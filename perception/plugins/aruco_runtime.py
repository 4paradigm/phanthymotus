"""ArUco detection, calibrated pose estimation and rendering with OpenCV."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


DICTIONARIES = ("DICT_4X4_50", "DICT_5X5_50", "DICT_6X6_250", "DICT_7X7_50")
DEFAULT_DICTIONARY = DICTIONARIES[0]
MAX_REPROJECTION_PX = 3.0


@dataclass(frozen=True)
class Calibration:
    width: int
    height: int
    matrix: np.ndarray
    distortion: np.ndarray | None

    def matches(self, other):
        return (other is not None and self.width == other.width and self.height == other.height
                and np.array_equal(self.matrix, other.matrix)
                and np.array_equal(self.distortion, other.distortion))

    @classmethod
    def from_declaration(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Expected camera calibration metadata for this image stream.")
        width, height = value.get("width"), value.get("height")
        if any(type(n) is not int or n <= 0 for n in (width, height)):
            raise ValueError("Calibration needs positive integer width and height.")
        try:
            matrix = np.asarray(value.get("K"), dtype=np.float64).reshape(3, 3)
            coeffs = value.get("D")
            distortion = np.asarray([] if coeffs is None else coeffs, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Calibration requires numeric K (nine values) and D.") from exc
        if (not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0
                or matrix[0, 1] != 0 or matrix[1, 0] != 0
                or not np.array_equal(matrix[2], [0, 0, 1])):
            raise ValueError("Calibration K must be a finite pinhole matrix with positive focal lengths.")
        if distortion.ndim != 1 or not np.isfinite(distortion).all():
            raise ValueError("Calibration D must be a finite list of distortion coefficients.")
        model = value.get("distortion_model")
        if model in ("pinhole", "none") and not np.any(distortion):
            return cls(width, height, matrix, None)
        if ((model == "plumb_bob" and distortion.size in (4, 5))
                or (model == "rational_polynomial" and distortion.size == 8)):
            return cls(width, height, matrix, distortion)
        raise ValueError("Calibration needs a pinhole, plumb_bob, or rational_polynomial model with matching D.")


@dataclass(frozen=True)
class CameraModel:
    """Use camera metadata when available; keep approximations local to ArUco."""

    calibration: Calibration | None
    source: str
    half_fov_h: float | None = None
    half_fov_v: float | None = None

    @property
    def status(self):
        return "calibrated" if self.source == "camera_info" else "estimated"

    def metadata(self):
        result = {"pose_status": self.status, "intrinsics_source": self.source}
        if self.status == "estimated":
            result["warning"] = (
                "相机参数不完整，当前为近似位姿，精度有限。 "
                "Approximate pose: camera intrinsics or distortion are estimated; metric accuracy is limited.")
        return result

    def matches(self, other):
        return (self.source == other.source and self.half_fov_h == other.half_fov_h
                and self.half_fov_v == other.half_fov_v
                and (self.calibration.matches(other.calibration) if self.calibration is not None
                     else other.calibration is None))

    @classmethod
    def from_declaration(cls, declaration):
        try:
            return cls(Calibration.from_declaration(declaration), "camera_info")
        except ValueError:
            pass
        # An otherwise valid K remains useful when the distortion model is
        # missing or unsupported, but zero distortion is explicitly an estimate.
        try:
            calibration = Calibration.from_declaration({**declaration, "distortion_model": "pinhole", "D": []})
            return cls(calibration, "estimated_from_K")
        except ValueError:
            pass

        def angle(key):
            value = declaration.get(key)
            return value if (type(value) in (int, float) and math.isfinite(value)
                             and 0 < value < math.pi / 2) else None

        horizontal, vertical = angle("half_fov_rad"), angle("half_fov_v_rad")
        if horizontal is not None or vertical is not None:
            return cls(None, "estimated_from_fov", horizontal, vertical)
        # This is an explicit assumption, not a measured camera declaration.
        return cls(None, "assumed_60deg_horizontal_fov", math.radians(30))

    def for_frame(self, width, height):
        if self.calibration is not None:
            if (width, height) != (self.calibration.width, self.calibration.height):
                raise ValueError("Camera JPEG dimensions differ from camera calibration.")
            return self.calibration
        fx = width / (2 * math.tan(self.half_fov_h)) if self.half_fov_h is not None else None
        fy = height / (2 * math.tan(self.half_fov_v)) if self.half_fov_v is not None else None
        # One known FOV assumes square pixels; two preserve independent axes.
        matrix = np.array([[fx if fx is not None else fy, 0, width / 2],
                           [0, fy if fy is not None else fx, height / 2], [0, 0, 1]], dtype=np.float64)
        return Calibration(width, height, matrix, None)


class MarkerDetector:
    def __init__(self, dictionary, *, draw_overlay=True):
        try:
            import cv2

            aruco = cv2.aruco
            get_dictionary = getattr(aruco, "getPredefinedDictionary", None) or aruco.Dictionary_get
            marker_dictionary = get_dictionary(getattr(aruco, dictionary))
            if hasattr(aruco, "ArucoDetector"):
                self._detect = aruco.ArucoDetector(marker_dictionary, aruco.DetectorParameters()).detectMarkers
            else:
                parameters = aruco.DetectorParameters_create()
                self._detect = lambda gray: aruco.detectMarkers(gray, marker_dictionary, parameters=parameters)
            # Check the rest of the native API before accepting a camera stream.
            required = ["solvePnP", "solvePnPGeneric", "projectPoints", "Rodrigues"]
            if draw_overlay:
                required.append("drawFrameAxes")
            if (not all(callable(getattr(cv2, name, None)) for name in required)
                    or not hasattr(cv2, "SOLVEPNP_IPPE_SQUARE")):
                raise AttributeError("calibrated pose API is unavailable")
        except (AttributeError, ImportError, OSError) as exc:
            raise RuntimeError("This Perception image lacks OpenCV ArUco or the calibrated pose API. "
                               "Use a compatible Perception image.") from exc
        self.cv = cv2
        self.draw_overlay = draw_overlay

    def _detect_markers(self, image):
        cv = self.cv
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return
        for marker_id, quad in zip(ids.reshape(-1), corners):
            pixels = np.asarray(quad, dtype=np.float64).reshape(4, 2)
            if np.isfinite(pixels).all():
                yield int(marker_id), pixels

    def _draw_marker(self, image, marker_id, pixels):
        cv = self.cv
        outline = np.rint(pixels).astype(np.int32)
        color = (0, 200, 255)
        cv.polylines(image, [outline], True, color, 1)
        cv.putText(image, str(marker_id), tuple(outline[0]), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    def estimate(self, image, calibration, marker_size_m):
        """Return each accepted marker's pose and optionally draw it on the source image."""
        cv = self.cv
        if image.shape[:2] != (calibration.height, calibration.width):
            raise ValueError("Decoded frame dimensions differ from camera calibration.")
        half = marker_size_m / 2
        # OpenCV IPPE_SQUARE order matches the detected, marker-oriented corners.
        square = np.array([[-half, half, 0], [half, half, 0],
                           [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        markers = []
        for marker_id, pixels in self._detect_markers(image):
            pose = self._solve(square, pixels, calibration)
            if pose is None:
                continue
            rms, rotation, translation = pose
            if self.draw_overlay:
                cv.drawFrameAxes(image, calibration.matrix, calibration.distortion, rotation, translation, half)
                self._draw_marker(image, marker_id, pixels)
            markers.append({"id": marker_id, "translation_m": translation.reshape(3).tolist(),
                            "rotation_rvec_rad": rotation.reshape(3).tolist(), "reprojection_rms_px": rms})
        return sorted(markers, key=lambda marker: marker["id"])

    def _solve(self, square, pixels, calibration):
        cv = self.cv
        matrix, distortion = calibration.matrix, calibration.distortion
        candidates = []
        try:
            _, rotations, translations, *_ = cv.solvePnPGeneric(
                square, pixels, matrix, distortion, flags=cv.SOLVEPNP_IPPE_SQUARE)
            candidates.extend(zip(rotations, translations))
        except cv.error:
            pass
        # IPPE can return degenerate candidates for a square viewed head-on.
        try:
            ok, rotation, translation = cv.solvePnP(
                square, pixels, matrix, distortion, flags=cv.SOLVEPNP_ITERATIVE)
            if ok:
                candidates.append((rotation, translation))
        except cv.error:
            pass
        best = None
        for rotation, translation in candidates:
            if not (np.isfinite(rotation).all() and np.isfinite(translation).all()):
                continue
            axes, _ = cv.Rodrigues(rotation)
            if np.any((square @ axes.T + translation.reshape(3))[:, 2] <= 0):
                continue
            projected, _ = cv.projectPoints(square, rotation, translation, matrix, distortion)
            residual = projected.reshape(4, 2) - pixels
            rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
            if rms <= MAX_REPROJECTION_PX and (best is None or rms < best[0]):
                best = rms, rotation, translation
        return best
