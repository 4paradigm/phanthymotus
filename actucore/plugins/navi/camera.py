"""Reading `motus.camera/1` — the consumer half of the camera declaration.

The spec is `phanthymotus-driver/README_dev.md` § Camera Parameters. This is a
**separate implementation of it**, not a shared import: the same rule as
`motus.control/1`, where a shared schema package would couple the two
repositories' release cadence and the `schema` field exists precisely to keep
them independent. What is shared is the document.

So this module is deliberately small and forgiving where the driver's is strict.
A driver must not be able to *emit* a declaration that is out of spec — its
`build()` validates and raises, in its own unit test. A consumer facing a
declaration it does not like has a different job: carry on, conservatively, and
say what it could not read. Refusing to navigate because a camera card shipped a
malformed field would turn one card's bug into a robot that will not move.

Why any of this exists: navi's avoidance corridor is metric, so every tick it
converts its half-width back into a range of image columns using the camera's
horizontal half field of view. On r1_sz that number was typed into navi's own
config as 0.55 rad against a lens measuring 0.888, and the corridor came out
1.86 m wide — wider than any door. Every doorframe read as dead ahead and the
robot turned away from openings it fitted through, while the depth map reported
clear. The camera knew, and had no way to say so.
"""
from __future__ import annotations

import math
from typing import NamedTuple

SCHEMA = "motus.camera/1"


def for_topic(declarations, topic: str) -> dict:
    """The declaration covering `topic`, or `{}`.

    How a consumer joins: it already knows which topic it bound as its depth
    input, so it looks that topic up. Not by position in the list — a card may
    publish several ports and a consumer may have several inputs — and not by
    the upstream card's name, which would undo the reason this card dispatches
    inputs by what they carry.

    `declarations` is what agent-core passes on `start`: a mapping from topic to
    declaration. A list is accepted too, so this also works when handed a
    card's raw `info()` output.
    """
    if isinstance(declarations, dict):
        entry = declarations.get(topic)
        return entry if isinstance(entry, dict) else {}
    for entry in declarations or ():
        if isinstance(entry, dict) and entry.get("topic") == topic:
            return entry
    return {}


class HorizontalIntrinsics(NamedTuple):
    width: float
    fx: float
    cx: float

    def for_width(self, width: int) -> tuple[float, float]:
        """Scale the focal length and principal point using pixel centres."""
        scale = width / self.width
        return self.fx * scale, (self.cx + 0.5) * scale - 0.5


def horizontal_intrinsics(declaration: dict) -> HorizontalIntrinsics | None:
    """Read the horizontal intrinsics of a rectified depth image."""
    if declaration.get("schema") != SCHEMA or declaration.get("distortion_model") != "pinhole":
        return None
    k = declaration.get("K")
    width = declaration.get("width")
    if not isinstance(k, (list, tuple)) or len(k) != 9:
        return None
    if type(width) is not int or width <= 0 or k[1] != 0 or tuple(k[6:]) != (0, 0, 1):
        return None
    values = (k[0], k[2])
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        return None
    try:
        width, fx, cx = map(float, (width, *values))
    except OverflowError:
        return None
    if not (0 < fx < math.inf and 0 <= cx < width and math.isfinite(width / fx)):
        return None
    return HorizontalIntrinsics(width, fx, cx)


def vertical_intrinsics(declaration: dict) -> tuple[int, float, float] | None:
    """Read the vertical axis of the rectified depth camera calibration."""
    if horizontal_intrinsics(declaration) is None:
        return None
    height = declaration.get("height")
    k = declaration["K"]
    if type(height) is not int or height <= 0 or k[3] != 0:
        return None
    fy, cy = k[4], k[5]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (fy, cy)):
        return None
    try:
        fy, cy = float(fy), float(cy)
    except OverflowError:
        return None
    if not (0 < fy < math.inf and 0 <= cy < height and math.isfinite(height / fy)):
        return None
    return height, fy, cy


def half_fov(declaration: dict) -> tuple:
    """`(half_fov_rad, source)` for the horizontal axis, or `(None, reason)`.

    **`K` wins over the declared angle when both are present.** A calibration
    matrix is solved from many observations; the angle beside it is usually a
    tape measure and some trigonometry. Preferring the coarser number because it
    sits in a handier field would be backwards.

    Anything unusable returns `None` with a reason fit to put in front of an
    operator, rather than a default — telling the two apart is the entire point
    of the format, and a consumer that substitutes a plausible number here
    recreates the bug it was written to prevent.
    """
    if not isinstance(declaration, dict) or not declaration:
        return None, "没有声明"

    schema = declaration.get("schema")
    if schema != SCHEMA:
        return None, f"schema 是 {schema!r}，不是 {SCHEMA!r}"

    K = declaration.get("K")
    width = declaration.get("width")
    if isinstance(K, (list, tuple)) and len(K) == 9 and width:
        try:
            fx, width = float(K[0]), float(width)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            if 0 < fx < math.inf and 0 < width < math.inf:
                angle = math.atan((width / 2.0) / fx)
                if 0 < angle < math.pi / 2:
                    return angle, "derived-from-K"

    angle = declaration.get("half_fov_rad")
    if angle is None:
        return None, "声明里没有视场角"
    if isinstance(angle, bool) or not isinstance(angle, (int, float)):
        return None, f"half_fov_rad 不是数字：{angle!r}"
    angle = float(angle)
    if not 0.0 < angle < math.pi / 2:
        # The driver's `build()` refuses these, so reaching here means a card
        # that did not go through it. Named rather than clamped: the likeliest
        # cause is the full angle in a half-angle field, and silently halving it
        # would be a guess about somebody else's bug.
        return None, (f"half_fov_rad={angle:.3f} 不在 (0, π/2) 内 —— 这个字段是"
                      f"**半**视场角，填进来的像是全视场角")

    source = declaration.get("source") or "unspecified"
    return angle, str(source)


def camera_id(declaration: dict) -> str:
    """The camera identity, which survives every stage of the chain.

    What makes "these two inputs are looking through the same lens" a checkable
    statement rather than an assumption.
    """
    if not isinstance(declaration, dict):
        return ""
    return str(declaration.get("id") or "")


def source_capture_clock(vendor):
    """Whether a camera's capture stamps are mapped to the host pose timeline."""
    clock = vendor.get("clock_reference")
    return (isinstance(clock, dict) and bool(clock.get("domain_id"))
            and clock.get("clock_id") == clock.get("timestamp_basis") == "host_realtime"
            and vendor.get("timestamp_semantics") == "source_capture_mapped")


def mount_topic(vendor):
    """Use a body mount only when its camera also declares a pose-pairing clock."""
    mount = vendor.get("body_mount")
    if (not source_capture_clock(vendor)
            or not isinstance(mount, dict) or mount.get("schema") != "motus.camera_mount/1"
            or mount.get("mode") != "dynamic" or mount.get("length_unit") != "m"
            or mount.get("parent_frame") not in ("base_link", "base_footprint", "body")
            or mount.get("transform_direction") != "body_from_camera"
            or mount.get("child_frame") != vendor.get("frame_id")
            or not all(isinstance(value, str) and value for value in
                       (mount.get("topic"), mount.get("epoch"), mount.get("version"),
                        vendor.get("frame_id"), vendor.get("clock_id")))):
        return None
    return mount["topic"]


def capture_mount(vendor, sample):
    """Read a rigid body-from-camera transform for one identified measurement."""
    import numpy as np

    if not mount_topic(vendor):
        return None
    declared = vendor["body_mount"]
    if (sample.get("status") != "available" or sample.get("stamp_source") != "measurement"
            or sample.get("clock_id") != vendor["clock_id"]
            or any(sample.get(key) != declared[key] for key in
                   ("schema", "mode", "length_unit", "transform_direction", "parent_frame",
                    "child_frame", "epoch", "version"))):
        return None
    try:
        mat = np.asarray(sample.get("matrix"), dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if (mat.shape != (4, 4) or not np.isfinite(mat).all()
            or not np.allclose(mat[3], (0, 0, 0, 1), atol=1e-6)
            or not np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3), atol=1e-5)
            or not math.isclose(np.linalg.det(mat[:3, :3]), 1., abs_tol=1e-5)):
        return None
    return mat, declared.get("accuracy_validated") is True and sample.get("accuracy_validated") is True


def optical_distortion(declaration):
    """A rectified pinhole image has no warp when optional D is omitted."""
    values = declaration.get("D")
    if declaration.get("distortion_model") == "pinhole" and (values is None or
            isinstance(values, (list, tuple)) and all(value == 0 for value in values)):
        return ()
    return values


def registered_target_source(binding, detector, depth):
    """Identify a precise optical pairing or the existing receipt-time fallback."""
    objects = binding.get("objects") or ""
    metric = binding.get("depth_map") or binding.get("depth_summary") or ""
    if not objects or not metric:
        return None
    root = objects.removesuffix("/objects")
    common = objects.endswith("/objects") and bool(root) and metric in (
        root + "/visual_depth", root + "/visual_depth_summary")
    for name in ("id", "distortion_model"):
        if detector.get(name) is not None and depth.get(name) is not None and detector[name] != depth[name]:
            return None
    detector_distortion, depth_distortion = map(optical_distortion, (detector, depth))
    if (detector_distortion is not None and depth_distortion is not None
            and detector_distortion != depth_distortion):
        return None
    if detector.get("half_fov_rad") is not None and depth.get("half_fov_rad") is not None:
        try:
            if not math.isclose(float(detector["half_fov_rad"]), float(depth["half_fov_rad"]), rel_tol=1e-6):
                return None
        except (ValueError, TypeError):
            return None
    vendors = [entry.get("vendor") or {} for entry in (detector, depth)]
    # Clock metadata controls temporal association, not whether two pixels
    # describe the same optical ray. Legacy drivers need no new declarations.
    for name in ("frame_id", "body_mount"):
        a, b = (vendor.get(name) for vendor in vendors)
        if a and b and a != b:
            return None
    for entry, stage in ((detector, "perception/vop"), (depth, "perception/visual_depth")):
        if common and entry.get("pipeline") and entry["pipeline"][-1] != stage:
            return None
        if any(entry.get(key) or (entry.get("vendor") or {}).get(key) for key in ("crop", "roi")):
            return None
    if common and detector.get("pipeline") and depth.get("pipeline") and detector["pipeline"][:-1] != depth["pipeline"][:-1]:
        return None
    if detector.get("K") and depth.get("K"):
        try:
            def normalized(entry, principal_offset):
                k = entry["K"]
                if len(k) != 9:
                    raise ValueError("invalid K")
                dimensions = [entry["width"]] * 3 + [entry["height"]] * 3 + [1] * 3
                return [(float(v) + (principal_offset if index in (2, 5) else 0.)) / dimension
                        for index, (v, dimension) in enumerate(zip(k, dimensions))]
            # Retain direct-scaled declarations and the pixel-centre resize
            # convention already used by HorizontalIntrinsics.for_width.
            # Each convention must match the complete calibration matrix.
            if not any(all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
                           for a, b in zip(normalized(detector, offset), normalized(depth, offset)))
                       for offset in (0., .5)):
                return None
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return None
    if common:
        return ("jpeg" if binding.get("depth_map") else "summary"), root, camera_id(detector) or camera_id(depth)
    # Matching camera names or timestamps alone do not identify the same rays.
    # On one declared optical frame, matching normalized calibration identifies
    # rays across full-frame resize, including the principal point and distortion.
    if (camera_id(detector) and camera_id(detector) == camera_id(depth)
            and detector.get("K") and depth.get("K") and detector.get("distortion_model") in ("pinhole", "plumb_bob")
            and detector.get("distortion_model") == depth.get("distortion_model")
            and detector_distortion is not None and detector_distortion == depth_distortion
            and horizontal_intrinsics(detector) and horizontal_intrinsics(depth)
            and vertical_intrinsics(detector) and vertical_intrinsics(depth)):
        optical_frame = vendors[0].get("frame_id") or vendors[1].get("frame_id") or camera_id(detector)
        return "registered", objects, metric, optical_frame
    # Incomplete calibration is an existing degraded input tier, not a failed
    # start. Preserve its image-centre/FOV range estimate without claiming that
    # acquisition stamps or exact calibrated rays have been registered. Any
    # explicit identity, calibration, crop or optical-frame conflict above still
    # prevents association.
    return "legacy", objects, metric, camera_id(detector) or camera_id(depth)
