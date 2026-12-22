"""Per-frame pose geometry for registered, rectified RGB-D pairs.

Depth is optical Z in millimetres. Each person's box centre is projected into
the RGB optical frame. Joint offsets use that origin and the same axes, in
metres. No cross-frame identity is retained.
"""

from collections import deque
from threading import Lock

import numpy as np

from plugins.camera_info import DEPTH_TOPIC_SUFFIXES, camera_id, for_topic, rescale_K


DEPTH_FORMAT = "image/depth-zlib"
MAX_SKEW_NS = 50_000_000


def box_center(box):
    """The same RGB pixel for normalised position and metric projection."""
    return ((float(box[0]) + float(box[2])) / 2,
            (float(box[1]) + float(box[3])) / 2)


def source_ns(message):
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    if stamp is None or not hasattr(stamp, "sec") or not hasattr(stamp, "nanosec"):
        return 0
    if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        return 0
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def input_topics(args):
    """Canvas sends both the first edge and the full list, in wiring order."""
    topics = [args.get("input_topic"), *(args.get("input_topics") or [])]
    return list(dict.fromkeys(t for t in topics if t))


def input_pair(args, *, defer_untyped=False):
    rgb, depth = [], []
    for topic in input_topics(args):
        fmt = for_topic(args.get("camera_info"), topic).get("format")
        if fmt == DEPTH_FORMAT or (not fmt and topic.endswith(DEPTH_TOPIC_SUFFIXES)):
            depth.append(topic)
        elif not fmt or fmt == "image/jpeg":
            rgb.append(topic)
        else:
            raise ValueError(f"Unsupported pose input format: {fmt}")
    # Core may supply only custom names before start. Without a depth
    # suffix or declarations we cannot choose the RGB base for outputs.
    if defer_untyped and len(rgb) == 2 and not depth and not args.get("camera_info"):
        return "", ""
    if len(depth) > 1 or len(rgb) > 1 or (depth and not rgb):
        raise ValueError("pose expects one RGB image and at most one registered depth stream")
    return (rgb[0] if rgb else ""), (depth[0] if depth else "")


class DepthStream:
    """Bounded, per-node compressed frame history. Decode only the chosen pair."""

    def __init__(self, topic, rgb, depth, confirmed=False):
        self.topic = topic
        self._lock = Lock()
        self._frames = deque(maxlen=12)
        self._decoded = (None, None)
        self.state = self._calibrate(rgb, depth, confirmed)

    def _calibrate(self, rgb, depth, confirmed):
        # A processor may inherit the colour port's vendor flags. Those do
        # not turn a monocular estimate into a measurement, even by opt-in.
        if (depth.get("source") == "inherited"
                or "perception/visual_depth" in (depth.get("pipeline") or [])):
            return "unverified_depth"
        if not rgb or not depth:
            return "missing_camera_info"
        vendor = depth.get("vendor") or {}
        if not isinstance(vendor, dict):
            return "invalid_calibration"
        registration = vendor.get("registration_to_color")
        if registration != "registered" and not (registration is None and confirmed):
            return "unregistered"
        if not camera_id(rgb) or camera_id(rgb) != camera_id(depth):
            return "camera_mismatch"
        rgb_vendor = rgb.get("vendor") or {}
        if not isinstance(rgb_vendor, dict):
            return "invalid_calibration"
        if (rgb_vendor.get("clock_id") and vendor.get("clock_id")
                and rgb_vendor["clock_id"] != vendor["clock_id"]):
            return "clock_mismatch"
        sizes = [cam.get(axis) for cam in (rgb, depth) for axis in ("width", "height")]
        if not all((type(v) is int or isinstance(v, float) and v.is_integer())
                   and v > 0 for v in sizes):
            return "invalid_calibration"
        self.rgb_size = [int(v) for v in sizes[:2]]
        self.depth_size = [int(v) for v in sizes[2:]]
        self.pixel_scale = None
        k = rgb.get("K")
        try:
            if self.rgb_size != self.depth_size:
                # A pure resize preserves rays only if both K matrices agree after scaling.
                if registration != "registered":
                    return "size_mismatch"
                k = rescale_K(k, self.rgb_size, self.depth_size)
                if k is None or depth.get("K") is None:
                    return "invalid_calibration"
                rw, rh = self.rgb_size
                dw, dh = self.depth_size
                self.pixel_scale = (dw / rw, dh / rh, 1.0)
            k = np.asarray(k if k is not None else depth.get("K"), dtype=float)
            if k.shape != (9,) or not np.isfinite(k).all() or min(k[0], k[4]) <= 0:
                return "invalid_calibration"
            if not np.allclose(k[[1, 3, 6, 7, 8]], [0, 0, 0, 0, 1]):
                return "invalid_calibration"
            if any(np.any(np.asarray(cam.get("D"), dtype=float))
                   for cam in (rgb, depth) if cam.get("D") is not None):
                return "distorted_image"
            if depth.get("K") is not None and (
                    np.shape(depth["K"]) != (9,) or not np.allclose(k, depth["K"], atol=.01)):
                return "calibration_mismatch"
            self.intrinsics = k[[0, 4, 2, 5]]
        except (TypeError, ValueError, OverflowError):
            return "invalid_calibration"
        return "ready"

    def push(self, message):
        stamp = source_ns(message)
        if stamp > 0 and self.state == "ready":
            with self._lock:
                self._frames.append((stamp, message))

    def enrich(self, skeleton, rgb_ns, threshold):
        """Compute all metric fields from one matched frame for both outputs."""
        meta = skeleton["depth"] = {"state": self.state, "frame": "rgb_optical",
                                    "joint_origin": "position_3d_m"}
        if self.state != "ready":
            return
        if not rgb_ns:
            meta["state"] = "missing_source_time"
            return
        meta["rgb_stamp_ns"] = str(rgb_ns)
        if self.rgb_size != skeleton["image_size"]:
            meta["state"] = "size_mismatch"
            return
        with self._lock:
            pair = min(self._frames, key=lambda item: abs(item[0] - rgb_ns), default=None)
        if pair is None:
            meta["state"] = "no_depth"
            return
        stamp, message = pair
        meta["depth_stamp_ns"] = str(stamp)
        if abs(stamp - rgb_ns) > MAX_SKEW_NS:
            meta["state"] = "unsynchronized"
            return
        from plugins.measure.geometry import DepthError, decode

        # Only the inference worker touches this one-frame cache. Two RGB
        # frames can select the same depth capture. Stamps alone may repeat.
        previous, depth = self._decoded
        if previous is not message:
            try:
                depth = decode(bytes(message.data), *self.depth_size)
            except DepthError:
                meta["state"] = "invalid_depth"
                return
            self._decoded = (message, depth)
        result = observe(skeleton, depth, self.intrinsics, threshold,
                         pixel_scale=self.pixel_scale)
        meta["state"] = result["state"]
        for person, extra in zip(skeleton["persons"], result["persons"]):
            person.update(extra)


def _project(u, v, depth, intrinsics):
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h):
        return None
    x, y = min(round(float(u)), w - 1), min(round(float(v)), h - 1)
    patch = depth[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
    valid = patch[(patch > 0) & (patch < 65.535)]
    if len(valid) <= patch.size // 2 or not 0 < depth[y, x] < 65.535:
        return None
    z = float(np.median(valid))
    # Reject mixed foreground/background depths rather than filling an edge.
    if np.max(np.abs(valid - z)) > 0.10:
        return None
    fx, fy, cx, cy = intrinsics
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])


def _person(samples, depth, intrinsics, threshold, origin):
    points = [_project(u, v, depth, intrinsics)
              if 0 < score <= 1 and score >= threshold else None
              for u, v, score in samples[:17]]
    # Never mix optical coordinates into a person-relative array, even when
    # only the centre pixel is invalid. Keep every COCO index in place.
    offsets = [p - origin if p is not None and origin is not None else None for p in points]
    distances = [float(np.linalg.norm(v)) if v is not None else None for v in offsets]
    distance, index = min(((d, i) for i, d in enumerate(distances) if d is not None),
                          default=(None, None))
    result = {
        "position_3d_m": origin.tolist() if origin is not None else None,
        "keypoints_3d_m": [v.tolist() if v is not None else None for v in offsets],
        "keypoint_distances_m": distances,
        "nearest_keypoint_index": index,
        "nearest_keypoint_distance_m": distance,
        "torso_center_m": None, "torso_distance_m": None, "facing": "unknown",
        "quality_flags": [],
    }
    if origin is None:
        result["quality_flags"].append("missing_position")
    if any(p is None for p in points):
        result["quality_flags"].append("partial_depth_or_pose")
    ls, rs, lh, rh = (points[i] for i in (5, 6, 11, 12))
    if any(p is None for p in (ls, rs, lh, rh)):
        result["quality_flags"].append("incomplete_torso")
        return result
    torso = (ls + rs + lh + rh) / 4
    if origin is not None:
        relative = torso - origin
        result["torso_center_m"] = relative.tolist()
        result["torso_distance_m"] = float(np.linalg.norm(relative))
    # Facing still uses the ray to the camera. The relative torso can be zero.
    # Anatomical left projects to image right for a front-facing subject.
    normal = np.cross(ls - rs, (ls + rs - lh - rh) / 2)
    norm = np.linalg.norm(normal)
    if norm < 0.01 or np.dot(ls - rs, lh - rh) <= 0:
        result["quality_flags"].append("ambiguous_orientation")
        return result
    cosine = np.dot(normal / norm, -torso / np.linalg.norm(torso))
    result["facing"] = "front" if cosine > .5 else "back" if cosine < -.5 else "side"
    return result


def observe(skeleton, depth_m, intrinsics, threshold=.5, *, pixel_scale=None):
    """Project the COCO-17 prefix, excluding optional hand landmarks."""
    persons = []
    for person in skeleton["persons"]:
        samples = np.asarray(person["keypoints"][:17], dtype=float)
        if samples.shape != (17, 3):
            return {"state": "invalid_pose", "persons": []}
        if pixel_scale is not None:
            # Work on a copy in depth pixels. Preserve the RGB joints and their scores.
            samples = samples * pixel_scale
        origin = None
        if person.get("bbox") is not None:
            u, v = box_center(person["bbox"])
            if pixel_scale is not None:
                u, v = u * pixel_scale[0], v * pixel_scale[1]
            origin = _project(u, v, depth_m, intrinsics)
        persons.append(_person(samples, depth_m, intrinsics, threshold, origin))
    return {"state": "ok", "persons": persons}
