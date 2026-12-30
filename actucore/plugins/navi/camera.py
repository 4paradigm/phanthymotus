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

from ..camera_optics import (
    SCHEMA,
    camera_id,
    for_topic,
    half_fov,
    half_vfov,
    horizontal_intrinsics,
    vertical_intrinsics,
)

__all__ = [
    "SCHEMA",
    "for_topic",
    "horizontal_intrinsics",
    "vertical_intrinsics",
    "half_fov",
    "half_vfov",
    "camera_id",
    "ground_origin",
    "mount_topic",
    "capture_mount",
]


#: Parent frames whose origin is the body centre projected onto the ground.
#: `base_footprint` is ground-projected by ROS convention, so declaring it is
#: already the statement we need. `base_link` and `body` are not: most vendor
#: URDFs put them at the pelvis or the chassis plate, and the two differ by the
#: robot's whole standing height. Those must say so with `origin`.
_GROUND_ORIGIN_FRAMES = ("base_footprint",)
_GROUND_ORIGIN_FRAMES_BY_DECLARATION = ("base_link", "body")


def ground_origin(mount) -> bool:
    """Whether the mount's parent frame has its origin on the ground.

    `navi` projects depth into the body frame and drops everything below 20 cm
    as floor, which reads the transform's `z` as *height above the ground*. If
    the publisher's origin is the pelvis instead, that number is short by the
    robot's standing height, the floor is never dropped, and the ground reads
    as a wall directly ahead — a permanent "front blocked" with nothing in any
    log. The failure is not detectable from the matrix: a head camera 1.4 m
    above the ground and one 0.4 m above a pelvis are both plausible mounts.

    So it has to be declared, not guessed. "Don't know" is treated as "not
    ground-projected" and the card stays in 2D camera mode, which is wrong in
    the recoverable direction.
    """
    if not isinstance(mount, dict):
        return False
    frame = mount.get("parent_frame")
    if frame in _GROUND_ORIGIN_FRAMES:
        return True
    return (frame in _GROUND_ORIGIN_FRAMES_BY_DECLARATION
            and mount.get("origin") == "ground_projected")


def mount_topic(vendor):
    """Use a body mount only when its camera also declares a pose-pairing clock."""
    mount = vendor.get("body_mount")
    clock = vendor.get("clock_reference")
    if (not isinstance(clock, dict) or not clock.get("domain_id")
            or clock.get("clock_id") != "host_realtime"
            or clock.get("timestamp_basis") != "host_realtime"
            or vendor.get("timestamp_semantics") != "source_capture_mapped"
            or not isinstance(mount, dict) or mount.get("schema") != "motus.camera_mount/1"
            or mount.get("mode") not in ("dynamic", "static") or mount.get("length_unit") != "m"
            or mount.get("parent_frame") not in (*_GROUND_ORIGIN_FRAMES,
                                                 *_GROUND_ORIGIN_FRAMES_BY_DECLARATION)
            or not ground_origin(mount)
            or mount.get("transform_direction") != "body_from_camera"
            or mount.get("child_frame") != vendor.get("frame_id")
            or not all(isinstance(value, str) and value for value in
                       (mount.get("topic"), mount.get("epoch"), mount.get("version"),
                        vendor.get("frame_id"), vendor.get("clock_id")))):
        return None
    return mount["topic"]


def capture_mount(vendor, sample):
    """Read the measured stamp, rigid body-from-camera transform and validation flag."""
    import numpy as np

    if not mount_topic(vendor):
        return None
    declared = vendor["body_mount"]
    identity = ("schema", "mode", "length_unit", "transform_direction", "parent_frame",
                "child_frame", "epoch", "version")
    if any(sample.get(key) != declared[key] for key in identity):
        return None
    is_static = declared["mode"] == "static"
    stamp_ns = sample.get("stamp_ns")
    if is_static:
        if stamp_ns is None:
            stamp_ns = 0
        elif type(stamp_ns) is not int or stamp_ns < 0:
            return None
        if "clock_id" in sample and sample.get("clock_id") != vendor["clock_id"]:
            return None
    else:
        if (type(stamp_ns) is not int or stamp_ns <= 0
                or sample.get("stamp_source") != "measurement"
                or sample.get("clock_id") != vendor["clock_id"]):
            return None
    measurement = sample
    if sample.get("status") == "unavailable":
        if is_static:
            return None
        # The driver may repeat a measured transform under its original stamp.
        measurement = sample.get("previous_measurement")
        if (not isinstance(measurement, dict)
                or any(key in measurement and measurement[key] != sample.get(key)
                       for key in (*identity, "clock_id", "stamp_source", "source"))):
            return None
        previous_ns = measurement.get("stamp_ns")
        if type(previous_ns) is not int or not 0 < previous_ns <= stamp_ns:
            return None
        stamp_ns = previous_ns
    elif sample.get("status") != "available":
        return None
    try:
        mat = np.asarray(measurement.get("matrix"), dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if (mat.shape != (4, 4) or not np.isfinite(mat).all()
            or not np.allclose(mat[3], (0, 0, 0, 1), atol=1e-6)
            or not np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3), atol=1e-5)
            or not math.isclose(np.linalg.det(mat[:3, :3]), 1., abs_tol=1e-5)):
        return None
    return stamp_ns, mat, declared.get("accuracy_validated") is True and measurement.get("accuracy_validated") is True
