"""Explicit acquisitions for tests that construct Navi inputs without sensor callbacks."""
from itertools import count

from plugins.navi.track import TargetObservation


_sequence = count(1)


def acquisition(objects, depth, receipt=None):
    if objects is None or not depth or depth.get("map") is None:
        return None
    # Many control-law fixtures have no wall clock. Give each simulated acquisition
    # its own identifier; retain explicit repeats and calibrated capture/pose fields.
    sample = {k: v for k, v in depth.items() if k not in ("target_observation", "grid_projection", "surface_evidence")}
    stamp = sample.get("capture_ms") or sample.get("frame_id") or receipt or sample.get("control_ms") or 1
    ns = sample.get("source_stamp_ns")
    if ns is None:
        ns = stamp * 10**6 if ("frame_id" in sample or receipt) else next(_sequence)
    sample.update(capture_ms=stamp, source_stamp_ns=ns)
    sample.setdefault("frame_id", receipt or stamp)
    return TargetObservation(objects, sample, stamp, ("synthetic-camera", 1), receipt or sample["frame_id"])


def paired_step(step, *, detections, depth, **kwargs):
    pair = acquisition(detections, depth, kwargs.get("objects_ms") or kwargs.get("receipt_ms"))
    return step(detections=pair.detections if pair else detections, depth=depth, target_observation=pair, **kwargs)


def paired_match(match, snapshot, detections, depth, **kwargs):
    pair = acquisition(detections, depth)
    return match(snapshot, detections, depth, target_observation=pair, **kwargs)


def acquired_scene(objects, depth, odom, receipt):
    pair = acquisition(objects, depth, receipt)
    return objects, dict(depth, target_observation=pair) if depth else depth, odom, receipt
