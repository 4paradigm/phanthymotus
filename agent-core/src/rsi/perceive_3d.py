"""Class-independent RGB-D pose estimates for pixel boxes from one VOP exposure."""
from __future__ import annotations

import asyncio
import inspect
import io
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image


def _camera(calibration, shape):
    height, width = shape
    if (not isinstance(calibration, dict) or not {"K", "T_base_from_cam"} <= calibration.keys()
            or (calibration.get("width", width), calibration.get("height", height)) != (width, height)):
        raise ValueError("missing calibration or incorrect resolution")
    k = np.asarray(calibration["K"], dtype=float).reshape(3, 3)
    t = np.asarray(calibration["T_base_from_cam"], dtype=float).reshape(4, 4)
    r = t[:3, :3]
    if (not np.isfinite(k).all() or not np.isfinite(t).all() or min(k[0, 0], k[1, 1]) <= 0
            or abs(np.linalg.det(k)) < 1e-12
            or not np.allclose(k[2], [0, 0, 1]) or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-3) or np.linalg.det(r) < 0):
        raise ValueError("invalid rectified camera geometry")
    return t[:3, 3], r @ np.linalg.inv(k), k[0, 0]


def _self_mask(xyz, capsules):
    """Distance to clamped line segments, including the hemispherical ends."""
    masked = np.zeros(len(xyz), dtype=bool)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    for _, p0, p1, radius, _ in capsules:
        radius += .018
        if np.any(np.minimum(p0, p1) > hi+radius) or np.any(np.maximum(p0, p1) < lo-radius):
            continue
        segment = np.subtract(p1, p0)
        delta = xyz - p0
        t = np.clip((delta @ segment) / max(segment @ segment, 1e-12), 0., 1.)
        delta -= t[:, None]*segment
        masked |= np.einsum("ij,ij->i", delta, delta) <= radius**2
    return masked


def _estimate(box, depth, camera, capsules):
    origin, rays, fx = camera
    x1, y1, x2, y2 = box
    bw, bh = x2-x1, y2-y1
    px = max(14, int(.4*bw))
    left, top = max(0, x1-px), max(0, y1-max(8, int(.15*bh)))
    patch = depth[top:y2+max(22, int(.35*bh)), left:x2+px]
    v, u = np.nonzero((patch > .15) & (patch < 2.2))
    d = patch[v, u]
    v += top
    u += left
    inside = (u >= x1) & (u < x2) & (v >= y1) & (v < y2)
    if inside.sum() < 20:
        return None
    xyz = origin + d[:, None]*(u[:, None]*rays[:, 0] + v[:, None]*rays[:, 1] + rays[:, 2])
    masked = _self_mask(xyz, capsules)
    fraction = float(masked[inside].mean())
    usable = inside & ~masked
    if fraction > .65 or usable.sum() < 20:
        return None
    core = (usable & (u >= x1+.15*bw) & (u < x2-.15*bw) & (v >= y1+.10*bh) & (v < y2-.10*bh))
    if not core.any():
        return None
    front = np.percentile(d[core], 20)
    fg = usable & (d >= front-.030) & (d <= front+.140)
    if fg.sum() < 15:
        return None
    # Use only observed, nearby support outside the box. A single frame can span several surfaces.
    xy = np.median(xyz[fg, :2], axis=0)
    z = xyz[:, 2]
    bottom = np.percentile(z[fg], 3)
    ring = (~inside & ~masked & (v >= y1+.55*bh) & (np.linalg.norm(xyz[:, :2]-xy, axis=1) <= .18)
            & (z >= bottom-.045) & (z <= bottom+.025))
    support = float(np.median(z[ring]) if ring.sum() >= 15 else bottom)
    fg &= z > support+.014
    if fg.sum() < 15:
        return None
    points = xyz[fg, :2]
    center = np.median(points, axis=0)
    radial = center-origin[:2]
    distance = np.linalg.norm(radial)
    radial /= max(distance, 1e-9)
    lateral = np.array([-radial[1], radial[0]])
    lateral_span = np.ptp(np.percentile(points @ lateral, [5, 95]))
    pixel_width = .86*bw*np.median(d[fg])/fx
    radius = float(np.clip(.5*max(lateral_span, min(pixel_width, lateral_span+.016)), .024, .055))
    # The first depth returns describe the visible skin, not the central axis.
    axis_distance = np.percentile((points-origin[:2]) @ radial, 15) + radius
    top_z = np.percentile(z[fg], 97)
    if np.mean(v[fg] < y1+.35*bh) < .15:
        # Sparse top returns: intersect the top-center ray with the vertical axis plane.
        ray = rays @ [x1+.5*bw, y1, 1.]
        denom = ray[:2] @ radial
        if denom > 1e-6:
            rgb_top = origin[2] + ray[2]*axis_distance/denom
            if top_z < rgb_top < support+.35:
                top_z = rgb_top
    height = float(top_z-support)
    if height < .020:
        return None
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    major = float(np.ptp(np.percentile(points @ axis, [3, 97])))
    upright = height >= .11 and height > 1.15*major
    if upright:
        center = origin[:2]+radial*axis_distance
        zc, yaw, length = support+height/2, 0., height
    else:
        radius = float(np.clip(.5*height, .024, .050))
        zc, yaw, length = support+radius, math.atan2(axis[1], axis[0]), major
    return dict(center_m=[*center.tolist(), zc], support_z_m=support, height_m=height,
                radius_m=radius, length_m=length, orientation="upright" if upright else "horizontal",
                yaw_rad=yaw, self_masked_fraction=fraction)


def estimate_3d_objects(detections, depth_m, calibration, q16, fk_model, *, classes=None, min_confidence=.35):
    """Estimate poses in base_Link from registered optical depth (metres), in left-to-right order."""
    depth = np.asarray(depth_m)
    if depth.ndim != 2 or depth.dtype.kind != "f" or not 0 <= min_confidence <= 1:
        raise ValueError("invalid aligned depth or minimum confidence")
    camera = _camera(calibration, depth.shape)
    capsules = list(fk_model.world_capsules(q16))
    labels = {label.casefold() for label in classes} if classes else None
    objects = []
    for det in detections:
        name, score = det["name"], float(det["confidence"])
        if not min_confidence <= score <= 1 or (labels and name.casefold() not in labels):
            continue
        x1, y1, x2, y2 = det["bbox"]
        box = [max(0, math.floor(x1)), max(0, math.floor(y1)),
               min(depth.shape[1], math.ceil(x2)), min(depth.shape[0], math.ceil(y2))]
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        obj = _estimate(box, depth, camera, capsules)
        if obj is not None:
            objects.append(dict(obj, class_name=name, confidence=score, bbox_px=box))
    objects.sort(key=lambda obj: (obj["bbox_px"], obj["class_name"], -obj["confidence"]))
    return [dict(obj, id=f"obj_{i}") for i, obj in enumerate(objects)]


async def perceive_3d_objects(runtime, *, classes=None, confidence=.35):
    """Observe once, using the same calibrated exposure for VOP and metric geometry."""
    from .frontdesk_frames import camera_frame
    from .frontdesk_motion import FrontdeskMotion
    from .runtime import MCPError
    from .tron2_kinematics import DachFK

    loader = runtime.loader
    mids = {kind: loader.binding(kind) for kind in ("safety_guard", "vop")}
    endpoints = {kind: loader.endpoint(mid) for kind, mid in mids.items()}

    def pinned(kind):
        mid = mids[kind]
        if loader.binding(kind) != mid or loader.endpoint(mid) != endpoints[kind]:
            raise MCPError("perception binding changed")
        return mid

    async def driver(tool, **args):
        return await loader.request(pinned("safety_guard"), tool, **args)

    try:
        frame = (runtime.frame_provider or camera_frame)("perceive")
        if inspect.isawaitable(frame):
            frame = await frame
        timestamp = time.time()
        q = await FrontdeskMotion(driver, None, None).joints()
        pinned("safety_guard")
        frame.validate()
        if frame.depth is None:
            raise ValueError("registered depth required")
        calibration = frame.calibration or json.loads(os.environ.get("RSI_FRONTDESK_CALIBRATION", "null"))
        with Image.open(io.BytesIO(frame.jpeg)) as image:
            size = list(image.size)
        depth = np.load(io.BytesIO(frame.depth), allow_pickle=False)
        if depth.shape != tuple(reversed(size)) or depth.dtype.kind != "f":
            raise ValueError("depth is not aligned with RGB")
        _camera(calibration, depth.shape)

        # The path is inside the configured shared volume and lives for this call only.
        root = Path(os.environ.get("RSI_FRAME_ROOT", runtime.root.parent))
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix="rsi-perceive-") as tmp:
            jpeg = Path(tmp) / "head.jpg"
            jpeg.write_bytes(frame.jpeg)
            start = time.monotonic()
            reply = await loader.request(pinned("vop"), "vop", action="recognize_by_photo",
                                         image_path=str(jpeg), confidence=confidence)
            elapsed = round((time.monotonic()-start)*1000)
        pinned("safety_guard")
        pinned("vop")
        if (reply.get("ok") is not True or reply.get("image_size") != size
                or not isinstance(reply.get("objects"), list)):
            raise MCPError("invalid VOP photo result")
        objects = await asyncio.to_thread(estimate_3d_objects, reply["objects"], depth, calibration, q,
                                          DachFK(), classes=classes, min_confidence=confidence)
        return dict(timestamp=timestamp, frame_size=size, vop_latency_ms=reply.get("latency_ms", elapsed),
                    joints_q=q, objects=objects)
    except (KeyError, TypeError, OSError, OverflowError, EOFError) as exc:
        raise RuntimeError("missing or invalid frame or perception data") from exc
