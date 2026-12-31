"""Overlay view worker and ACP completion callback helpers for `NaviPlugin`."""

from __future__ import annotations

import json
import os
import queue
import ssl
import time
import urllib.request

from . import policy as policy_mod


def compute_box_stats(objects_payload: dict | None, target: str, is_place_route: bool) -> dict:
    """Explain why the overlay has a box or does not, without guessing."""
    payload = objects_payload or {}
    objects = payload.get("objects") or []
    tgt = "" if is_place_route else (target or "").lower()
    named = [
        o for o in objects
        if tgt and (tgt in str(o.get("name") or "").lower()
                    or str(o.get("name") or "").lower() in tgt)
    ]
    return {
        "detections": len(objects),
        "with_bbox": sum(1 for o in objects if o.get("bbox")),
        "with_bbox_norm": sum(1 for o in objects if o.get("bbox_norm")),
        "matching_target": len(named),
        "target_has_box": sum(1 for o in named if o.get("bbox_norm")),
    }


def select_overlay_box(
    snapshot: dict,
    *,
    is_place_route: bool,
    config: policy_mod.Config,
    depth_bands: dict,
):
    """Return `(box, measured_distance)` for the tracked target, or `(None, None)`."""
    payload = snapshot["objects"] or {}
    if is_place_route:
        return None, None
    target = snapshot["target"]
    bearing = snapshot["bearing"]
    if not target or bearing is None:
        return None, None
    best, best_gap, best_obj = None, 1e9, None
    for obj in payload.get("objects") or []:
        name = str(obj.get("name") or "").lower()
        if target not in name and name not in target:
            continue
        box = obj.get("bbox_norm")
        if not box:
            continue
        position = obj.get("position") or [0.0, 0.0]
        obj_bearing = float(position[0]) * config.half_fov_rad
        gap = abs(obj_bearing - bearing)
        if gap < best_gap:
            best, best_gap, best_obj = box, gap, obj
    if best_obj is None:
        return None, None
    depth_m = snapshot["depth_m"]
    source = (
        {"map": depth_m, "bands": dict(depth_bands)}
        if depth_m is not None or depth_bands else None
    )
    try:
        measured = policy_mod.target_distance(best_obj, source, config)
    except Exception:  # noqa: BLE001
        measured = None
    return best, measured


def run_view_worker(
    view_queue: queue.Queue,
    stop,
    publisher,
    *,
    box_for_fn,
    view_blend: float,
    get_config,
    on_error,
):
    """Render and publish overlay frames off the command tick."""
    while not stop.is_set():
        try:
            snapshot = view_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            from sensor_msgs.msg import CompressedImage
            from . import view as view_mod

            box, measured = box_for_fn(snapshot)
            frame = view_mod.render(
                depth_m=snapshot["depth_m"],
                decision=snapshot["decision"],
                track=snapshot["track"],
                box=box,
                measured=measured,
                clearance=snapshot["clearance"],
                coverage=snapshot["coverage"],
                rgb_jpeg=snapshot["jpeg"],
                blend=view_blend,
                config=get_config(),
            )
            message = CompressedImage()
            message.format = "jpeg"
            message.data = view_mod.encode(frame)
            if stop.is_set():
                return
            publisher.publish(message)
        except Exception as error:  # noqa: BLE001
            if stop.is_set():
                return
            on_error(error)
            return


def post_acp_completion(action_id: str, status: str, result: dict, *, timeout_s: float, logger):
    """POST the completion to agent-core, off the timer thread."""
    url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678")
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    payload = json.dumps({
        "action_id": action_id,
        "status": status,
        "result": result,
        "tool": "navi",
        "ts": time.time(),
    }).encode()
    request = urllib.request.Request(
        f"{url}/api/acp/complete",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(request, timeout=timeout_s, context=context).read()
        logger.info("navi ACP %s: %s", status, result.get("reason"))
    except Exception as error:  # noqa: BLE001
        logger.warning("navi ACP callback failed: %s", error)
