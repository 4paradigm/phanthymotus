"""Debug overlay (`image/jpeg`) for `armnavi` (ROS-free).

Draws what `armnavi` sees and computes on a single frame:
- RGB + metric depth composite (or depth colormap alone)
- Detected target 2D bounding box + tracked 3D coordinates in `base_link`
- Projected 3D target point and projected TCP pre-grasp approach reticle
- Active end-effector profile, phase, and live TCP position/orientation error

ASCII-only text because OpenCV's Hershey fonts render CJK as boxes; full Chinese
reasons stay in `info().last.reason`.
"""

from __future__ import annotations

import math

import numpy as np

from .camera import Extrinsics, Intrinsics, base_to_pixel

_CASING = (20, 20, 20)
_TARGET_BOX = (80, 220, 255)
_APPROACH_RETICLE = (120, 255, 120)
_TABLE_EDGE = (255, 220, 60)
_OBSTACLE = (40, 140, 255)
_WARN = (80, 120, 255)
_TEXT = (255, 255, 255)


def _text(frame, text: str, org: tuple[int, int], colour, scale: float = 0.5):
    import cv2

    for thickness, shade in ((3, _CASING), (1, colour)):
        cv2.putText(
            frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, shade, thickness, cv2.LINE_AA
        )


def _depth_colormap(depth_m: np.ndarray, *, max_m: float = 2.0) -> np.ndarray:
    import cv2

    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    scaled = np.clip(np.nan_to_num(depth_m, nan=0.0) / max(max_m, 0.1), 0.0, 1.0)
    u8 = (scaled * 255.0).astype(np.uint8)
    coloured = cv2.applyColorMap(255 - u8, cv2.COLORMAP_TURBO)
    coloured[~valid] = (70, 70, 70)
    return coloured


def render(
    *,
    depth_m: np.ndarray | None,
    rgb_jpeg: bytes | None,
    decision,
    track: dict | None,
    profile_name: str,
    box: tuple[float, float, float, float] | None,
    intrinsics: Intrinsics | None,
    extrinsics: Extrinsics | None,
    flange_matrix_base: np.ndarray | None = None,
    scene=None,
    blend: float = 0.35,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    """Render one BGR debug frame."""
    import cv2

    rgb = None
    if rgb_jpeg:
        try:
            rgb = cv2.imdecode(np.frombuffer(rgb_jpeg, np.uint8), cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            rgb = None

    if rgb is not None:
        base = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        if depth_m is not None and blend > 0.0:
            col = _depth_colormap(depth_m)
            if col.shape[:2] != (height, width):
                col = cv2.resize(col, (width, height), interpolation=cv2.INTER_NEAREST)
            frame = cv2.addWeighted(col, float(blend), base, 1.0 - float(blend), 0.0)
        else:
            frame = base
    elif depth_m is not None:
        frame = _depth_colormap(depth_m)
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_NEAREST)
    else:
        frame = np.full((height, width, 3), 35, dtype=np.uint8)

    if box is not None and len(box) == 4:
        x1, y1 = int(box[0] * width), int(box[1] * height)
        x2, y2 = int(box[2] * width), int(box[3] * height)
        cv2.rectangle(frame, (x1, y1), (x2, y2), _CASING, 5)
        cv2.rectangle(frame, (x1, y1), (x2, y2), _TARGET_BOX, 2)

    # Project 3D target, scene table/obstacles, and TCP approach goal into the view
    if intrinsics is not None and extrinsics is not None:
        scaled_intr = intrinsics.scaled_to(width, height)

        # Render depth-detected tabletop front edge and obstacle spheres
        if scene is not None:
            tbl = getattr(scene, "table", None)
            if tbl is not None:
                p_l = base_to_pixel(
                    (tbl.front_x_m, tbl.min_y_m, tbl.z_m),
                    extrinsics,
                    scaled_intr,
                    flange_matrix_base=flange_matrix_base,
                )
                p_r = base_to_pixel(
                    (tbl.front_x_m, tbl.max_y_m, tbl.z_m),
                    extrinsics,
                    scaled_intr,
                    flange_matrix_base=flange_matrix_base,
                )
                if p_l is not None and p_r is not None:
                    pt1 = (int(round(p_l[0])), int(round(p_l[1])))
                    pt2 = (int(round(p_r[0])), int(round(p_r[1])))
                    cv2.line(frame, pt1, pt2, _CASING, 4, cv2.LINE_AA)
                    cv2.line(frame, pt1, pt2, _TABLE_EDGE, 2, cv2.LINE_AA)
                    mid_x = max(8, min(width - 140, (pt1[0] + pt2[0]) // 2))
                    mid_y = max(24, min(height - 24, (pt1[1] + pt2[1]) // 2 - 6))
                    _text(frame, f"TABLE z={tbl.z_m:+.2f} x={tbl.front_x_m:.2f}", (mid_x, mid_y), _TABLE_EDGE, 0.42)
            for obs in getattr(scene, "obstacles", ()) or ():
                p_obs = base_to_pixel(
                    obs.center, extrinsics, scaled_intr, flange_matrix_base=flange_matrix_base
                )
                if p_obs is not None:
                    ou, ov, oz = int(round(p_obs[0])), int(round(p_obs[1])), max(0.2, float(p_obs[2]))
                    if 0 <= ou < width and 0 <= ov < height:
                        rad_px = max(6, min(48, int(round(obs.radius_m * scaled_intr.fx / oz))))
                        cv2.circle(frame, (ou, ov), rad_px, _CASING, 3, cv2.LINE_AA)
                        cv2.circle(frame, (ou, ov), rad_px, _OBSTACLE, 2, cv2.LINE_AA)
                        _text(frame, f"OBS:{obs.label[:8]}", (ou + 4, max(18, ov - rad_px - 2)), _OBSTACLE, 0.38)

        target_3d = decision.target_pos_base if decision is not None else None
        goal_tcp = decision.tcp_pose_goal if decision is not None else None

        p_tgt = (
            base_to_pixel(target_3d, extrinsics, scaled_intr, flange_matrix_base=flange_matrix_base)
            if target_3d is not None
            else None
        )
        p_goal = (
            base_to_pixel(goal_tcp[:3], extrinsics, scaled_intr, flange_matrix_base=flange_matrix_base)
            if goal_tcp is not None
            else None
        )

        if p_tgt is not None:
            tu, tv = int(round(p_tgt[0])), int(round(p_tgt[1]))
            if 0 <= tu < width and 0 <= tv < height:
                cv2.circle(frame, (tu, tv), 7, _CASING, -1)
                cv2.circle(frame, (tu, tv), 5, _TARGET_BOX, -1)
                _text(frame, "OBJ", (tu + 8, max(18, tv - 6)), _TARGET_BOX, 0.45)

        if p_goal is not None:
            gu, gv = int(round(p_goal[0])), int(round(p_goal[1]))
            if 0 <= gu < width and 0 <= gv < height:
                if p_tgt is not None:
                    tu, tv = int(round(p_tgt[0])), int(round(p_tgt[1]))
                    cv2.line(frame, (gu, gv), (tu, tv), _CASING, 4, cv2.LINE_AA)
                    cv2.line(frame, (gu, gv), (tu, tv), _APPROACH_RETICLE, 2, cv2.LINE_AA)
                cv2.drawMarker(
                    frame, (gu, gv), _CASING, cv2.MARKER_CROSS, 16, 4, cv2.LINE_AA
                )
                cv2.drawMarker(
                    frame, (gu, gv), _APPROACH_RETICLE, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA
                )
                _text(frame, "TCP_GOAL", (gu + 8, max(18, gv - 6)), _APPROACH_RETICLE, 0.45)

    # Top-left HUD: profile + tracker state + 3D position
    tr_state = (track or {}).get("state", "idle")
    tr_pos = (track or {}).get("position_base")
    top_line = f"profile={profile_name}  track={tr_state}"
    if tr_pos:
        top_line += f"  obj=[{tr_pos[0]:+.2f},{tr_pos[1]:+.2f},{tr_pos[2]:+.2f}]m"
    if scene is not None:
        tbl = getattr(scene, "table", None)
        n_obs = len(getattr(scene, "obstacles", ()) or ())
        if tbl is not None:
            top_line += f"  tbl={tbl.z_m:+.2f}m"
        if n_obs:
            top_line += f"  obs={n_obs}"
    _text(frame, top_line, (8, 22), _TEXT, 0.5)

    # Bottom-left HUD: status + live TCP error
    status = (decision.status if decision is not None else "idle") or "idle"
    bot = f"phase={status}"
    if decision is not None and decision.position_error_m is not None:
        bot += f"  pos_err={decision.position_error_m * 1000:.1f}mm"
    if decision is not None and decision.rotation_error_rad is not None:
        bot += f"  rot_err={math.degrees(decision.rotation_error_rad):.1f}deg"
    colour = _WARN if status in ("failed", "blind") else _APPROACH_RETICLE if status == "arrived" else _TEXT
    _text(frame, bot, (8, height - 12), colour, 0.55)
    return frame


def encode(frame: np.ndarray, quality: int = 70) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:  # pragma: no cover
        raise RuntimeError("JPEG encode failed")
    return bytes(buf)
