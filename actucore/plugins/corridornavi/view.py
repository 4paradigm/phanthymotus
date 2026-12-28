"""2D bird's-eye diagnostic view renderer for `corridornavi`.

Pure ROS-free rendering module. Draws the LiDAR wall slice, fitted left/right
corridor walls, optional front-wall anchor, torso obstacle safety box, robot
footprint, and commanded velocity vector onto a 480x560 canvas so an operator
can verify axis signs (`cloud_frame_preset`) and steering polarity under
``dry_run=true`` before unlocking chassis motion.

Uses OpenCV (``cv2``) when available inside the Jetson/DriveOS runtime image,
with a Pillow fallback for minimal offline test environments. Text is
deliberately ASCII-only because ``cv2.putText`` uses Hershey fonts without CJK.
"""

from __future__ import annotations

import io
import math

import numpy as np

from .policy import OBSTACLE_HOLD, Config, Decision
from .wall import CorridorObservation

VIEW_WIDTH = 480
VIEW_HEIGHT = 560
X_MIN_M = -1.5
X_MAX_M = 5.0
Y_HALF_M = 3.0


def _world_to_pixel(x_m: float, y_m: float, width: int = VIEW_WIDTH, height: int = VIEW_HEIGHT) -> tuple[int, int]:
    """Map body-frame ``(+X forward, +Y left)`` to pixel ``(col, row)``.

    Forward ``+X`` points UP; Left ``+Y`` points LEFT so the operator sees
    the exact top-down corridor perspective behind the robot.
    """
    header_h = 56
    footer_h = 44
    plot_h = height - header_h - footer_h
    scale = min((width - 24) / (2.0 * Y_HALF_M), plot_h / (X_MAX_M - X_MIN_M))
    origin_col = width // 2
    origin_row = header_h + round(X_MAX_M * scale)
    col = round(origin_col - y_m * scale)
    row = round(origin_row - x_m * scale)
    return col, row


def render(
    *,
    corridor: CorridorObservation | None,
    decision: Decision | None,
    config: Config,
    dry_run: bool = False,
) -> np.ndarray:
    """Render one diagnostic BGR `(H, W, 3)` uint8 image."""
    try:
        import cv2  # noqa: F401
        return _render_cv2(corridor=corridor, decision=decision, config=config, dry_run=dry_run)
    except ImportError:
        return _render_pil(corridor=corridor, decision=decision, config=config, dry_run=dry_run)


def encode(frame: np.ndarray, *, quality: int = 80) -> bytes:
    """Encode BGR uint8 image into JPEG bytes."""
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("cv2.imencode returned False")
        return bytes(buf)
    except ImportError:
        from PIL import Image

        rgb = frame[:, :, ::-1]
        out = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(out, format="JPEG", quality=int(quality))
        return out.getvalue()


def _hud_lines(corridor: CorridorObservation | None, decision: Decision | None, config: Config, dry_run: bool) -> tuple[str, str, str]:
    status = decision.status.upper() if decision else "IDLE"
    if dry_run:
        status += " [DRY]"
    if decision and decision.segment_count > 0:
        seg_txt = f"SEG {decision.segment_index + 1}/{decision.segment_count} {decision.distance_m:.2f}/{decision.target_distance_m:.2f}m"
    else:
        frame_lbl = config.cloud_frame_preset or "motus.scan/1"
        seg_txt = f"FRAME:{frame_lbl}"
    line1 = f"{status} | {seg_txt}"

    l_txt = f"L:{corridor.left.dist_m:.2f}m({math.degrees(corridor.left.angle_rad):+.0f}d)" if corridor and corridor.left else "L:--"
    r_txt = f"R:{corridor.right.dist_m:.2f}m({math.degrees(corridor.right.angle_rad):+.0f}d)" if corridor and corridor.right else "R:--"
    f_txt = f"F:{corridor.front_wall.dist_m:.2f}m" if corridor and corridor.front_wall else "F:--"
    obs_txt = f"OBS:{corridor.obstacle.stop_pts}" if corridor else "OBS:--"
    line2 = f"{l_txt}  {r_txt}  {f_txt}  {obs_txt}"

    if decision and decision.values is not None:
        vx, vy, wz = decision.values[0], decision.values[1], decision.values[5]
        line3 = f"CMD vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} | +X=UP +Y=LEFT"
    else:
        line3 = "CMD SILENT (watchdog hold) | +X=UP +Y=LEFT"
    return line1, line2, line3


def _render_cv2(
    *,
    corridor: CorridorObservation | None,
    decision: Decision | None,
    config: Config,
    dry_run: bool,
) -> np.ndarray:
    import cv2

    # Dark slate background (BGR)
    img = np.full((VIEW_HEIGHT, VIEW_WIDTH, 3), (38, 26, 18), dtype=np.uint8)
    # Header & footer strips
    cv2.rectangle(img, (0, 0), (VIEW_WIDTH, 54), (24, 18, 12), -1)
    cv2.rectangle(img, (0, VIEW_HEIGHT - 42), (VIEW_WIDTH, VIEW_HEIGHT), (24, 18, 12), -1)

    # 1 m metric grid
    for xm in range(-1, 6):
        p1 = _world_to_pixel(float(xm), Y_HALF_M)
        p2 = _world_to_pixel(float(xm), -Y_HALF_M)
        cv2.line(img, p1, p2, (58, 46, 36), 1)
    for ym in range(-3, 4):
        p1 = _world_to_pixel(X_MIN_M, float(ym))
        p2 = _world_to_pixel(X_MAX_M, float(ym))
        cv2.line(img, p1, p2, (58, 46, 36), 1)

    # Safety box (stop zone + slow zone)
    blocked = bool(
        (decision and decision.status == OBSTACLE_HOLD)
        or (corridor and corridor.obstacle.blocked_raw)
    )
    slow = bool(corridor and corridor.obstacle.slow_raw)
    box_col = (60, 60, 240) if blocked else (40, 180, 245) if slow else (100, 160, 100)
    hw = config.obstacle_half_width_m
    sb_tl = _world_to_pixel(config.obstacle_stop_m, hw)
    sb_br = _world_to_pixel(0.32, -hw)
    cv2.rectangle(img, sb_tl, sb_br, box_col, 2)
    sl_tl = _world_to_pixel(config.obstacle_slow_m, hw)
    sl_br = _world_to_pixel(config.obstacle_stop_m, -hw)
    cv2.rectangle(img, sl_tl, sl_br, (85, 110, 120), 1)

    # Point cloud slice
    if corridor is not None and corridor.wall_points_xy.size > 0:
        for xp, yp in corridor.wall_points_xy:
            if X_MIN_M <= xp <= X_MAX_M and -Y_HALF_M <= yp <= Y_HALF_M:
                col, row = _world_to_pixel(float(xp), float(yp))
                if 55 <= row < VIEW_HEIGHT - 43 and 1 <= col < VIEW_WIDTH - 1:
                    img[row, col] = (190, 175, 155)

    # Highlighted torso obstacle points
    if corridor is not None and corridor.obstacle_points_xy.size > 0:
        for xp, yp in corridor.obstacle_points_xy:
            col, row = _world_to_pixel(float(xp), float(yp))
            if 55 <= row < VIEW_HEIGHT - 43 and 2 <= col < VIEW_WIDTH - 2:
                cv2.circle(img, (col, row), 2, (40, 220, 255), -1)

    # Fitted walls
    if corridor is not None:
        if corridor.left is not None:
            w = corridor.left
            p1 = _world_to_pixel(-0.6, w.slope * (-0.6) + w.intercept)
            p2 = _world_to_pixel(3.8, w.slope * 3.8 + w.intercept)
            cv2.line(img, p1, p2, (245, 145, 50), 3, cv2.LINE_AA)
        if corridor.right is not None:
            w = corridor.right
            p1 = _world_to_pixel(-0.6, w.slope * (-0.6) + w.intercept)
            p2 = _world_to_pixel(3.8, w.slope * 3.8 + w.intercept)
            cv2.line(img, p1, p2, (40, 130, 250), 3, cv2.LINE_AA)
        if corridor.front_wall is not None:
            fd = corridor.front_wall.dist_m
            p1 = _world_to_pixel(fd, 0.65)
            p2 = _world_to_pixel(fd, -0.65)
            cv2.line(img, p1, p2, (240, 110, 200), 3, cv2.LINE_AA)

    # Robot footprint
    rhw = config.chassis_half_width_m
    rb_tl = _world_to_pixel(0.24, rhw)
    rb_br = _world_to_pixel(-0.24, -rhw)
    cv2.rectangle(img, rb_tl, rb_br, (80, 195, 65), -1)
    cv2.rectangle(img, rb_tl, rb_br, (210, 250, 210), 1)

    # Commanded velocity vector
    if decision and decision.values is not None:
        vx, vy, wz = decision.values[0], decision.values[1], decision.values[5]
        origin = _world_to_pixel(0.0, 0.0)
        if abs(vx) > 0.01 or abs(vy) > 0.01:
            tip = _world_to_pixel(vx * 3.0, vy * 3.0)
            cv2.arrowedLine(img, origin, tip, (90, 255, 160), 3, tipLength=0.25)
        if abs(wz) > 0.02:
            yaw_tip = _world_to_pixel(0.45, math.copysign(min(0.8, abs(wz) * 0.9), wz))
            cv2.arrowedLine(img, _world_to_pixel(0.45, 0.0), yaw_tip, (60, 230, 255), 2, tipLength=0.3)

    # HUD text (ASCII only)
    line1, line2, line3 = _hud_lines(corridor, decision, config, dry_run)
    cv2.putText(img, line1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(img, line2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 215, 230), 1, cv2.LINE_AA)
    cv2.putText(img, line3, (10, VIEW_HEIGHT - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 230, 200), 1, cv2.LINE_AA)
    return img


def _render_pil(
    *,
    corridor: CorridorObservation | None,
    decision: Decision | None,
    config: Config,
    dry_run: bool,
) -> np.ndarray:
    from PIL import Image, ImageDraw

    # RGB background
    canvas = Image.new("RGB", (VIEW_WIDTH, VIEW_HEIGHT), (18, 26, 38))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, VIEW_WIDTH, 54], fill=(12, 18, 24))
    draw.rectangle([0, VIEW_HEIGHT - 42, VIEW_WIDTH, VIEW_HEIGHT], fill=(12, 18, 24))

    for xm in range(-1, 6):
        draw.line([_world_to_pixel(float(xm), Y_HALF_M), _world_to_pixel(float(xm), -Y_HALF_M)], fill=(36, 46, 58))
    for ym in range(-3, 4):
        draw.line([_world_to_pixel(X_MIN_M, float(ym)), _world_to_pixel(X_MAX_M, float(ym))], fill=(36, 46, 58))

    blocked = bool(
        (decision and decision.status == OBSTACLE_HOLD)
        or (corridor and corridor.obstacle.blocked_raw)
    )
    slow = bool(corridor and corridor.obstacle.slow_raw)
    box_col = (240, 60, 60) if blocked else (245, 180, 40) if slow else (100, 160, 100)
    hw = config.obstacle_half_width_m
    draw.rectangle([_world_to_pixel(config.obstacle_stop_m, hw), _world_to_pixel(0.32, -hw)], outline=box_col, width=2)
    draw.rectangle([_world_to_pixel(config.obstacle_slow_m, hw), _world_to_pixel(config.obstacle_stop_m, -hw)], outline=(120, 110, 85), width=1)

    if corridor is not None and corridor.wall_points_xy.size > 0:
        for xp, yp in corridor.wall_points_xy:
            if X_MIN_M <= xp <= X_MAX_M and -Y_HALF_M <= yp <= Y_HALF_M:
                col, row = _world_to_pixel(float(xp), float(yp))
                if 55 <= row < VIEW_HEIGHT - 43 and 1 <= col < VIEW_WIDTH - 1:
                    canvas.putpixel((col, row), (155, 175, 190))

    if corridor is not None and corridor.obstacle_points_xy.size > 0:
        for xp, yp in corridor.obstacle_points_xy:
            col, row = _world_to_pixel(float(xp), float(yp))
            if 55 <= row < VIEW_HEIGHT - 43 and 2 <= col < VIEW_WIDTH - 2:
                draw.ellipse([col - 2, row - 2, col + 2, row + 2], fill=(255, 220, 40))

    if corridor is not None:
        if corridor.left is not None:
            w = corridor.left
            draw.line([_world_to_pixel(-0.6, w.slope * (-0.6) + w.intercept),
                       _world_to_pixel(3.8, w.slope * 3.8 + w.intercept)], fill=(50, 145, 245), width=3)
        if corridor.right is not None:
            w = corridor.right
            draw.line([_world_to_pixel(-0.6, w.slope * (-0.6) + w.intercept),
                       _world_to_pixel(3.8, w.slope * 3.8 + w.intercept)], fill=(250, 130, 40), width=3)
        if corridor.front_wall is not None:
            fd = corridor.front_wall.dist_m
            draw.line([_world_to_pixel(fd, 0.65), _world_to_pixel(fd, -0.65)], fill=(200, 110, 240), width=3)

    rhw = config.chassis_half_width_m
    draw.rectangle([_world_to_pixel(0.24, rhw), _world_to_pixel(-0.24, -rhw)], fill=(65, 195, 80), outline=(210, 250, 210))

    if decision and decision.values is not None:
        vx, vy, wz = decision.values[0], decision.values[1], decision.values[5]
        origin = _world_to_pixel(0.0, 0.0)
        if abs(vx) > 0.01 or abs(vy) > 0.01:
            draw.line([origin, _world_to_pixel(vx * 3.0, vy * 3.0)], fill=(160, 255, 90), width=3)
        if abs(wz) > 0.02:
            draw.line([_world_to_pixel(0.45, 0.0), _world_to_pixel(0.45, math.copysign(min(0.8, abs(wz) * 0.9), wz))], fill=(255, 230, 60), width=2)

    line1, line2, line3 = _hud_lines(corridor, decision, config, dry_run)
    draw.text((10, 10), line1, fill=(245, 248, 252))
    draw.text((10, 32), line2, fill=(210, 220, 230))
    draw.text((10, VIEW_HEIGHT - 28), line3, fill=(195, 235, 205))
    rgb = np.asarray(canvas, dtype=np.uint8)
    return rgb[:, :, ::-1].copy()
