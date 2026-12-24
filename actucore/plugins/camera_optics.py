"""Shared `motus.camera/1` optics & declaration lookup helpers (ROS-free).

Single source of truth imported by both `actucore/plugins/navi/camera.py` and
`actucore/plugins/armnavi/camera.py` so `for_topic`, `camera_id`, `K` matrix
validation, and `half_fov` / `half_vfov` derivation never drift between cards.
"""

from __future__ import annotations

import math

SCHEMA = "motus.camera/1"


def for_topic(declarations, topic: str) -> dict:
    """Return the `motus.camera/1` declaration covering `topic`, or `{}`."""
    if isinstance(declarations, dict):
        entry = declarations.get(topic)
        return entry if isinstance(entry, dict) else {}
    for entry in declarations or ():
        if isinstance(entry, dict) and entry.get("topic") == topic:
            return entry
    return {}


def camera_id(declaration: dict) -> str:
    """Return the camera identity (`id`), or `""` when absent."""
    if not isinstance(declaration, dict):
        return ""
    return str(declaration.get("id") or "")


def horizontal_intrinsics(declaration):
    """Calibration `(width, fx, cx)` in pixels, or `None` if invalid/absent."""
    if not isinstance(declaration, dict) or declaration.get("schema") != SCHEMA:
        return None
    k = declaration.get("K")
    if not isinstance(k, (list, tuple)) or len(k) != 9:
        return None
    width, fx, cx = declaration.get("width"), k[0], k[2]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (width, fx, cx)):
        return None
    return (width, fx, cx) if width > 0 and fx > 0 and 0 <= cx < width else None


def vertical_intrinsics(declaration: dict) -> tuple[int, float, float] | None:
    """Read `(height, fy, cy)` for the vertical axis of a rectified camera."""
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
    """`(half_fov_rad, source)` for the horizontal axis, or `(None, reason)`."""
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
        except (TypeError, ValueError):
            fx = 0.0
        if fx > 0 and width > 0:
            return math.atan((width / 2.0) / fx), "derived-from-K"

    angle = declaration.get("half_fov_rad")
    if angle is None:
        return None, "声明里没有视场角"
    if isinstance(angle, bool) or not isinstance(angle, (int, float)):
        return None, f"half_fov_rad 不是数字：{angle!r}"
    angle = float(angle)
    if not 0.0 < angle < math.pi / 2:
        return None, (
            f"half_fov_rad={angle:.3f} 不在 (0, π/2) 内 —— 这个字段是"
            f"**半**视场角，填进来的像是全视场角"
        )

    source = declaration.get("source") or "unspecified"
    return angle, str(source)


def half_vfov(declaration: dict) -> tuple:
    """`(half_vfov_rad, source)` for the vertical axis, or `(None, reason)`."""
    if not isinstance(declaration, dict) or not declaration:
        return None, "没有声明"

    schema = declaration.get("schema")
    if schema != SCHEMA:
        return None, f"schema 是 {schema!r}，不是 {SCHEMA!r}"

    K = declaration.get("K")
    height = declaration.get("height")
    if isinstance(K, (list, tuple)) and len(K) == 9 and height:
        try:
            fy, h = float(K[4]), float(height)
        except (TypeError, ValueError):
            fy, h = 0.0, 0.0
        if fy > 0 and h > 0:
            return math.atan((h / 2.0) / fy), "derived-from-K"

    angle = declaration.get("half_vfov_rad")
    if angle is None:
        angle = declaration.get("half_fov_v_rad")
    if angle is not None:
        if isinstance(angle, bool) or not isinstance(angle, (int, float)):
            return None, f"half_vfov_rad 不是数字：{angle!r}"
        angle = float(angle)
        if not 0.0 < angle < math.pi / 2:
            return None, f"half_vfov_rad={angle:.3f} 不在 (0, π/2) 内"
        source = declaration.get("source") or "unspecified"
        return angle, str(source)

    hfov, _ = half_fov(declaration)
    width = declaration.get("width")
    if hfov is not None and width and height:
        try:
            w, h = float(width), float(height)
        except (TypeError, ValueError):
            w, h = 0.0, 0.0
        if w > 0 and h > 0:
            return math.atan(math.tan(hfov) * (h / w)), "derived-from-aspect"

    return None, "声明里没有垂直视场角"
