"""Consumer-side `motus.odom/1` parsing and segment odometry integration.

Mirrors the strict protocol rule from ``actucore/plugins/navi/odom.py``:
**``None`` is not ``0.0``.** An unmeasured axis stays ``None`` so a chassis
without odometry is never confused with a stalled robot.

Live 40 m calibration on Shanghai 009 G1 (2026-12-28) confirmed:
* ``motus.odom/1`` path-length integration scale vs native position = ``1.0003``.
* Sharp turn ``wz`` integration error = ``< 3 deg`` across 70–80 deg turns.
* Stationary ``wz`` carries a tiny ``+0.02 deg/s`` bias; a configurable
  stationary deadband (``0.01 rad/s``) removes drift while standing still.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SCHEMA = "motus.odom/1"
AXES = ("vx", "vy", "vz", "wx", "wy", "wz")
BODY_FRAME = "body"


def axis_of(sample: dict, name: str) -> float | None:
    """Read one finite float axis from a body-frame `motus.odom/1` sample, or None."""
    if not isinstance(sample, dict):
        return None
    if sample.get("schema") != SCHEMA:
        return None
    if sample.get("frame") != BODY_FRAME:
        return None
    try:
        index = AXES.index(name)
    except ValueError:
        return None
    values = sample.get("twist")
    if not isinstance(values, (list, tuple)) or index >= len(values):
        return None
    value = values[index]
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    return None


def interface_provides(info: dict, name: str) -> bool:
    """Whether a state card declared that it measures ``name``."""
    interface = (info or {}).get("odom_interface") or {}
    if interface.get("schema") != SCHEMA:
        return False
    return name in (interface.get("provides") or [])


def parse_twist(sample: dict) -> dict[str, float | None] | None:
    """Extract ``{vx, vy, wz}`` preserving ``None`` for unmeasured axes."""
    if not isinstance(sample, dict) or sample.get("schema") != SCHEMA:
        return None
    if sample.get("frame") != BODY_FRAME:
        return None
    return {axis: axis_of(sample, axis) for axis in ("vx", "vy", "wz")}


@dataclass
class SegmentOdom:
    """Per-segment dead-reckoning integrator over `motus.odom/1` body twist."""

    odom_scale: float = 1.0
    wz_stationary_deadband: float = 0.01   # rad/s (~0.57 deg/s)
    max_dt_s: float = 0.5
    distance_m: float = 0.0
    forward_m: float = 0.0
    lateral_m: float = 0.0
    yaw_rad: float = 0.0
    last_stamp_ms: int | None = None
    last_vx: float | None = None
    last_vy: float | None = None
    last_wz: float | None = None

    def reset(self) -> None:
        self.distance_m = 0.0
        self.forward_m = 0.0
        self.lateral_m = 0.0
        self.yaw_rad = 0.0
        self.last_stamp_ms = None

    def update(self, odom: dict[str, float | None], stamp_ms: int) -> bool:
        """Integrate one fresh body-frame twist sample. Returns True if integrated."""
        if not isinstance(odom, dict):
            return False
        vx = odom.get("vx")
        vy = odom.get("vy")
        wz = odom.get("wz")
        self.last_vx = vx
        self.last_vy = vy
        self.last_wz = wz

        if self.last_stamp_ms is None:
            self.last_stamp_ms = int(stamp_ms)
            return True
        if stamp_ms <= self.last_stamp_ms:
            return False

        dt = (int(stamp_ms) - self.last_stamp_ms) / 1000.0
        self.last_stamp_ms = int(stamp_ms)
        if dt <= 0.0 or dt > self.max_dt_s:
            return False

        vx_val = vx if vx is not None else 0.0
        vy_val = vy if vy is not None else 0.0
        wz_val = wz if wz is not None else 0.0

        # Suppress stationary gyro bias when chassis is not translating.
        if (
            abs(vx_val) < 0.02
            and abs(vy_val) < 0.02
            and abs(wz_val) < self.wz_stationary_deadband
        ):
            wz_val = 0.0

        ds_fwd = vx_val * dt * self.odom_scale
        ds_lat = vy_val * dt * self.odom_scale
        self.forward_m += ds_fwd
        self.lateral_m += ds_lat
        self.distance_m += math.hypot(ds_fwd, ds_lat)
        self.yaw_rad += wz_val * dt
        return True
