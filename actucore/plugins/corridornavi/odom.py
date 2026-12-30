"""Segment odometry integration over the shared `motus.odom/1` reader.

Reuses ``plugins.navi.odom`` directly for ``motus.odom/1`` parsing so the
strict ``None != 0.0`` protocol rule stays in a single source of truth.

Live 40 m calibration on Shanghai 009 G1 (2026-12-28) confirmed:
* ``motus.odom/1`` integrated path length vs native position = ``1.0003``.
* Sharp turn ``wz`` integration error = ``< 3 deg`` across 70–80 deg turns.
* Stationary ``wz`` carries a small ``+0.02 deg/s`` bias; a stationary
  deadband (``0.01 rad/s``) prevents phantom yaw drift while standing still.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..navi.odom import AXES, BODY_FRAME, SCHEMA, axis_of

__all__ = ["AXES", "BODY_FRAME", "SCHEMA", "SegmentOdom", "axis_of", "parse_twist"]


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
    yaw_rad: float = 0.0
    last_stamp_ms: int | None = None
    last_vx: float | None = None
    last_vy: float | None = None
    last_wz: float | None = None

    def reset(self) -> None:
        self.distance_m = 0.0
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
        self.distance_m += math.hypot(ds_fwd, ds_lat)
        self.yaw_rad += wz_val * dt
        return True
