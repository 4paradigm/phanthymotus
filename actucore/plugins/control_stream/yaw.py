"""Negotiate a yaw-only controller against a standard twist descriptor."""
import math
from typing import NamedTuple

from .negotiate import SCHEMA, ttl_ms


class YawLimits(NamedTuple):
    cap: float
    floor: float
    step: float
    ttl: int
    age: float


def validate(d):
    if not isinstance(d, dict):
        raise ValueError("Expected a control descriptor object")
    errors = []
    limits, rate, units = (d[k] if isinstance(d.get(k), dict) else {}
                           for k in ("limits", "rate", "units"))
    for key, expected in (("control_interface", SCHEMA), ("mode", "twist"), ("dof", 6),
                          ("frame", "base_link"), ("joint_names", ["vx", "vy", "vz", "wx", "wy", "wz"])):
        if d.get(key) != expected:
            errors.append(f"{key}={d.get(key)!r}, expected {expected!r}")
    if units.get("angular") != "rad/s":
        errors.append(f"units.angular={units.get('angular')!r}, expected rad/s")
    if limits.get("zero_immediate") is not True:
        errors.append(f"zero_immediate={limits.get('zero_immediate')!r}, expected true")

    def number(x):
        return type(x) in (int, float) and -math.inf < x < math.inf

    def vector(key, default=None):
        values = limits.get(key)
        if values is None and default is not None:
            return default
        if not isinstance(values, (list, tuple)) or len(values) != 6 or not all(map(number, values)):
            errors.append(f"{key}={values!r}, expected 6 finite numbers")
            return [0.] * 6
        return values

    lower, upper = vector("lower"), vector("upper")
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        if not lo <= 0 <= hi:
            errors.append(f"axis {i} limits [{lo}, {hi}] must include 0")
    cap = min(.30, -lower[5], upper[5])
    floor = vector("min_magnitude", [0.] * 6)[5]
    delta = vector("max_delta_per_step", [0., 0., 0., 0., 0., .04])[5]
    if cap <= 0 or delta <= 0 or not 0 <= floor <= min(cap, delta):
        errors.append(f"wz needs positive cap={cap}, step={delta} and 0 <= floor={floor} <= {min(cap, delta)}")

    def bound(key, low, high=math.inf, default=None):
        value = rate.get(key)
        if value is None and default is not None:
            return default
        if not number(value) or not low <= value <= high:
            errors.append(f"{key}={value!r}, expected [{low}, {high}]")
            return low
        return value

    # max_hz is the driver's own pace ceiling, not a floor to meet. A chassis
    # that can only be commanded at 5 Hz is the *stricter* robot — rejecting
    # its declaration only teaches integrators to overdeclare. Adopt it and
    # compute ttl at the adopted pace so a command never outlives a period at
    # that rate; anything above the card's own 10 Hz changes nothing.
    declared_hz = rate.get("max_hz")
    if declared_hz is None:
        hz = 10.
    elif not number(declared_hz) or declared_hz <= 0:
        errors.append(f"max_hz={declared_hz!r}, expected a positive number")
        hz = 10.
    else:
        hz = min(10., float(declared_hz))

    # The watchdog must outlast one command period at the adopted rate, or the
    # driver stops executing between commands and the stream starves. Stricter
    # (smaller) declarations are adopted — ttl_ms already caps the command ttl
    # at the watchdog, so a large claim costs nothing.
    bound("watchdog_ms", math.ceil(1000. / hz))
    age = bound("max_obs_age_ms", 1, default=250)
    ttl = bound("max_command_ttl_ms", 100, default=200)
    if errors:
        raise ValueError("; ".join(errors))
    return YawLimits(cap, floor, min(.04, delta), min(int(ttl), ttl_ms(hz, d)), min(250, age) / 1000)
