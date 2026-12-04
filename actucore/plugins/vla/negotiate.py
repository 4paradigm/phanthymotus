"""Common stream negotiation plus the VLA-only, opt-in chunk contract."""

import math
import re

from ..control_stream.negotiate import (
    SCHEMA,
    _group_problems,
    _shape,
    check,
    effective_rate,
    ttl_ms,
)

__all__ = ["SCHEMA", "check", "effective_rate", "ttl_ms", "sync_options",
           "_group_problems", "_shape"]

SYNC_SCHEMA = "motus.sync_chunk/1"


def _positive(value, key):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:  # A JSON integer may not be representable by the driver.
        return False


def sync_options(cfg, capabilities, descriptor):
    """Resolve both explicit budgets, or return None without changing legacy streaming."""
    mode = cfg.get("execution_mode", "continuous")
    if mode == "continuous":
        return None
    if mode != "sync_chunk":
        raise ValueError(f"unknown execution_mode {mode!r}")
    local, driver = cfg.get("sync_chunk"), descriptor.get("sync_chunk")
    if (not isinstance(local, dict) or not isinstance(driver, dict) or
            driver.get("schema") != SYNC_SCHEMA):
        raise ValueError(f"sync_chunk requires local budgets and a {SYNC_SCHEMA} descriptor")
    budgets = {"max_infer_wait_ms", "max_state_drift", "max_exec_steps", "chunk_deadline_ms"}
    if (local.keys() - budgets - {"exec_steps"} or
            driver.keys() != budgets | {"schema", "ready_topic", "receipt_topic"}):
        raise ValueError("unexpected sync_chunk fields; topics come only from the v1 descriptor")

    if (descriptor.get("control_interface") != SCHEMA or descriptor.get("mode") != "joint_position" or
            capabilities.get("control_mode") != "joint_position" or capabilities.get("needs_state") is not True or
            capabilities.get("needs_eef_state")):
        raise ValueError("sync_chunk requires measured state and pure joint_position on both ends")
    for owner, key in ((capabilities, "control_groups"), (descriptor, "groups")):
        groups = owner.get(key, [])
        if not isinstance(groups, (list, tuple)) or any(
                not isinstance(g, dict) or (g.get("mode") or "joint_position") != "joint_position" or
                g.get("advisory") for g in groups):
            raise ValueError(f"{key} must contain only executed joint_position axes")
    model_groups, driver_groups = capabilities.get("control_groups", []), descriptor.get("groups", [])
    if (len(model_groups) > 1 and not driver_groups) or (len(driver_groups) > 1 and not model_groups):
        raise ValueError("sync_chunk requires action groups on both sides when either declares multiple groups")

    dof = _positive(descriptor.get("dof"), "dof")
    joints = descriptor.get("joint_names")
    if (not isinstance(joints, list) or len(joints) != dof or
            not all(isinstance(j, str) and j.strip() for j in joints) or len(set(joints)) != dof or
            capabilities.get("state_names") != joints or capabilities.get("action_names") != joints or
            _positive(capabilities.get("action_dim"), "action_dim") != dof or
            _positive(capabilities.get("state_dim", dof), "state_dim") != dof):
        raise ValueError("state_names and action_names must match descriptor.joint_names in width and order")

    opts = {key: driver.get(key) for key in ("ready_topic", "receipt_topic")}
    if (not all(isinstance(t, str) and re.fullmatch(r"(?:/[a-zA-Z_][a-zA-Z_0-9]*)+", t)
                for t in opts.values()) or opts["ready_topic"] == opts["receipt_topic"]):
        raise ValueError("ready_topic and receipt_topic must be distinct absolute ROS topics")
    rate = descriptor.get("rate")
    if not isinstance(rate, dict):
        raise ValueError("rate.watchdog_ms is required")
    opts.update(dof=dof, watchdog_ms=_positive(rate.get("watchdog_ms"), "watchdog_ms"),
                chunk_size=_positive(capabilities.get("chunk_size"), "chunk_size"))
    for key in ("max_infer_wait_ms", "max_exec_steps", "chunk_deadline_ms"):
        left, right = _positive(local.get(key), key), _positive(driver.get(key), key)
        if key == "max_exec_steps" and max(left, right) > opts["chunk_size"]:
            raise ValueError("neither max_exec_steps may exceed the declared model chunk_size")
        opts[key] = min(left, right)
    opts["exec_steps"] = _positive(local.get("exec_steps", opts["max_exec_steps"]), "exec_steps")
    if opts["exec_steps"] > opts["max_exec_steps"]:
        raise ValueError("exec_steps exceeds negotiated max_exec_steps")
    left, right = local.get("max_state_drift"), driver.get("max_state_drift")
    for limits in (left, right):
        if not (isinstance(limits, list) and len(limits) == dof and
                all(_finite(v) and v >= 0 for v in limits)):
            raise ValueError(f"max_state_drift must contain {dof} finite nonnegative limits")
    opts["max_state_drift"] = list(map(min, left, right))
    return opts
