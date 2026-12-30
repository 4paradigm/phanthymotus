"""ActuCore ``spatial_action_sequence`` plugin (PREFIX='spatial', tool='action_sequence')."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from typing import Any

import numpy as np

from plugins.control_stream import message as ctrl_msg
from plugins.control_stream import negotiate as ctrl_negotiate
from plugins.control_stream.acp import post_acp_complete
from ..motion_core.collision import CollisionChecker
from ..motion_core.frames import FrameRegistry
from ..motion_core.kinematics import KinematicTree, matrix_to_quat_xyzw
from .planner import PlanError, TrajectoryPlanner
from ..motion_core.qp_solver import TaskTarget, WholeBodyQPSolver
from .schema import ACP_COMPLETION_TIMEOUT_S, build_tool_schema
from .stream import (
    DEFAULT_FOLLOWING_ERROR_M,
    DEFAULT_FOLLOWING_ERROR_RAD,
    DEFAULT_STREAM_WATCHDOG_MS,
    ActiveActionEvent,
    MotionEngine,
)

log = logging.getLogger(__name__)

_RESTART_CONFIG_KEYS = frozenset(("collision_margin_m", "urdf_topic"))
_HOT_CONFIG_KEYS = frozenset(("following_error_rad", "following_error_m", "workspace_bounds_m"))
_ALL_CONFIG_KEYS = _HOT_CONFIG_KEYS | _RESTART_CONFIG_KEYS
# self_collision_check is deploy-YAML-only and always remains enabled at runtime.

# Default observation staleness basis when downstream descriptor omits rate.max_obs_age_ms:
# 1.5 * 333.0 ms = 500 ms local staleness window, matching navi's 500 ms default.
DEFAULT_MAX_OBS_AGE_MS = 333.0


def _joint_staleness_limit_s(rate_cfg: dict[str, Any]) -> float:
    obs_age_ms = float(rate_cfg.get("max_obs_age_ms") or DEFAULT_MAX_OBS_AGE_MS)
    return max(0.2, 1.5 * obs_age_ms / 1000.0)


def _command_ttl_ms(rate_hz: float, descriptor: dict | None) -> int:
    """Compute per-frame command ttl_ms bounded strictly by downstream watchdog & max_command_ttl_ms.

    At 50 Hz (20 ms period), ``ctrl_negotiate.ttl_ms`` floors at 50 ms (~2.5 ticks), which causes
    spurious ``hold_on_expiry`` brakes on normal 30-60 ms Python/ROS2 scheduling jitter. Targeting
    up to 180 ms while staying strictly ``<= min(watchdog_ms, max_command_ttl_ms)`` preserves the
    driver's watchdog safety bound without stop-go stutter.
    """
    period_ms = 1000.0 / max(10.0, float(rate_hz))
    if not descriptor:
        return max(120, int(period_ms * 6))
    base_ttl = ctrl_negotiate.ttl_ms(rate_hz, descriptor)
    rate_cfg = descriptor.get("rate") if isinstance(descriptor.get("rate"), dict) else {}
    caps: list[float] = []
    for key in ("watchdog_ms", "max_command_ttl_ms"):
        v = rate_cfg.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            caps.append(float(v))
    if not caps:
        return max(base_ttl, 120)
    ceiling = min(caps)
    return int(min(ceiling, max(float(base_ttl), min(ceiling, 180.0))))


def _is_abs_topic(topic: Any) -> bool:
    return isinstance(topic, str) and topic.startswith("/") and len(topic) > 1


def _parse_workspace_bounds(cfg: dict) -> dict[str, tuple[float | None, float | None]]:
    """Parse workspace_bounds_m (standard dict or JSON dict string)."""
    out: dict[str, tuple[float | None, float | None]] = {
        "x": (None, None),
        "y": (None, None),
        "z": (None, None),
    }
    raw = cfg.get("workspace_bounds_m")
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raw = None
        else:
            raw = json.loads(s)
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError('workspace_bounds_m must be a dict {"x":[min,max],"y":[min,max],"z":[min,max]}')
        unknown = set(raw.keys()) - {"x", "y", "z"}
        if unknown:
            raise ValueError(f"workspace_bounds_m has unknown axis keys: {sorted(unknown)}")
        for axis in ("x", "y", "z"):
            pair = raw.get(axis)
            if pair is None:
                continue
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"workspace_bounds_m.{axis} must be a [min, max] list of length 2")
            lo_raw, hi_raw = pair
            lo = None if lo_raw is None else float(lo_raw)
            hi = None if hi_raw is None else float(hi_raw)
            if lo is not None and not math.isfinite(lo):
                raise ValueError(f"workspace_bounds_m.{axis}[0] must be finite")
            if hi is not None and not math.isfinite(hi):
                raise ValueError(f"workspace_bounds_m.{axis}[1] must be finite")
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError(f"workspace_bounds_m.{axis} requires min < max (got [{lo}, {hi}])")
            out[axis] = (lo, hi)
    return out


class SpatialActionSequencePlugin:
    """Thin lifecycle, ROS 2 I/O & MCP dispatch shell for ``spatial_action_sequence``."""

    PREFIX = "spatial"  # no underscore — ActuCoreBundle dispatches on partition("_")

    def __init__(self, cfg: dict | None, executor=None, *, clock=None):
        self._cfg = dict(cfg or {})
        self._executor = executor
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._running = False
        self._starting = False
        self._node = None
        self._worker: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._cmd_pub = None
        self._subs: list[Any] = []
        # Seed seq from wall-clock ms so recreating the actucore container while a driver
        # ControlSink stays running never drops commands with "seq not newer".
        self._seq = int(time.time() * 1000)
        self._error: str | None = None
        self._eef_reject_count: int = 0
        self._skeleton_err_count: int = 0
        self._eef_err_count: int = 0
        self._missing_stamp_warned: bool = False
        self._obs_stamp_degraded: bool = False
        self._string_msg_cls: Any = None

        self._cmd_topic = str(self._cfg.get("cmd_topic") or "/actucore/spatial_action_sequence/cmd")
        self._control_hz = float(self._cfg.get("control_hz") if self._cfg.get("control_hz") is not None else 50.0)
        raw_err_rad = float(self._cfg.get("following_error_rad") if self._cfg.get("following_error_rad") is not None else DEFAULT_FOLLOWING_ERROR_RAD)
        self._following_error_rad = min(DEFAULT_FOLLOWING_ERROR_RAD, max(0.01, raw_err_rad))
        if self._following_error_rad != raw_err_rad:
            log.warning(
                "deploy config following_error_rad=%s clamped to %s (allowed range [0.01, %s])",
                raw_err_rad, self._following_error_rad, DEFAULT_FOLLOWING_ERROR_RAD,
            )
        raw_err_m = float(self._cfg.get("following_error_m") if self._cfg.get("following_error_m") is not None else DEFAULT_FOLLOWING_ERROR_M)
        self._following_error_m = min(DEFAULT_FOLLOWING_ERROR_M, max(0.002, raw_err_m))
        if self._following_error_m != raw_err_m:
            log.warning(
                "deploy config following_error_m=%s clamped to %s (allowed range [0.002, %s])",
                raw_err_m, self._following_error_m, DEFAULT_FOLLOWING_ERROR_M,
            )
        # Deploy-tightened ceilings: LLM config may tighten further (down to MotionEngine floor)
        # but never loosen above the deploy-YAML configured value or module default.
        self._configured_following_error_rad = self._following_error_rad
        self._configured_following_error_m = self._following_error_m
        self._max_torso_tilt_deg = float(
            self._cfg.get("max_torso_tilt_deg") if self._cfg.get("max_torso_tilt_deg") is not None else 20.0
        )
        self._max_joint_age_s: float = 0.5
        self._part_z_ranges: dict[str, list[float]] = {}
        self._config_error: str | None = None
        try:
            self._workspace_bounds_m = _parse_workspace_bounds(self._cfg)
        except Exception as exc:
            log.error("invalid deploy workspace_bounds_m (card disabled until fixed): %s", exc)
            self._config_error = f"invalid deploy workspace_bounds_m: {exc}"
            self._error = self._config_error
            self._workspace_bounds_m = {"x": (None, None), "y": (None, None), "z": (None, None)}
        self._configured_workspace_bounds_m = dict(self._workspace_bounds_m)
        self._self_collision_check = bool(self._cfg.get("self_collision_check", True))
        raw_margin = self._cfg.get("collision_margin_m")
        self._collision_margin_m = max(0.0, float(raw_margin)) if raw_margin is not None else 0.02
        self._configured_collision_margin_m = self._collision_margin_m
        self._urdf_topic_override = str(self._cfg.get("urdf_topic") or "")
        # Effective restart-scoped values (only updated when model is rebuilt / restarted)
        self._eff_workspace_bounds_m = dict(self._workspace_bounds_m)
        self._eff_workspace_z_min_m = self._workspace_bounds_m["z"][0]
        self._eff_collision_margin_m = self._collision_margin_m
        self._eff_urdf_topic_override = self._urdf_topic_override
        self._bound_skeleton_topic = ""
        self._bound_eef_topic = ""

        self._frames = FrameRegistry()
        self._tree: KinematicTree | None = None
        self._collision: CollisionChecker | None = None
        self._solver: WholeBodyQPSolver | None = None
        self._planner: TrajectoryPlanner | None = None
        self._engine: MotionEngine | None = None

        self._q_meas: np.ndarray | None = None
        self._q_startup: np.ndarray | None = None
        self._q_obs: dict[str, float] = {}
        self._last_joint_mono: float = 0.0
        self._last_joint_stamp_ms: int | None = None
        self._downstream_descriptor: dict[str, Any] = {}
        self._urdf_xml: str = ""
        self._urdf_event = threading.Event()
        self._urdf_load_timeout_s: float = 15.0
        self._start_gen: int = 0
        self._stream_event_log_count: int = 0

    # ── Schema & Discovery ───────────────────────────────────────────────────

    def get_tools(self) -> list[dict]:
        with self._lock:
            part_names = tuple(self._tree.parts.keys()) if self._tree is not None else ()
            resources = (
                tuple(dict.fromkeys(p.resource for p in self._tree.parts.values() if p.resource))
                if self._tree is not None
                else ()
            )
        return [
            build_tool_schema(
                part_enum=part_names,
                frame_enum=self._frames.list_names(),
                resources=resources,
                cmd_topic=self._cmd_topic,
                collision_margin_m=self._collision_margin_m,
                urdf_topic=self._urdf_topic_override,
                workspace_bounds_m=self._workspace_bounds_m,
            )
        ]

    # ── Model initialization (also callable directly in offline tests) ───────

    def load_model(
        self,
        urdf_xml: str,
        descriptor: dict[str, Any],
        *,
        expected_gen: int | None = None,
    ) -> None:
        desc = descriptor if isinstance(descriptor, dict) else {}
        tree = KinematicTree(urdf_xml, desc)
        # Validate actual URDF/KinematicTree dimensions and joint order against the negotiated descriptor
        declared_dof = desc.get("dof")
        if declared_dof is not None and int(declared_dof) != tree.dof:
            raise ValueError(
                f"descriptor dof ({int(declared_dof)}) does not match KinematicTree dof ({tree.dof})"
            )
        declared_names = desc.get("joint_names")
        if isinstance(declared_names, list) and [str(n) for n in declared_names] != list(tree.act_joint_names):
            raise ValueError("descriptor joint_names do not match KinematicTree actuated joint order")
        post_caps = {
            "control_mode": "joint_position",
            "action_dim": tree.dof,
            "control_hz": self._control_hz,
        }
        post_problems = ctrl_negotiate.check(post_caps, desc, label="spatial_action_sequence")
        if post_problems:
            raise ValueError("; ".join(post_problems))
        desc_floor = desc.get("floor_z_m")
        collision = CollisionChecker(
            tree,
            margin_m=self._collision_margin_m,
            workspace_bounds_m=self._workspace_bounds_m,
            descriptor_floor_z_m=float(desc_floor) if desc_floor is not None else None,
            enabled=self._self_collision_check,
        )
        solver = WholeBodyQPSolver(tree, collision)
        tilt_rad = math.radians(self._max_torso_tilt_deg)
        planner = TrajectoryPlanner(
            tree, solver, self._frames, collision, control_hz=self._control_hz, max_torso_tilt_rad=tilt_rad
        )
        rate_cfg = descriptor.get("rate") if isinstance(descriptor, dict) and isinstance(descriptor.get("rate"), dict) else {}
        wd_ms = float(rate_cfg.get("watchdog_ms") or DEFAULT_STREAM_WATCHDOG_MS)
        max_joint_age_s = _joint_staleness_limit_s(rate_cfg)
        engine = MotionEngine(
            tree,
            solver,
            self._frames,
            control_hz=self._control_hz,
            following_error_rad=self._following_error_rad,
            following_error_m=self._following_error_m,
            stream_watchdog_ms=wd_ms,
            on_event=self._on_motion_event,
        )
        # Precompute upright Z range for shared torso/lift parts (works for both prismatic rails and multi-link legs)
        z_ranges: dict[str, list[float]] = {}
        q_zero = np.array(
            [
                0.0 if tree.act_types[i] == "continuous" else max(float(tree.act_lower[i]), min(float(tree.act_upper[i]), 0.0))
                for i in range(tree.dof)
            ],
            dtype=float,
        )
        fk_z0 = tree.forward_kinematics(q_zero)
        z_span = max(0.5, float(tree.max_reach_m))
        for pname, spec in tree.parts.items():
            if spec.cost_tier == 1 and spec.tip_link in fk_z0:
                p0, R0 = tree.part_pose(pname, fk_z0)
                z0 = float(p0[2])
                zs = [z0]
                rot_target = R0 if tree.has_rotational_torso_pitch else None
                for dz in (-z_span, z_span):
                    sr = solver.solve_ik(
                        q_zero,
                        [
                            TaskTarget(
                                part=pname,
                                mode="pose",
                                position=np.array([0.0, 0.0, z0 + dz]),
                                rotation=rot_target,
                                pos_mask=np.array([False, False, True]),
                            )
                        ],
                        allow_shared_ancestors=True,
                        max_iters=40,
                        restarts=2,
                    )
                    fk_s = tree.forward_kinematics(sr.q_next)
                    if not tree.has_rotational_torso_pitch or tree.torso_tilt_rad(fk_s) <= tilt_rad + 1e-3:
                        zs.append(float(tree.part_pose(pname, fk_s)[0][2]))
                z_ranges[pname] = [round(min(zs), 3), round(max(zs), 3)]
        # Register dynamic body frames for shared ancestor parts (cost_tier==1, e.g. 'torso')
        # so limbs can be commanded relative to the moving torso without coupling waist/legs.
        dyn_frames: dict[str, np.ndarray] = {}
        for pname, spec in tree.parts.items():
            if spec.cost_tier == 1 and spec.tip_link in fk_z0:
                dyn_frames[pname] = fk_z0[spec.tip_link]
        with self._lock:
            if expected_gen is not None and self._start_gen != expected_gen:
                return
            self._urdf_xml = urdf_xml
            self._downstream_descriptor = dict(descriptor or {})
            self._tree = tree
            self._collision = collision
            self._solver = solver
            self._planner = planner
            self._engine = engine
            self._max_joint_age_s = max_joint_age_s
            self._part_z_ranges = z_ranges
            self._q_startup = None
            self._eff_workspace_bounds_m = dict(collision.workspace_bounds_m)
            self._eff_workspace_z_min_m = collision.floor_z_m
            self._eff_collision_margin_m = self._collision_margin_m
            self._eff_urdf_topic_override = self._urdf_topic_override
            self._frames.set_dynamic_frames(dyn_frames)

    def update_joint_state(
        self,
        names: list[str],
        positions: list[float],
        now_mono: float | None = None,
        stamp_ms: int | None = None,
    ) -> None:
        """Ingest latest full-body joint state (fail-closed on NaN/Inf or incomplete actuated joints)."""
        if not names or len(names) != len(positions):
            return
        q_map: dict[str, float] = {}
        for n, p in zip(names, positions):
            if isinstance(p, bool) or not isinstance(p, (int, float)):
                return
            pf = float(p)
            if not math.isfinite(pf):
                return
            q_map[str(n)] = pf
        valid_stamp: int | None = None
        if stamp_ms is not None and not isinstance(stamp_ms, bool):
            try:
                sf = float(stamp_ms)
                if math.isfinite(sf) and sf > 0:
                    valid_stamp = int(sf)
            except (TypeError, ValueError):
                valid_stamp = None
        rebuild_col = None
        with self._lock:
            self._q_obs = q_map
            if self._tree is not None:
                q_arr = np.zeros(self._tree.dof, dtype=float)
                all_present = True
                for i, jn in enumerate(self._tree.act_joint_names):
                    if jn in q_map:
                        q_arr[i] = q_map[jn]
                    else:
                        all_present = False
                if all_present and np.all(np.isfinite(q_arr)):
                    was_none = self._q_meas is None
                    self._q_meas = q_arr
                    if self._q_startup is None:
                        self._q_startup = q_arr.copy()
                    rebuild_col = None
                    if was_none:
                        self._tree.set_nominal_pose(q_arr)
                        if self._collision is not None:
                            rebuild_col = self._collision
                    # Keep dynamic body frames (e.g. 'torso') synced to live robot pose
                    dyn_names = self._frames.dynamic_names()
                    if dyn_names:
                        fk_live = self._tree.forward_kinematics(q_arr, q_map)
                        for dname in dyn_names:
                            spec_d = self._tree.parts.get(dname)
                            if spec_d is not None and spec_d.tip_link in fk_live:
                                self._frames.update_dynamic_frame(dname, fk_live[spec_d.tip_link])
                    self._last_joint_mono = now_mono if now_mono is not None else self._clock()
                    self._last_joint_stamp_ms = valid_stamp
            else:
                rebuild_col = None
        if rebuild_col is not None:
            # Never run O(capsules^2 * 6 FK) rebuild on the ROS callback thread under self._lock
            # (which the 50 Hz control loop acquires every tick).
            if self._executor is not None:
                threading.Thread(
                    target=rebuild_col.rebuild_from_nominal,
                    daemon=True,
                    name="spatial-collision-rebuild",
                ).start()
            else:
                rebuild_col.rebuild_from_nominal()

    # ── MCP Dispatch ─────────────────────────────────────────────────────────

    _JSON_STRUCT_FIELDS = frozenset({"position", "quat_xyzw", "target", "steps", "workspace_bounds_m"})
    _OPT_SCALAR_FIELDS = frozenset(
        {"speed", "repeat", "following_error_rad", "following_error_m"}
    )
    _BOOL_FIELDS = frozenset({"dry_run", "ping_pong", "include_joints"})

    @staticmethod
    def _parse_bool(val: Any, default: bool = False) -> bool:
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if not low:
                return default
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off"):
                return False
            raise ValueError(f"invalid boolean string {val!r}")
        return bool(val)

    @classmethod
    def _coerce_canvas_args(cls, args: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        """Accept JSON-encoded arrays/objects, boolean strings, and blank optional fields from canvas inputs."""
        out = dict(args)
        for key in cls._JSON_STRUCT_FIELDS:
            val = out.get(key)
            if isinstance(val, str):
                s = val.strip()
                if not s:
                    out[key] = None
                elif s[0] in "[{":
                    try:
                        out[key] = json.loads(s)
                    except Exception as exc:
                        return out, f"invalid JSON for '{key}': {exc}"
        for key in cls._OPT_SCALAR_FIELDS:
            val = out.get(key)
            if isinstance(val, str) and not val.strip():
                out[key] = None
        for key in cls._BOOL_FIELDS:
            if key in out and out[key] is not None:
                try:
                    out[key] = cls._parse_bool(out[key])
                except ValueError as exc:
                    return out, f"invalid boolean for '{key}': {exc}"
        return out, None

    def dispatch(self, name: str, args: dict | None) -> dict | None:
        if name != "action_sequence":
            return None
        args, coerce_err = self._coerce_canvas_args(dict(args or {}))
        if coerce_err:
            return {"ok": False, "error": coerce_err}
        action = str(args.get("action") or "").strip()
        if action == "info":
            return self._handle_info()
        if action == "config":
            return self._handle_config(args)
        if action == "start":
            return self._handle_start(args)
        if action == "stop":
            return self._handle_stop()
        if action == "get_state":
            return self._handle_get_state(args)
        if action == "move":
            return self._handle_move(args)
        if action == "movej":
            return self._handle_movej(args)
        if action == "execute":
            return self._handle_execute(args)
        if action == "stop_motion":
            return self._handle_stop_motion(args, system_interrupt=False)
        if action == "interrupt":
            return self._handle_stop_motion({"part": "all"}, system_interrupt=True)
        return {"ok": False, "error": f"unknown action {action!r}"}

    # ── Lifecycle & Config Handlers ──────────────────────────────────────────

    def _handle_info(self) -> dict:
        with self._lock:
            # Always advertise both declared input ports so canvas.js (which replaces card
            # topicIn with info.topic_in whenever any entry has a bound topic) never hides
            # the optional control/eef port after start().
            topic_in = [
                {"format": "sensor/skeleton", "topic": self._bound_skeleton_topic},
                {"format": "control/eef", "topic": self._bound_eef_topic},
            ]
            out = {
                "ok": True,
                "running": self._running,
                "starting": self._starting,
                "control_hz": self._control_hz,
                "following_error_rad": self._following_error_rad,
                "following_error_m": self._following_error_m,
                "workspace_bounds_m": {
                    k: [v[0], v[1]] for k, v in self._eff_workspace_bounds_m.items()
                },
                "workspace_guard_active": self._collision.workspace_guard_active if self._collision is not None else False,
                "workspace_z_min_m": self._eff_workspace_z_min_m,
                "floor_guard_active": self._collision.floor_z_m is not None if self._collision is not None else False,
                "com_guard_active": self._tree.support_radius_m is not None if self._tree is not None else False,
                "self_collision_check": self._self_collision_check,
                "collision_margin_m": self._eff_collision_margin_m,
                "urdf_topic": self._eff_urdf_topic_override or self._downstream_descriptor.get("urdf_topic", ""),
                "topic_in": topic_in,
                "model_loaded": self._tree is not None,
                "parts": list(self._tree.parts.keys()) if self._tree is not None else [],
                "frames": self._frames.list_names(),
                "cmd_topic": self._cmd_topic,
                "last_joint_age_ms": (
                    round((self._clock() - self._last_joint_mono) * 1000.0, 1)
                    if self._last_joint_mono > 0.0
                    else None
                ),
                "obs_stamp_degraded": self._obs_stamp_degraded,
                "q_nom_source": self._tree.q_nom_source if self._tree is not None else None,
                "pruned_collision_pairs": list(self._collision.pruned_pairs) if self._collision is not None else [],
                "revolute_contact_guard_basis": "estimated_from_free_space_lag",
                "max_torso_tilt_deg": self._max_torso_tilt_deg,
                "torso_tilt_guard_basis": "estimated_conservative_default",
            }
            if self._tree is not None and any(t == "prismatic" for t in self._tree.act_types):
                out["prismatic_contact_guard_basis"] = "estimated_uncalibrated"
            if self._error:
                out["error"] = self._error
            return out

    def _handle_config(self, args: dict) -> dict:
        # Ignore framework-injected metadata/trace keys (e.g. instance_id, _trace_id)
        _META_KEYS = {"action", "instance_id", "card_id"}
        unknown = [k for k in args if k not in _META_KEYS and not str(k).startswith("_") and k not in _ALL_CONFIG_KEYS]
        if unknown:
            return {
                "ok": False,
                "error": f"unknown config keys: {unknown}; accepted: {sorted(_ALL_CONFIG_KEYS)}",
            }

        # Validate & coerce before mutating any state
        parsed_hot: dict[str, Any] = {}
        parsed_restart: dict[str, Any] = {}
        wb_updated = False
        with self._lock:
            new_wb = {k: [v[0], v[1]] for k, v in self._workspace_bounds_m.items()}
        try:
            if "following_error_rad" in args:
                raw_v = args["following_error_rad"]
                if isinstance(raw_v, bool):
                    return {"ok": False, "error": "following_error_rad must be a number, not bool"}
                v = float(raw_v)
                cap_rad = self._configured_following_error_rad
                if not math.isfinite(v) or v < 0.01 or v > cap_rad:
                    return {"ok": False, "error": f"following_error_rad must be in [0.01, {cap_rad}]"}
                parsed_hot["following_error_rad"] = v
            if "following_error_m" in args:
                raw_v = args["following_error_m"]
                if isinstance(raw_v, bool):
                    return {"ok": False, "error": "following_error_m must be a number, not bool"}
                v = float(raw_v)
                cap_m = self._configured_following_error_m
                if not math.isfinite(v) or v < 0.002 or v > cap_m:
                    return {"ok": False, "error": f"following_error_m must be in [0.002, {cap_m}]"}
                parsed_hot["following_error_m"] = v
            if "workspace_bounds_m" in args:
                raw_wb = args["workspace_bounds_m"]
                if raw_wb is None or raw_wb == "":
                    new_wb = {k: [v[0], v[1]] for k, v in self._configured_workspace_bounds_m.items()}
                else:
                    parsed_wb = _parse_workspace_bounds({"workspace_bounds_m": raw_wb})
                    for axis in ("x", "y", "z"):
                        cfg_lo, cfg_hi = self._configured_workspace_bounds_m.get(axis, (None, None))
                        req_lo, req_hi = parsed_wb[axis]
                        if cfg_lo is not None and (req_lo is None or req_lo < cfg_lo - 1e-9):
                            return {
                                "ok": False,
                                "error": f"workspace_bounds_m.{axis}[0] cannot loosen below deploy limit {cfg_lo} (got {req_lo})",
                            }
                        if cfg_hi is not None and (req_hi is None or req_hi > cfg_hi + 1e-9):
                            return {
                                "ok": False,
                                "error": f"workspace_bounds_m.{axis}[1] cannot loosen above deploy limit {cfg_hi} (got {req_hi})",
                            }
                    new_wb = {k: [v[0], v[1]] for k, v in parsed_wb.items()}
                wb_updated = True
            if "collision_margin_m" in args:
                raw_cm = args["collision_margin_m"]
                if isinstance(raw_cm, bool):
                    return {"ok": False, "error": "collision_margin_m must be a number, not bool"}
                cm = float(raw_cm)
                floor_cm = self._configured_collision_margin_m
                if not math.isfinite(cm) or cm < floor_cm or cm > 0.2:
                    return {
                        "ok": False,
                        "error": f"collision_margin_m must be in [{floor_cm}, 0.2] (cannot loosen below deploy value)",
                    }
                parsed_restart["collision_margin_m"] = cm
            if "urdf_topic" in args:
                raw_ut = str(args["urdf_topic"] or "").strip()
                if raw_ut and not _is_abs_topic(raw_ut):
                    return {"ok": False, "error": f"invalid urdf_topic {raw_ut!r}; must be empty or absolute ROS topic"}
                parsed_restart["urdf_topic_override"] = raw_ut
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

        with self._lock:
            for k, v in parsed_hot.items():
                setattr(self, f"_{k}", v)
            for k, v in parsed_restart.items():
                setattr(self, f"_{k}", v)
            if wb_updated:
                wb_tuples = {k: (v[0], v[1]) for k, v in new_wb.items()}
                self._workspace_bounds_m = wb_tuples
                if self._collision is not None:
                    self._collision.set_workspace_bounds(wb_tuples)
                    self._eff_workspace_bounds_m = dict(self._collision.workspace_bounds_m)
                    self._eff_workspace_z_min_m = self._collision.floor_z_m
                else:
                    self._eff_workspace_bounds_m = dict(wb_tuples)
                    self._eff_workspace_z_min_m = wb_tuples["z"][0]
            if self._engine is not None:
                self._engine.configure(
                    following_error_rad=self._following_error_rad,
                    following_error_m=self._following_error_m,
                )
            applied = {
                "following_error_rad": self._following_error_rad,
                "following_error_m": self._following_error_m,
                "workspace_bounds_m": {k: [v[0], v[1]] for k, v in self._eff_workspace_bounds_m.items()},
                "self_collision_check": self._self_collision_check,
                "collision_margin_m": self._collision_margin_m,
                "urdf_topic": self._urdf_topic_override,
                "restart_required": bool(parsed_restart) and self._running,
            }
        return {"ok": True, **applied}

    def _collect_input_topics(self, args: dict) -> tuple[str, str]:
        """Require explicit absolute input topics (no flying wires / hardcoded defaults).

        Accepts ``input_topics`` as a dict, a list of ``{"format","topic"}`` dicts,
        OR a list of plain topic strings (as emitted by ``agent-core/src/api/config.py:_resolve_input_topics``).
        No substring guessing is used on plain strings: all bound input topics subscribe
        through ``_on_auto_input_ros`` and dispatch strictly by JSON payload schema.
        """
        raw_topics = args.get("input_topics")
        skeleton_topic = ""
        eef_topic = ""
        if isinstance(raw_topics, dict):
            skeleton_topic = str(raw_topics.get("sensor/skeleton") or raw_topics.get("skeleton") or "")
            eef_topic = str(raw_topics.get("control/eef") or raw_topics.get("eef") or "")
        elif isinstance(raw_topics, list):
            plain_topics: list[str] = []
            for entry in raw_topics:
                if isinstance(entry, dict):
                    fmt = str(entry.get("format") or "")
                    t = str(entry.get("topic") or "")
                    if fmt == "sensor/skeleton" and not skeleton_topic:
                        skeleton_topic = t
                    elif fmt == "control/eef" and not eef_topic:
                        eef_topic = t
                elif isinstance(entry, str) and entry.strip():
                    t = entry.strip()
                    if t not in plain_topics:
                        plain_topics.append(t)
            for t in plain_topics:
                if not skeleton_topic:
                    skeleton_topic = t
                elif not eef_topic and t != skeleton_topic:
                    eef_topic = t
        if not skeleton_topic:
            skeleton_topic = str(args.get("input_topic") or "")
        return skeleton_topic, eef_topic

    def _handle_start(self, args: dict) -> dict:
        if self._config_error:
            return {"ok": False, "error": self._config_error}
        skeleton_topic, eef_topic = self._collect_input_topics(args)
        if not _is_abs_topic(skeleton_topic):
            return {
                "ok": False,
                "error": "missing or invalid absolute sensor/skeleton input_topic (refusing to start without canvas wiring)",
            }
        if eef_topic and not _is_abs_topic(eef_topic):
            return {"ok": False, "error": f"invalid control/eef topic {eef_topic!r}; must be absolute ROS topic"}

        # Idempotent restart: cleanly tear down any previous ROS node/worker before re-binding
        if self._running or self._node is not None or self._worker is not None:
            self._handle_stop()

        descriptor = args.get("downstream_descriptor") or args.get("control_interface") or {}
        if not (isinstance(descriptor, dict) and descriptor):
            return {
                "ok": False,
                "running": False,
                "error_code": "missing_control_interface",
                "error": "start requires a valid downstream control_interface (motus.control/1); fail-closed",
            }
        dof = int(descriptor.get("dof") or len(descriptor.get("joint_names") or ()))
        caps = {
            "control_mode": "joint_position",
            "action_dim": dof,
            "control_hz": self._control_hz,
        }
        problems = ctrl_negotiate.check(caps, descriptor, label="spatial_action_sequence")
        if problems:
            return {
                "ok": False,
                "running": False,
                "error_code": "control_interface_incompatible",
                "error": "; ".join(problems),
            }
        # Compare only the descriptor fields that actually determine the kinematic/collision
        # model so incidental metadata (e.g. extra rate keys) on restart does not wipe _tree.
        def _model_signature(d: dict) -> dict:
            return {
                k: d.get(k)
                for k in (
                    "dof",
                    "joint_names",
                    "limits",
                    "groups",
                    "urdf_topic",
                    "base_axes",
                    "floor_z_m",
                    "support_radius_m",
                    "disabled_collision_pairs",
                )
            }

        eff_new_urdf = self._urdf_topic_override or str(descriptor.get("urdf_topic") or "")
        eff_old_urdf = self._eff_urdf_topic_override or str(self._downstream_descriptor.get("urdf_topic") or "")
        urdf_topic_changed = self._executor is not None and eff_new_urdf != eff_old_urdf
        if self._tree is not None and (
            _model_signature(descriptor) != _model_signature(self._downstream_descriptor)
            or urdf_topic_changed
        ):
            with self._lock:
                self._tree = None
                self._collision = None
                self._solver = None
                self._planner = None
                self._engine = None
                self._urdf_xml = None
                self._downstream_descriptor = {}
                self._q_meas = None
                self._q_startup = None
                self._part_z_ranges = {}
            self._frames.set_dynamic_frames({})
            self._urdf_event.clear()
        elif self._tree is not None and self._collision_margin_m != self._eff_collision_margin_m and self._urdf_xml:
            # Restart-only collision_margin_m changed: rebuild CollisionChecker/planner/engine from cached URDF
            self.load_model(self._urdf_xml, descriptor)
        elif self._tree is not None:
            # Same kinematic model on restart: refresh safety timing (watchdog_ms, max_obs_age_ms,
            # ttl_ms via _downstream_descriptor) from the newly negotiated descriptor.
            rate_cfg = descriptor.get("rate") if isinstance(descriptor.get("rate"), dict) else {}
            wd_ms = float(rate_cfg.get("watchdog_ms") or DEFAULT_STREAM_WATCHDOG_MS)
            max_joint_age_s = _joint_staleness_limit_s(rate_cfg)
            with self._lock:
                self._downstream_descriptor = dict(descriptor)
                self._max_joint_age_s = max_joint_age_s
                if self._engine is not None:
                    self._engine.stream_watchdog_ms = max(50.0, wd_ms)

        # ROS 2 wiring when running inside live ActuCore runtime
        if self._executor is not None:
            with self._lock:
                self._start_gen += 1
                gen = self._start_gen
                self._starting = True
            try:
                self._start_ros(skeleton_topic, eef_topic, descriptor, gen)
                if self._tree is None and (self._urdf_topic_override or descriptor.get("urdf_topic")):
                    self._urdf_event.wait(timeout=self._urdf_load_timeout_s)
            finally:
                with self._lock:
                    self._starting = False
            if self._tree is None:
                self._handle_stop()
                return {
                    "ok": False,
                    "running": False,
                    "error_code": "model_not_ready",
                    "error": "URDF model failed to load within timeout; check urdf_topic or downstream descriptor",
                }

        with self._lock:
            self._running = True
            self._error = None
            self._bound_skeleton_topic = skeleton_topic
            self._bound_eef_topic = eef_topic
            self._stop_ev.clear()
            if self._engine is not None:
                self._engine.clear_stop_latch()
            if self._executor is not None and self._worker is None:
                self._worker = threading.Thread(target=self._control_loop, name="spatial-control-loop", daemon=True)
                self._worker.start()

        return {"ok": True, "running": True, "skeleton_topic": skeleton_topic, "eef_topic": eef_topic or None}

    def _handle_stop(self) -> dict:
        # Detach worker and ROS handles under lock, join/destroy outside lock!
        with self._lock:
            self._start_gen += 1
            self._running = False
            self._starting = False
            self._bound_skeleton_topic = ""
            self._bound_eef_topic = ""
            self._stop_ev.set()
            worker = self._worker
            self._worker = None
            engine = self._engine
            node = self._node
            self._node = None
            self._cmd_pub = None
            self._subs = []
            self._q_meas = None
            self._q_obs = {}
            self._last_joint_mono = 0.0
            self._last_joint_stamp_ms = None
        if engine is not None:
            engine.stop_motion("all")
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        if node is not None:
            try:
                if self._executor is not None:
                    self._executor.remove_node(node)
                node.destroy_node()
            except Exception:
                pass
        self._urdf_event.clear()
        return {"ok": True, "running": False}

    def shutdown(self) -> None:
        self._handle_stop()

    # ── Spatial Action Handlers ──────────────────────────────────────────────

    def _require_ready(self, *, require_running: bool = True) -> tuple[KinematicTree, TrajectoryPlanner, MotionEngine, np.ndarray, dict[str, float]]:
        with self._lock:
            if require_running and not self._running:
                raise PlanError("card_not_running", "card is stopped; call start first")
            if self._tree is None or self._planner is None or self._engine is None:
                raise PlanError("model_not_ready", "URDF model and downstream control_interface not loaded yet; start card first")
            if require_running and self._engine.is_interrupt_latched():
                raise PlanError("interrupt_latched", "motion halted by system interrupt; call start to re-arm")
            if self._q_meas is None:
                raise PlanError("no_joint_observation", "no measured joint state received yet (fail-closed)")
            if self._last_joint_mono > 0.0 and (self._clock() - self._last_joint_mono) > self._max_joint_age_s:
                age_ms = round((self._clock() - self._last_joint_mono) * 1000.0, 1)
                raise PlanError(
                    "stale_joint_observation",
                    f"measured joint state is stale ({age_ms} ms > {round(self._max_joint_age_s * 1000.0, 1)} ms limit; fail-closed)",
                )
            return self._tree, self._planner, self._engine, self._q_meas.copy(), dict(self._q_obs)

    def _handle_get_state(self, args: dict | None = None) -> dict:
        include_joints = bool((args or {}).get("include_joints", False))
        try:
            tree, _, engine, q_meas, q_obs = self._require_ready(require_running=False)
        except PlanError as exc:
            return exc.to_dict()
        fk = tree.forward_kinematics(q_meas, q_obs)
        with self._lock:
            z_ranges = dict(self._part_z_ranges)
            floor_z = self._collision.floor_z_m if self._collision is not None else None
            running = self._running
            startup_q = self._q_startup.copy() if self._q_startup is not None else None

        # 2-tier embodiment-agnostic home pose: startup_measured > tree.q_nom (never hard-coded 0)
        if startup_q is not None:
            q_home_full = startup_q
            home_source = "startup_measured"
        else:
            q_home_full = tree.q_nom.copy()
            home_source = "urdf_neutral"

        dyn_frames = self._frames.dynamic_names()
        dyn_inv_mats: dict[str, np.ndarray] = {}
        for df in dyn_frames:
            try:
                T_df = self._frames.frame_to_base_matrix(df)
                R_df = T_df[:3, :3]
                t_df = T_df[:3, 3]
                T_inv = np.eye(4, dtype=float)
                T_inv[:3, :3] = R_df.T
                T_inv[:3, 3] = -(R_df.T @ t_df)
                dyn_inv_mats[df] = T_inv
            except Exception:
                pass

        parts_out: dict[str, Any] = {}
        for pname, spec in tree.parts.items():
            p, R = tree.part_pose(pname, fk) if spec.tip_link in fk else (np.zeros(3), np.eye(3))
            # Apply ONLY this part's local home_joints while keeping all other joints at q_meas
            q_part_home = q_meas.copy()
            for idx_z in spec.act_indices:
                q_part_home[idx_z] = float(q_home_full[idx_z])
            fk_part_home = tree.forward_kinematics(q_part_home, q_obs)
            p_home = tree.part_pose(pname, fk_part_home)[0] if spec.tip_link in fk_part_home else p
            part_home_joints = [round(float(q_home_full[idx_z]), 5) for idx_z in spec.act_indices]
            max_home_err = max(
                (abs(float(q_meas[idx_z]) - float(q_home_full[idx_z])) for idx_z in spec.act_indices),
                default=0.0,
            )
            q_xyzw = matrix_to_quat_xyzw(R)
            joints_info = []
            for i in spec.act_indices:
                jname = tree.act_joint_names[i]
                uj = tree.joints.get(jname)
                axis_base = [0.0, 0.0, 1.0]
                if uj is not None and uj.child in fk:
                    aw = fk[uj.child][:3, :3] @ uj.axis
                    axis_base = [round(float(aw[0]), 3), round(float(aw[1]), 3), round(float(aw[2]), 3)]
                joints_info.append(
                    {
                        "name": jname,
                        "value": round(float(q_meas[i]), 5),
                        "unit": tree.act_units[i],
                        "axis_in_base": axis_base,
                        "limits": [
                            math.ceil(float(tree.act_lower[i]) * 1e4) / 1e4,
                            math.floor(float(tree.act_upper[i]) * 1e4) / 1e4,
                        ],
                    }
                )
            u_opt = R @ np.asarray(spec.optical_axis_local, dtype=float)
            pointing_dir = [round(float(u_opt[0]), 3), round(float(u_opt[1]), 3), round(float(u_opt[2]), 3)]
            part_entry: dict[str, Any] = {
                "resource": spec.resource,
                "task_kind": spec.task_kind,
                "tip_link": spec.tip_link,
                "parent_part": spec.parent_part,
                "position_m": [round(float(v), 4) for v in p],
                "home_position_m": [round(float(v), 4) for v in p_home],
                "home_joints": part_home_joints,
                "home_source": home_source,
                "at_home": max_home_err < 0.05,
                "quat_xyzw": [round(float(v), 4) for v in q_xyzw],
                "pointing_dir_in_base": pointing_dir,
                "joint_types": list(spec.joint_types),
                "controllable_axes": list(spec.controllable_axes),
                "joint_names": [tree.act_joint_names[i] for i in spec.act_indices],
            }
            if include_joints:
                part_entry["joints"] = joints_info
            if spec.task_kind == "pose":
                part_entry["offset_from_home_m"] = [round(float(p[k] - p_home[k]), 4) for k in range(3)]
                if dyn_inv_mats:
                    part_entry["position_in_frames"] = {
                        df: [round(float(v), 4) for v in (T_inv[:3, :3] @ p + T_inv[:3, 3])]
                        for df, T_inv in dyn_inv_mats.items()
                    }
            elif spec.task_kind == "look_at":
                fwd_c = float(np.dot(u_opt, tree.base_forward_vec))
                left_c = float(np.dot(u_opt, tree.base_left_vec))
                up_c = float(np.dot(u_opt, tree.base_up_vec))
                part_entry["aim_azimuth_deg"] = round(math.degrees(math.atan2(left_c, fwd_c)), 1)
                part_entry["aim_elevation_deg"] = round(
                    math.degrees(math.atan2(up_c, math.hypot(fwd_c, left_c))), 1
                )
            elif spec.task_kind == "aperture" and spec.act_indices:
                vals_norm = []
                for idx_a in spec.act_indices:
                    span_a = float(tree.act_upper[idx_a] - tree.act_lower[idx_a])
                    if span_a > 1e-6:
                        vals_norm.append(
                            max(0.0, min(1.0, (float(q_meas[idx_a]) - float(tree.act_lower[idx_a])) / span_a))
                        )
                if vals_norm:
                    part_entry["normalized_value"] = round(sum(vals_norm) / len(vals_norm), 3)
            if pname in z_ranges:
                part_entry["z_range_m"] = list(z_ranges[pname])
            if spec.task_kind == "pose" and len(spec.act_indices) >= 3:
                chain_len = sum(
                    float(np.linalg.norm(tree.joints[tree.act_joint_names[idx]].origin_xyz))
                    for idx in spec.act_indices[1:]
                    if tree.act_joint_names[idx] in tree.joints
                )
                if chain_len > 0.05:
                    part_entry["reach_m"] = round(chain_len, 3)
            parts_out[pname] = part_entry
        out: dict[str, Any] = {
            "ok": True,
            "running": running,
            "motion_status": engine.motion_status(),
            "base_frame": tree.base_frame_info,
            "floor_z_m": round(float(floor_z), 4) if floor_z is not None else None,
            "workspace_bounds_m": {
                k: [round(float(v[0]), 4) if v[0] is not None else None, round(float(v[1]), 4) if v[1] is not None else None]
                for k, v in self._eff_workspace_bounds_m.items()
            },
            "frames": self._frames.list_names(),
            "chain_landmarks_m": tree.chain_landmarks_m(fk),
            "parts": parts_out,
        }
        if tree.has_rotational_torso_pitch:
            out["ancestor_tilt_deg"] = round(math.degrees(tree.torso_tilt_rad(fk)), 2)
        return out

    def _live_q_anchor(self, fallback_q: np.ndarray) -> np.ndarray:
        """Read the latest measured joint pose right before trajectory start so _q_cmd never anchors to a stale pre-plan snapshot."""
        with self._lock:
            if self._q_meas is not None:
                return self._q_meas.copy()
        return fallback_q

    def _handle_move(self, args: dict) -> dict:
        for bad_k in ("motion", "stop_on_contact"):
            if bad_k in args and args[bad_k] is not None:
                return {
                    "ok": False,
                    "error_code": "unsupported_argument",
                    "error": f"top-level move does not accept {bad_k!r}; specify it on a move step inside execute",
                }
        try:
            _, planner, engine, q_meas, q_obs = self._require_ready()
            plan = planner.plan_move(
                q_meas,
                part=str(args.get("part") or ""),
                frame=str(args.get("frame") or "base"),
                position=args.get("position"),
                quat_xyzw=args.get("quat_xyzw"),
                motion="auto",
                speed=float(args.get("speed") if args.get("speed") is not None else 0.5),
                stop_on_contact=False,
                q_obs=q_obs,
            )
        except (PlanError, ValueError, TypeError, KeyError) as exc:
            return exc.to_dict() if isinstance(exc, PlanError) else {"ok": False, "error": str(exc)}

        if args.get("dry_run") is True:
            return {
                "ok": True,
                "dry_run": True,
                "duration_s": round(plan.duration_s, 3),
                "min_clearance_m": None if not np.isfinite(plan.min_clearance_m) else round(plan.min_clearance_m, 4),
                "recruited_shared_ancestor": plan.recruited_shared_ancestor,
                **plan.meta,
            }

        if plan.duration_s > float(ACP_COMPLETION_TIMEOUT_S):
            return {
                "ok": False,
                "error_code": "duration_exceeds_timeout",
                "error": (
                    f"planned move duration ({plan.duration_s:.1f}s) exceeds "
                    f"ACP completion timeout ({ACP_COMPLETION_TIMEOUT_S}s); increase speed or split the move"
                ),
                "expected_duration_s": round(plan.duration_s, 3),
                "max_duration_s": float(ACP_COMPLETION_TIMEOUT_S),
            }
        action_id = f"sas_move_{uuid.uuid4().hex[:8]}"
        engine.start_trajectory(action_id, plan, self._live_q_anchor(q_meas))
        return {
            "ok": True,
            "status": "accepted",
            "action_id": action_id,
            "duration_s": round(plan.duration_s, 3),
            "expected_duration_s": round(plan.duration_s, 3),
            "recruited_shared_ancestor": plan.recruited_shared_ancestor,
            **plan.meta,
        }

    def _handle_movej(self, args: dict) -> dict:
        try:
            _, planner, engine, q_meas, q_obs = self._require_ready()
            if "target" not in args or args["target"] is None:
                raise PlanError("missing_target", "movej requires target ({joint: val} or [q1, q2, ...])")
            plan = planner.plan_movej(
                q_meas,
                part=str(args.get("part") or ""),
                target=args["target"],
                mode=str(args.get("mode") or "absolute"),
                speed=float(args.get("speed") if args.get("speed") is not None else 0.5),
                q_obs=q_obs,
            )
        except (PlanError, ValueError, TypeError, KeyError) as exc:
            return exc.to_dict() if isinstance(exc, PlanError) else {"ok": False, "error": str(exc)}

        if args.get("dry_run") is True:
            return {
                "ok": True,
                "dry_run": True,
                "duration_s": round(plan.duration_s, 3),
                "min_clearance_m": None if not np.isfinite(plan.min_clearance_m) else round(plan.min_clearance_m, 4),
            }

        if plan.duration_s > float(ACP_COMPLETION_TIMEOUT_S):
            return {
                "ok": False,
                "error_code": "duration_exceeds_timeout",
                "error": (
                    f"planned movej duration ({plan.duration_s:.1f}s) exceeds "
                    f"ACP completion timeout ({ACP_COMPLETION_TIMEOUT_S}s); increase speed or split the move"
                ),
                "expected_duration_s": round(plan.duration_s, 3),
                "max_duration_s": float(ACP_COMPLETION_TIMEOUT_S),
            }
        action_id = f"sas_movej_{uuid.uuid4().hex[:8]}"
        engine.start_trajectory(action_id, plan, self._live_q_anchor(q_meas))
        return {
            "ok": True,
            "status": "accepted",
            "action_id": action_id,
            "duration_s": round(plan.duration_s, 3),
            "expected_duration_s": round(plan.duration_s, 3),
            "min_clearance_m": None if not np.isfinite(plan.min_clearance_m) else round(plan.min_clearance_m, 4),
            "recruited_shared_ancestor": plan.recruited_shared_ancestor,
        }

    def _handle_execute(self, args: dict) -> dict:
        try:
            _, planner, engine, q_meas, q_obs = self._require_ready()
            plan = planner.plan_execute(
                q_meas,
                steps=args.get("steps"),
                repeat=int(args.get("repeat") if args.get("repeat") is not None else 1),
                ping_pong=bool(args.get("ping_pong", False)),
                speed=float(args.get("speed") if args.get("speed") is not None else 0.5),
                q_obs=q_obs,
            )
        except (PlanError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            return exc.to_dict() if isinstance(exc, PlanError) else {"ok": False, "error": str(exc)}

        if bool(args.get("dry_run", False)):
            return {
                "ok": True,
                "dry_run": True,
                "segments": len(plan.segments),
                "duration_s": round(plan.duration_s, 3),
                "min_clearance_m": None if not np.isfinite(plan.min_clearance_m) else round(plan.min_clearance_m, 4),
                "recruited_shared_ancestor": plan.recruited_shared_ancestor,
            }

        if plan.repeat == -1:
            # Infinite loop: x-completion.background in agent-core is tool-scoped (setting it
            # would make move/movej non-blocking too), so omit action_id only for repeat=-1.
            engine.start_trajectory(None, plan, self._live_q_anchor(q_meas))
            return {
                "ok": True,
                "status": "looping",
                "segments": len(plan.segments),
                "duration_s": round(plan.duration_s, 3),
                "repeat": plan.repeat,
                "ping_pong": plan.ping_pong,
            }
        total_expected_s = plan.duration_s * plan.repeat * (2.0 if plan.ping_pong else 1.0)
        if total_expected_s > float(ACP_COMPLETION_TIMEOUT_S):
            return {
                "ok": False,
                "error_code": "duration_exceeds_timeout",
                "error": (
                    f"planned finite sequence duration ({total_expected_s:.1f}s) exceeds "
                    f"ACP completion timeout ({ACP_COMPLETION_TIMEOUT_S}s); reduce repeat, "
                    "split into shorter sequences, or use repeat=-1 for an unbounded loop"
                ),
                "expected_duration_s": round(total_expected_s, 3),
                "max_duration_s": float(ACP_COMPLETION_TIMEOUT_S),
            }
        action_id = f"sas_exec_{uuid.uuid4().hex[:8]}"
        engine.start_trajectory(action_id, plan, self._live_q_anchor(q_meas))
        return {
            "ok": True,
            "status": "accepted",
            "action_id": action_id,
            "segments": len(plan.segments),
            "duration_s": round(plan.duration_s, 3),
            "expected_duration_s": round(total_expected_s, 3),
            "repeat": plan.repeat,
            "ping_pong": plan.ping_pong,
        }

    def _handle_stop_motion(self, args: dict, *, system_interrupt: bool = False) -> dict:
        with self._lock:
            engine = self._engine
        part = str(args.get("part") or "all")
        if engine is None:
            return {"ok": True, "stopped": True, "part": part, "global_estop": False}
        return engine.stop_motion(part, system_interrupt=system_interrupt)

    # ── ROS 2 Runtime Loop (optional in host unit tests) ─────────────────────

    def _on_skeleton_ros(self, msg, *, payload: dict | None = None) -> None:
        try:
            if payload is None:
                raw = getattr(msg, "data", "")
                if not isinstance(raw, str) or len(raw) > 65536:
                    return
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    return
            names: list[str] = []
            positions: list[float] = []
            raw_joints = payload.get("joints")
            if isinstance(raw_joints, list):
                for entry in raw_joints:
                    if isinstance(entry, dict) and entry.get("name") and entry.get("q") is not None:
                        q_val = entry["q"]
                        if isinstance(q_val, bool) or not isinstance(q_val, (int, float)):
                            return
                        qf = float(q_val)
                        if not math.isfinite(qf):
                            return
                        names.append(str(entry["name"]))
                        positions.append(qf)
            elif isinstance(raw_joints, dict):
                for k, v in raw_joints.items():
                    if v is not None:
                        if isinstance(v, bool) or not isinstance(v, (int, float)):
                            return
                        vf = float(v)
                        if not math.isfinite(vf):
                            return
                        names.append(str(k))
                        positions.append(vf)
            elif isinstance(payload.get("name"), list) and isinstance(payload.get("position"), list):
                n_list = payload["name"]
                p_list = payload["position"]
                if len(n_list) != len(p_list):
                    return
                for n, p in zip(n_list, p_list):
                    if isinstance(p, bool) or not isinstance(p, (int, float)):
                        return
                    pf = float(p)
                    if not math.isfinite(pf):
                        return
                    names.append(str(n))
                    positions.append(pf)
            if names and len(names) == len(positions):
                stamp_ms = payload.get("stamp_ms")
                if stamp_ms is None:
                    stamp_ms = payload.get("timestamp_ms")
                valid_stamp: int | None = None
                if isinstance(stamp_ms, (int, float)) and not isinstance(stamp_ms, bool) and math.isfinite(float(stamp_ms)) and float(stamp_ms) > 0:
                    valid_stamp = int(stamp_ms)
                    with self._lock:
                        self._obs_stamp_degraded = False
                else:
                    # Drivers following README_dev.md sensor/skeleton without stamp_ms:
                    # stamp at ROS arrival time, mark degraded in info(), and enforce local freshness in _control_loop.
                    valid_stamp = int(time.time() * 1000)
                    warn_topic: str | None = None
                    with self._lock:
                        self._obs_stamp_degraded = True
                        if not self._missing_stamp_warned:
                            self._missing_stamp_warned = True
                            warn_topic = self._bound_skeleton_topic
                    if warn_topic is not None:
                        log.warning(
                            "sensor/skeleton payload on %s has no stamp_ms; stamping with ROS arrival time (degraded)",
                            warn_topic,
                        )
                self.update_joint_state(names, positions, stamp_ms=valid_stamp)
        except Exception as exc:
            self._skeleton_err_count += 1
            if self._skeleton_err_count == 1 or self._skeleton_err_count % 50 == 0:
                log.warning("dropping malformed sensor/skeleton message (%d): %s", self._skeleton_err_count, exc)

    def _start_ros(self, skeleton_topic: str, eef_topic: str, descriptor: dict, gen: int) -> None:
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        self._string_msg_cls = String
        node = Node(f"actucore_spatial_{uuid.uuid4().hex[:6]}")
        best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        latched = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        cmd_pub = node.create_publisher(String, self._cmd_topic, best_effort)
        subs = [
            node.create_subscription(String, skeleton_topic, self._on_auto_input_ros, best_effort)
        ]
        if eef_topic and eef_topic != skeleton_topic:
            subs.append(node.create_subscription(String, eef_topic, self._on_auto_input_ros, best_effort))

        urdf_topic = self._urdf_topic_override or str(descriptor.get("urdf_topic") or "")
        if urdf_topic and self._tree is None:
            self._urdf_event.clear()

            def _on_urdf(msg):
                data = getattr(msg, "data", "")
                if (
                    not isinstance(data, str)
                    or not data
                    or len(data) > 2 * 1024 * 1024
                    or self._tree is not None
                ):
                    return
                upper_xml = data.upper()
                if "<!DOCTYPE" in upper_xml or "<!ENTITY" in upper_xml:
                    log.warning("rejected URDF from %s: DOCTYPE/ENTITY not allowed", urdf_topic)
                    return

                def _load_async(xml_text: str) -> None:
                    try:
                        with self._lock:
                            if self._start_gen != gen or self._tree is not None:
                                return
                        self.load_model(xml_text, descriptor, expected_gen=gen)
                        with self._lock:
                            if self._start_gen == gen and self._tree is not None:
                                self._urdf_event.set()
                    except Exception as exc:
                        log.warning("failed to load URDF from %s: %s", urdf_topic, exc)

                threading.Thread(target=_load_async, args=(data,), daemon=True, name="spatial-urdf-load").start()

            subs.append(node.create_subscription(String, urdf_topic, _on_urdf, latched))

        self._executor.add_node(node)
        with self._lock:
            self._node = node
            self._cmd_pub = cmd_pub
            self._subs = subs

    def _on_auto_input_ros(self, msg) -> None:
        """Dispatch incoming ROS String messages by payload shape (order-independent wiring)."""
        raw = getattr(msg, "data", "")
        if not isinstance(raw, str) or len(raw) > 65536:
            return
        try:
            payload = json.loads(raw)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        if (
            isinstance(payload.get("joints"), (list, dict))
            or (isinstance(payload.get("name"), list) and isinstance(payload.get("position"), list))
        ):
            self._on_skeleton_ros(msg, payload=payload)
        elif any(k in payload for k in ("tasks", "eef_pose", "values", "position")):
            self._on_eef_ros(msg, payload=payload)

    def _on_eef_ros(self, msg, *, payload: dict | None = None) -> None:
        try:
            if payload is None:
                raw = getattr(msg, "data", "")
                if not isinstance(raw, str) or len(raw) > 65536:
                    return
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    return
            with self._lock:
                engine = self._engine
                q_meas = self._q_meas.copy() if self._q_meas is not None else None
                q_obs = dict(self._q_obs)
            if engine is not None and q_meas is not None:
                ok, reason = engine.ingest_eef_message(payload, q_meas, q_obs)
                if not ok:
                    self._eef_reject_count += 1
                    if self._eef_reject_count == 1 or self._eef_reject_count % 50 == 0:
                        log.warning("control/eef rejected (%d): %s", self._eef_reject_count, str(reason)[:200])
        except Exception as exc:
            self._eef_err_count += 1
            if self._eef_err_count == 1 or self._eef_err_count % 50 == 0:
                log.warning("dropping malformed control/eef message (%d): %s", self._eef_err_count, exc)

    def _control_loop(self) -> None:
        period = 1.0 / max(10.0, self._control_hz)
        next_t = time.monotonic() + period
        try:
            while not self._stop_ev.wait(max(0.0, next_t - time.monotonic())):
                now_t = time.monotonic()
                next_t += period
                if next_t < now_t:
                    next_t = now_t + period
                try:
                    with self._lock:
                        engine = self._engine
                        tree = self._tree
                        q_meas = self._q_meas.copy() if self._q_meas is not None else None
                        q_obs = dict(self._q_obs)
                        joint_stamp_ms = self._last_joint_stamp_ms
                        joint_mono = self._last_joint_mono
                        cmd_pub = self._cmd_pub
                        downstream_desc = self._downstream_descriptor
                    if engine is None or tree is None or q_meas is None or cmd_pub is None:
                        continue
                    # Local freshness bound derived from downstream rate.max_obs_age_ms
                    if joint_mono <= 0.0 or (time.monotonic() - joint_mono) > self._max_joint_age_s:
                        continue
                    q_cmd, obs_ms = engine.step_tick(period, q_meas, q_obs, joint_obs_stamp_ms=joint_stamp_ms)
                    if q_cmd is None or obs_ms is None:
                        continue
                    if not np.all(np.isfinite(q_cmd)):
                        raise ValueError("non-finite joint command produced by motion engine")
                    self._seq += 1
                    now_ms = int(time.time() * 1000)
                    ttl = _command_ttl_ms(self._control_hz, downstream_desc)
                    wire = ctrl_msg.build(
                        seq=self._seq,
                        values=q_cmd.tolist(),
                        mode="joint_position",
                        dof=tree.dof,
                        source=f"mcp__actucore__{self.PREFIX}",
                        stamp_ms=now_ms,
                        obs_stamp_ms=obs_ms,
                        ttl_ms=ttl,
                    )
                    StringCls = self._string_msg_cls
                    if StringCls is None:
                        from std_msgs.msg import String as StringCls
                        self._string_msg_cls = StringCls
                    out = StringCls()
                    out.data = json.dumps(wire)
                    cmd_pub.publish(out)
                except Exception as exc:
                    log.error("spatial control loop fault; stopping motion: %s", exc)
                    with self._lock:
                        self._error = str(exc)[:300]
                        self._running = False
                        self._starting = False
                        self._stop_ev.set()
                        eng = self._engine
                    if eng is not None:
                        eng.stop_motion("all")
                    break
        finally:
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None

    def _on_motion_event(self, event: ActiveActionEvent) -> None:
        if not event.action_id:
            self._stream_event_log_count += 1
            if self._stream_event_log_count == 1 or self._stream_event_log_count % 50 == 0:
                log.warning(
                    "spatial stream/background event (%d, %s): %s",
                    self._stream_event_log_count,
                    event.status,
                    str(event.payload)[:200],
                )
            return
        threading.Thread(
            target=self._post_acp_complete,
            args=(event.action_id, event.status, event.payload),
            daemon=True,
            name="spatial-acp",
        ).start()

    @staticmethod
    def _post_acp_complete(action_id: str, status: str, result: dict) -> None:
        """POST completion off the 50 Hz control thread to Agent Core /api/acp/complete."""
        post_acp_complete("spatial_action_sequence", action_id, status, result, timeout_s=5.0)
