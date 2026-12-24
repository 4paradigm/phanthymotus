"""ActuCore ``spatial_action_sequence`` plugin (PREFIX='spatial', tool='action_sequence')."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Any

import numpy as np

from plugins.control_stream import message as ctrl_msg
from .collision import CollisionChecker
from .frames import FrameRegistry
from .kinematics import KinematicTree, matrix_to_quat_xyzw
from .planner import ASSIST_SCOPE_ORDER, PlanError, TrajectoryPlanner
from .qp_solver import WholeBodyQPSolver
from .schema import build_tool_schema
from .stream import ActiveActionEvent, MotionEngine

log = logging.getLogger(__name__)

_HOT_CONFIG_KEYS = frozenset(("assist_scope", "following_error_rad", "following_error_m"))
_RESTART_CONFIG_KEYS = frozenset(("workspace_z_min_m", "self_collision_check", "collision_margin_m", "urdf_topic"))
_ALL_CONFIG_KEYS = _HOT_CONFIG_KEYS | _RESTART_CONFIG_KEYS


def _is_abs_topic(topic: Any) -> bool:
    return isinstance(topic, str) and topic.startswith("/") and len(topic) > 1


class SpatialActionSequencePlugin:
    """Thin lifecycle, ROS 2 I/O & MCP dispatch shell for ``spatial_action_sequence``."""

    PREFIX = "spatial"  # no underscore — ActuCoreBundle dispatches on partition("_")

    def __init__(self, cfg: dict | None, executor=None):
        self._cfg = dict(cfg or {})
        self._executor = executor
        self._lock = threading.Lock()
        self._running = False
        self._node = None
        self._worker: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._cmd_pub = None
        self._state_pub = None
        self._subs: list[Any] = []
        self._seq = 0

        self._cmd_topic = str(self._cfg.get("cmd_topic") or "/actucore/spatial_action_sequence/cmd")
        self._state_topic = str(self._cfg.get("state_topic") or "/actucore/spatial_action_sequence/state")
        self._control_hz = float(self._cfg.get("control_hz") or 50.0)
        self._assist_scope = str(self._cfg.get("assist_scope") or "upper_body")
        self._following_error_rad = float(self._cfg.get("following_error_rad") or 0.35)
        self._following_error_m = float(self._cfg.get("following_error_m") or 0.02)
        self._workspace_z_min_m = self._cfg.get("workspace_z_min_m")
        self._self_collision_check = bool(self._cfg.get("self_collision_check", True))
        self._collision_margin_m = float(self._cfg.get("collision_margin_m") or 0.02)
        self._urdf_topic_override = str(self._cfg.get("urdf_topic") or "")

        self._frames = FrameRegistry()
        self._tree: KinematicTree | None = None
        self._collision: CollisionChecker | None = None
        self._solver: WholeBodyQPSolver | None = None
        self._planner: TrajectoryPlanner | None = None
        self._engine: MotionEngine | None = None

        self._q_meas: np.ndarray | None = None
        self._q_obs: dict[str, float] = {}
        self._last_joint_mono: float = 0.0
        self._downstream_descriptor: dict[str, Any] = {}
        self._urdf_xml: str = ""
        self._urdf_event = threading.Event()

    # ── Schema & Discovery ───────────────────────────────────────────────────

    def get_tools(self) -> list[dict]:
        with self._lock:
            part_names = tuple(self._tree.parts.keys()) if self._tree is not None else ()
        return [
            build_tool_schema(
                part_enum=part_names,
                frame_enum=self._frames.list_names(),
                custom_frame_enum=self._frames.custom_names(),
                cmd_topic=self._cmd_topic,
                state_topic=self._state_topic,
            )
        ]

    # ── Model initialization (also callable directly in offline tests) ───────

    def load_model(self, urdf_xml: str, descriptor: dict[str, Any]) -> None:
        tree = KinematicTree(urdf_xml, descriptor, tcp_offsets=self._cfg.get("tcp_offsets"))
        collision = CollisionChecker(
            tree,
            margin_m=self._collision_margin_m,
            workspace_z_min_m=self._workspace_z_min_m,
            enabled=self._self_collision_check,
        )
        solver = WholeBodyQPSolver(tree, collision)
        planner = TrajectoryPlanner(tree, solver, self._frames, collision, control_hz=self._control_hz)
        engine = MotionEngine(
            tree,
            solver,
            self._frames,
            control_hz=self._control_hz,
            assist_scope_ceiling=self._assist_scope,
            following_error_rad=self._following_error_rad,
            following_error_m=self._following_error_m,
            on_event=self._on_motion_event,
        )
        with self._lock:
            self._urdf_xml = urdf_xml
            self._downstream_descriptor = dict(descriptor or {})
            self._tree = tree
            self._collision = collision
            self._solver = solver
            self._planner = planner
            self._engine = engine

    def update_joint_state(self, names: list[str], positions: list[float], now_mono: float | None = None) -> None:
        """Ingest latest full-body joint state (splits into q_meas and q_obs)."""
        q_map = {str(n): float(p) for n, p in zip(names, positions)}
        with self._lock:
            self._q_obs = q_map
            self._last_joint_mono = now_mono if now_mono is not None else time.monotonic()
            if self._tree is not None:
                q_arr = np.zeros(self._tree.dof, dtype=float)
                all_present = True
                for i, jn in enumerate(self._tree.act_joint_names):
                    if jn in q_map:
                        q_arr[i] = q_map[jn]
                    else:
                        all_present = False
                if all_present:
                    self._q_meas = q_arr

    # ── MCP Dispatch ─────────────────────────────────────────────────────────

    def dispatch(self, name: str, args: dict | None) -> dict | None:
        if name != "action_sequence":
            return None
        args = dict(args or {})
        action = str(args.get("action") or "").strip()
        if action == "info":
            return self._handle_info()
        if action == "config":
            return self._handle_config(args)
        if action == "start":
            return self._handle_start(args)
        if action == "stop":
            return self._handle_stop()
        if action == "interrupt":
            return self._handle_stop_motion({"part": "all"})
        if action == "get_state":
            return self._handle_get_state()
        if action == "move":
            return self._handle_move(args)
        if action == "movej":
            return self._handle_movej(args)
        if action == "execute":
            return self._handle_execute(args)
        if action == "stop_motion":
            return self._handle_stop_motion(args)
        if action == "set_frame":
            return self._handle_set_frame(args)
        if action == "remove_frame":
            return self._handle_remove_frame(args)
        return {"ok": False, "error": f"unknown action {action!r}"}

    # ── Lifecycle & Config Handlers ──────────────────────────────────────────

    def _handle_info(self) -> dict:
        with self._lock:
            return {
                "ok": True,
                "running": self._running,
                "control_hz": self._control_hz,
                "assist_scope": self._assist_scope,
                "following_error_rad": self._following_error_rad,
                "following_error_m": self._following_error_m,
                "workspace_z_min_m": self._workspace_z_min_m,
                "self_collision_check": self._self_collision_check,
                "collision_margin_m": self._collision_margin_m,
                "urdf_topic": self._urdf_topic_override or self._downstream_descriptor.get("urdf_topic", ""),
                "model_loaded": self._tree is not None,
                "parts": list(self._tree.parts.keys()) if self._tree is not None else [],
                "frames": self._frames.list_names(),
                "cmd_topic": self._cmd_topic,
                "state_topic": self._state_topic,
            }

    def _handle_config(self, args: dict) -> dict:
        unknown = [k for k in args if k != "action" and k not in _ALL_CONFIG_KEYS]
        if unknown:
            return {"ok": False, "error": f"unknown config keys: {unknown}"}

        restart_needed: list[str] = []
        with self._lock:
            if "assist_scope" in args:
                val = str(args["assist_scope"]).strip().lower()
                if val not in ASSIST_SCOPE_ORDER:
                    return {"ok": False, "error": f"invalid assist_scope {val!r}"}
                self._assist_scope = val
            if "following_error_rad" in args:
                self._following_error_rad = max(0.01, float(args["following_error_rad"]))
            if "following_error_m" in args:
                self._following_error_m = max(0.002, float(args["following_error_m"]))
            for k in _RESTART_CONFIG_KEYS:
                if k in args:
                    setattr(self, f"_{k}" if k != "urdf_topic" else "_urdf_topic_override", args[k])
                    if self._running:
                        restart_needed.append(k)
            if self._engine is not None:
                self._engine.configure(
                    assist_scope_ceiling=self._assist_scope,
                    following_error_rad=self._following_error_rad,
                    following_error_m=self._following_error_m,
                )
        return {"ok": True, "restart_required": restart_needed}

    def _collect_input_topics(self, args: dict) -> tuple[str, str]:
        """Require explicit absolute skeleton topic (no flying wires / hardcoded defaults)."""
        raw_topics = args.get("input_topics")
        skeleton_topic = ""
        eef_topic = ""
        if isinstance(raw_topics, dict):
            skeleton_topic = str(raw_topics.get("sensor/skeleton") or raw_topics.get("skeleton") or "")
            eef_topic = str(raw_topics.get("control/eef") or raw_topics.get("eef") or "")
        elif isinstance(raw_topics, list):
            for entry in raw_topics:
                if isinstance(entry, dict):
                    fmt = str(entry.get("format") or "")
                    t = str(entry.get("topic") or "")
                    if fmt == "sensor/skeleton" and not skeleton_topic:
                        skeleton_topic = t
                    elif fmt == "control/eef" and not eef_topic:
                        eef_topic = t
        if not skeleton_topic:
            skeleton_topic = str(args.get("input_topic") or args.get("skeleton_topic") or "")
        if not eef_topic:
            eef_topic = str(args.get("eef_topic") or "")
        return skeleton_topic, eef_topic

    def _handle_start(self, args: dict) -> dict:
        skeleton_topic, eef_topic = self._collect_input_topics(args)
        if not _is_abs_topic(skeleton_topic):
            return {
                "ok": False,
                "error": "missing or invalid absolute sensor/skeleton input_topic (refusing to start without canvas wiring)",
            }
        if eef_topic and not _is_abs_topic(eef_topic):
            return {"ok": False, "error": f"invalid control/eef topic {eef_topic!r}; must be absolute ROS topic"}

        # Clear session-scoped external frames on fresh start (fail-closed)
        self._frames.clear()

        descriptor = args.get("downstream_descriptor") or args.get("control_interface") or {}
        urdf_xml = str(args.get("urdf_xml") or "")
        if urdf_xml and descriptor:
            self.load_model(urdf_xml, descriptor)

        # ROS 2 wiring when running inside live ActuCore runtime
        if self._executor is not None:
            self._start_ros(skeleton_topic, eef_topic, descriptor)
            if self._tree is None and (self._urdf_topic_override or descriptor.get("urdf_topic")):
                self._urdf_event.wait(timeout=3.0)

        with self._lock:
            self._running = True
            self._stop_ev.clear()
        if self._executor is not None and self._worker is None:
            self._worker = threading.Thread(target=self._control_loop, name="spatial-control-loop", daemon=True)
            self._worker.start()

        return {"ok": True, "running": True, "skeleton_topic": skeleton_topic, "eef_topic": eef_topic or None}

    def _handle_stop(self) -> dict:
        # Detach worker and ROS handles under lock, join/destroy outside lock!
        with self._lock:
            self._running = False
            self._stop_ev.set()
            worker = self._worker
            self._worker = None
            engine = self._engine
            node = self._node
            self._node = None
            self._cmd_pub = None
            self._state_pub = None
            self._subs = []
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
        self._frames.clear()
        return {"ok": True, "running": False}

    def shutdown(self) -> None:
        self._handle_stop()

    # ── Spatial Action Handlers ──────────────────────────────────────────────

    def _require_ready(self) -> tuple[KinematicTree, TrajectoryPlanner, MotionEngine, np.ndarray, dict[str, float]]:
        with self._lock:
            if self._tree is None or self._planner is None or self._engine is None:
                raise PlanError("model_not_ready", "URDF model and downstream control_interface not loaded yet; start card first")
            if self._q_meas is None:
                raise PlanError("no_joint_observation", "no measured joint state received yet (fail-closed)")
            return self._tree, self._planner, self._engine, self._q_meas.copy(), dict(self._q_obs)

    def _handle_get_state(self) -> dict:
        try:
            tree, _, _, q_meas, q_obs = self._require_ready()
        except PlanError as exc:
            return exc.to_dict()
        fk = tree.forward_kinematics(q_meas, q_obs)
        parts_out: dict[str, Any] = {}
        for pname, spec in tree.parts.items():
            p, R = tree.part_pose(pname, fk) if spec.tip_link in fk else (np.zeros(3), np.eye(3))
            q_xyzw = matrix_to_quat_xyzw(R)
            joints_info = [
                {
                    "name": tree.act_joint_names[i],
                    "value": round(float(q_meas[i]), 5),
                    "unit": tree.act_units[i],
                    "limits": [round(float(tree.act_lower[i]), 4), round(float(tree.act_upper[i]), 4)],
                }
                for i in spec.act_indices
            ]
            parts_out[pname] = {
                "resource": spec.resource,
                "task_kind": spec.task_kind,
                "position_m": [round(float(v), 4) for v in p],
                "quat_xyzw": [round(float(v), 4) for v in q_xyzw],
                "joint_types": list(spec.joint_types),
                "controllable_axes": list(spec.controllable_axes),
                "joints": joints_info,
            }
        return {
            "ok": True,
            "base_frame": tree.base_frame_info,
            "frames": self._frames.list_names(),
            "assist_scope": self._assist_scope,
            "body_landmarks_m": tree.body_landmarks_m(fk),
            "parts": parts_out,
        }

    def _handle_move(self, args: dict) -> dict:
        try:
            _, planner, engine, q_meas, q_obs = self._require_ready()
            plan = planner.plan_move(
                q_meas,
                part=str(args.get("part") or ""),
                frame=str(args.get("frame") or "base"),
                position=args.get("position"),
                quat_xyzw=args.get("quat_xyzw"),
                motion=str(args.get("motion") or "auto"),
                speed=float(args.get("speed") if args.get("speed") is not None else 1.0),
                assist_scope=args.get("assist_scope"),
                assist_scope_ceiling=self._assist_scope,
                stop_on_contact=bool(args.get("stop_on_contact", False)),
                q_obs=q_obs,
            )
        except (PlanError, ValueError, KeyError) as exc:
            return exc.to_dict() if isinstance(exc, PlanError) else {"ok": False, "error": str(exc)}

        if bool(args.get("dry_run", False)):
            return {
                "ok": True,
                "dry_run": True,
                "duration_s": round(plan.duration_s, 3),
                "min_clearance_m": None if not np.isfinite(plan.min_clearance_m) else round(plan.min_clearance_m, 4),
                "recruited_shared_torso": plan.recruited_shared_torso,
                **plan.meta,
            }

        action_id = f"sas_move_{uuid.uuid4().hex[:8]}"
        engine.start_trajectory(action_id, plan, q_meas)
        return {
            "ok": True,
            "status": "accepted",
            "action_id": action_id,
            "duration_s": round(plan.duration_s, 3),
            "recruited_shared_torso": plan.recruited_shared_torso,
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
                speed=float(args.get("speed") if args.get("speed") is not None else 1.0),
                q_obs=q_obs,
            )
        except (PlanError, ValueError, KeyError) as exc:
            return exc.to_dict() if isinstance(exc, PlanError) else {"ok": False, "error": str(exc)}

        if bool(args.get("dry_run", False)):
            return {
                "ok": True,
                "dry_run": True,
                "duration_s": round(plan.duration_s, 3),
                "min_clearance_m": None if not np.isfinite(plan.min_clearance_m) else round(plan.min_clearance_m, 4),
            }

        action_id = f"sas_movej_{uuid.uuid4().hex[:8]}"
        engine.start_trajectory(action_id, plan, q_meas)
        return {"ok": True, "status": "accepted", "action_id": action_id, "duration_s": round(plan.duration_s, 3)}

    def _handle_execute(self, args: dict) -> dict:
        try:
            _, planner, engine, q_meas, q_obs = self._require_ready()
            steps = args.get("steps")
            if isinstance(steps, str):
                steps = json.loads(steps)
            ping_pong_raw = args.get("ping_pong", False)
            ping_pong = (
                ping_pong_raw.lower() == "true" if isinstance(ping_pong_raw, str) else bool(ping_pong_raw)
            )
            plan = planner.plan_execute(
                q_meas,
                steps=steps,
                repeat=int(args.get("repeat") if args.get("repeat") is not None else 1),
                ping_pong=ping_pong,
                speed=float(args.get("speed") if args.get("speed") is not None else 1.0),
                assist_scope_ceiling=self._assist_scope,
                q_obs=q_obs,
            )
        except (PlanError, ValueError, KeyError, json.JSONDecodeError) as exc:
            return exc.to_dict() if isinstance(exc, PlanError) else {"ok": False, "error": str(exc)}

        if bool(args.get("dry_run", False)):
            return {
                "ok": True,
                "dry_run": True,
                "segments": len(plan.segments),
                "duration_s": round(plan.duration_s, 3),
                "min_clearance_m": None if not np.isfinite(plan.min_clearance_m) else round(plan.min_clearance_m, 4),
                "recruited_shared_torso": plan.recruited_shared_torso,
            }

        action_id = f"sas_exec_{uuid.uuid4().hex[:8]}"
        engine.start_trajectory(action_id, plan, q_meas)
        return {
            "ok": True,
            "status": "looping" if plan.repeat == -1 else "accepted",
            "action_id": action_id,
            "segments": len(plan.segments),
            "duration_s": round(plan.duration_s, 3),
            "repeat": plan.repeat,
            "ping_pong": plan.ping_pong,
        }

    def _handle_stop_motion(self, args: dict) -> dict:
        with self._lock:
            engine = self._engine
        part = str(args.get("part") or "all")
        if engine is None:
            return {"ok": True, "stopped": True, "part": part, "global_estop": False}
        return engine.stop_motion(part)

    def _handle_set_frame(self, args: dict) -> dict:
        try:
            entry = self._frames.set_frame(
                name=str(args.get("name") or ""),
                translation_m=args.get("translation_m") or [0.0, 0.0, 0.0],
                rotation_quat_xyzw=args.get("rotation_quat_xyzw") or [0.0, 0.0, 0.0, 1.0],
                parent=str(args.get("parent") or "base"),
            )
            return {"ok": True, "frame": entry, "frames": self._frames.list_names()}
        except (ValueError, KeyError) as exc:
            return {"ok": False, "error": str(exc)}

    def _handle_remove_frame(self, args: dict) -> dict:
        try:
            res = self._frames.remove_frame(str(args.get("frame_name") or ""))
            return {"ok": True, **res}
        except (ValueError, KeyError) as exc:
            return {"ok": False, "error": str(exc)}

    # ── ROS 2 Runtime Loop (optional in host unit tests) ─────────────────────

    def _on_skeleton_ros(self, msg) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        names: list[str] = []
        positions: list[float] = []
        raw_joints = payload.get("joints")
        if isinstance(raw_joints, list):
            for entry in raw_joints:
                if isinstance(entry, dict) and entry.get("name") and entry.get("q") is not None:
                    names.append(str(entry["name"]))
                    positions.append(float(entry["q"]))
        elif isinstance(raw_joints, dict):
            for k, v in raw_joints.items():
                if v is not None:
                    names.append(str(k))
                    positions.append(float(v))
        elif isinstance(payload.get("name"), list) and isinstance(payload.get("position"), list):
            names = [str(n) for n in payload["name"]]
            positions = [float(p) for p in payload["position"]]
        if names and len(names) == len(positions):
            self.update_joint_state(names, positions)

    def _start_ros(self, skeleton_topic: str, eef_topic: str, descriptor: dict) -> None:
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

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
        state_pub = node.create_publisher(String, self._state_topic, best_effort)
        subs = [
            node.create_subscription(String, skeleton_topic, self._on_skeleton_ros, best_effort)
        ]
        if eef_topic:
            subs.append(node.create_subscription(String, eef_topic, self._on_eef_ros, best_effort))

        urdf_topic = self._urdf_topic_override or str(descriptor.get("urdf_topic") or "")
        if urdf_topic and self._tree is None:
            self._urdf_event.clear()

            def _on_urdf(msg):
                if msg.data and self._tree is None:
                    try:
                        self.load_model(msg.data, descriptor)
                        self._urdf_event.set()
                    except Exception as exc:
                        log.warning("failed to load URDF from %s: %s", urdf_topic, exc)

            subs.append(node.create_subscription(String, urdf_topic, _on_urdf, latched))

        self._executor.add_node(node)
        with self._lock:
            self._node = node
            self._cmd_pub = cmd_pub
            self._state_pub = state_pub
            self._subs = subs

    def _on_eef_ros(self, msg) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        with self._lock:
            engine = self._engine
            q_meas = self._q_meas.copy() if self._q_meas is not None else None
            q_obs = dict(self._q_obs)
        if engine is not None and q_meas is not None:
            engine.ingest_eef_message(payload, q_meas, q_obs)

    def _control_loop(self) -> None:
        period = 1.0 / max(10.0, self._control_hz)
        while not self._stop_ev.wait(period):
            with self._lock:
                engine = self._engine
                tree = self._tree
                q_meas = self._q_meas.copy() if self._q_meas is not None else None
                q_obs = dict(self._q_obs)
                cmd_pub = self._cmd_pub
            if engine is None or tree is None or q_meas is None or cmd_pub is None:
                continue
            q_cmd, obs_ms = engine.step_tick(period, q_meas, q_obs)
            if q_cmd is None or obs_ms is None:
                continue
            self._seq += 1
            now_ms = int(time.time() * 1000)
            wire = ctrl_msg.build(
                seq=self._seq,
                values=q_cmd.tolist(),
                mode="joint_position",
                dof=tree.dof,
                source="mcp__actucore__spatial_action_sequence",
                stamp_ms=now_ms,
                obs_stamp_ms=obs_ms,
                ttl_ms=max(120, int(period * 1000 * 6)),
            )
            try:
                from std_msgs.msg import String
                out = String()
                out.data = json.dumps(wire)
                cmd_pub.publish(out)
            except Exception:
                pass

    def _on_motion_event(self, event: ActiveActionEvent) -> None:
        try:
            from main import sse_push
            sse_push({
                "type": "acp_event",
                "tool": "spatial_action_sequence",
                "action_id": event.action_id,
                "status": event.status,
                "result": event.payload,
            })
        except Exception:
            pass
