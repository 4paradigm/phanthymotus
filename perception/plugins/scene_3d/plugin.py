#!/usr/bin/env python3
"""
plugins/scene_3d/plugin.py — Unified 3D Scene Perception Card (zero GPU inference).

Fuses aligned depth (`image/depth-zlib`) with optional VOP detections (`data/json`)
and `camera_info` / `motus.camera_mount/1` extrinsics to produce:
  1. Streamed `spatial/obstacles` (`motus.obstacles/1`) in `base_link` / `base_footprint`
     for ActuCore's `spatial_action_sequence` (sensor-agnostic 3D spheres + AABB boxes).
  2. On-demand `get_scene` pull action for Agents (semantic 3D objects + clustered
     unknown obstacle AABBs + `clear_z_above_m`), avoiding event-bus LLM spam.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import logging
import threading
import time
from typing import Optional

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from plugins.camera_info import for_topic as _camera_for_topic
from utils.ros_lifecycle import dispose_node

from .geometry import (
    DEFAULT_SYNC_TOLERANCE_MS,
    DEPTH_FORMAT,
    DepthDecodeError,
    MountBuffer,
    OBSTACLES_SCHEMA,
    check_depth_rgb_alignment,
    decode_depth_zlib,
    extract_mount_spec,
    extract_obstacles,
    localize_vop_bbox_3d,
    resolve_depth_intrinsics,
    stamp_to_ns,
)

log = logging.getLogger(__name__)

PREFIX = "scene_3d"
DEFAULT_OBSTACLES_TOPIC = "/perception/scene_3d/obstacles"
OBSTACLES_FORMAT = "spatial/obstacles"

_SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=2,
    durability=DurabilityPolicy.VOLATILE,
)

_PUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
    durability=DurabilityPolicy.VOLATILE,
)


@dataclass
class Scene3DConfig:
    rate_hz: float = 5.0
    transform_to_base: bool = True
    voxel_size_m: float = 0.03
    min_depth_m: float = 0.15
    max_depth_m: float = 2.5
    workspace_x_m: tuple[float, float] = (0.05, 1.4)
    workspace_y_m: tuple[float, float] = (-0.9, 0.9)
    workspace_z_m: tuple[float, float] = (0.05, 1.8)
    max_spheres: int = 256
    max_boxes: int = 8
    max_depth_age_ms: int = 1000
    stride: int = 4

    @classmethod
    def from_dict(cls, values: Optional[dict]) -> "Scene3DConfig":
        values = values or {}
        cfg = cls()
        for key in ("rate_hz", "voxel_size_m", "min_depth_m", "max_depth_m"):
            if key in values and values[key] is not None:
                setattr(cfg, key, float(values[key]))
        for key in ("max_spheres", "max_boxes", "max_depth_age_ms", "stride"):
            if key in values and values[key] is not None:
                setattr(cfg, key, int(values[key]))
        if "transform_to_base" in values and values["transform_to_base"] is not None:
            cfg.transform_to_base = bool(values["transform_to_base"])
        for key in ("workspace_x_m", "workspace_y_m", "workspace_z_m"):
            if key in values and values[key] is not None:
                pair = values[key]
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"scene_3d.{key} must be [min, max]")
                lo, hi = float(pair[0]), float(pair[1])
                if lo >= hi:
                    raise ValueError(f"scene_3d.{key} requires min < max")
                setattr(cfg, key, (lo, hi))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not 0.5 <= self.rate_hz <= 20.0:
            raise ValueError("scene_3d.rate_hz must be in [0.5, 20]")
        if not 0.01 <= self.voxel_size_m <= 0.15:
            raise ValueError("scene_3d.voxel_size_m must be in [0.01, 0.15]")
        if not 0.05 <= self.min_depth_m < self.max_depth_m <= 10.0:
            raise ValueError("scene_3d depth range must satisfy 0.05 <= min < max <= 10")
        if not 16 <= self.max_spheres <= 2000:
            raise ValueError("scene_3d.max_spheres must be in [16, 2000]")
        if not 1 <= self.max_boxes <= 32:
            raise ValueError("scene_3d.max_boxes must be in [1, 32]")
        if not 100 <= self.max_depth_age_ms <= 5000:
            raise ValueError("scene_3d.max_depth_age_ms must be in [100, 5000]")
        if not 1 <= self.stride <= 16:
            raise ValueError("scene_3d.stride must be in [1, 16]")


def _split_input_topics(args: dict, camera_info=None) -> tuple[str, str]:
    """Classify wired inputs into (depth_topic, vop_topic) without hardcoding names."""
    topics: list[str] = []
    for topic in (args.get("input_topics") or ()):
        if isinstance(topic, str) and topic.strip() and topic.strip() not in topics:
            topics.append(topic.strip())
    single = args.get("input_topic")
    if isinstance(single, str) and single.strip() and single.strip() not in topics:
        topics.insert(0, single.strip())
    if not topics:
        return "", ""

    depth_topic = ""
    vop_topic = ""
    unclassified: list[str] = []
    for topic in topics:
        decl = _camera_for_topic(camera_info, topic)
        fmt = decl.get("format") if isinstance(decl, dict) else ""
        if fmt == DEPTH_FORMAT:
            if not depth_topic:
                depth_topic = topic
        elif fmt == "data/json":
            if not vop_topic:
                vop_topic = topic
        else:
            unclassified.append(topic)

    for topic in unclassified:
        if not depth_topic:
            depth_topic = topic
        elif not vop_topic:
            vop_topic = topic
    return depth_topic, vop_topic


TOOLS = [
    {
        "name": "scene_3d",
        "type": "processor",
        "multiInstance": False,
        "description": (
            "3D Scene Perception (zero GPU inference) — fuses aligned depth and optional "
            "VOP detections into base_link 3D objects and category-agnostic obstacle maps "
            "(motus.obstacles/1) for spatial_action_sequence and on-demand get_scene queries"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "stop", "info", "config", "get_scene"],
                    "description": "Action to perform",
                },
                "name": {
                    "type": "string",
                    "description": "仅用于 get_scene：按物体类别名过滤（不区分大小写，如 cup）",
                },
                "include_obstacles": {
                    "type": "boolean",
                    "description": "仅用于 get_scene：是否返回工作区障碍物 AABB 列表（默认 true）",
                },
                "max_age_ms": {
                    "type": "integer",
                    "description": "仅用于 get_scene：允许的最大帧龄（毫秒，默认 2000）",
                },
            },
            "required": ["action"],
            "x-action-params": {
                "start": {"params": [], "description": "启动 3D 场景感知（需连线 image/depth-zlib，可选连线 VOP 的 data/json）"},
                "stop": {"params": [], "description": "停止 3D 场景感知"},
                "info": {"params": [], "description": "查询当前运行状态、端口与最新场景状态"},
                "config": {"params": [], "description": "更新体素尺寸、工作空间、频率或坐标系变换开关"},
                "get_scene": {
                    "params": ["name", "include_obstacles", "max_age_ms"],
                    "description": "按需拉取最新 3D 场景快照：包含已知语义物体 3D 坐标/尺寸（若接入 VOP）以及工作区障碍物包围盒与净空高度",
                },
            },
        },
        "configSchema": {
            "type": "object",
            "properties": {
                "rate_hz": {"type": "number", "description": "场景更新与障碍发布频率（Hz，0.5–20）", "default": 5.0},
                "transform_to_base": {
                    "type": "boolean",
                    "title": "变换到 base_link 坐标系",
                    "description": "是否通过相机外参（motus.camera_mount/1 或静态 extrinsic）变换到 base_link/base_footprint 并发布 motus.obstacles/1。关闭则仅在 get_scene 中输出相机光学系 3D 物体坐标",
                    "default": True,
                },
                "voxel_size_m": {"type": "number", "description": "障碍物下采样体素边长（米，默认 0.03）", "default": 0.03},
                "min_depth_m": {"type": "number", "description": "最小有效深度（米）", "default": 0.15},
                "max_depth_m": {"type": "number", "description": "最大有效深度（米）", "default": 2.5},
                "max_spheres": {"type": "integer", "description": "发布给控制器的最大障碍球数量", "default": 256},
                "max_boxes": {"type": "integer", "description": "返回给 Agent 的最大障碍物聚类 AABB 数量", "default": 8},
            },
        },
        "topic_in": [
            {"format": DEPTH_FORMAT, "desc": "aligned depth map (required, 640x480 uint16 mm zlib)"},
            {"format": "data/json", "desc": "VOP detections ({rgb_topic}/objects, optional — adds 3D semantic objects)"},
        ],
        "topic_out": [
            {"format": OBSTACLES_FORMAT, "desc": "motus.obstacles/1 3D obstacle spheres & AABBs in base_link"},
        ],
    }
]


class _Scene3DNode(Node):
    """Pure-CPU ROS 2 fusion node: depth + optional VOP -> motus.obstacles/1 + get_scene."""

    def __init__(
        self,
        *,
        depth_topic: str,
        vop_topic: str,
        obstacles_topic: str,
        depth_cam: dict,
        vop_cam: dict,
        cfg: Scene3DConfig,
    ):
        super().__init__("scene_3d")
        self._depth_topic = depth_topic
        self._vop_topic = vop_topic
        self._obstacles_topic = obstacles_topic
        self._depth_cam = dict(depth_cam or {})
        self._vop_cam = dict(vop_cam or {})
        self._cfg = cfg
        self._sync_tolerance_ns = int(DEFAULT_SYNC_TOLERANCE_MS * 1_000_000)

        self._pub = self.create_publisher(String, self._obstacles_topic, _PUB_QOS)
        self._depth_sub: Optional[object] = None
        self._vop_sub: Optional[object] = None
        self._mount_sub: Optional[object] = None

        self._obs_lock = threading.Lock()
        self._depth_seq = 0
        self._latest_depth: Optional[tuple[int, int, float, bytes, str]] = None  # (seq, stamp_ns, mono, payload, frame_id)
        self._saw_unstamped_depth = False
        self._decoded_depth_cache: Optional[tuple[int, object]] = None
        self._vop_buffer: deque[tuple[Optional[int], float, list[dict]]] = deque(maxlen=16)

        self._mount_spec = (
            extract_mount_spec(self._depth_cam, self._vop_cam)
            if self._cfg.transform_to_base else {"kind": "none"}
        )
        self._mount_buffer = (
            MountBuffer(expected=self._mount_spec.get("expected"))
            if self._mount_spec.get("kind") == "mount_topic" else None
        )

        self._latest_scene_lock = threading.Lock()
        self._latest_scene: Optional[tuple[float, dict]] = None
        self._publish_count = 0
        self._last_status = "idle"

        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._lifecycle_lock = threading.RLock()
        self._running = False

    def request_stop(self) -> None:
        self._stop_event.set()

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                return
            self._stop_event.clear()
            if self._depth_sub is None:
                self._depth_sub = self.create_subscription(
                    CompressedImage, self._depth_topic, self._depth_cb, _SENSOR_QOS
                )
            if self._vop_topic and self._vop_sub is None:
                self._vop_sub = self.create_subscription(
                    String, self._vop_topic, self._vop_cb, _SENSOR_QOS
                )
            if self._mount_spec.get("kind") == "mount_topic" and self._mount_sub is None:
                self._mount_sub = self.create_subscription(
                    String, self._mount_spec["topic"], self._mount_cb, _SENSOR_QOS
                )
            self._worker = threading.Thread(
                target=self._loop, daemon=True, name="scene_3d_worker"
            )
            self._worker.start()
            self._running = True
            log.info(
                "[scene_3d] started: depth=%s vop=%s -> %s (transform_to_base=%s)",
                self._depth_topic,
                self._vop_topic or "(none)",
                self._obstacles_topic,
                self._cfg.transform_to_base,
            )

    def stop(self) -> None:
        self._stop_event.set()
        with self._lifecycle_lock:
            worker = self._worker
            self._worker = None
            self._running = False
        if worker and worker.is_alive():
            worker.join(timeout=3.0)

    def _depth_cb(self, msg: CompressedImage) -> None:
        stamp_ns = stamp_to_ns(msg.header)
        if stamp_ns is None:
            with self._obs_lock:
                self._saw_unstamped_depth = True
            return
        frame_id = str(getattr(msg.header, "frame_id", "") or "").strip().lstrip("/")
        with self._obs_lock:
            self._depth_seq += 1
            self._latest_depth = (
                self._depth_seq, stamp_ns, time.monotonic(), bytes(msg.data), frame_id
            )

    def _vop_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(payload, dict):
            return
        objects = payload.get("objects")
        if not isinstance(objects, list):
            return
        img_stamp = payload.get("image_stamp")
        stamp_ns: Optional[int] = None
        if isinstance(img_stamp, (int, float)) and img_stamp > 0:
            stamp_ns = int(round(float(img_stamp) * 1_000_000_000))
        with self._obs_lock:
            self._vop_buffer.append((stamp_ns, time.monotonic(), list(objects)))

    def _mount_cb(self, msg: String) -> None:
        if self._mount_buffer is not None:
            self._mount_buffer.push_json(msg.data)

    def _decode_depth_cached(self, seq: int, payload: bytes):
        cached = self._decoded_depth_cache
        if cached is not None and cached[0] == seq:
            return cached[1]
        depth_m = decode_depth_zlib(payload)
        self._decoded_depth_cache = (seq, depth_m)
        return depth_m

    def _match_vop_objects(self, depth_stamp_ns: int) -> tuple[Optional[list[dict]], Optional[str]]:
        if not self._vop_topic:
            return [], None
        align_err = check_depth_rgb_alignment(self._vop_cam, self._depth_cam)
        if align_err is not None:
            return None, align_err
        with self._obs_lock:
            samples = list(self._vop_buffer)
        if not samples:
            return [], None
        stamped = [s for s in samples if s[0] is not None]
        if not stamped:
            return None, "vop_missing_timestamp"
        best_ns, _, objects = min(stamped, key=lambda item: abs(item[0] - depth_stamp_ns))
        if abs(best_ns - depth_stamp_ns) > self._sync_tolerance_ns:
            return None, "vop_timestamp_mismatch"
        return objects, None

    def _publish_unavailable(self, reason: str, parent_frame: str = "base_link") -> None:
        msg = String()
        msg.data = json.dumps({
            "schema": OBSTACLES_SCHEMA,
            "status": "unavailable",
            "reason": reason,
            "frame": "base",
            "parent_frame": parent_frame,
            "stamp_ns": 0,
            "voxel_size_m": self._cfg.voxel_size_m,
            "clear_z_above_m": None,
            "spheres": [],
            "boxes": [],
        }, ensure_ascii=False)
        self._pub.publish(msg)
        self._publish_count += 1
        self._last_status = reason

    def step_once(self) -> dict:
        """Process the latest observations once, publish motus.obstacles/1, and cache scene."""
        now_mono = time.monotonic()
        parent_frame = self._mount_spec.get("parent_frame") or "base_link"
        frame_origin = self._mount_spec.get("frame_origin")

        with self._obs_lock:
            depth_entry = self._latest_depth
            saw_unstamped = self._saw_unstamped_depth

        if depth_entry is None:
            reason = "missing_timestamp" if saw_unstamped else "missing_depth"
            self._publish_unavailable(reason, parent_frame)
            scene = {"status": "unavailable", "reason": reason, "objects": [], "obstacles": []}
            with self._latest_scene_lock:
                self._latest_scene = (now_mono, scene)
            return scene

        seq, depth_stamp_ns, recv_mono, payload, depth_frame_id = depth_entry
        depth_age_ms = int(round(max(0.0, (now_mono - recv_mono) * 1000.0)))
        if depth_age_ms > self._cfg.max_depth_age_ms:
            self._publish_unavailable("depth_stale", parent_frame)
            scene = {
                "status": "unavailable",
                "reason": "depth_stale",
                "depth_age_ms": depth_age_ms,
                "objects": [],
                "obstacles": [],
            }
            with self._latest_scene_lock:
                self._latest_scene = (now_mono, scene)
            return scene

        try:
            depth_m = self._decode_depth_cached(seq, payload)
        except DepthDecodeError:
            self._publish_unavailable("invalid_depth_payload", parent_frame)
            scene = {"status": "unavailable", "reason": "invalid_depth_payload", "objects": [], "obstacles": []}
            with self._latest_scene_lock:
                self._latest_scene = (now_mono, scene)
            return scene

        intrinsics, intr_err = resolve_depth_intrinsics(
            self._depth_cam, depth_m.shape, fallback_rgb_cam=self._vop_cam
        )
        if intr_err is not None or intrinsics is None:
            reason = intr_err or "missing_intrinsics"
            self._publish_unavailable(reason, parent_frame)
            scene = {"status": "unavailable", "reason": reason, "objects": [], "obstacles": []}
            with self._latest_scene_lock:
                self._latest_scene = (now_mono, scene)
            return scene

        depth_vendor = self._depth_cam.get("vendor") if isinstance(self._depth_cam.get("vendor"), dict) else {}
        cam_frame_id = str(depth_vendor.get("frame_id") or depth_frame_id or "").strip().lstrip("/")

        body_from_camera = None
        mount_tag = "camera"
        accuracy_validated: Optional[bool] = None
        if self._cfg.transform_to_base:
            kind = self._mount_spec.get("kind")
            if kind == "mount_topic" and self._mount_buffer is not None:
                mode = self._mount_spec.get("mode", "dynamic")
                body_from_camera, accuracy_validated, mount_err = self._mount_buffer.lookup(
                    depth_stamp_ns, mode=mode, tolerance_ns=self._sync_tolerance_ns
                )
                mount_tag = "mount"
            elif kind == "static_matrix":
                body_from_camera = self._mount_spec["matrix"]
                accuracy_validated = bool(self._mount_spec.get("accuracy_validated", False))
                mount_tag = self._mount_spec.get("tag", "static")
                mount_err = None
            elif kind == "invalid_static":
                mount_err = self._mount_spec.get("reason", "invalid_mount_matrix")
            else:
                mount_err = "missing_mount"

            if mount_err is not None or body_from_camera is None:
                reason = mount_err or "missing_mount"
                self._publish_unavailable(reason, parent_frame)
                scene = {"status": "unavailable", "reason": reason, "objects": [], "obstacles": []}
                with self._latest_scene_lock:
                    self._latest_scene = (now_mono, scene)
                return scene

        # Extract base_link obstacle spheres & clustered AABBs when transforming to base.
        spheres: list[list[float]] = []
        boxes: list[dict] = []
        clear_z_above_m: Optional[float] = None
        if body_from_camera is not None:
            spheres, boxes, clear_z_above_m = extract_obstacles(
                depth_m,
                intrinsics,
                body_from_camera,
                voxel_size_m=self._cfg.voxel_size_m,
                min_depth_m=self._cfg.min_depth_m,
                max_depth_m=self._cfg.max_depth_m,
                workspace_x_m=self._cfg.workspace_x_m,
                workspace_y_m=self._cfg.workspace_y_m,
                workspace_z_m=self._cfg.workspace_z_m,
                stride=self._cfg.stride,
                max_spheres=self._cfg.max_spheres,
                max_boxes=self._cfg.max_boxes,
            )
            obs_payload = {
                "schema": OBSTACLES_SCHEMA,
                "status": "ok",
                "reason": None,
                "frame": "base",
                "parent_frame": parent_frame,
                "mount_accuracy_validated": bool(accuracy_validated),
                "stamp_ns": depth_stamp_ns,
                "voxel_size_m": self._cfg.voxel_size_m,
                "clear_z_above_m": clear_z_above_m,
                "spheres": spheres,
                "boxes": boxes,
            }
            if frame_origin:
                obs_payload["frame_origin"] = frame_origin
            msg = String()
            msg.data = json.dumps(obs_payload, ensure_ascii=False)
            self._pub.publish(msg)
            self._publish_count += 1
            self._last_status = "ok"
        else:
            # Never emit camera-frame points on motus.obstacles/1 (which promises base frame).
            self._publish_unavailable("camera_frame_only", parent_frame)

        # Lift matched VOP detections into 3D (if VOP is wired).
        vop_objects, vop_err = self._match_vop_objects(depth_stamp_ns)
        rgb_w = int(self._vop_cam.get("width") or depth_m.shape[1])
        rgb_h = int(self._vop_cam.get("height") or depth_m.shape[0])
        lifted_objects: list[dict] = []
        if vop_objects is not None:
            for raw_obj in vop_objects:
                obj = dict(raw_obj)
                bbox = obj.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    pose, status = localize_vop_bbox_3d(
                        bbox,
                        (rgb_h, rgb_w),
                        depth_m,
                        intrinsics,
                        body_from_camera,
                        depth_stamp_ns,
                        mount_tag=mount_tag,
                        parent_frame=parent_frame,
                        frame_origin=frame_origin,
                        camera_frame_id=cam_frame_id,
                        mount_accuracy_validated=accuracy_validated,
                        min_depth_m=self._cfg.min_depth_m,
                        max_depth_m=self._cfg.max_depth_m,
                    )
                    if pose is not None:
                        obj.update(pose)
                    else:
                        obj["pose_3d_status"] = status
                else:
                    obj["pose_3d_status"] = "missing_bbox"
                lifted_objects.append(obj)

        scene = {
            "status": "ok",
            "frame": "base" if body_from_camera is not None else "camera",
            "depth_stamp_ms": int(depth_stamp_ns // 1_000_000),
            "clear_z_above_m": clear_z_above_m,
            "objects": lifted_objects,
            "obstacles": boxes,
            "sphere_count": len(spheres),
        }
        if body_from_camera is not None:
            scene["parent_frame"] = parent_frame
            scene["mount_accuracy_validated"] = bool(accuracy_validated)
            if frame_origin:
                scene["frame_origin"] = frame_origin
        elif cam_frame_id:
            scene["camera_frame_id"] = cam_frame_id
        if vop_err is not None:
            scene["vop_status"] = vop_err

        with self._latest_scene_lock:
            self._latest_scene = (recv_mono, scene)
        return scene

    def latest_scene(self) -> Optional[tuple[float, dict]]:
        with self._latest_scene_lock:
            if self._latest_scene is None:
                return None
            mono_ts, scene = self._latest_scene
            return mono_ts, {
                **scene,
                "objects": [dict(o) for o in scene.get("objects") or ()],
                "obstacles": [dict(b) for b in scene.get("obstacles") or ()],
            }

    def _loop(self) -> None:
        period = 1.0 / max(self._cfg.rate_hz, 0.5)
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self.step_once()
            except Exception as exc:
                log.error("[scene_3d] step error: %s", exc, exc_info=True)
            elapsed = time.monotonic() - started
            wait_s = max(0.01, period - elapsed)
            self._stop_event.wait(wait_s)


class Scene3DPlugin:
    PREFIX = PREFIX

    def __init__(self, plugin_cfg: Optional[dict], executor):
        self._executor = executor
        raw_cfg = dict(plugin_cfg or {})
        self._obstacles_topic = str(raw_cfg.get("topic") or DEFAULT_OBSTACLES_TOPIC)
        self._cfg = Scene3DConfig.from_dict(raw_cfg)
        self._lock = threading.RLock()
        self._node: Optional[_Scene3DNode] = None
        self._bound_depth_topic = ""
        self._bound_vop_topic = ""

    def get_tools(self) -> list:
        return TOOLS

    def _retire_node(self) -> None:
        with self._lock:
            node = self._node
            self._node = None
            self._bound_depth_topic = ""
            self._bound_vop_topic = ""
        if node is None:
            return
        node.request_stop()
        node.stop()
        dispose_node(self._executor, node, label="scene_3d")

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)

        if action == "info":
            with self._lock:
                node = self._node
                depth_topic = self._bound_depth_topic
                vop_topic = self._bound_vop_topic
                cfg = self._cfg
            topic_in = []
            if depth_topic:
                topic_in.append({"topic": depth_topic, "format": DEPTH_FORMAT})
            if vop_topic:
                topic_in.append({"topic": vop_topic, "format": "data/json"})
            return {
                "name": "Scene3DPerception",
                "manufacture": "Embodied",
                "state": "running" if node is not None else "idle",
                "topic_in": topic_in,
                "topic_out": [{"topic": self._obstacles_topic, "format": OBSTACLES_FORMAT}],
                "transform_to_base": cfg.transform_to_base,
                "rate_hz": cfg.rate_hz,
                "voxel_size_m": cfg.voxel_size_m,
                "last_status": node._last_status if node is not None else "idle",
                "publish_count": node._publish_count if node is not None else 0,
            }

        if action == "config":
            updates = {
                k: v for k, v in args.items()
                if k not in ("action", "instance_id") and v is not None and v != ""
            }
            with self._lock:
                merged = {
                    "rate_hz": self._cfg.rate_hz,
                    "transform_to_base": self._cfg.transform_to_base,
                    "voxel_size_m": self._cfg.voxel_size_m,
                    "min_depth_m": self._cfg.min_depth_m,
                    "max_depth_m": self._cfg.max_depth_m,
                    "workspace_x_m": list(self._cfg.workspace_x_m),
                    "workspace_y_m": list(self._cfg.workspace_y_m),
                    "workspace_z_m": list(self._cfg.workspace_z_m),
                    "max_spheres": self._cfg.max_spheres,
                    "max_boxes": self._cfg.max_boxes,
                    "max_depth_age_ms": self._cfg.max_depth_age_ms,
                    "stride": self._cfg.stride,
                }
                merged.update(updates)
                new_cfg = Scene3DConfig.from_dict(merged)
                was_running = self._node is not None
                self._cfg = new_cfg
            if was_running:
                self._retire_node()
            return {"status": "configured", "config": updates}

        if action == "start":
            camera_info = args.get("camera_info")
            depth_topic, vop_topic = _split_input_topics(args, camera_info)
            if not depth_topic or not depth_topic.startswith("/"):
                raise ValueError(
                    "scene_3d start requires an absolute image/depth-zlib input topic from canvas wiring"
                )
            if vop_topic and not vop_topic.startswith("/"):
                raise ValueError(
                    f"scene_3d vop topic must be an absolute ROS topic, got {vop_topic!r}"
                )
            self._retire_node()
            depth_cam = _camera_for_topic(camera_info, depth_topic)
            vop_cam = _camera_for_topic(camera_info, vop_topic) if vop_topic else {}
            with self._lock:
                node = _Scene3DNode(
                    depth_topic=depth_topic,
                    vop_topic=vop_topic,
                    obstacles_topic=self._obstacles_topic,
                    depth_cam=depth_cam,
                    vop_cam=vop_cam,
                    cfg=self._cfg,
                )
                self._executor.add_node(node)
                self._node = node
                self._bound_depth_topic = depth_topic
                self._bound_vop_topic = vop_topic
            node.start()
            return {
                "state": "running",
                "depth_input": depth_topic,
                "vop_input": vop_topic or None,
                "output": self._obstacles_topic,
                "transform_to_base": self._cfg.transform_to_base,
            }

        if action == "stop":
            self._retire_node()
            return {"state": "idle"}

        if action == "get_scene":
            return self._get_scene(args)

        return None

    def _get_scene(self, args: dict) -> dict:
        raw_max_age = args.get("max_age_ms")
        if raw_max_age in (None, ""):
            max_age_ms = 2000
        else:
            try:
                max_age_ms = int(raw_max_age)
            except (TypeError, ValueError):
                return {"ok": False, "reason": "bad_input", "detail": f"invalid max_age_ms: {raw_max_age!r}"}
            if max_age_ms <= 0:
                return {"ok": False, "reason": "bad_input", "detail": "max_age_ms must be > 0"}

        with self._lock:
            node = self._node
        if node is None:
            return {
                "ok": False,
                "reason": "not_running",
                "detail": "scene_3d is idle; start the scene_3d card first.",
            }
        snap = node.latest_scene()
        if snap is None:
            return {
                "ok": False,
                "reason": "no_frames_yet",
                "detail": "scene_3d is running but has not processed any depth frame yet.",
            }
        mono_ts, scene = snap
        age_ms = int(round(max(0.0, (time.monotonic() - mono_ts) * 1000.0)))
        if scene.get("status") != "ok":
            return {
                "ok": False,
                "reason": scene.get("reason") or "unavailable",
                "age_ms": age_ms,
                "detail": f"3D scene unavailable: {scene.get('reason')}",
            }
        if age_ms > max_age_ms:
            return {
                "ok": False,
                "reason": "stale",
                "age_ms": age_ms,
                "max_age_ms": max_age_ms,
                "detail": f"Latest depth frame is {age_ms} ms old (exceeds max_age_ms={max_age_ms}).",
            }

        all_objects = scene.get("objects") or []
        filter_name = str(args.get("name") or "").strip().lower()
        if filter_name:
            objects = [o for o in all_objects if str(o.get("name", "")).lower() == filter_name]
        else:
            objects = all_objects

        include_obstacles = args.get("include_obstacles", True)
        if isinstance(include_obstacles, str):
            include_obstacles = include_obstacles.strip().lower() not in ("false", "0", "no")
        else:
            include_obstacles = bool(include_obstacles)

        result = {
            "ok": True,
            "status": "ok",
            "frame": scene.get("frame"),
            "age_ms": age_ms,
            "depth_stamp_ms": scene.get("depth_stamp_ms"),
            "object_count": len(objects),
            "objects": objects,
        }
        for opt_key in ("parent_frame", "frame_origin", "camera_frame_id",
                        "mount_accuracy_validated", "vop_status"):
            if opt_key in scene:
                result[opt_key] = scene[opt_key]
        if include_obstacles:
            obstacles = scene.get("obstacles") or []
            result["obstacle_count"] = len(obstacles)
            result["obstacles"] = obstacles
            result["clear_z_above_m"] = scene.get("clear_z_above_m")
        if filter_name:
            result["filter_name"] = filter_name
            if not objects:
                result["all_visible_names"] = sorted(
                    {str(o.get("name", "")) for o in all_objects if o.get("name")}
                )
        return result
