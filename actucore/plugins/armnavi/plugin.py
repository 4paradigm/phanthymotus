"""通用 3D 视觉操作与闭环跟随卡片（armnavi）：VOP/深度/外参 → 3D 场景几何 + 3 个正交操作原语 → control/eef。

设计原则：
- 不按任务枚举（抓杯子/抱箱子/按按钮），只提供 3 个正交几何原语 + 1 个 3D 场景感知查询：
  1. `perceive_scene`：返回可见物体 3D 包围盒（center/size/yaw/faces_m）、桌面高度与末端能力名片（eef_profile）；
  2. `align_to_surface`：单臂或双臂同步，基于物体接触面与 eef_profile 自动规划预备位与接触位；
  3. `move_constrained`：单臂或双臂同步，支持姿态锁定（keep_orientation）与双臂刚体联动（keep_relative）；
  4. `follow_target`：非阻塞 50 Hz 闭环视觉跟随，直接输出带 arm 与真实曝光 obs_stamp_ms 的 control/eef 给 ik.StreamTracker；
  5. `stop_motion`：平滑停止当前跟随或输出，不触发全机急停（interrupt 仅保留在 x-hooks）。
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
import zlib

import numpy as np

from .planner import (
    compute_constrained_motion,
    compute_follow_target,
    compute_surface_alignment,
)
from .profile import ArmEefProfile, parse_eef_profile, resolve_arm_profile
from .scene import (
    CameraExtrinsic,
    Object3D,
    deproject_bbox_3d,
    estimate_table_z_m,
    parse_extrinsic,
)

log = logging.getLogger(__name__)

DEFAULT_EEF_TOPIC = "/actucore/armnavi/eef_cmd"
DEFAULT_RATE_HZ = 30.0
DEFAULT_TTL_MS = 200
DEFAULT_OBS_TIMEOUT_S = 1.5


def _sensor_qos():
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        durability=DurabilityPolicy.VOLATILE,
    )


def _collect_topics(args: dict) -> tuple[list[str], str]:
    raw: list[str] = []
    single = args.get("input_topic")
    if isinstance(single, str) and single.strip():
        raw.append(single.strip())
    multi = args.get("input_topics")
    if isinstance(multi, (list, tuple)):
        for item in multi:
            if isinstance(item, str) and item.strip():
                raw.append(item.strip())
    elif isinstance(multi, dict):
        for item in multi.values():
            if isinstance(item, str) and item.strip():
                raw.append(item.strip())
    topics: list[str] = []
    seen: set[str] = set()
    for t in raw:
        if not t.startswith("/"):
            return [], f"输入话题必须为绝对路径（以 '/' 开头），收到 {t!r}"
        if t not in seen:
            seen.add(t)
            topics.append(t)
    return topics, ""


class ArmNaviPlugin:
    PREFIX = "armnavi"

    def __init__(self, plugin_cfg: dict, executor, namespace: str = ""):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._namespace = (namespace or "").strip("/")
        self._eef_topic = str(self._cfg.get("eef_topic") or DEFAULT_EEF_TOPIC)
        self._rate_hz = float(self._cfg.get("rate_hz") or DEFAULT_RATE_HZ)
        self._ttl_ms = int(self._cfg.get("ttl_ms") or DEFAULT_TTL_MS)
        self._obs_timeout_s = float(self._cfg.get("obs_timeout_s") or DEFAULT_OBS_TIMEOUT_S)

        self._lock = threading.RLock()
        self._obs_lock = threading.RLock()

        self._running = False
        self._node = None
        self._publisher = None
        self._timer = None
        self._subscriptions: list = []

        # 末端能力名片（来自启动参数 eef_profile 或配置）
        self._profiles: dict[str, ArmEefProfile] = parse_eef_profile(self._cfg.get("eef_profile"))

        # 实时观测缓存
        self._camera_K: list[float] | None = None
        self._extrinsic: CameraExtrinsic | None = parse_extrinsic(self._cfg.get("extrinsics"))
        self._extrinsic_recv_mono = time.monotonic() if self._extrinsic is not None else 0.0
        self._depth_m: np.ndarray | None = None
        self._depth_width = 640
        self._depth_height = 480
        self._depth_ms = 0
        self._depth_recv_mono = 0.0
        self._detections: list[dict] = []
        self._det_ms = 0
        self._det_recv_mono = 0.0
        self._eef_poses: dict[str, list[float]] = {}
        self._table_z_m: float | None = None

        # 活跃视觉跟随状态：{arm_name: {label, object_id, standoff_m, offset_xyz, deadband_m, last_pose}}
        self._follow_tasks: dict[str, dict] = {}
        self._seq = 0
        self._published = 0
        self._last_error = ""

    def get_tools(self) -> list[dict]:
        return [{
            "name": self.PREFIX,
            "type": "processor",
            "multiInstance": False,
            "description": (
                "通用 3D 视觉场景感知与机械臂操作编排卡片（与机型/手型解耦，输出 control/eef 接 ik 卡片）："
                "perceive_scene 返回物体 3D 包围盒/接触面/桌面高度与末端能力名片（eef_profile）；"
                "align_to_surface 支持单臂或双臂相对物体指定面预备与贴近；"
                "move_constrained 支持单臂保持姿态或双臂刚体联动搬运；"
                "follow_target 支持非阻塞 50 Hz 闭环视觉跟随（调 stop_motion 平滑停止）。"
            ),
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "start", "stop", "info",
                            "perceive_scene", "align_to_surface", "move_constrained",
                            "follow_target", "stop_motion", "interrupt",
                        ],
                    },
                    "arm": {"type": "string", "description": "单臂模式臂名（如 arm_l / arm_r / left / right；缺省默认臂）"},
                    "arms": {
                        "type": "object",
                        "description": "多臂同步目标字典（如 {\"arm_l\": {\"object_id\": \"obj_0\", \"surface\": \"left\"}, \"arm_r\": {\"object_id\": \"obj_0\", \"surface\": \"right\"}}）",
                    },
                    "object_id": {"type": "string", "description": "目标物体 ID（来自 perceive_scene）"},
                    "label": {"type": "string", "description": "目标物体类别名（如 cup / box，未指定 object_id 时按最高置信度匹配）"},
                    "surface": {
                        "type": "string",
                        "enum": ["left", "right", "front", "back", "top"],
                        "description": "物体接触面：left/right（双臂抱箱或侧抓）、front（正前方按压/侧抓）、top（垂直上抓）",
                    },
                    "standoff_m": {"type": "number", "description": "预备/跟随保持距离（米，默认 align=0.08 / follow=0.20）"},
                    "margin_m": {"type": "number", "description": "贴近接触面时的额外法向余量（米，负值表示微压夹紧，默认 0.0）"},
                    "delta_xyz": {"type": "array", "items": {"type": "number"}, "description": "约束搬运相对位移 [dx, dy, dz]（米）"},
                    "target_xyz": {"type": "array", "items": {"type": "number"}, "description": "约束搬运目标位置 [x, y, z]（米）"},
                    "offset_xyz": {"type": "array", "items": {"type": "number"}, "description": "视觉跟随相对物体中心的固定偏移 [dx, dy, dz]（米）"},
                    "deadband_m": {"type": "number", "description": "视觉跟随防抖死区（米，默认 0.015）"},
                    "keep_orientation": {"type": "boolean", "description": "是否锁定末端姿态（默认 true）"},
                    "keep_relative": {"type": "boolean", "description": "多臂搬运时是否锁定双臂相对间距与姿态同步平移（默认 true）"},
                    "use_orientation": {"type": "boolean", "description": "align_to_surface 是否同时输出掌心对准四元数（默认 true）"},
                    "input_topic": {"type": "string"},
                    "input_topics": {"type": "array", "items": {"type": "string"}},
                    "eef_profile": {"type": "object"},
                },
                "x-action-params": {
                    "perceive_scene": {
                        "params": [],
                        "description": "查询当前可见物体的 3D 中心、尺寸、朝向、5 个接触面（faces_m）、桌面高度与末端能力名片（只读，不动真机）",
                    },
                    "align_to_surface": {
                        "params": ["arm", "arms", "object_id", "label", "surface", "standoff_m", "margin_m", "use_orientation"],
                        "description": "根据物体指定接触面与 eef_profile 计算单臂或双臂预备位（pre_pose）与接触位（contact_pose）",
                    },
                    "move_constrained": {
                        "params": ["arm", "arms", "delta_xyz", "target_xyz", "keep_orientation", "keep_relative"],
                        "description": "计算带姿态锁定或双臂刚体相对位姿约束的搬运目标（如端水杯平移、双臂抱箱同步抬升）",
                    },
                    "follow_target": {
                        "params": ["arm", "object_id", "label", "standoff_m", "offset_xyz", "deadband_m"],
                        "description": "启动非阻塞 50 Hz 闭环视觉跟随（输出 control/eef 驱动 ik.StreamTracker，用户喊停时调 stop_motion）",
                    },
                    "stop_motion": {
                        "params": ["arm"],
                        "description": "平滑停止视觉跟随并保持当前姿态（不触发全机急停）",
                    },
                },
                "x-hooks": {
                    "on_interrupt_all": {"action": "interrupt"},
                    "on_interrupt_motion": {"action": "interrupt"},
                },
                "x-is-dangerous": True,
                "x-resource": ["arm"],
            },
            "configSchema": {
                "type": "object",
                "properties": {
                    "rate_hz": {"type": "number", "default": DEFAULT_RATE_HZ, "scope": "instance"},
                    "obs_timeout_s": {"type": "number", "default": DEFAULT_OBS_TIMEOUT_S, "scope": "instance"},
                },
                "required": [],
            },
            "topic_in": [
                {
                    "format": "data/json",
                    "desc": "VOP 目标检测结果（接 vop 的 data/json）；也可接 ik 的末端位姿摘要（/actucore/ik/eef_pose）",
                },
                {
                    "format": "image/depth-zlib",
                    "desc": "与 RGB 对齐的深度图（接 camera_depth 的 image/depth-zlib，zlib 压缩 uint16 mm）；相机内参 K 与动态 body_mount 外参话题通过 camera_info 隐式自动发现，无需单独连接 state/extrinsic",
                },
            ],
            "topic_out": [
                {
                    "topic": self._eef_topic,
                    "format": "control/eef",
                    "desc": "motus.control/1 eef_pose 实时末端位姿控制流（直连 ik 卡片）",
                },
            ],
        }]

    def dispatch(self, name: str, args: dict):
        if name != self.PREFIX:
            return None
        args = args or {}
        action = args.get("action")
        if action == "start":
            return self._start(args)
        if action == "stop":
            return self._stop()
        if action == "info":
            return self._info()
        if action == "perceive_scene":
            return self._perceive_scene()
        if action == "align_to_surface":
            return self._align_to_surface(args)
        if action == "move_constrained":
            return self._move_constrained(args)
        if action == "follow_target":
            return self._follow_target(args)
        if action == "stop_motion":
            return self._stop_motion(args)
        if action == "interrupt":
            return self._stop_motion(args)
        return self._error(f"未知动作：{action!r}")

    def _adopt_camera_info(self, camera_info) -> str | None:
        """从 agent-core 注入的 motus.camera/1 声明（{topic: dict} / list / 单条 dict）中提取 K、分辨率、静态外参与动态 body_mount 话题。"""
        if not camera_info:
            return None
        if isinstance(camera_info, list):
            entries = camera_info
        elif isinstance(camera_info, dict):
            if any(k in camera_info for k in ("schema", "K", "vendor")):
                entries = [camera_info]
            else:
                entries = list(camera_info.values())
        else:
            return None
        mount_topic: str | None = None
        now_mono = time.monotonic()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            fmt = str(entry.get("format") or "")
            w = entry.get("width")
            h = entry.get("height")
            if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
                if fmt == "image/depth-zlib" or "depth" in str(entry.get("topic") or ""):
                    with self._obs_lock:
                        self._depth_width = w
                        self._depth_height = h
            K = entry.get("K")
            if isinstance(K, list) and len(K) == 9:
                with self._obs_lock:
                    if self._camera_K is None or fmt == "image/depth-zlib":
                        self._camera_K = [float(v) for v in K]
            vendor = entry.get("vendor") if isinstance(entry.get("vendor"), dict) else {}
            static_ext = parse_extrinsic(vendor.get("extrinsics") or entry.get("extrinsics"))
            if static_ext is not None:
                with self._obs_lock:
                    if self._extrinsic is None:
                        self._extrinsic = static_ext
                        self._extrinsic_recv_mono = now_mono
            body_mount = vendor.get("body_mount") if isinstance(vendor.get("body_mount"), dict) else None
            if body_mount:
                t = body_mount.get("topic")
                if isinstance(t, str) and t.startswith("/") and mount_topic is None:
                    mount_topic = t
        return mount_topic

    @staticmethod
    def _depth_topic_set(topics: list[str], input_bindings) -> set[str]:
        """根据 input_bindings（list[dict] 或 dict）识别需要用 CompressedImage 订阅的 depth-zlib 话题。"""
        depth_topics: set[str] = set()
        if isinstance(input_bindings, list):
            for item in input_bindings:
                if isinstance(item, dict) and item.get("format") == "image/depth-zlib":
                    t = str(item.get("topic") or "").strip()
                    if t:
                        depth_topics.add(t)
        elif isinstance(input_bindings, dict):
            for k, v in input_bindings.items():
                if isinstance(v, dict):
                    if v.get("format") == "image/depth-zlib":
                        t = str(v.get("topic") or k).strip()
                        if t.startswith("/"):
                            depth_topics.add(t)
                elif isinstance(v, str) and v == "image/depth-zlib" and str(k).startswith("/"):
                    depth_topics.add(str(k))
                elif isinstance(v, str) and k in ("depth", "depth_map", "image/depth-zlib") and v.startswith("/"):
                    depth_topics.add(v)
        for t in topics:
            if t not in depth_topics and "depth" in t.lower():
                depth_topics.add(t)
        return depth_topics

    def _start(self, args: dict) -> dict:
        topics, topic_err = _collect_topics(args)
        if topic_err:
            return self._error(topic_err)
        if isinstance(args.get("eef_profile"), dict):
            self._profiles = parse_eef_profile(args["eef_profile"])
        self._stop()
        mount_topic = self._adopt_camera_info(args.get("camera_info"))
        if mount_topic and mount_topic not in topics:
            topics = list(topics) + [mount_topic]
        depth_topics = self._depth_topic_set(topics, args.get("input_bindings"))
        if self._executor is not None:
            from rclpy.node import Node
            from sensor_msgs.msg import CompressedImage
            from std_msgs.msg import String

            node = Node("actucore_armnavi")
            pub = node.create_publisher(String, self._eef_topic, _sensor_qos())
            subs = []
            for t in topics:
                if t in depth_topics:
                    subs.append(node.create_subscription(CompressedImage, t, self._on_depth_compressed, _sensor_qos()))
                else:
                    subs.append(node.create_subscription(String, t, self._on_message, _sensor_qos()))
            timer = node.create_timer(1.0 / max(1.0, self._rate_hz), self._tick)
            self._executor.add_node(node)
            with self._lock:
                self._node = node
                self._publisher = pub
                self._subscriptions = subs
                self._timer = timer
        with self._lock:
            self._running = True
            self._last_error = ""
        return self._info()

    def _stop(self) -> dict:
        with self._lock:
            node = self._node
            timer = self._timer
            self._node = None
            self._publisher = None
            self._timer = None
            self._subscriptions = []
            self._running = False
            self._follow_tasks.clear()
        if timer is not None:
            try:
                timer.cancel()
            except Exception:          # noqa: BLE001
                pass
        if node is not None:
            if self._executor is not None:
                try:
                    self._executor.remove_node(node)
                except Exception:      # noqa: BLE001
                    pass
            try:
                node.destroy_node()
            except Exception:          # noqa: BLE001
                pass
        return {"state": "idle"}

    def stop(self):
        self._stop()

    def _info(self) -> dict:
        with self._lock:
            running = self._running
            following = list(self._follow_tasks)
            published = self._published
            err = self._last_error
        with self._obs_lock:
            ext = self._extrinsic
            has_depth = self._depth_m is not None
            has_K = self._camera_K is not None
            table_z = self._table_z_m
        return {
            "state": "running" if running else "idle",
            "eef_topic": self._eef_topic,
            "rate_hz": self._rate_hz,
            "following_arms": following,
            "published": published,
            "has_camera_K": has_K,
            "has_depth": has_depth,
            "has_extrinsic": ext is not None,
            "extrinsic_validated": bool(ext.accuracy_validated) if ext is not None else False,
            "table_z_m": table_z,
            "eef_profile": {k: v.to_dict() for k, v in self._profiles.items()},
            "error": err,
        }

    def _on_depth_compressed(self, message) -> None:
        """解码 sensor_msgs/CompressedImage（image/depth-zlib：zlib 压缩 uint16 毫米深度图）。"""
        data = bytes(getattr(message, "data", b"") or b"")
        if not data:
            return
        try:
            raw = zlib.decompress(data)
            with self._obs_lock:
                w, h = self._depth_width, self._depth_height
            if len(raw) != w * h * 2:
                return
            arr = np.frombuffer(raw, dtype=np.uint16).reshape((h, w)).astype(np.float32) * 0.001
        except Exception:              # noqa: BLE001
            return
        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        sec = getattr(stamp, "sec", 0)
        nsec = getattr(stamp, "nanosec", 0)
        if isinstance(sec, int) and isinstance(nsec, int) and (sec > 0 or nsec > 0):
            stamp_ms = sec * 1000 + nsec // 1_000_000
        else:
            stamp_ms = int(time.time() * 1000)
        with self._obs_lock:
            self._depth_m = arr
            self._depth_ms = stamp_ms
            self._depth_recv_mono = time.monotonic()

    def _on_message(self, message) -> None:
        """统一分派 JSON 话题：外参、相机内参、检测框、深度图与 ik 末端位姿。"""
        try:
            payload = json.loads(message.data)
        except Exception:              # noqa: BLE001
            return
        if not isinstance(payload, dict):
            return
        now_mono = time.monotonic()

        # 1. 动态外参（motus.camera_mount/1）
        if payload.get("schema") == "motus.camera_mount/1" or (
            "translation_m" in payload and "rotation_quat_xyzw" in payload
        ):
            ext = parse_extrinsic(payload)
            with self._obs_lock:
                self._extrinsic = ext
                self._extrinsic_recv_mono = now_mono if ext is not None else 0.0
            return

        # 2. 相机内参（sensor/camera_info）
        if isinstance(payload.get("K"), list) and len(payload["K"]) == 9:
            with self._obs_lock:
                self._camera_K = [float(v) for v in payload["K"]]
                vendor = payload.get("vendor") if isinstance(payload.get("vendor"), dict) else {}
                static_ext = parse_extrinsic(vendor.get("extrinsics") or payload.get("extrinsics"))
                if static_ext is not None and self._extrinsic is None:
                    self._extrinsic = static_ext
                    self._extrinsic_recv_mono = now_mono
            return

        # 3. 深度图（base64 uint16 mm 或 float32 m）
        if "depth_b64" in payload and payload.get("width") and payload.get("height"):
            try:
                raw = base64.b64decode(payload["depth_b64"])
                w, h = int(payload["width"]), int(payload["height"])
                unit = str(payload.get("unit") or "mm").lower()
                if unit == "mm":
                    arr = np.frombuffer(raw, dtype=np.uint16).reshape((h, w)).astype(np.float32) * 0.001
                else:
                    arr = np.frombuffer(raw, dtype=np.float32).reshape((h, w))
                stamp_ms = int(payload.get("stamp_ms") or payload.get("obs_stamp_ms") or 0)
            except Exception:          # noqa: BLE001
                return
            with self._obs_lock:
                self._depth_m = arr
                self._depth_ms = stamp_ms
                self._depth_recv_mono = now_mono
            return

        # 4. 2D 检测框（vision/detection）
        boxes = payload.get("boxes") or payload.get("detections") or payload.get("objects")
        if isinstance(boxes, list):
            stamp_ms = int(payload.get("stamp_ms") or payload.get("timestamp_ms") or 0)
            with self._obs_lock:
                self._detections = [b for b in boxes if isinstance(b, dict)]
                self._det_ms = stamp_ms
                self._det_recv_mono = now_mono
            return

        # 5. ik 末端位姿摘要（/actucore/ik/eef_pose）
        if isinstance(payload.get("pose"), list) and len(payload["pose"]) >= 7:
            arm_name = str(payload.get("arm") or "default")
            with self._obs_lock:
                self._eef_poses[arm_name] = [float(v) for v in payload["pose"][:7]]
                if isinstance(payload.get("arms"), dict):
                    for aname, ainfo in payload["arms"].items():
                        if isinstance(ainfo, dict) and isinstance(ainfo.get("pose"), list) and len(ainfo["pose"]) >= 7:
                            self._eef_poses[str(aname)] = [float(v) for v in ainfo["pose"][:7]]

    def _compute_scene_objects(
        self,
        *,
        compute_table: bool = True,
        target_labels: set[str] | None = None,
    ) -> tuple[list[Object3D], float | None, str]:
        now_mono = time.monotonic()
        with self._obs_lock:
            K = list(self._camera_K) if self._camera_K is not None else None
            ext = self._extrinsic
            ext_mono = self._extrinsic_recv_mono
            depth = self._depth_m
            depth_ms = self._depth_ms
            depth_mono = self._depth_recv_mono
            dets = list(self._detections)
            det_ms = self._det_ms
            det_mono = self._det_recv_mono
            cached_table_z = self._table_z_m

        if K is None:
            return [], None, "尚未收到相机内参 K（sensor/camera_info）"
        if ext is None or (ext_mono > 0 and (now_mono - ext_mono) > self._obs_timeout_s * 3.0):
            return [], None, "缺少有效 3D 手眼外参（state/extrinsic 或 camera_info.extrinsics），fail-closed 拒绝 3D 估计"
        if depth is None or (depth_mono > 0 and (now_mono - depth_mono) > self._obs_timeout_s):
            return [], None, "缺少新鲜对齐深度图（sensor/depth）"

        if compute_table or cached_table_z is None:
            table_z = estimate_table_z_m(depth, K, ext)
            with self._obs_lock:
                self._table_z_m = table_z
        else:
            table_z = cached_table_z

        if not dets or (det_mono > 0 and (now_mono - det_mono) > self._obs_timeout_s):
            return [], table_z, ""

        obs_stamp = min(t for t in (det_ms, depth_ms) if t > 0) if (det_ms > 0 or depth_ms > 0) else 0
        objs: list[Object3D] = []
        for idx, det in enumerate(dets):
            bbox = det.get("bbox") or det.get("box") or det.get("xyxy")
            if bbox is None:
                continue
            oid = str(det.get("id") or det.get("object_id") or f"obj_{idx}")
            label = str(det.get("label") or det.get("class") or det.get("name") or "object")
            if target_labels:
                low_label = label.lower()
                if not any(t in low_label for t in target_labels):
                    continue
            score = float(det.get("score") or det.get("confidence") or 1.0)
            obj = deproject_bbox_3d(oid, label, score, bbox, depth, K, ext, stamp_ms=obs_stamp)
            if obj is not None:
                objs.append(obj)
        return objs, table_z, ""

    @staticmethod
    def _match_object(objs: list[Object3D], object_id: str = "", label: str = "") -> Object3D | None:
        if object_id:
            for o in objs:
                if o.object_id == object_id:
                    return o
            return None
        if label:
            low = label.strip().lower()
            hits = [o for o in objs if low in o.label.lower()]
            if hits:
                return max(hits, key=lambda o: o.score)
            return None
        return max(objs, key=lambda o: o.score) if objs else None

    def _perceive_scene(self) -> dict:
        objs, table_z, err = self._compute_scene_objects()
        if err:
            return self._error(err)
        with self._obs_lock:
            ext = self._extrinsic
        return {
            "ok": True,
            "frame": ext.parent_frame if ext is not None else "base_link",
            "objects": [o.to_dict() for o in objs],
            "table_z_m": table_z,
            "extrinsic_validated": bool(ext.accuracy_validated) if ext is not None else False,
            "eef_profile": {k: v.to_dict() for k, v in self._profiles.items()},
        }

    def _align_to_surface(self, args: dict) -> dict:
        objs, table_z, err = self._compute_scene_objects()
        if err:
            return self._error(err)
        standoff = float(args.get("standoff_m", 0.08))
        margin = float(args.get("margin_m", 0.0))
        use_ori = bool(args.get("use_orientation", True))

        if isinstance(args.get("arms"), dict) and args["arms"]:
            plans = {}
            for arm_name, spec in args["arms"].items():
                if not isinstance(spec, dict):
                    return self._error(f"arms[{arm_name!r}] 必须为字典")
                obj = self._match_object(objs, str(spec.get("object_id") or ""), str(spec.get("label") or ""))
                if obj is None:
                    return self._error(f"arms[{arm_name!r}] 未找到目标物体")
                prof = resolve_arm_profile(self._profiles, str(arm_name))
                try:
                    plans[str(arm_name)] = compute_surface_alignment(
                        obj,
                        str(spec.get("surface") or "front"),
                        prof,
                        standoff_m=float(spec.get("standoff_m", standoff)),
                        margin_m=float(spec.get("margin_m", margin)),
                        table_z_m=table_z,
                        use_orientation=bool(spec.get("use_orientation", use_ori)),
                    )
                except ValueError as exc:
                    return self._error(str(exc))
            return {"ok": True, "arms": plans, "table_z_m": table_z}

        arm_name = str(args.get("arm") or "default")
        obj = self._match_object(objs, str(args.get("object_id") or ""), str(args.get("label") or ""))
        if obj is None:
            return self._error("视野中未找到匹配的目标物体")
        prof = resolve_arm_profile(self._profiles, arm_name)
        try:
            plan = compute_surface_alignment(
                obj,
                str(args.get("surface") or "front"),
                prof,
                standoff_m=standoff,
                margin_m=margin,
                table_z_m=table_z,
                use_orientation=use_ori,
            )
        except ValueError as exc:
            return self._error(str(exc))
        return {"ok": True, "arm": arm_name, "object_id": obj.object_id, **plan, "table_z_m": table_z}

    def _move_constrained(self, args: dict) -> dict:
        with self._obs_lock:
            poses_snap = dict(self._eef_poses)
            table_z = self._table_z_m
        if isinstance(args.get("arms"), dict) and args["arms"]:
            selected = {}
            for arm_name, spec in args["arms"].items():
                if isinstance(spec, list) and len(spec) >= 3:
                    selected[str(arm_name)] = [float(v) for v in spec]
                elif str(arm_name) in poses_snap:
                    selected[str(arm_name)] = poses_snap[str(arm_name)]
                else:
                    return self._error(f"缺少 {arm_name!r} 的当前末端位姿")
        else:
            arm_name = str(args.get("arm") or "default")
            cur = poses_snap.get(arm_name) or (next(iter(poses_snap.values())) if poses_snap else None)
            if cur is None:
                return self._error("尚未收到当前末端位姿（请连接 ik 的 /actucore/ik/eef_pose）")
            selected = {arm_name: cur}
        try:
            targets = compute_constrained_motion(
                selected,
                delta_xyz=args.get("delta_xyz"),
                target_xyz=args.get("target_xyz"),
                keep_orientation=bool(args.get("keep_orientation", True)),
                keep_relative=bool(args.get("keep_relative", True)),
                table_z_m=table_z,
            )
        except ValueError as exc:
            return self._error(str(exc))
        return {"ok": True, "targets": targets, "table_z_m": table_z}

    def _follow_target(self, args: dict) -> dict:
        if not self._running:
            return self._error("armnavi 卡片尚未启动")
        objs, _, err = self._compute_scene_objects()
        if err:
            return self._error(err)
        obj = self._match_object(objs, str(args.get("object_id") or ""), str(args.get("label") or ""))
        if obj is None:
            return self._error("当前视野未检测到匹配目标，无法启动视觉跟随")
        arm_name = str(args.get("arm") or "default")
        task = {
            "object_id": str(args.get("object_id") or ""),
            "label": str(args.get("label") or obj.label),
            "standoff_m": float(args.get("standoff_m", 0.20)),
            "offset_xyz": args.get("offset_xyz"),
            "deadband_m": float(args.get("deadband_m", 0.015)),
            "last_pose": None,
        }
        with self._lock:
            self._follow_tasks[arm_name] = task
        return {
            "ok": True,
            "status": "following",
            "arm": arm_name,
            "target": obj.label,
            "object_id": obj.object_id,
        }

    def _stop_motion(self, args: dict) -> dict:
        arm_name = str((args or {}).get("arm") or "").strip()
        with self._lock:
            if arm_name:
                self._follow_tasks.pop(arm_name, None)
            else:
                self._follow_tasks.clear()
        return {"ok": True, "stopped": True, **({"arm": arm_name} if arm_name else {})}

    def next_eef_commands(self) -> list[dict]:
        """为所有活跃视觉跟随臂产出下一拍 motus.control/1 eef_pose 指令；目标丢失/过期 fail-closed 返回空。"""
        with self._lock:
            if not self._running or not self._follow_tasks:
                return []
            tasks_snap = {k: dict(v) for k, v in self._follow_tasks.items()}
        # 30 Hz 跟随热路径：仅反投影当前跟踪的目标类别并复用缓存桌面高度，避免阻塞 ROS 2 执行器导致观测过期
        labels = {
            str(t.get("label") or "").strip().lower()
            for t in tasks_snap.values()
            if not str(t.get("object_id") or "").strip() and str(t.get("label") or "").strip()
        }
        objs, table_z, err = self._compute_scene_objects(
            compute_table=False,
            target_labels=labels or None,
        )
        if err or not objs:
            return []
        with self._obs_lock:
            eef_snap = dict(self._eef_poses)

        out: list[dict] = []
        now_ms = int(time.time() * 1000)
        for arm_name, task in tasks_snap.items():
            obj = self._match_object(objs, task["object_id"], task["label"])
            if obj is None or obj.stamp_ms <= 0:
                continue
            # 过滤即将超过下游 max_obs_age_ms (1000ms) 的陈旧检测帧，避免触发 arm_servo 连续丢帧与看门狗中断
            if (now_ms - obj.stamp_ms) > 900:
                continue
            goal_pose = compute_follow_target(
                obj,
                standoff_m=task["standoff_m"],
                offset_xyz=task["offset_xyz"],
                current_eef_pose=eef_snap.get(arm_name),
                last_cmd_pose=task["last_pose"],
                deadband_m=task["deadband_m"],
                table_z_m=table_z,
            )
            with self._lock:
                if arm_name in self._follow_tasks:
                    self._follow_tasks[arm_name]["last_pose"] = goal_pose
                self._seq += 1
                seq = self._seq
                self._published += 1
            msg = {
                "schema": "motus.control/1",
                "mode": "eef_pose",
                "source": "actucore:armnavi",
                "seq": seq,
                "stamp_ms": now_ms,
                "obs_stamp_ms": obj.stamp_ms,
                "ttl_ms": self._ttl_ms,
                "values": goal_pose,
            }
            if arm_name and arm_name != "default":
                msg["arm"] = arm_name
            out.append(msg)
        return out

    def _tick(self) -> None:
        cmds = self.next_eef_commands()
        if not cmds or self._publisher is None:
            return
        from std_msgs.msg import String

        for cmd in cmds:
            msg = String()
            msg.data = json.dumps(cmd, ensure_ascii=False)
            self._publisher.publish(msg)

    def _error(self, message: str) -> dict:
        with self._lock:
            self._last_error = message
        return {"ok": False, "error": message}
