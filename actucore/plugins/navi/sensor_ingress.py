"""ROS 2 topic role binding, async depth decoding, LiDAR/mount pairing, and freshness snapshots."""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time

from . import camera as camera_mod
from . import depth as depth_mod
from . import lidar as lidar_mod
from . import odom as odom_mod
from . import policy as policy_mod
from . import reactive as reactive_mod

log = logging.getLogger(__name__)

REACTIVE_DEPTH_MAX_TRANSPORT_MS = 1200
_DEPTH_PAIR_HISTORY = 8
_DEPTH_TYPE_WAIT_S = 5.0


def _new_callback_group(node):
    """Allocate an isolated ROS2 callback group on real rclpy nodes."""
    if not hasattr(node, "default_callback_group"):
        return None
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    return MutuallyExclusiveCallbackGroup()


def _cb_kwargs(group):
    return {"callback_group": group} if group is not None else {}


def _sensor_qos(depth=2):
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                           ReliabilityPolicy)

    return QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                      history=HistoryPolicy.KEEP_LAST,
                      depth=depth,
                      durability=DurabilityPolicy.VOLATILE)


class SensorIngressMixin:
    """ROS input binding, async depth decode worker, and observation snapshots for NaviPlugin."""

    _ROLE_SUFFIXES = (
        ("/visual_depth_summary", "depth_summary"),
        ("/visual_depth", "depth_map"),

        # Hardware drivers may publish metric depth directly. Support both
        # normal camera/depth paths and namespaced head cameras.
        ("/camera/head/depth", "depth_map"),
        ("/camera/depth", "depth_map"),
        ("/depth", "depth_map"),

        ("/pointcloud_slam/navigation_map", "navigation_map"),
        ("/pointcloud_slam/map_pose", "map_pose"),
        ("/objects", "objects"),
        ("/state/odom", "odom"),
        ("/state/laser_scan/points", "lidar"),
        ("/laser_scan/points", "lidar"),
    )

    @staticmethod
    def _declared_format(bindings, topic: str) -> str:
        """Return the explicit format for one bound topic, if one was sent.

        Agent Core may carry bindings as a topic-keyed mapping or as entries
        containing ``topic``, ``format`` and ``port_index``.  Port index is not
        used to infer a type: the resolved topic is the stable identity once
        the canvas is started.  Accepting both shapes keeps this reader
        compatible with existing callers while avoiding a positional guess.
        """
        if isinstance(bindings, dict):
            entry = bindings.get(topic)
            if isinstance(entry, str):
                return entry
            if isinstance(entry, dict):
                return str(entry.get("format") or "")
            entries = bindings.get("bindings") or bindings.get("inputs") or ()
        else:
            entries = bindings or ()
        for entry in entries:
            if isinstance(entry, dict) and entry.get("topic") == topic:
                return str(entry.get("format") or "")
        return ""

    def _cancel_pending_depth_bind(self, node=None):
        timer, self._depth_bind_timer = self._depth_bind_timer, None
        self._depth_bind_deadline = 0.0
        self._depth_bind_topic = ""
        if timer is not None and node is not None:
            try:
                node.destroy_timer(timer)
            except Exception:                                 # noqa: BLE001
                pass

    def _bind_inputs(self, node, topics, declarations=None, input_bindings=None, scan_info=None):
        """把连上来的话题分派到角色。

        **上游此刻有没有在发布，不参与这个判断。** 这一条是真机上换来的：
        perception 的卡片启动时会先回一个 `loading`（TensorRT engine 在后台加
        载），agent-core 明确支持这种返回并会轮询到 `settled`，但在那之前 ROS
        图上是空的。早先这里靠查图里的消息类型定角色，于是 visual_depth 还在
        加载时，它的话题被判成「无发布者、认不出」，navi 启动失败，整个项目按
        严格模式回滚 —— 而日志的下一行正是 `visual_depth settled: running`。
        连线完全正确，报错却说没连上。

        所以角色按**话题名**判定：后缀由 perception 自己的 `output_topic_for` /
        `output_topics_for` 决定，是个确定的契约，不依赖时序。消息类型只在名字
        认不出来时作为兜底 —— 那时图里有没有发布者才真的有参考价值。

        还没有数据不是错误：`observation()` 的过期检查已经覆盖它，而那条路径的
        结论是「什么都不发，让下游 watchdog 停住底盘」，正是此时该做的事。
        """
        bound = {"objects": "", "depth_map": "", "depth_summary": "", "odom": "",
                 "image": "", "navigation_map": "", "map_pose": "", "lidar": ""}
        unknown = []

        for topic in topics:
            fmt = (self._declared_format(input_bindings, topic)
                   or self._declared_format(declarations, topic))
            role = {"data/navigation-map": "navigation_map", "state/map-pose": "map_pose",
                    "image/depth-zlib": "depth_map"}.get(fmt) or self._role_of(topic)
            if not role:
                # Older canvases only send topic names. VOP's /objects
                # output names its camera even before DDS discovers it.
                if fmt == "image/jpeg" or (
                        not fmt and topic + "/objects" in topics):
                    role = "image"
                elif fmt == "sensor/pointcloud":
                    t_low = topic.lower()
                    if ((isinstance(scan_info, dict) and topic in scan_info)
                            or ("camera" not in t_low and any(k in t_low for k in ("laser", "lidar", "scan")))):
                        role = "lidar"
            if not role:
                role, hint = self._role_from_graph(node, topic)
                if not role:
                    unknown.append(hint)
                    continue
            # First topic of a role wins. Two depth maps wired to one card is
            # a slip on the canvas, and silently switching to whichever came
            # last only makes "why is the distance wrong" harder to answer.
            if not bound[role]:
                bound[role] = topic

        rotation_only = (
            (bool(self._descriptor)
             and self._config.vx_max <= 0 and self._config.vy_max <= 0
             and (self._config.wy_max > 0 or self._config.wz_max > 0))
            or (not self._descriptor and bool(self._head_descriptor))
        )
        missing = []
        has_place_obs = bool(bound["navigation_map"] and (bound["depth_map"] or bound["lidar"]))
        if not bound["objects"] and not has_place_obs:
            missing.append("vop 的检测结果，或地点导航所需的地图与深度图/激光雷达")
        if not rotation_only and not bound["depth_map"] and not bound["depth_summary"] and not has_place_obs:
            missing.append("深度（深度图或深度摘要，至少一路）")
        if missing:
            return bound, ("导航需要的观测没有连上：" + "、".join(missing)
                           + "。请在画布上把 vop 卡片和 visual_depth 卡片的输出"
                             "连到本卡片的输入端口。"
                           + (f"（无法识别的输入：{'、'.join(unknown)}）"
                              if unknown else ""))

        # Everything required is present, but something else is wired and not
        # recognised: do not block the start — the observations are all there —
        # and do not pretend not to have noticed either. The operator drew that
        # line on purpose, and an ignored input looks exactly like a working one
        # on the canvas. It goes into the degradations.
        bound["unknown"] = unknown

        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String

        qos = _sensor_qos()
        if bound["depth_map"]:
            topic = bound["depth_map"]
            # ``camera_info`` is optical metadata, not a wire-format registry.
            # Prefer the canvas binding when supplied; keep the declaration
            # fallback for callers that already attach format to it.
            fmt = self._declared_format(input_bindings, topic)
            if not fmt:
                fmt = self._declared_format(declarations, topic)
            declared = {"image/depth-zlib": CompressedImage}.get(fmt)
            if fmt and declared is None:
                # `image/depth-z16` used to be accepted here. It is retired:
                # every driver that published it was already producing exactly
                # 640x480 little-endian 16UC1 — the zlib form's contract — and
                # the raw form costs ~614 KB/frame, which saturates ARM64 CPU
                # on DDS serialization. The sources were converted in
                # phanthymotus-driver#419. Named explicitly rather than lumped
                # in with "incompatible", because a robot still running a
                # pre-#419 driver image hits exactly this and the fix is to
                # update that image, not to rewire the canvas.
                if fmt == "image/depth-z16":
                    return bound, (
                        f"深度输入是 image/depth-z16：{topic}。该格式已停用 —— "
                        f"请把这台机器的驱动镜像更新到含 phanthymotus-driver#419 "
                        f"的版本，它会改发 image/depth-zlib（同样是 640x480 "
                        f"uint16 毫米，只是压缩过）。")
                return bound, f"深度输入格式不兼容：{fmt}（JPEG预览不能作米制深度）"

            def bind_depth():
                types = set(dict(node.get_topic_names_and_types()).get(topic) or [])
                # Only CompressedImage now. A raw `sensor_msgs/msg/Image` on a
                # depth topic lands in the `types and not observed` branch
                # below and is refused by type rather than bound to a decoder
                # that no longer exists.
                supported = {"sensor_msgs/msg/CompressedImage": CompressedImage}
                observed = [supported[t] for t in types if t in supported]
                if len(types) > 1 or (types and not observed):
                    raise ValueError(f"深度话题类型冲突：{topic}: {sorted(types)}")
                if declared and observed and observed[0] is not declared:
                    raise ValueError(f"深度声明与ROS类型不一致：{topic}")
                selected = declared or (observed[0] if observed else None)
                if selected is None and topic.endswith("/visual_depth"):
                    selected = CompressedImage
                if selected is None:
                    return False
                node.create_subscription(
                    selected, topic, lambda msg: self._on_depth_map(msg, node=node), qos,
                    **_cb_kwargs(_new_callback_group(node)),
                )
                self._cancel_pending_depth_bind(node)
                with self._lock:
                    if self._last_error.startswith(f"深度话题 {topic} 等待超过"):
                        self._last_error = ""
                return True

            try:
                ready = bind_depth()
            except ValueError as error:
                return bound, str(error)
            if not ready:
                def retry_depth():
                    # A stopped/restarted card must never let a timer from its
                    # previous node create a late duplicate subscription.
                    if not self._running or self._node is not node:
                        self._cancel_pending_depth_bind(node)
                        return
                    try:
                        if bind_depth():
                            return
                    except Exception as error:
                        with self._lock:
                            self._last_error = f"深度订阅失败：{error}"
                        self._cancel_pending_depth_bind(node)
                        return
                    if time.monotonic() >= self._depth_bind_deadline:
                        with self._lock:
                            self._last_error = (
                                f"深度话题 {topic} 等待超过 {_DEPTH_TYPE_WAIT_S:g}s，"
                                "尚未发现可识别的 ROS 消息类型；持续等待发布者"
                            )
                        # Keep retrying while Navi is running. A late driver
                        # must not leave depth permanently unsubscribed.
                        self._depth_bind_deadline = float("inf")

                self._depth_bind_topic = topic
                self._depth_bind_deadline = time.monotonic() + _DEPTH_TYPE_WAIT_S
                self._depth_bind_timer = node.create_timer(0.1, retry_depth)
        if bound["depth_map"]:
            vendor = camera_mod.for_topic(declarations, bound["depth_map"]).get("vendor")
            mount = camera_mod.mount_topic(vendor) if isinstance(vendor, dict) else None
            if mount:
                bound["body_mount"] = mount
                node.create_subscription(
                    String, mount, lambda m: self._on_string("body_mount", m, node=node),
                    _sensor_qos(depth=_DEPTH_PAIR_HISTORY),
                    **_cb_kwargs(_new_callback_group(node)),
                )
        if bound["image"]:
            # Kept as bytes and decoded only when a frame is drawn: the camera
            # runs at 15 fps and the overlay at 5, so decoding on arrival would
            # spend two thirds of the work on frames nobody looks at.
            node.create_subscription(
                CompressedImage, bound["image"], self._on_image, qos,
                **_cb_kwargs(_new_callback_group(node)),
            )
        obs_group = _new_callback_group(node)
        for role in ("objects", "depth_summary", "odom"):
            # A summary has its own receipt time and cannot refresh a wired depth map.
            if role == "depth_summary" and bound["depth_map"]:
                continue
            if bound[role]:
                node.create_subscription(
                    String, bound[role],
                    lambda message, r=role: self._on_string(r, message, node=node), qos,
                    **_cb_kwargs(obs_group),
                )
        for role in ("map_pose", "navigation_map"):
            if bound[role]:
                from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

                durability = (DurabilityPolicy.TRANSIENT_LOCAL if role == "navigation_map"
                              else DurabilityPolicy.VOLATILE)
                depth = 8 if role == "navigation_map" else 1
                profile = QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE,
                                     durability=durability, history=HistoryPolicy.KEEP_LAST)
                node.create_subscription(String, bound[role],
                                         lambda msg, r=role: self._on_map_input(r, msg, node), profile,
                                         **_cb_kwargs(obs_group))
        if bound["lidar"]:
            lidar_topic = bound["lidar"]
            if isinstance(scan_info, dict) and isinstance(scan_info.get(lidar_topic), dict):
                self._lidar_scan_interface = dict(scan_info[lidar_topic])
            from std_msgs.msg import UInt8MultiArray
            node.create_subscription(
                UInt8MultiArray, lidar_topic,
                lambda message: self._on_lidar_pointcloud(message, node=node), qos,
                **_cb_kwargs(obs_group),
            )
        return bound, ""

    def _role_of(self, topic: str) -> str:
        """角色，纯按话题名。认不出返回 ''。"""
        for suffix, role in self._ROLE_SUFFIXES:
            if topic.endswith(suffix):
                return role
        return ""

    def _role_from_graph(self, node, topic: str):
        """兜底：名字认不出时问 ROS 图。返回 (role, hint)。

        到这里才看发布者是合理的 —— 名字已经没能给出答案，图是仅剩的线索。
        """
        types = dict(node.get_topic_names_and_types()).get(topic) or []

        # Hardware depth topics do not always follow perception's
        # `/visual_depth` naming convention. If ROS tells us this is an Image
        # stream and the topic itself is clearly depth, bind it as metric depth
        # instead of treating it as a camera preview.
        # Only accept real depth endpoints. Avoid turning topics such as
        # `/camera/depth_preview` (JPEG preview) into metric depth.
        topic_lower = topic.lower()
        if topic_lower.endswith("/depth"):
            if any(n.endswith("Image") for n in types):
                return "depth_map", "raw depth Image"
            if any(n.endswith("CompressedImage") for n in types):
                return "depth_map", "compressed depth"

        if any(n.endswith(("CompressedImage", "Image")) for n in types):
            # **The camera, not the depth map.** perception derives its depth
            # topic from the camera's (`<camera>/visual_depth`), so a
            # CompressedImage whose name does not end in that suffix cannot be
            # the depth map — `_role_of` would already have caught it. Guessing
            # `depth_map` here instead would bind the raw camera as depth and
            # produce distances from JPEG bytes; guessing wrong this way costs
            # only the loud "depth is not connected" refusal at start.
            return "image", ""
        if any(n.endswith("UInt8MultiArray") for n in types):
            if any(k in topic_lower for k in ("laser", "lidar", "scan")):
                return "lidar", ""
        if any(n.endswith("String") for n in types):
            # Three different payloads ride on String and the name says
            # nothing, so a wrong guess means reading a depth summary as
            # odometry or the reverse — and the robot then acts on entirely the
            # wrong numbers. Do not guess.
            return "", f"{topic}（String，但话题名不符合 perception 的命名约定，无法确定用途）"
        return "", f"{topic}（{'/'.join(types) or '暂无发布者，且话题名不符合命名约定'}）"

    def _normalise_boxes(self, payload: dict) -> dict:
        """Give every detection a `bbox_norm`, from the pixel box vop publishes.

        **These two sides never agreed on a key.** vop publishes `bbox` in *its
        camera's* pixels; `policy.target_distance` asks for `bbox_norm` in 0..1.
        Nobody publishes that name, so the box path has never once run: every
        target's distance has come from the centre-patch fallback, and
        `_degradations()` did not catch it because it checks the config switch
        rather than whether a box ever arrived.

        `sample_box`'s own docstring says why the normalised form is the one
        that crosses the boundary: vop's pixels are in its camera's resolution
        and the depth map has been resampled to 640x480, so passing pixels
        across "produces plausible numbers for the wrong part of the image".
        The contract was right; the key name was never wired.

        The frame size comes from the camera declaration on the objects topic
        (`motus.camera/1`). **No declaration, no conversion** — inferring the
        resolution from a box that happens to be large would be exactly the kind
        of plausible guess this card keeps being bitten by.
        """
        objects = (payload or {}).get("objects")
        if not isinstance(objects, list):
            return payload
        width, height = self._objects_frame
        for obj in objects:
            if not isinstance(obj, dict) or obj.get("bbox_norm"):
                continue
            box = obj.get("bbox")
            if not box or len(box) != 4 or not (width and height):
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            obj["bbox_norm"] = [x1 / width, y1 / height, x2 / width, y2 / height]
        return payload

    def _store_lidar_scan(self, pts, meta, now: int):
        """Store parsed LiDAR obstacles under `self._obs_lock`, without hiding close sparse returns."""
        far = meta.get("far_returns")
        total_pts = len(pts) + (len(far) if far is not None else 0)
        recent_prev = (
            self._lidar_points is not None
            and self._lidar_ms > 0
            and (now - self._lidar_ms) < min(self._config.max_lidar_age_ms, 500)
        )
        if total_pts < 6 and recent_prev:
            # Never suppress newly observed near-field obstacles on a sparse scan:
            # merge them conservatively with the retained scan while keeping the
            # previous scan's timestamp so a dead scanner still expires naturally.
            if len(pts):
                import numpy as np
                self._lidar_points = (
                    np.vstack((self._lidar_points, pts))
                    if len(self._lidar_points) else pts
                )
            return
        self._lidar_points = pts
        self._lidar_meta = meta
        self._lidar_ms = now

    def _on_lidar_pointcloud(self, message, *, node=None):
        """Receive Motus `sensor/pointcloud` UInt8MultiArray bytes from a LiDAR card."""
        try:
            raw = bytes(message.data)
        except Exception:                                     # noqa: BLE001
            return
        pts, meta = lidar_mod.parse_pointcloud(raw, scan_interface=self._lidar_scan_interface)
        now = int(time.time() * 1000)
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            self._store_lidar_scan(pts, meta, now)

    def _on_string(self, role, message, *, node=None):
        if role == "body_mount" and self._static_depth_mount is not None:
            return
        try:
            payload = json.loads(message.data)
        except Exception:                                     # noqa: BLE001
            return          # one bad frame must not take the stream down
        if not isinstance(payload, dict):
            return
        now = int(time.time() * 1000)
        paired_received = None
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            if role == "objects":
                self._objects = self._normalise_boxes(payload)
                self._objects_ms = now
                self._recent.append(payload)
            elif role == "depth_summary":
                self._depth_bands = depth_mod.bands_from_summary(payload)
                self._depth_ms = now
            elif role == "body_mount":
                measurement = camera_mod.capture_mount(self._depth_vendor, payload)
                if measurement is not None:
                    stamp_ns, mount, validated = measurement
                    is_static = (self._depth_vendor.get("body_mount") or {}).get("mode") == "static"
                    if is_static:
                        self._depth_mount_validated = validated
                        self._static_depth_mount = mount
                        if self._depth_source_ns is not None:
                            paired_received = self._pair_depth(self._depth_source_ns)
                    else:
                        if payload.get("status") == "unavailable" and (
                                stamp_ns in self._depth_mounts
                                or self._depth_source_ns is not None and stamp_ns < self._depth_source_ns
                                and stamp_ns not in self._depth_frames):
                            return
                        self._depth_mount_validated = validated
                        self._depth_mounts[stamp_ns] = mount
                        self._latest_mount = mount
                        self._latest_mount_recv_ms = now
                        self._latest_mount_ms = (
                            stamp_ns // 10**6
                            if (self._depth_header_host_time and type(stamp_ns) is int and 0 < stamp_ns // 10**6 <= now)
                            else now
                        )
                        paired_received = self._pair_depth(stamp_ns)
                        if len(self._depth_mounts) > 32:
                            # Retain transforms for the eight buffered depth frames.
                            oldest = next(stamp for stamp in self._depth_mounts if stamp not in self._depth_frames)
                            self._depth_mounts.pop(oldest)
            elif role == "odom":
                # All three axes the policy uses, not just `vx`. The stuck
                # detector only ever wanted forward speed, but the tracker
                # compensates its prediction for the robot's whole twist —
                # yaw most of all, since on a legged chassis turning is what
                # moves a target across the frame fastest.
                #
                # `axis_of` returns None for an unmeasured axis rather than
                # 0.0, and both consumers depend on the difference: a robot
                # that cannot answer "am I moving" must not look stopped, and
                # one that cannot answer "am I turning" must not have its own
                # rotation assumed to be zero.
                self._odom = {axis: odom_mod.axis_of(payload, axis)
                              for axis in ("vx", "vy", "wz")}
                stamp = payload.get("stamp_ms")
                if self._odom_interface:
                    # A declared interface makes stamp_ms authoritative. An
                    # absent/non-finite stamp is not silently upgraded to a
                    # fresh receipt-time sample, because the declared maximum
                    # measurement delay would then be meaningless.
                    if (isinstance(stamp, (int, float))
                            and not isinstance(stamp, bool)
                            and math.isfinite(stamp)):
                        self._odom_ms = int(stamp)
                    else:
                        self._odom_ms = 0
                else:
                    # Backwards compatibility for old producers whose timing
                    # contract predates stamp_source.
                    self._odom_ms = now
                if (0 < self._odom_ms <= now
                        and (not self._motion_samples or self._motion_samples[-1][0] < self._odom_ms)):
                    vx, vy, wz = (self._odom[k] for k in ("vx", "vy", "wz"))
                    # The experiment commands a differential body twist.
                    twist = (vx, vy if vy is not None else 0., wz)
                    if not all(v is not None and math.isfinite(v) for v in twist):
                        twist = None
                    self._motion_samples.append((self._odom_ms, twist))

        if paired_received is not None:
            self._resume_on_depth_pair(paired_received)

    def _on_image(self, message):
        """The raw camera frame, kept compressed until something draws it."""
        with self._obs_lock:
            self._image_jpeg = bytes(message.data)
            self._image_ms = int(time.time() * 1000)

    def _pair_depth(self, source_ns):
        frame = self._depth_frames.get(source_ns)
        mount = (self._static_depth_mount
                 if self._static_depth_mount is not None
                 else self._depth_mounts.get(source_ns))
        if frame is not None and mount is not None and (
                self._paired_depth is None or self._paired_depth[0] < source_ns):
            self._paired_depth = source_ns, *frame, mount
            if isinstance(frame[0], (bytes, bytearray)):
                self._depth_decode_event.set()
            return frame[1]  # First local receipt of this depth frame.
        return None

    def _resume_on_depth_pair(self, received_ms):
        # A delayed transform can complete a valid pair between timer ticks.
        # Re-run the normal decision once, including the newest raw-depth veto.
        with self._lock:
            if (self._timer is None or not self._running or self._paused
                    or self._last_decision is None
                    or self._last_decision.reason != policy_mod.WAITING_FOR_DEPTH_MOUNT):
                return
            # A due timer can already be queued on this callback group.
            if self._timer.is_ready():
                return
            now = time.time()
            last_send = self._published_until_s - self._ttl_ms / 1000.
            if now - last_send < 1. / self._rate_hz:
                return
            depth_age = self._config.max_depth_age_ms or self._config.max_obs_age_ms
            if not 0 <= int(now * 1000) - received_ms <= depth_age:
                return
            before = self._published
            self._tick()
            if self._published != before:
                self._timer.reset()

    def _set_depth_map(self, depth, *, received_ms=None, source_ms=None, source_ns=None,
                       capture_ms=None, frame_id=None, node=None):
        if received_ms is None:
            received_ms = int(time.time() * 1000)
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            if (source_ms is not None and self._depth_source_ms is not None
                    and source_ms <= self._depth_source_ms):
                return
            self._depth_map = depth
            self._view_depth_map = depth
            self._depth_raw = None
            self._depth_bands = depth_mod.nearest_by_band(depth)
            self._depth_ms = received_ms
            self._depth_source_ms = source_ms
            self._depth_source_ns = source_ns
            self._depth_capture_ms = capture_ms if capture_ms is not None else source_ms
            self._depth_frame_id = frame_id or self._depth_vendor.get("frame_id")
            if source_ns is not None and camera_mod.mount_topic(self._depth_vendor):
                self._depth_frames[source_ns] = (depth, received_ms, self._depth_frame_id)
                if len(self._depth_frames) > _DEPTH_PAIR_HISTORY:
                    self._depth_frames.pop(next(iter(self._depth_frames)))
                paired_received = self._pair_depth(source_ns)
            else:
                paired_received = None
        if paired_received is not None:
            self._resume_on_depth_pair(paired_received)

    def _resolve_depth(self):
        """Decode the latest compressed depth frame on demand, outside `_obs_lock`."""
        with self._obs_lock:
            raw = self._depth_raw if self._depth_map is None else None
            raw_ns = self._depth_source_ns
            paired = self._paired_depth
            paired_raw = (paired[1] if paired is not None
                          and isinstance(paired[1], (bytes, bytearray)) else None)
            paired_ns = paired[0] if paired_raw is not None else None
        if raw is not None:
            try:
                decoded = depth_mod.decode(raw)
                bands = depth_mod.nearest_by_band(decoded)
            except depth_mod.DepthError as error:
                with self._obs_lock:
                    if self._depth_raw is raw:
                        self._depth_raw = None
                        self._depth_ms = 0
                with self._lock:
                    self._last_error = f"深度图解码失败：{error}"
            else:
                with self._obs_lock:
                    if self._depth_raw is raw:
                        self._depth_map = decoded
                        self._view_depth_map = decoded
                        self._depth_bands = bands
                        self._depth_raw = None
                    if raw_ns is not None and raw_ns in self._depth_frames and self._depth_frames[raw_ns][0] is raw:
                        _, rec_ms, fid = self._depth_frames[raw_ns]
                        self._depth_frames[raw_ns] = (decoded, rec_ms, fid)
                    if self._paired_depth is not None and self._paired_depth[1] is raw:
                        p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                        self._paired_depth = (p_ns, decoded, p_rec, p_fid, p_mount)
                        if paired_raw is raw:
                            paired_raw = None
        if paired_raw is not None:
            try:
                decoded = depth_mod.decode(paired_raw)
            except depth_mod.DepthError:
                with self._obs_lock:
                    if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                        self._paired_depth = None
            else:
                with self._obs_lock:
                    if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                        p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                        self._paired_depth = (p_ns, decoded, p_rec, p_fid, p_mount)
                    if paired_ns is not None and paired_ns in self._depth_frames and self._depth_frames[paired_ns][0] is paired_raw:
                        _, rec_ms, fid = self._depth_frames[paired_ns]
                        self._depth_frames[paired_ns] = (decoded, rec_ms, fid)

    def _depth_decode_worker(self):
        """Decode compressed depth frames off the 10 Hz `_tick()` timer thread."""
        while not self._depth_decode_stop.is_set():
            self._depth_decode_event.wait(timeout=0.5)
            self._depth_decode_event.clear()
            if self._depth_decode_stop.is_set():
                break
            with self._obs_lock:
                pending = self._depth_pending
                self._depth_pending = None
                paired = self._paired_depth
                paired_raw = (paired[1] if paired is not None
                              and isinstance(paired[1], (bytes, bytearray)) else None)
                paired_ns = paired[0] if paired_raw is not None else None
            if pending is not None:
                data, received_ms, source_ms, source_ns, capture_ms, frame_id, node = pending
                try:
                    decoded = depth_mod.decode(data)
                    bands = depth_mod.nearest_by_band(decoded)
                except depth_mod.DepthError as error:
                    with self._lock:
                        self._last_error = f"深度图解码失败：{error}"
                else:
                    with self._obs_lock:
                        if node is None or node is self._node:
                            if not (source_ms is not None and self._depth_source_ms is not None
                                    and source_ms < self._depth_source_ms):
                                self._depth_map = decoded
                                self._view_depth_map = decoded
                                self._depth_bands = bands
                                self._depth_raw = None
                                self._depth_ms = received_ms
                                self._depth_source_ms = source_ms
                                self._depth_source_ns = source_ns
                                self._depth_capture_ms = capture_ms if capture_ms is not None else source_ms
                                self._depth_frame_id = frame_id
                            if source_ns is not None and source_ns in self._depth_frames and self._depth_frames[source_ns][0] is data:
                                _, rec_ms, fid = self._depth_frames[source_ns]
                                self._depth_frames[source_ns] = (decoded, rec_ms, fid)
                            if self._paired_depth is not None and self._paired_depth[1] is data:
                                p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                                self._paired_depth = (p_ns, decoded, p_rec, p_fid, p_mount)
                                if paired_raw is data:
                                    paired_raw = None
            if paired_raw is not None:
                try:
                    decoded_p = depth_mod.decode(paired_raw)
                except depth_mod.DepthError:
                    with self._obs_lock:
                        if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                            self._paired_depth = None
                else:
                    with self._obs_lock:
                        if self._paired_depth is not None and self._paired_depth[1] is paired_raw:
                            p_ns, _, p_rec, p_fid, p_mount = self._paired_depth
                            self._paired_depth = (p_ns, decoded_p, p_rec, p_fid, p_mount)
                        if paired_ns is not None and paired_ns in self._depth_frames and self._depth_frames[paired_ns][0] is paired_raw:
                            _, rec_ms, fid = self._depth_frames[paired_ns]
                            self._depth_frames[paired_ns] = (decoded_p, rec_ms, fid)

    def _on_depth_map(self, message, *, node=None):
        """Store compressed depth bytes in the ROS callback; decode asynchronously when worker is live."""
        received_ms = int(time.time() * 1000)
        data = bytes(getattr(message, "data", b"") or b"")
        if not data:
            return
        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        sec, nsec = getattr(stamp, "sec", None), getattr(stamp, "nanosec", None)
        source_ms = source_ns = capture_ms = None
        if type(sec) is int and sec >= 0 and type(nsec) is int and 0 <= nsec < 10**9 and (sec or nsec):
            ns = sec * 10**9 + nsec
            capture_ms = ns / 1e6
            if self._depth_header_host_time and 0 < ns // 10**6 <= received_ms:
                source_ms, source_ns = ns // 10**6, ns
        frame_id = getattr(header, "frame_id", None) or self._depth_vendor.get("frame_id")
        worker = self._depth_decode_thread
        if worker is not None and worker.is_alive():
            paired_received = None
            with self._obs_lock:
                if node is not None and node is not self._node:
                    return
                if (source_ms is not None and self._depth_source_ms is not None
                        and source_ms <= self._depth_source_ms):
                    return
                self._depth_pending = (data, received_ms, source_ms, source_ns, capture_ms, frame_id, node)
                # Always register every depth frame for body_mount timestamp pairing
                # so skipped intermediate frames never starve _paired_depth freshness.
                if source_ns is not None and camera_mod.mount_topic(self._depth_vendor):
                    self._depth_frames[source_ns] = (data, received_ms, frame_id)
                    if len(self._depth_frames) > _DEPTH_PAIR_HISTORY:
                        self._depth_frames.pop(next(iter(self._depth_frames)))
                    paired_received = self._pair_depth(source_ns)
            self._depth_decode_event.set()
            if paired_received is not None:
                self._resume_on_depth_pair(paired_received)
            return
        with self._obs_lock:
            if node is not None and node is not self._node:
                return
            if (source_ms is not None and self._depth_source_ms is not None
                    and source_ms <= self._depth_source_ms):
                return
            self._depth_raw = data
            self._depth_map = None
            self._depth_bands = {}
            self._depth_ms = received_ms
            self._depth_source_ms = source_ms
            self._depth_source_ns = source_ns
            self._depth_capture_ms = capture_ms if capture_ms is not None else source_ms
            self._depth_frame_id = frame_id
            if source_ns is not None and camera_mod.mount_topic(self._depth_vendor):
                self._depth_frames[source_ns] = (data, received_ms, self._depth_frame_id)
                if len(self._depth_frames) > _DEPTH_PAIR_HISTORY:
                    self._depth_frames.pop(next(iter(self._depth_frames)))
                paired_received = self._pair_depth(source_ns)
            else:
                paired_received = None
        if paired_received is not None:
            self._resume_on_depth_pair(paired_received)

    def _fresh_odom(self, now_ms):
        with self._obs_lock:
            max_age = min(self._odom_max_age_ms, self._config.max_feedback_gap_ms)
            return self._odom if 0 <= now_ms - self._odom_ms <= max_age else None

    def observation(self):
        """The three inputs, with anything stale replaced by None.

        Staleness is checked here rather than in the policy so that "too old"
        and "never arrived" are the same thing to the decision — both mean the
        card cannot see, and both must stop the robot.
        """
        for attempt in range(3):
            self._resolve_depth()
            now = int(time.time() * 1000)
            max_age = self._config.max_obs_age_ms
            with self._obs_lock:
                if attempt < 2 and self._depth_map is None and self._depth_raw is not None:
                    continue
                objects = self._objects if now - self._objects_ms <= max_age else None
                feedback_age = self._odom_max_age_ms
                feedback_age = min(feedback_age, self._config.max_feedback_gap_ms)
                depth_age = self._config.max_depth_age_ms or max_age
                registered_age = max(depth_age, 750) if self._config.max_depth_age_ms is None else depth_age
                fresh_verified_lidar = (
                    self._lidar_points is not None
                    and 0 <= now - self._lidar_ms <= self._config.max_lidar_age_ms
                    and bool(self._lidar_meta.get("verified_mount"))
                )
                bridge_age = max(registered_age, 1500) if fresh_verified_lidar else registered_age
                lidar_only_bridge_age = max(bridge_age, 5000) if fresh_verified_lidar else bridge_age
                fresh_depth = (self._depth_ms > 0 and self._depth_raw is None
                               and now - self._depth_ms <= bridge_age)
                depth = ({"map": self._depth_map, "bands": dict(self._depth_bands)}
                         if fresh_depth else None)
                if depth is not None:
                    stamp = self._depth_source_ms or self._depth_ms
                    # Receipt freshness is checked above. Check transport age
                    # when the frame arrived, and enforce total capture-to-now age
                    # when the depth header uses host wall-clock time so outgoing
                    # commands never exceed downstream staleness gates.
                    if self._depth_ms - stamp > REACTIVE_DEPTH_MAX_TRANSPORT_MS:
                        depth = None
                    else:
                        delta = odom_mod.planar_delta(self._motion_samples, stamp, now, feedback_age)
                        # Uncompensated depth and head-mounted RGB-D (body_mount)
                        # must satisfy total capture-to-now age <= registered_age
                        # so outgoing commands stay below downstream staleness gates.
                        # Estimated (pending real-robot calibration): when fresh verified
                        # 360-deg LiDAR is online, bridge brief depth drops up to 1000 ms
                        # while flagging depth_stale_lidar_guard so policy caps speed
                        # instead of triggering an abrupt BLIND brake.
                        host_aged = self._depth_header_host_time and (delta is None or self._depth_mount_required)
                        stale_beyond_normal = ((now - self._depth_ms > depth_age and delta is None)
                                               or (host_aged and now - stamp > registered_age))
                        stale_beyond_bridge = ((now - self._depth_ms > bridge_age and delta is None)
                                               or (host_aged and now - stamp > bridge_age))
                        if stale_beyond_bridge or (stale_beyond_normal and not fresh_verified_lidar):
                            depth = None
                        else:
                            if stale_beyond_normal or now - self._depth_ms > registered_age:
                                depth["depth_stale_lidar_guard"] = True
                            depth["frame_id"] = self._depth_frame_id
                            depth["capture_ms"] = self._depth_capture_ms
                            depth["received_ms"] = self._depth_ms
                            depth["age_ms"] = now - self._depth_ms
                            depth["source_ms"] = self._depth_source_ms
                            depth["body_mount_required"] = self._depth_mount_required
                            depth["body_from_optical"] = (
                                self._static_depth_mount
                                if self._static_depth_mount is not None
                                else self._depth_mounts.get(self._depth_source_ns)
                            )
                            depth["planar_delta"] = delta
                            if depth["body_from_optical"] is None and self._paired_depth is not None:
                                paired_ns, paired_map, paired_received, paired_frame_id, mount = self._paired_depth
                                paired_ms = paired_ns // 10**6
                                if (not isinstance(paired_map, (bytes, bytearray))
                                        and now - paired_received <= bridge_age
                                        and paired_received - paired_ms <= REACTIVE_DEPTH_MAX_TRANSPORT_MS):
                                    p_delta = odom_mod.planar_delta(self._motion_samples, paired_ms, now, feedback_age)
                                    if p_delta is not None:
                                        depth.update(paired_map=paired_map, body_from_optical=mount,
                                                     planar_delta=p_delta, paired_received_ms=paired_received,
                                                     paired_source_ms=paired_ms, paired_frame_id=paired_frame_id)
                odom_age = now - self._odom_ms
                odom = (self._odom
                        if 0 <= odom_age <= feedback_age else None)
                if (self._latest_mount is not None
                        and 0 <= now - self._latest_mount_recv_ms <= max_age):
                    if depth is None:
                        depth = {"map": None, "bands": {}}
                    depth["head_from_optical"] = self._latest_mount
                    depth["head_mount_ms"] = self._latest_mount_ms
                if (self._lidar_points is not None
                        and 0 <= now - self._lidar_ms <= self._config.max_lidar_age_ms):
                    lpts = self._lidar_points
                    ldelta = odom_mod.planar_delta(
                        self._motion_samples, self._lidar_ms, now, feedback_age)
                    if ldelta is not None and len(lpts):
                        lpts = reactive_mod.register_depth(lpts, ldelta)
                    if depth is None:
                        depth = {"map": None, "bands": {}}
                    depth["lidar_points"] = lpts
                    far = self._lidar_meta.get("far_returns")
                    if far is not None and len(far):
                        depth["lidar_far_returns"] = (
                            reactive_mod.register_depth(far, ldelta) if ldelta is not None else far
                        )
                    depth["lidar_verified_mount"] = bool(
                        self._lidar_meta.get("verified_mount"))
                    lidar_only_robot = (
                        bool(self._bound_inputs.get("lidar"))
                        and not self._bound_inputs.get("depth_map")
                        and not self._bound_inputs.get("depth_summary")
                    )
                    if (depth.get("map") is None and not depth.get("bands")
                            and fresh_verified_lidar
                            and (lidar_only_robot
                                 or (self._depth_ms > 0
                                     and 0 <= now - self._depth_ms <= lidar_only_bridge_age))):
                        depth["depth_stale_lidar_guard"] = True
                        depth["age_ms"] = 0 if lidar_only_robot else (now - self._depth_ms)
                return objects, depth, odom
        return None, None, None

