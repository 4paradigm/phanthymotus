"""IK 卡片实时观测接入、历史插值、ACP 队列管理与高频控制输出循环。"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid

from ..acp import post_acp
from ..control_stream import build as build_message
from .solver import KinematicsError, validate_pose, validate_target

log = logging.getLogger(__name__)


class _IKRuntimeMixin:
    """挂接到 IKPlugin 的实时控制循环与观测处理混入类。"""

    def _fail_acp_for_arms_locked(self, arm_names: list[str], *, reason: str) -> list[tuple[str, dict]]:
        """在持 self._lock 下移除受影响的活跃 ACP action，返回需在锁外上报的 (action_id, result)。"""
        affected_ids: list[str] = []
        for arm_name in arm_names:
            aid = self._arm_action_id.pop(arm_name, "")
            if aid and aid not in affected_ids:
                affected_ids.append(aid)
        to_notify: list[tuple[str, dict]] = []
        for aid in affected_ids:
            entry = self._acp_actions.pop(aid, None)
            if entry is None:
                continue
            for a in entry["arms"]:
                if self._arm_action_id.get(a) == aid:
                    self._arm_action_id.pop(a, None)
            to_notify.append((aid, {"status": reason, "reason": reason, "arms": sorted(entry["arms"])}))
        return to_notify

    def _drain_acp_actions_locked(self, *, reason: str) -> list[tuple[str, dict]]:
        """在持 self._lock 下清空全部活跃 ACP action，返回需在锁外上报的列表。"""
        to_notify = [
            (aid, {"status": reason, "reason": reason, "arms": sorted(entry["arms"])})
            for aid, entry in self._acp_actions.items()
        ]
        self._acp_actions.clear()
        self._arm_action_id.clear()
        return to_notify

    def _complete_acp_for_arms_locked(self, finished_arms: list[str]) -> list[tuple[str, dict]]:
        """在持 self._lock 下标记已播完的臂，全部臂完成时返回需上报的 (action_id, result)。"""
        to_notify: list[tuple[str, dict]] = []
        for arm_name in finished_arms:
            aid = self._arm_action_id.pop(arm_name, "")
            if not aid:
                continue
            entry = self._acp_actions.get(aid)
            if entry is None:
                continue
            entry["remaining"].discard(arm_name)
            if not entry["remaining"]:
                self._acp_actions.pop(aid, None)
                to_notify.append((aid, {"status": "completed", "reason": "completed", "arms": sorted(entry["arms"])}))
        return to_notify

    def _fire_acp_async(self, action_id: str, status: str, result: dict) -> None:
        if not action_id:
            return
        threading.Thread(
            target=self._post_acp,
            args=(action_id, status, result),
            daemon=True,
            name="ik_acp",
        ).start()

    def _post_acp(self, action_id: str, status: str, result: dict) -> None:
        """向 Agent Core 上报 ACP 完成态（在独立守护线程执行，绝不阻塞控制定时线程）。"""
        post_acp(action_id, self.PREFIX, status, result)

    def _enqueue(
        self,
        arm_name: str,
        trajectory: tuple[tuple[float, ...], ...],
        *,
        loop_trajectory: tuple[tuple[float, ...], ...] | None = None,
    ) -> dict:
        """入队一条机械臂轨迹并立即返回 ACP action_id（repeat=-1 无限循环时返回 looping 不阻塞 barrier）。"""
        return self._enqueue_multi(
            {arm_name: trajectory},
            loop_trajectories=({arm_name: loop_trajectory} if loop_trajectory else None),
        )

    def _enqueue_multi(
        self,
        arm_trajectories: dict[str, tuple[tuple[float, ...], ...]],
        *,
        loop_trajectories: dict[str, tuple[tuple[float, ...], ...]] | None = None,
    ) -> dict:
        """原子化同时入队单臂或多臂轨迹；有限轨迹注册非阻塞 ACP action_id，无限循环返回 looping。"""
        is_loop = bool(loop_trajectories)
        non_empty = {arm: traj for arm, traj in arm_trajectories.items() if traj}
        action_id = ""
        preempted_acp: list[tuple[str, dict]] = []
        with self._lock:
            preempted_acp = self._fail_acp_for_arms_locked(list(arm_trajectories), reason="preempted")
            if non_empty and not is_loop:
                action_id = f"ik_{uuid.uuid4().hex[:12]}"
                self._acp_actions[action_id] = {
                    "arms": set(non_empty),
                    "remaining": set(non_empty),
                }
            for arm_name, trajectory in arm_trajectories.items():
                self._loop_trajs.pop(arm_name, None)
                if is_loop and loop_trajectories and arm_name in loop_trajectories and loop_trajectories[arm_name]:
                    self._loop_trajs[arm_name] = tuple(loop_trajectories[arm_name])
                    initial = list(trajectory) if trajectory else list(loop_trajectories[arm_name])
                    self._queues[arm_name] = initial
                    self._queue_indices[arm_name] = 0
                else:
                    self._queues[arm_name] = list(trajectory)
                    self._queue_indices[arm_name] = 0
                    if action_id and arm_name in non_empty:
                        self._arm_action_id[arm_name] = action_id

        for aid, res in preempted_acp:
            self._fire_acp_async(aid, "failed", res)

        if is_loop:
            return {"looping": True, "status": "looping"}
        if action_id:
            return {"action_id": action_id, "status": "running"}
        return {}

    def _has_live_joint_state(self) -> bool:
        with self._obs_lock:
            return self._joint_state is not None

    def _on_json_input(self, message):
        """统一分派 String 话题：按载荷结构自动区分 state/joint 与 control/eef。"""
        try:
            payload = json.loads(message.data)
        except Exception:      # noqa: BLE001
            return
        if not isinstance(payload, dict):
            return

        schema = str(payload.get("schema") or "")
        mode = str(payload.get("mode") or "")

        def _parse_obs_stamp(raw_val) -> int:
            if raw_val is None or isinstance(raw_val, bool):
                return 0
            try:
                val = int(raw_val)
            except (TypeError, ValueError):
                return 0
            return val if val > 0 else 0

        # 1. 在线末端位姿流（严格匹配 motus.control/1 eef_pose，支持 3D 仅位置与 7D 完整位姿及可选 arm 字段）
        if schema == "motus.control/1" and mode == "eef_pose":
            raw_pose = payload.get("pose") if "pose" in payload else payload.get("values")
            if isinstance(raw_pose, list) and (len(raw_pose) == 3 or len(raw_pose) >= 7):
                try:
                    pose, _ = validate_target(raw_pose[:7] if len(raw_pose) >= 7 else raw_pose)
                except KinematicsError as exc:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = str(exc)
                    return
                stamp_ms = _parse_obs_stamp(
                    payload.get("obs_stamp_ms") or payload.get("stamp_ms") or payload.get("timestamp_ms")
                )
                if stamp_ms <= 0:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = "control/eef 缺少有效时间戳（obs_stamp_ms/stamp_ms），fail-closed 丢弃"
                    return
                raw_arm = payload.get("arm")
                if raw_arm:
                    arm_name, _, _, arm_err = self._select_arm({"arm": raw_arm})
                    if arm_err or not arm_name:
                        with self._lock:
                            self._reject_count += 1
                            self._last_reject_reason = arm_err or f"control/eef 未知机械臂 {raw_arm!r}"
                        return
                else:
                    arm_name = self._default_arm or "default"
                with self._obs_lock:
                    entry = self._stream_eef_by_arm.get(arm_name)
                    next_seq = (int(entry["seq"]) + 1) if entry is not None else 1
                    last_seq = int(entry["last_seq"]) if entry is not None else 0
                    self._stream_eef_by_arm[arm_name] = {
                        "pose": pose,
                        "ms": stamp_ms,
                        "seq": next_seq,
                        "last_seq": last_seq,
                    }
                    if arm_name == (self._default_arm or "default"):
                        self._stream_eef_pose = pose
                        self._stream_eef_ms = stamp_ms
                        self._stream_eef_seq += 1
            return

        # 2. 实时关节状态（兼容 sensor/skeleton、带 names 的 state/joint、以及纯数组 state/joint）
        name_map: dict[str, float] | None = None
        if isinstance(payload.get("joints"), list):
            if payload.get("valid") is False:
                return
            parsed_map: dict[str, float] = {}
            for item in payload["joints"]:
                if not isinstance(item, dict):
                    continue
                jname = item.get("name")
                jval = item.get("q") if "q" in item else item.get("position")
                if not jname or jval is None:
                    continue
                try:
                    fv = float(jval)
                except (TypeError, ValueError):
                    return
                if not math.isfinite(fv):
                    return
                parsed_map[str(jname)] = fv
            if parsed_map:
                name_map = parsed_map
        else:
            raw_names = payload.get("names")
            if not isinstance(raw_names, list):
                raw_names = payload.get("joint_names")
            raw_vals = payload.get("values")
            if not isinstance(raw_vals, list):
                raw_vals = payload.get("positions")
            if not isinstance(raw_vals, list):
                raw_vals = payload.get("q")
            if isinstance(raw_names, list) and isinstance(raw_vals, list) and raw_names and len(raw_names) == len(raw_vals):
                parsed_map = {}
                for jname, jval in zip(raw_names, raw_vals):
                    try:
                        fv = float(jval)
                    except (TypeError, ValueError):
                        return
                    if not math.isfinite(fv):
                        return
                    parsed_map[str(jname)] = fv
                name_map = parsed_map

        if name_map is not None:
            target_names = list(self._descriptor.get("joint_names") or [])
            if target_names:
                missing = [n for n in target_names if n not in name_map]
                if missing:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = f"sensor/skeleton 缺少下游声明的关节：{missing}"
                    return
                aligned = [name_map[n] for n in target_names]
            else:
                aligned = list(name_map.values())
            stamp_ms = _parse_obs_stamp(
                payload.get("stamp_ms") or payload.get("obs_stamp_ms") or payload.get("timestamp_ms")
            )
            if stamp_ms <= 0:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "sensor/skeleton 缺少有效时间戳（stamp_ms），fail-closed 丢弃"
                return
            with self._obs_lock:
                self._full_joint_map = name_map
                self._joint_state = aligned
                self._joint_state_ms = stamp_ms
                self._joint_state_recv_mono = time.monotonic()
                self._record_joint_history_locked(stamp_ms, aligned)
            return

        values = payload.get("values")
        if not isinstance(values, list):
            values = payload.get("positions")
        if isinstance(values, list) and values:
            try:
                parsed = [float(v) for v in values]
            except (TypeError, ValueError):
                return
            if not all(math.isfinite(v) for v in parsed):
                return
            expected_dof = int(self._descriptor.get("dof") or 0)
            if expected_dof > 0 and len(parsed) != expected_dof:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = (
                        f"无名关节数组长度（{len(parsed)}）与下游 descriptor.dof（{expected_dof}）不匹配，fail-closed 丢弃"
                    )
                return
            stamp_ms = _parse_obs_stamp(
                payload.get("stamp_ms") or payload.get("obs_stamp_ms") or payload.get("timestamp_ms")
            )
            if stamp_ms <= 0:
                with self._lock:
                    self._reject_count += 1
                    self._last_reject_reason = "state/joint 缺少有效时间戳（stamp_ms），fail-closed 丢弃"
                return
            with self._obs_lock:
                self._full_joint_map = {}
                self._joint_state = parsed
                self._joint_state_ms = stamp_ms
                self._joint_state_recv_mono = time.monotonic()
                self._record_joint_history_locked(stamp_ms, parsed)

    def _record_joint_history_locked(self, stamp_ms: int, values: list[float]) -> None:
        """在 _obs_lock 内记录带时间戳的关节环形历史（用于视觉曝光时刻插值）。"""
        if stamp_ms <= 0 or not values:
            return
        if self._joint_history and stamp_ms < self._joint_history[-1][0]:
            # 时钟回跳时清空旧历史，保持严格单调
            self._joint_history.clear()
        elif self._joint_history and stamp_ms == self._joint_history[-1][0]:
            self._joint_history[-1] = (stamp_ms, tuple(values))
            return
        self._joint_history.append((stamp_ms, tuple(values)))

    def _interpolate_joint_state(
        self, at_stamp_ms: int, max_gap_ms: int = 200
    ) -> tuple[list[float] | None, str]:
        """按图像曝光时间戳在关节环形缓冲区做线性插值（超范围 fail-closed，不做盲目外推）。"""
        with self._obs_lock:
            hist = list(self._joint_history)
        if not hist:
            return None, "关节历史缓冲区为空，无法按 at_stamp_ms 插值"
        oldest_ms, oldest_q = hist[0]
        newest_ms, newest_q = hist[-1]
        if at_stamp_ms < oldest_ms or at_stamp_ms > newest_ms:
            return None, (
                f"at_stamp_ms={at_stamp_ms} 超出关节历史范围 [{oldest_ms}, {newest_ms}]，fail-closed 拒绝外推"
            )
        if at_stamp_ms == oldest_ms:
            return list(oldest_q), ""
        if at_stamp_ms == newest_ms:
            return list(newest_q), ""
        # 二分查找包围区间 [t0, t1]
        lo, hi = 0, len(hist) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if hist[mid][0] <= at_stamp_ms:
                lo = mid
            else:
                hi = mid
        t0, q0 = hist[lo]
        t1, q1 = hist[hi]
        gap = t1 - t0
        if gap <= 0 or gap > max_gap_ms or len(q0) != len(q1):
            return None, f"包围区间异常（gap={gap}ms > {max_gap_ms}ms），fail-closed 拒绝插值"
        alpha = (at_stamp_ms - t0) / float(gap)
        return [a + alpha * (b - a) for a, b in zip(q0, q1)], ""

    def _assemble_full_command(
        self,
        arm_updates: dict[str, tuple[float, ...]],
        live_state: list[float] | None,
    ) -> list[float] | None:
        """将一条或多条活跃臂的关节角合并填回下游完整 dof 向量（fail-closed：无实测状态绝不伪造非活跃关节）。"""
        ref_sl = self._arm_slice or next(iter(self._arm_slices.values()), {})
        dof = int(ref_sl.get("dof", sum(len(v) for v in arm_updates.values())))
        if live_state is None or len(live_state) < dof:
            return None

        full = list(live_state[:dof])
        for arm_name, joints in arm_updates.items():
            sl = self._arm_slices.get(arm_name) or ref_sl
            offset = int(sl.get("offset", 0))
            count = int(sl.get("count", len(joints)))
            full[offset:offset + count] = [float(v) for v in joints]
        return full

    def next_command(self) -> dict | None:
        """产出下一拍 motus.control/1 指令字典；无可发指令、无实测关节状态或求解失败返回 None（fail-closed）。"""
        if not self._running or not self._solvers:
            return None

        with self._obs_lock:
            live_state = list(self._joint_state) if self._joint_state is not None else None
            live_obs_ms = self._joint_state_ms
            live_recv_mono = self._joint_state_recv_mono

        ref_sl = self._arm_slice or next(iter(self._arm_slices.values()), {})
        dof = int(ref_sl.get("dof", 0))
        if live_state is None or live_obs_ms <= 0 or (dof > 0 and len(live_state) < dof):
            with self._lock:
                has_pending = bool(self._queues)
                if has_pending:
                    self._reject_count += 1
                    self._last_reject_reason = "缺少实时关节状态（sensor/skeleton），拒绝下发未观测的关节指令"
            return None

        # 用本机单调接收时钟判定观测新鲜度，避免跨机/周期时钟偏移导致误判，同时指令里仍透传生产者原始 obs_stamp_ms；
        # 若下游未声明 rate.max_obs_age_ms，回退至 rate.watchdog_ms（绝不静默关闭新鲜度门禁）。
        rate_cfg = self._descriptor.get("rate") or {}
        max_obs_age_ms = int(rate_cfg.get("max_obs_age_ms") or rate_cfg.get("watchdog_ms") or 0)
        obs_age_ms = int((time.monotonic() - live_recv_mono) * 1000.0) if live_recv_mono > 0.0 else 0
        if max_obs_age_ms <= 0:
            acp_missing: list[tuple[str, dict]] = []
            with self._lock:
                if self._queues or self._loop_trajs:
                    self._queues.clear()
                    self._queue_indices.clear()
                    self._loop_trajs.clear()
                    self._reject_count += 1
                    self._last_reject_reason = (
                        "下游 descriptor 未声明 rate.max_obs_age_ms 或 rate.watchdog_ms，fail-closed 停止下发"
                    )
                    acp_missing = self._drain_acp_actions_locked(reason="missing_rate_guard")
            for aid, res in acp_missing:
                self._fire_acp_async(aid, "failed", res)
            return None
        if live_recv_mono > 0.0 and obs_age_ms > max_obs_age_ms:
            acp_stale: list[tuple[str, dict]] = []
            with self._lock:
                if self._queues or self._loop_trajs:
                    self._queues.clear()
                    self._queue_indices.clear()
                    self._loop_trajs.clear()
                    self._reject_count += 1
                    self._last_reject_reason = (
                        f"实时关节状态过期（recv_age={obs_age_ms}ms > max_obs_age_ms={max_obs_age_ms}ms），fail-closed 停止下发"
                    )
                    acp_stale = self._drain_acp_actions_locked(reason="stale_joint_state")
            for aid, res in acp_stale:
                self._fire_acp_async(aid, "failed", res)
            return None

        arm_updates: dict[str, tuple[float, ...]] = {}
        obs_ms = live_obs_ms
        acp_completed: list[tuple[str, dict]] = []

        # 1. 合并消费所有活跃臂的轨迹队列（支持双臂同步并发执行与 repeat=-1 无缝无限循环）
        now_mono = time.monotonic()
        with self._lock:
            finished: list[str] = []
            for arm_name, traj in list(self._queues.items()):
                idx = self._queue_indices.get(arm_name, 0)
                if idx < len(traj):
                    frame = traj[idx]
                    arm_updates[arm_name] = frame
                    self._last_sent_arm[arm_name] = (frame, now_mono)
                    idx += 1
                    self._queue_indices[arm_name] = idx
                    if idx >= len(traj):
                        loop_t = self._loop_trajs.get(arm_name)
                        if loop_t:
                            self._queues[arm_name] = list(loop_t)
                            self._queue_indices[arm_name] = 1 if len(loop_t) > 1 else 0
                        else:
                            finished.append(arm_name)
                else:
                    loop_t = self._loop_trajs.get(arm_name)
                    if loop_t:
                        self._queues[arm_name] = list(loop_t)
                        self._queue_indices[arm_name] = 0
                    else:
                        finished.append(arm_name)
            for arm_name in finished:
                self._queues.pop(arm_name, None)
                self._queue_indices.pop(arm_name, None)
            if finished:
                acp_completed = self._complete_acp_for_arms_locked(finished)
            # 当仍有其他臂在流式下发时，已播完的臂继续保持上次下发末帧，避免回退到滞后的实测角造成回拉跳变
            if arm_updates:
                for other_name, (last_frame, last_mono) in self._last_sent_arm.items():
                    if other_name not in arm_updates and (now_mono - last_mono) < 2.0:
                        arm_updates[other_name] = last_frame
        for aid, res in acp_completed:
            self._fire_acp_async(aid, "completed", res)

        # 2. 若无队列任务，处理在线流式 control/eef（按臂独立 StreamTracker，支持双臂各自或同时视觉伺服）
        if not arm_updates:
            with self._obs_lock:
                stream_snap = {k: dict(v) for k, v in self._stream_eef_by_arm.items()}
            if not stream_snap:
                return None

            min_eef_ms: int | None = None
            for arm_name, st in stream_snap.items():
                tracker = self._trackers.get(arm_name)
                slv = self._solvers.get(arm_name)
                sl = self._arm_slices.get(arm_name)
                if tracker is None or slv is None or sl is None:
                    continue
                has_new = st["pose"] is not None and st["seq"] != st["last_seq"]
                target_pose = st["pose"] if has_new else None
                eef_ms = int(st["ms"])
                eef_seq = int(st["seq"])

                is_extrapolated = False
                if target_pose is None and eef_ms > 0:
                    # 15–30 Hz 视觉帧间隙有界速度前馈升频到 50–100 Hz，消除阶梯感
                    pred_pose = tracker.predict_target(now_mono)
                    if pred_pose is not None:
                        target_pose = pred_pose
                        is_extrapolated = True
                if target_pose is None:
                    continue

                offset = int(sl.get("offset", 0))
                count = int(sl.get("count", slv.dof))
                if len(live_state) < offset + count:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = "在线流模式缺少实时关节状态（state/joint），静默保持"
                    continue

                measured_arm = live_state[offset:offset + count]
                col_jmap = (
                    self._build_joint_map(arm_name, measured_arm, solver=slv)
                    if self._collision_checker is not None
                    else None
                )
                solved, reason = tracker.step(
                    target_pose,
                    measured_arm,
                    timestamp_s=now_mono,
                    is_extrapolated=is_extrapolated,
                    collision_checker=self._collision_checker,
                    collision_joint_map=col_jmap,
                )
                if not is_extrapolated:
                    with self._obs_lock:
                        cur_entry = self._stream_eef_by_arm.get(arm_name)
                        if cur_entry is not None and cur_entry["seq"] == eef_seq:
                            cur_entry["last_seq"] = eef_seq
                        if arm_name == self._default_arm:
                            self._last_stream_eef_seq = self._stream_eef_seq
                if solved is None:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = reason
                    continue
                if self._collision_checker is not None:
                    jmap = self._build_joint_map(arm_name, solved, solver=slv)
                    col = self._collision_checker.check(jmap, active_joints=slv.joint_names)
                    if col.colliding:
                        with self._lock:
                            self._reject_count += 1
                            self._last_reject_reason = col.reason
                        continue
                if eef_ms <= 0:
                    with self._lock:
                        self._reject_count += 1
                        self._last_reject_reason = "control/eef 缺少有效时间戳，静默保持"
                    continue
                arm_updates[arm_name] = solved
                min_eef_ms = eef_ms if min_eef_ms is None else min(min_eef_ms, eef_ms)

            if not arm_updates or min_eef_ms is None:
                return None
            # 在线流式控制同时依赖实时关节角与目标末端位姿，取二者较旧时间戳以防隐藏陈旧观测
            obs_ms = min(min_eef_ms, live_obs_ms)

        full_values = self._assemble_full_command(arm_updates, live_state)
        if full_values is None:
            return None
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._published += 1

        return build_message(
            seq=seq,
            values=full_values,
            mode="joint_position",
            dof=len(full_values),
            source="actucore:ik",
            stamp_ms=int(time.time() * 1000),
            obs_stamp_ms=obs_ms,
            ttl_ms=self._ttl_ms,
            priority=int(self._cfg.get("priority", 50)),
        )

    def _publish_pose_status(self):
        pose_pub = self._pose_publisher
        solver = self._solver
        if pose_pub is None or solver is None or self._pose_rate_hz <= 0:
            return
        now = time.monotonic()
        if self._last_pose_pub_mono and (now - self._last_pose_pub_mono) < (1.0 / self._pose_rate_hz):
            return
        try:
            data = self._current_pose_payload(solver)
        except KinematicsError:
            return
        if data is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(data, separators=(",", ":"))
        pose_pub.publish(msg)
        self._last_pose_pub_mono = now

    def _tick(self):
        publisher = self._publisher
        if publisher is None or not self._running:
            return
        self._publish_pose_status()
        cmd = self.next_command()
        if cmd is None:
            return
        from std_msgs.msg import String

        msg = String()
        msg.data = json.dumps(cmd, separators=(",", ":"))
        publisher.publish(msg)
