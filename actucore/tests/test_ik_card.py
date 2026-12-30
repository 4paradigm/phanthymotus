"""ActuCore IK 卡片契约、协商、多段 group 拼装与流式执行单元测试。"""

from __future__ import annotations

import json
import math
import time
import types

import pytest

from ik_fixtures import (
    ARM_JOINTS,
    SEVEN_DOF_URDF,
    dual_arm_with_gripper_descriptor as _dual_arm_with_gripper_descriptor,
    single_arm_descriptor as _single_arm_descriptor,
)
from plugins.ik import IKPlugin


def _now_ms(offset_ms: int = 0) -> int:
    return int(time.time() * 1000) + offset_ms


def _make_card(**cfg_overrides) -> IKPlugin:
    cfg = {
        "urdf_xml": SEVEN_DOF_URDF,
        "tip_link": "ee_link",
        "base_link": "base_link",
        "topic": "/actucore/ik/cmd",
    }
    cfg.update(cfg_overrides)
    return IKPlugin(cfg, executor=None)


def test_card_schema_contract():
    card = _make_card()
    assert "_" not in card.PREFIX
    tools = card.get_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool["name"] == "ik"
    assert tool["type"] == "processor"
    actions = tool["inputSchema"]["properties"]["action"]["enum"]
    assert "info" in actions
    assert "get_pose" in actions
    assert "solve" not in actions and "solve_sequence" not in actions
    assert "move_to" in actions and "move_by" in actions and "execute_sequence" in actions
    assert tool["inputSchema"]["x-hooks"]["on_interrupt_all"]["action"] == "interrupt"
    assert tool["topic_out"][0]["format"] == "control/joint"
    assert tool["topic_out"][0]["topic"] == "/actucore/ik/cmd"
    assert tool["topic_out"][1]["format"] == "state/eef"
    assert tool["topic_out"][1]["topic"] == "/actucore/ik/eef_pose"
    assert any(p["format"] == "sensor/skeleton" for p in tool["topic_in"])
    assert not any(p["format"] == "state/joint" for p in tool["topic_in"])
    assert any(p["format"] == "control/eef" for p in tool["topic_in"])


def test_start_rejects_missing_or_wrong_descriptor_and_relative_topic():
    card = _make_card()
    res_no_desc = card.dispatch("ik", {"action": "start"})
    assert res_no_desc["ok"] is False

    twist_desc = _single_arm_descriptor()
    twist_desc["mode"] = "twist"
    res_twist = card.dispatch("ik", {"action": "start", "control_interface": twist_desc})
    assert res_twist["ok"] is False
    assert "twist" in res_twist["error"]

    res_rel = card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(),
        "input_topic": "relative/topic",
    })
    assert res_rel["ok"] is False
    assert "绝对路径" in res_rel["error"]


def test_move_to_and_execute_sequence_fail_closed_before_enqueue():
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topics": ["/rm75/joint_state"],
    })["state"] == "running"
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "values": q0,
        "stamp_ms": _now_ms(),
    })))
    p0 = list(card._solver.forward(q0))
    unreachable = [p0[0] + 5.0, p0[1], p0[2]]

    res_mv = card.dispatch("ik", {"action": "move_to", "pose": unreachable})
    assert res_mv["ok"] is False
    assert card.next_command() is None

    res_seq = card.dispatch("ik", {"action": "execute_sequence", "poses": [p0[:3], unreachable]})
    assert res_seq["ok"] is False
    assert card.next_command() is None


def test_move_to_and_execute_sequence_emit_motus_control_v1():
    card = _make_card()
    started = card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topics": ["/rm75/joint_state"],
    })
    assert started["state"] == "running"

    # 没有实时关节状态时拒绝盲目 move_to
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    p0 = list(card._solver.forward(q0))
    p1 = [p0[0] + 0.05, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6]]
    res_blind = card.dispatch("ik", {"action": "move_to", "pose": p1})
    assert res_blind["ok"] is False

    # 注入 state/joint 观测后再执行 move_to
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "values": q0,
        "stamp_ms": _now_ms(),
    })))
    res_move = card.dispatch("ik", {"action": "move_to", "pose": p1})
    assert res_move["ok"] is True
    assert res_move["steps"] >= 2

    cmds = []
    while True:
        cmd = card.next_command()
        if cmd is None:
            break
        cmds.append(cmd)
    assert len(cmds) == res_move["steps"]
    assert cmds[0]["schema"] == "motus.control/1"
    assert cmds[0]["mode"] == "joint_position"
    assert cmds[0]["dof"] == 7
    assert cmds[0]["source"] == "actucore:ik"
    assert cmds[-1]["seq"] == len(cmds)

    # interrupt 清空队列后不再发指令
    card.dispatch("ik", {"action": "execute_sequence", "poses": [p0, p1]})
    card.dispatch("ik", {"action": "interrupt"})
    assert card.next_command() is None


def test_multigroup_servo_preserves_non_ik_joints():
    """复用双臂+夹爪 servo 卡片时，IK 只解选中 arm_group，其余槽位保持实测值。"""
    card = _make_card(arm_group="arm_l")
    started = card.dispatch("ik", {
        "action": "start",
        "control_interface": _dual_arm_with_gripper_descriptor(30.0),
    })
    assert started["state"] == "running"
    assert started["dof"] == 16
    assert started["arm_group"] == "arm_l"

    # 16 维实测状态：arm_l(0..6) + gripper_l(0.75) + arm_r(8..14) + gripper_r(0.25)
    q_arm_l = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    q_arm_r = [0.3, -0.2, 0.4, 0.6, -0.1, 0.2, 0.5]
    full_state = q_arm_l + [0.75] + q_arm_r + [0.25]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "values": full_state,
        "stamp_ms": _now_ms(),
    })))

    p0 = list(card._solver.forward(q_arm_l))
    p1 = [p0[0] + 0.03, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6]]
    res = card.dispatch("ik", {"action": "move_to", "pose": p1})
    assert res["ok"] is True

    cmd = card.next_command()
    assert cmd is not None
    assert cmd["dof"] == 16
    # 非 IK 段严格保持实测值
    assert cmd["values"][7] == pytest.approx(0.75)
    assert cmd["values"][8:15] == pytest.approx(q_arm_r)
    assert cmd["values"][15] == pytest.approx(0.25)


def test_streaming_eef_input_and_fail_closed_silence():
    card = _make_card()
    card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
    })
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    p0 = list(card._solver.forward(q0))
    t0 = _now_ms(-50)
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q0, "stamp_ms": t0})))

    # 正常流式 eef_pose
    p1 = [p0[0] + 0.02, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6]]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": p1,
        "obs_stamp_ms": t0 + 20,
    })))
    cmd = card.next_command()
    assert cmd is not None
    # 流式模式取 min(eef_ms, joint_ms)，不隐藏陈旧关节观测
    assert cmd["obs_stamp_ms"] == t0

    # 不可达流式 eef_pose → 静默不发并记入 reject_count
    bad = [p0[0] + 5.0, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6]]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": bad,
        "obs_stamp_ms": t0 + 40,
    })))
    assert card.next_command() is None
    info = card.dispatch("ik", {"action": "info"})
    assert info["reject_count"] >= 1
    assert info["last_reject_reason"] != ""


def test_subscriptions_use_best_effort_qos_and_add_node_last(monkeypatch):
    """确认订阅与发布都用 BEST_EFFORT，且所有实体建完后再把 node 交给 executor。"""
    events = []
    qos_profiles = []

    class FakeNode:
        def __init__(self, name):
            events.append(("init", name))

        def create_publisher(self, msg_type, topic, qos):
            events.append(("pub", topic))
            qos_profiles.append(qos)
            return object()

        def create_timer(self, period, cb):
            events.append(("timer", period))
            return object()

        def create_subscription(self, msg_type, topic, cb, qos):
            events.append(("sub", topic))
            qos_profiles.append(qos)
            return object()

        def destroy_node(self):
            events.append(("destroy",))

    class FakeExecutor:
        def add_node(self, node):
            events.append(("add_node",))

        def remove_node(self, node):
            events.append(("remove_node",))

    import sys
    fake_node_mod = types.ModuleType("rclpy.node")
    fake_node_mod.Node = FakeNode
    monkeypatch.setitem(sys.modules, "rclpy.node", fake_node_mod)

    card = IKPlugin(
        {"urdf_xml": SEVEN_DOF_URDF, "tip_link": "ee_link", "base_link": "base_link"},
        executor=FakeExecutor(),
    )
    res = card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topics": ["/rm75/joint_state", "/actucore/vla/cmd"],
    })
    assert res["state"] == "running"
    assert events[-1] == ("add_node",)
    assert len(qos_profiles) == 4
    for qos in qos_profiles:
        assert qos.reliability == "best_effort"

    card.dispatch("ik", {"action": "stop"})
    assert ("remove_node",) in events
    assert ("destroy",) in events


def test_get_pose_and_data_json_pose_status_output():
    card = _make_card()
    card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
    })
    # 未收到实时 state/joint 时 get_pose 应明确报错，不编造零位
    missing = card.dispatch("ik", {"action": "get_pose"})
    assert missing["ok"] is False

    # 传入显式 joints 可离线正解查询
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    offline = card.dispatch("ik", {"action": "get_pose", "joints": q0})
    assert offline["ok"] is True
    assert offline["frame"] == "base_link"
    assert offline["tip_link"] == "ee_link"
    assert len(offline["pose"]) == 7
    assert offline["workspace"]["max_reach_m"] == pytest.approx(0.78, abs=1e-3)

    # 注入实时 state/joint 后 get_pose、info 和 data/json 话题均返回真实末端位姿
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q0, "stamp_ms": 2000})))
    live = card.dispatch("ik", {"action": "get_pose"})
    assert live["ok"] is True
    assert live["pose"] == pytest.approx(offline["pose"])
    assert live["stamp_ms"] == 2000

    info = card.dispatch("ik", {"action": "info"})
    assert info["current_pose"] == pytest.approx(offline["pose"])
    assert info["workspace"]["max_reach_m"] == pytest.approx(0.78, abs=1e-3)

    published_pose_msgs = []
    card._pose_publisher = types.SimpleNamespace(publish=lambda msg: published_pose_msgs.append(msg))
    card._publish_pose_status()
    assert len(published_pose_msgs) == 1
    payload = json.loads(published_pose_msgs[0].data)
    assert payload["frame"] == "base_link"
    assert payload["pose"] == pytest.approx(offline["pose"])
    assert payload["workspace"]["max_reach_m"] == pytest.approx(0.78, abs=1e-3)


def test_start_fetches_urdf_from_downstream_urdf_topic(monkeypatch):
    """未配置 urdf_path/urdf_xml 时，自动从 control_interface.urdf_topic 拉取 TRANSIENT_LOCAL URDF。"""
    import sys

    sub_qos = []

    class FakeNode:
        def __init__(self, name):
            self.name = name
            self._cb = None

        def create_publisher(self, msg_type, topic, qos):
            return types.SimpleNamespace(publish=lambda msg: None)

        def create_timer(self, period, cb):
            return object()

        def create_subscription(self, msg_type, topic, cb, qos):
            sub_qos.append((topic, qos))
            self._cb = cb
            return object()

        def destroy_node(self):
            pass

    class FakeExecutor:
        def add_node(self, node):
            if node.name == "actucore_ik_urdf_fetch" and node._cb is not None:
                node._cb(types.SimpleNamespace(data=SEVEN_DOF_URDF))

        def remove_node(self, node):
            pass

    fake_node_mod = types.ModuleType("rclpy.node")
    fake_node_mod.Node = FakeNode
    monkeypatch.setitem(sys.modules, "rclpy.node", fake_node_mod)

    desc = _single_arm_descriptor(30.0)
    desc["urdf_topic"] = "/kuavo/arm_servo/urdf"
    card = IKPlugin({"tip_link": "ee_link", "base_link": "base_link"}, executor=FakeExecutor())
    res = card.dispatch("ik", {"action": "start", "control_interface": desc})
    assert res["state"] == "running"
    assert res["tip_link"] == "ee_link"
    assert any(t == "/kuavo/arm_servo/urdf" and q.durability == "transient_local" for t, q in sub_qos)
    card.dispatch("ik", {"action": "stop"})


def test_zero_config_dual_arm_auto_loads_both_arms_and_infers_tips():
    """不填 arm_group、不填 tip_link，双臂机器人直接启动并支持分别控制左右臂。"""
    def _arm_xml(side: str, y_sign: float) -> str:
        return f"""
        <link name="zarm_{side}1_link"/><link name="zarm_{side}2_link"/><link name="zarm_{side}3_link"/>
        <link name="zarm_{side}4_link"/><link name="zarm_{side}5_link"/><link name="zarm_{side}6_link"/>
        <link name="zarm_{side}7_link"/><link name="zarm_{side}7_end_effector"/>
        <joint name="zarm_{side}1_joint" type="revolute">
          <parent link="waist_yaw_link"/><child link="zarm_{side}1_link"/>
          <origin xyz="0 {0.2 * y_sign} 0.2" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-2.8" upper="2.8"/>
        </joint>
        <joint name="zarm_{side}2_joint" type="revolute">
          <parent link="zarm_{side}1_link"/><child link="zarm_{side}2_link"/>
          <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/><limit lower="-2.2" upper="2.2"/>
        </joint>
        <joint name="zarm_{side}3_joint" type="revolute">
          <parent link="zarm_{side}2_link"/><child link="zarm_{side}3_link"/>
          <origin xyz="0 0 -0.25" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/>
        </joint>
        <joint name="zarm_{side}4_joint" type="revolute">
          <parent link="zarm_{side}3_link"/><child link="zarm_{side}4_link"/>
          <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-2.4" upper="2.4"/>
        </joint>
        <joint name="zarm_{side}5_joint" type="revolute">
          <parent link="zarm_{side}4_link"/><child link="zarm_{side}5_link"/>
          <origin xyz="0 0 -0.25" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/>
        </joint>
        <joint name="zarm_{side}6_joint" type="revolute">
          <parent link="zarm_{side}5_link"/><child link="zarm_{side}6_link"/>
          <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2"/>
        </joint>
        <joint name="zarm_{side}7_joint" type="revolute">
          <parent link="zarm_{side}6_link"/><child link="zarm_{side}7_link"/>
          <origin xyz="0 0 -0.1" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14"/>
        </joint>
        <joint name="zarm_{side}7_end_effector_joint" type="fixed">
          <parent link="zarm_{side}7_link"/><child link="zarm_{side}7_end_effector"/>
          <origin xyz="0 0 -0.05" rpy="0 0 0"/>
        </joint>"""

    urdf_text = f'<robot name="dual_arm"><link name="waist_yaw_link"/>{_arm_xml("l", 1.0)}{_arm_xml("r", -1.0)}</robot>'
    names = [f"zarm_{s}{i}_joint" for s in ("l", "r") for i in range(1, 8)]
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 14,
        "joint_names": names,
        "units": {"angle": "rad", "time": "s"},
        "frame": "waist_yaw_link",
        "groups": [
            {"name": "arm_l", "offset": 0, "count": 7, "unit": "rad", "resource": "arm_l"},
            {"name": "arm_r", "offset": 7, "count": 7, "unit": "rad", "resource": "arm_r"},
        ],
        "limits": {
            "lower": [-3.0] * 14,
            "upper": [3.0] * 14,
            "max_velocity": [1.0] * 14,
            "max_delta_per_step": [0.05] * 14,
        },
        "rate": {"expected_hz": 20.0, "max_hz": 50.0, "watchdog_ms": 300, "max_obs_age_ms": 500},
    }
    # 完全零配置（不填 arm_group / tip_link / urdf_path）
    card = IKPlugin({}, executor=None)
    assert set(card.get_tools()[0]["configSchema"]["properties"]) == {"arm_group", "tip_link", "urdf_path"}

    res = card.dispatch("ik", {"action": "start", "control_interface": desc, "urdf_xml": urdf_text})
    assert res["state"] == "running"
    assert res["arms"]["arm_l"]["tip_link"] == "zarm_l7_end_effector"
    assert res["arms"]["arm_r"]["tip_link"] == "zarm_r7_end_effector"

    # 注入 14 维实时状态，验证 get_pose 一次返回左右双臂
    q_state = [0.1, 0.2, 0.0, -0.8, 0.0, 0.3, 0.0, 0.1, -0.2, 0.0, -0.8, 0.0, 0.3, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q_state, "stamp_ms": _now_ms()})))
    gp = card.dispatch("ik", {"action": "get_pose"})
    assert gp["ok"] is True
    assert set(gp["arms"]) == {"arm_l", "arm_r"}

    # 控右臂 arm_r 时，左臂 0..6 严格保持原值
    p_r = list(gp["arms"]["arm_r"]["pose"])
    p_r[0] += 0.02
    mv = card.dispatch("ik", {"action": "move_to", "arm": "arm_r", "pose": p_r})
    assert mv["ok"] is True and mv["arm"] == "arm_r"
    cmd = card.next_command()
    assert cmd is not None
    assert cmd["values"][0:7] == pytest.approx(q_state[0:7])

    # 验证动态 enum 与自然别名（left / 右臂）
    arm_schema = card.get_tools()[0]["inputSchema"]["properties"]["arm"]
    assert arm_schema["enum"] == ["arm_l", "arm_r"]
    assert card.dispatch("ik", {"action": "get_pose", "arm": "左臂"})["arm"] == "arm_l"
    assert card.dispatch("ik", {"action": "get_pose", "arm": "right"})["arm"] == "arm_r"

    # 验证 3 维仅位置模式 + 双臂同步并发执行（两队列互不覆盖、同帧合并输出）
    card.dispatch("ik", {"action": "interrupt"})
    p_l_3d = [gp["arms"]["arm_l"]["pose"][0] + 0.06, gp["arms"]["arm_l"]["pose"][1], gp["arms"]["arm_l"]["pose"][2] + 0.05]
    p_r_3d = [gp["arms"]["arm_r"]["pose"][0] + 0.06, gp["arms"]["arm_r"]["pose"][1], gp["arms"]["arm_r"]["pose"][2] + 0.05]
    mv_l = card.dispatch("ik", {"action": "move_to", "arm": "left", "pose": p_l_3d})
    mv_r = card.dispatch("ik", {"action": "move_to", "arm": "right", "pose": p_r_3d})
    assert mv_l["ok"] is True and mv_r["ok"] is True
    # 模拟持续 30 Hz 实测流，避免慢速容器环境下两次 IK 求解耗时超过 max_obs_age_ms
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q_state, "stamp_ms": _now_ms()})))
    last_cmd = None
    while True:
        c = card.next_command()
        if c is None:
            break
        last_cmd = c
    assert last_cmd is not None
    # 两臂均从初始角度发生真实位移（没有互相覆盖）
    assert any(abs(a - b) > 1e-3 for a, b in zip(last_cmd["values"][0:7], q_state[0:7]))
    assert any(abs(a - b) > 1e-3 for a, b in zip(last_cmd["values"][7:14], q_state[7:14]))

    # 验证 move_by：相对平移（3D）与相对旋转（7D）以及全零拒收
    assert card.dispatch("ik", {"action": "move_by", "arm": "arm_l"})["ok"] is False
    mb_pos = card.dispatch("ik", {"action": "move_by", "arm": "左臂", "dx": 0.04, "dz": 0.03})
    assert mb_pos["ok"] is True
    assert mb_pos["arm"] == "arm_l"
    assert len(mb_pos["target_pose"]) == 3
    assert mb_pos["target_pose"][0] == pytest.approx(gp["arms"]["arm_l"]["pose"][0] + 0.04, abs=1e-4)
    assert mb_pos["target_pose"][2] == pytest.approx(gp["arms"]["arm_l"]["pose"][2] + 0.03, abs=1e-4)

    mb_rot = card.dispatch("ik", {"action": "move_by", "arm": "right", "dyaw": 0.15})
    assert mb_rot["ok"] is True
    assert mb_rot["arm"] == "arm_r"
    assert len(mb_rot["target_pose"]) == 7

    # 验证单次调用同步双臂 move_to(arms=...) 与 execute_sequence(arms=...)
    card.dispatch("ik", {"action": "interrupt"})
    mv_both = card.dispatch("ik", {
        "action": "move_to",
        "arms": {"arm_l": p_l_3d, "arm_r": p_r_3d},
    })
    assert mv_both["ok"] is True, mv_both
    assert set(mv_both["arms"]) == {"arm_l", "arm_r"}
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q_state, "stamp_ms": _now_ms()})))
    last_sync = None
    while True:
        c = card.next_command()
        if c is None:
            break
        last_sync = c
    assert last_sync is not None
    assert any(abs(a - b) > 1e-3 for a, b in zip(last_sync["values"][0:7], q_state[0:7]))
    assert any(abs(a - b) > 1e-3 for a, b in zip(last_sync["values"][7:14], q_state[7:14]))

    seq_both = card.dispatch("ik", {
        "action": "execute_sequence",
        "arms": {"左臂": [p_l_3d], "右臂": [p_r_3d]},
    })
    assert seq_both["ok"] is True, seq_both
    assert set(seq_both["arms"]) == {"arm_l", "arm_r"}

    # 验证自碰撞拦截：把左臂伸向躯干/右臂方向（y = -0.15）应被 fail-closed 拒收
    card.dispatch("ik", {"action": "interrupt"})
    collide_target = [0.05, -0.18, -0.15]
    mv_col = card.dispatch("ik", {"action": "move_to", "arm": "arm_l", "pose": collide_target})
    assert mv_col["ok"] is False
    assert "自碰撞" in mv_col["error"] or "未收敛" in mv_col["error"]


def test_move_to_is_always_non_blocking_and_has_no_wait_param():
    card = _make_card()
    card._post_acp = lambda *a, **kw: None
    tool = card.get_tools()[0]
    assert "wait" not in tool["inputSchema"]["properties"]
    for spec in tool["inputSchema"]["x-action-params"].values():
        assert "wait" not in spec["params"]

    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"
    q_state = [0.1, 0.5, 0.0, 0.8, 0.0, -0.4, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "values": q_state,
        "stamp_ms": _now_ms(),
    })))
    p0 = card._solver.forward(q_state)
    target = [p0[0] + 0.04, p0[1], p0[2]]

    # 即使在线定时器存在且传入 wait=True，也不阻塞 dispatch，立即返回 action_id
    card._timer = object()
    res = card.dispatch("ik", {"action": "move_to", "pose": target, "wait": True})
    assert res["ok"] is True
    assert res["status"] == "running"
    assert res["action_id"].startswith("ik_")
    assert card._queues
    card.dispatch("ik", {"action": "interrupt"})
    card._timer = None


def test_preempting_move_to_uses_active_command_seed():
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"
    q_state = [0.1, 0.5, 0.0, 0.8, 0.0, -0.4, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "values": q_state,
        "stamp_ms": _now_ms(),
    })))
    p0 = card._solver.forward(q_state)

    # 先发第一条轨迹并消费几帧（不更新实测关节状态，模拟实测滞后）
    res1 = card.dispatch("ik", {"action": "move_to", "pose": [p0[0] + 0.05, p0[1], p0[2]], "wait": False})
    assert res1["ok"] is True
    sent = None
    for _ in range(5):
        cmd = card.next_command()
        assert cmd is not None
        sent = tuple(cmd["values"])
    assert sent is not None and sent != tuple(q_state)

    # 中途覆写新目标：新轨迹首帧应无缝衔接当前正在下发的指令帧 sent，而非滞后的 q_state
    res2 = card.dispatch("ik", {"action": "move_to", "pose": [p0[0] + 0.02, p0[1] + 0.03, p0[2]], "wait": False})
    assert res2["ok"] is True, res2
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q_state, "stamp_ms": _now_ms()})))
    next_cmd = card.next_command()
    assert next_cmd is not None
    assert all(abs(a - b) < 1e-6 for a, b in zip(next_cmd["values"], sent))


def test_accepts_sensor_skeleton_and_named_full_body_joint_state():
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"

    # 1. sensor/skeleton（valid=False 应被忽略）
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "valid": False,
        "joints": [{"name": n, "q": 0.0} for n in ARM_JOINTS],
    })))
    assert card.dispatch("ik", {"action": "get_pose"})["ok"] is False

    # 2. sensor/skeleton（乱序全身关节 + 额外腿/头关节，应按 joint_names 精确对齐）
    expected = [0.1, 0.2, -0.1, 0.4, 0.05, -0.2, 0.15]
    shuffled = [{"name": "leg_1_joint", "q": 0.9}] + [
        {"name": n, "q": v} for n, v in reversed(list(zip(ARM_JOINTS, expected)))
    ] + [{"name": "head_yaw_joint", "q": -0.3}]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "valid": True,
        "joints": shuffled,
        "stamp_ms": 1700000001000,
    })))
    gp = card.dispatch("ik", {"action": "get_pose"})
    assert gp["ok"] is True
    assert gp["joints"] == pytest.approx(expected)
    assert "body_landmarks_m" in gp
    assert "shoulder" in gp["body_landmarks_m"]
    assert "elbow" in gp["body_landmarks_m"]
    assert "eef" in gp["body_landmarks_m"]

    # 3. 带 names + positions 的全身 state/joint
    expected2 = [0.2, 0.3, 0.0, 0.5, -0.1, -0.3, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ["waist_joint", *reversed(ARM_JOINTS)],
        "positions": [0.11, *reversed(expected2)],
        "stamp_ms": 1700000002000,
    })))
    gp2 = card.dispatch("ik", {"action": "get_pose"})
    assert gp2["ok"] is True
    assert gp2["joints"] == pytest.approx(expected2)


def test_move_j_and_move_arc_primitives():
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": q0,
        "stamp_ms": 1700000001000,
    })))
    p0 = list(card._solver.forward(q0))

    # 1. MoveJ 显式关节空间点到点
    res_j = card.dispatch("ik", {
        "action": "move_to",
        "pose": [p0[0] - 0.04, p0[1] + 0.05, p0[2] - 0.03],
        "mode": "joint",
    })
    assert res_j["ok"] is True, res_j
    assert res_j["motion_mode"] == "joint"
    assert len(res_j["end_pose"]) == 3
    assert res_j["steps"] >= 2

    # 2. MoveC 圆心+半径画圆（YZ 身前平面）
    card.dispatch("ik", {"action": "interrupt"})
    res_circle = card.dispatch("ik", {
        "action": "move_arc",
        "center": [p0[0], p0[1], p0[2]],
        "radius": 0.03,
        "plane": "yz",
        "angle_deg": 360,
    })
    assert res_circle["ok"] is True, res_circle
    assert res_circle["motion_mode"] == "arc"
    assert res_circle["arc_points"] >= 16

    # 3. MoveC 三点定弧（via + target）及共线拒收
    card.dispatch("ik", {"action": "interrupt"})
    res_3pt = card.dispatch("ik", {
        "action": "move_arc",
        "via": [p0[0], p0[1] + 0.03, p0[2] + 0.03],
        "target": [p0[0], p0[1] + 0.06, p0[2]],
    })
    assert res_3pt["ok"] is True, res_3pt
    assert res_3pt["motion_mode"] == "arc"

    res_collinear = card.dispatch("ik", {
        "action": "move_arc",
        "via": [p0[0], p0[1] + 0.02, p0[2]],
        "target": [p0[0], p0[1] + 0.04, p0[2]],
    })
    assert res_collinear["ok"] is False
    assert "共线" in res_collinear["error"]


def test_move_joints_and_get_pose_degrees_and_dual_arm_sync():
    # 1. 单臂：get_pose 暴露 joints_deg / joint_limits_deg，move_joints 支持 deltas_deg / targets_deg 与限位拒收
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    q0 = [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": q0,
        "stamp_ms": 1700000001000,
    })))

    gp = card.dispatch("ik", {"action": "get_pose"})
    assert gp["ok"] is True
    assert set(gp["joints_deg"]) == set(ARM_JOINTS)
    assert set(gp["joint_limits_deg"]) == set(ARM_JOINTS)
    assert set(gp["joint_axes"]) == set(ARM_JOINTS)
    assert gp["joints_deg"]["j4"] == pytest.approx(round(math.degrees(0.5), 1))

    # 相对增量微调单关节（度）
    res_delta = card.dispatch("ik", {
        "action": "move_joints",
        "deltas_deg": {"j7": 30.0},
    })
    assert res_delta["ok"] is True, res_delta
    assert res_delta["motion_mode"] == "move_joints"
    assert res_delta["end_joints_deg"]["j7"] == pytest.approx(30.0, abs=0.2)
    assert res_delta["end_joints_deg"]["j4"] == pytest.approx(gp["joints_deg"]["j4"], abs=0.2)
    # 短微调应有 >= 0.4s 缓冲
    assert res_delta["duration_s"] >= 0.4

    # 未知关节名 / 超限位均 fail-closed 拒收
    res_bad_name = card.dispatch("ik", {
        "action": "move_joints",
        "deltas_deg": {"nonexistent_joint": 10.0},
    })
    assert res_bad_name["ok"] is False
    assert "未知关节名" in res_bad_name["error"]

    res_bad_lim = card.dispatch("ik", {
        "action": "move_joints",
        "targets_deg": {"j4": 300.0},
    })
    assert res_bad_lim["ok"] is False
    assert "超过上限" in res_bad_lim["error"]

    # 2. 双臂同步时长对齐（sync_duration=True 同起同落 vs sync_duration=False 各自独立）
    dual_urdf = """<?xml version="1.0"?>
    <robot name="dual_test">
      <link name="base_link"/>
      <link name="l1_l"/><link name="l2_l"/><link name="l3_l"/><link name="l_ee"/>
      <link name="r1_l"/><link name="r2_l"/><link name="r3_l"/><link name="r_ee"/>
      <joint name="l1" type="revolute"><parent link="base_link"/><child link="l1_l"/>
        <origin xyz="0 0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l2" type="revolute"><parent link="l1_l"/><child link="l2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l3" type="revolute"><parent link="l2_l"/><child link="l3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l_tip" type="fixed"><parent link="l3_l"/><child link="l_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
      <joint name="r1" type="revolute"><parent link="base_link"/><child link="r1_l"/>
        <origin xyz="0 -0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r2" type="revolute"><parent link="r1_l"/><child link="r2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r3" type="revolute"><parent link="r2_l"/><child link="r3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r_tip" type="fixed"><parent link="r3_l"/><child link="r_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
    </robot>"""
    dual_joints = ["l1", "l2", "l3", "r1", "r2", "r3"]
    dual_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 6,
        "joint_names": dual_joints,
        "units": {"angle": "rad", "time": "s"},
        "limits": {
            "lower": [-2.5] * 6,
            "upper": [2.5] * 6,
            "max_velocity": [1.0] * 6,
            "max_delta_per_step": [1.0 / 30.0] * 6,
        },
        "rate": {"expected_hz": 30.0, "min_hz": 10.0, "max_hz": 100.0},
        "frame": "base_link",
        "groups": [
            {"name": "arm_l", "offset": 0, "count": 3, "unit": "rad"},
            {"name": "arm_r", "offset": 3, "count": 3, "unit": "rad"},
        ],
    }
    dual_card = IKPlugin({"urdf_xml": dual_urdf, "rate_hz": 30.0}, executor=None)
    assert dual_card.dispatch("ik", {
        "action": "start",
        "control_interface": dual_desc,
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    dual_card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": dual_joints,
        "positions": [0.0] * 6,
        "stamp_ms": 1700000002000,
    })))

    # 左臂转 10°（很快），右臂转 90°（较慢）
    res_sync = dual_card.dispatch("ik", {
        "action": "move_joints",
        "arms": {
            "arm_l": {"deltas_deg": {"l1": 10.0}},
            "arm_r": {"deltas_deg": {"r1": 90.0}},
        },
        "sync_duration": True,
    })
    assert res_sync["ok"] is True, res_sync
    assert res_sync["sync_duration"] is True
    assert res_sync["arms"]["arm_l"]["steps"] == res_sync["arms"]["arm_r"]["steps"]

    dual_card.dispatch("ik", {"action": "interrupt"})
    res_async = dual_card.dispatch("ik", {
        "action": "move_joints",
        "arms": {
            "arm_l": {"deltas_deg": {"l1": 10.0}},
            "arm_r": {"deltas_deg": {"r1": 90.0}},
        },
        "sync_duration": False,
    })
    assert res_async["ok"] is True, res_async
    assert res_async["sync_duration"] is False
    assert res_async["arms"]["arm_l"]["steps"] < res_async["arms"]["arm_r"]["steps"]

    # 3. execute_sequence.arms 异构同步：左臂圆弧字典 + 右臂折线列表，同起同落
    dual_card.dispatch("ik", {"action": "interrupt"})
    q_init = [-0.6, 0.3, -0.8, -0.6, -0.3, -0.8]
    dual_card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": dual_joints,
        "positions": q_init,
        "stamp_ms": 1700000003000,
    })))
    pl = list(dual_card._solvers["arm_l"].forward(q_init[:3])[:3])
    pr = list(dual_card._solvers["arm_r"].forward(q_init[3:])[:3])
    res_mixed = dual_card.dispatch("ik", {
        "action": "execute_sequence",
        "arms": {
            "arm_l": {"center": [pl[0], pl[1], pl[2]], "radius": 0.03, "plane": "yz", "angle_deg": 360},
            "arm_r": [
                [pr[0], pr[1] - 0.03, pr[2]],
                [pr[0], pr[1] - 0.03, pr[2] + 0.03],
                [pr[0], pr[1], pr[2] + 0.03],
                [pr[0], pr[1], pr[2]],
            ],
        },
    })
    assert res_mixed["ok"] is True, res_mixed
    assert res_mixed["arms"]["arm_l"]["motion_mode"] == "arc"
    assert res_mixed["arms"]["arm_r"]["motion_mode"] == "linear"
    assert res_mixed["arms"]["arm_l"]["steps"] == res_mixed["arms"]["arm_r"]["steps"]


def test_queued_command_preserves_live_obs_stamp_and_back_to_back_seed_continuity():
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    q0 = [0.1, 0.5, 0.0, 0.8, 0.0, -0.4, 0.0]
    obs_ts = _now_ms(-30)
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": q0,
        "stamp_ms": obs_ts,
    })))

    # 1. 队列下发的 obs_stamp_ms 必须反映真实关节观测时间戳，不能伪造为 now_ms
    res1 = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": 5.0}, "wait": False})
    assert res1["ok"] is True, res1
    last_cmd = None
    for _ in range(200):
        cmd = card.next_command()
        if cmd is None:
            break
        assert cmd["obs_stamp_ms"] == obs_ts
        last_cmd = cmd
    assert last_cmd is not None

    # 2. 刚播完第一段轨迹（< 0.5s）紧接着下发第二段，且实测关节仍滞后 0.08 rad：
    #    新轨迹首帧应无缝衔接上一拍末帧 last_cmd["values"]，避免撞上下游 max_delta_per_step
    res2 = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": 5.0}, "wait": False})
    assert res2["ok"] is True, res2
    first_of_second = card.next_command()
    assert first_of_second is not None
    assert first_of_second["values"] == pytest.approx(last_cmd["values"], abs=1e-6)


def test_speed_scale_and_multi_arm_move_to_elbow_pose():
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    q0 = [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": q0,
        "stamp_ms": 1700000001000,
    })))

    # 1. speed_scale 校验（拒绝 >1.0 或 <0.1）与减速拉长时长
    assert card.dispatch("ik", {
        "action": "move_joints", "deltas_deg": {"j1": 60.0}, "speed_scale": 1.5,
    })["ok"] is False
    assert card.dispatch("ik", {
        "action": "move_joints", "deltas_deg": {"j1": 60.0}, "speed_scale": 0.05,
    })["ok"] is False

    fast = card.dispatch("ik", {
        "action": "move_joints", "deltas_deg": {"j1": 60.0}, "speed_scale": 1.0,
    })
    card.dispatch("ik", {"action": "interrupt"})
    slow = card.dispatch("ik", {
        "action": "move_joints", "deltas_deg": {"j1": 60.0}, "speed_scale": 0.5,
    })
    assert fast["ok"] is True and slow["ok"] is True
    assert slow["steps"] > fast["steps"] * 1.8

    # 2. 多臂 move_to 支持每臂传 {"pose": [...], "elbow_pose": [...]}
    dual_urdf = """<?xml version="1.0"?>
    <robot name="dual_elbow">
      <link name="base_link"/>
      <link name="l1_l"/><link name="l2_l"/><link name="l3_l"/><link name="l4_l"/><link name="l_ee"/>
      <link name="r1_l"/><link name="r2_l"/><link name="r3_l"/><link name="r4_l"/><link name="r_ee"/>
      <joint name="l1" type="revolute"><parent link="base_link"/><child link="l1_l"/>
        <origin xyz="0 0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l2" type="revolute"><parent link="l1_l"/><child link="l2_l"/>
        <origin xyz="0 0 0"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l3" type="revolute"><parent link="l2_l"/><child link="l3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l4" type="revolute"><parent link="l3_l"/><child link="l4_l"/>
        <origin xyz="0 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l_tip" type="fixed"><parent link="l4_l"/><child link="l_ee"/>
        <origin xyz="0 0 -0.2"/></joint>
      <joint name="r1" type="revolute"><parent link="base_link"/><child link="r1_l"/>
        <origin xyz="0 -0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r2" type="revolute"><parent link="r1_l"/><child link="r2_l"/>
        <origin xyz="0 0 0"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r3" type="revolute"><parent link="r2_l"/><child link="r3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r4" type="revolute"><parent link="r3_l"/><child link="r4_l"/>
        <origin xyz="0 0 0"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r_tip" type="fixed"><parent link="r4_l"/><child link="r_ee"/>
        <origin xyz="0 0 -0.2"/></joint>
    </robot>"""
    dual_joints = ["l1", "l2", "l3", "l4", "r1", "r2", "r3", "r4"]
    dual_desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 8,
        "joint_names": dual_joints,
        "units": {"angle": "rad", "time": "s"},
        "limits": {
            "lower": [-2.5] * 8,
            "upper": [2.5] * 8,
            "max_velocity": [1.0] * 8,
            "max_delta_per_step": [1.0 / 30.0] * 8,
        },
        "rate": {"expected_hz": 30.0, "min_hz": 10.0, "max_hz": 100.0},
        "frame": "base_link",
        "groups": [
            {"name": "arm_l", "offset": 0, "count": 4, "unit": "rad"},
            {"name": "arm_r", "offset": 4, "count": 4, "unit": "rad"},
        ],
    }
    dual_card = IKPlugin({"urdf_xml": dual_urdf, "rate_hz": 30.0}, executor=None)
    assert dual_card.dispatch("ik", {
        "action": "start",
        "control_interface": dual_desc,
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    q_init = [-0.5, 0.3, 0.0, -0.8, -0.5, -0.3, 0.0, -0.8]
    dual_card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": dual_joints,
        "positions": q_init,
        "stamp_ms": 1700000003000,
    })))
    pl = list(dual_card._solvers["arm_l"].forward(q_init[:4])[:3])
    pr = list(dual_card._solvers["arm_r"].forward(q_init[4:])[:3])
    res_dual = dual_card.dispatch("ik", {
        "action": "move_to",
        "arms": {
            "arm_l": {"pose": [pl[0] + 0.04, pl[1], pl[2]], "elbow_pose": [0.0, 0.5, 0.3]},
            "arm_r": {"pose": [pr[0] + 0.04, pr[1], pr[2]], "elbow_pose": [0.0, -0.5, 0.3]},
        },
        "speed_scale": 0.6,
    })
    assert res_dual["ok"] is True, res_dual
    assert res_dual["arms"]["arm_l"]["steps"] == res_dual["arms"]["arm_r"]["steps"]


def test_collision_escape_from_step0_margin_allowed_while_deeper_blocked():
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    # 人工模拟第 0 步已处于 -4mm 安全余量内：远离方向应放行逃逸，继续顶入方向仍拒收
    class _FakeChecker:
        def check(self, jmap):
            q1 = jmap.get("j1", 0.0)
            # q1 == 0 时余量 -0.004m，q1 > 0 远离，q1 < 0 加深穿透
            clear = -0.004 + 0.1 * q1
            return types.SimpleNamespace(
                colliding=clear < 0.0,
                min_clearance_m=clear,
                reason=f"余量 {clear * 1000:.1f} mm",
            )

    card._collision_checker = _FakeChecker()
    q_trapped = [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": q_trapped,
        "stamp_ms": 1700000004000,
    })))

    # 远离（j1 -> +20°）应放行脱困
    res_escape = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j1": 20.0}})
    assert res_escape["ok"] is True, res_escape

    # 继续顶入（j1 -> -20°）仍应 fail-closed 拦截
    card.dispatch("ik", {"action": "interrupt"})
    res_deeper = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j1": -20.0}})
    assert res_deeper["ok"] is False
    assert res_deeper.get("self_collision") is True


def test_x_completion_non_blocking_acp_callbacks():
    """默认非阻塞运动返回 action_id，播完/中断/抢占时异步回调 ACP。"""
    import threading

    card = _make_card()
    tool = card.get_tools()[0]
    xcomp = tool["inputSchema"]["x-completion"]
    assert set(xcomp["actions"]) == {"move_to", "move_by", "move_arc", "move_joints", "execute_sequence"}
    assert xcomp["timeout"] >= 60

    events: list[tuple[str, str, dict]] = []
    ev_done = threading.Event()

    def _capture(action_id: str, status: str, result: dict):
        events.append((action_id, status, result))
        ev_done.set()

    card._post_acp = _capture
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0],
        "stamp_ms": _now_ms(),
    })))

    # 1. 正常播完触发 completed
    res1 = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": 5.0}})
    assert res1["ok"] is True
    assert res1["status"] == "running"
    aid1 = res1["action_id"]
    assert aid1.startswith("ik_")
    ev_done.clear()
    for _ in range(300):
        if card.next_command() is None:
            break
    assert ev_done.wait(timeout=2.0)
    assert events[-1][0] == aid1 and events[-1][1] == "completed"

    # 2. 中途 interrupt 触发 failed(interrupted)
    res2 = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": 5.0}})
    aid2 = res2["action_id"]
    ev_done.clear()
    card.dispatch("ik", {"action": "interrupt"})
    assert ev_done.wait(timeout=2.0)
    assert events[-1][0] == aid2 and events[-1][1] == "failed"
    assert events[-1][2]["reason"] == "interrupted"

    # 3. 抢占触发旧 action failed(preempted)
    res3 = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": 5.0}})
    aid3 = res3["action_id"]
    ev_done.clear()
    res4 = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": -5.0}})
    assert res4["action_id"] != aid3
    assert ev_done.wait(timeout=2.0)
    assert events[-1][0] == aid3 and events[-1][1] == "failed"
    assert events[-1][2]["reason"] == "preempted"


def test_fail_closed_without_live_joint_state_never_fabricates_obs_stamp_or_joints():
    """无实时关节状态时，即使显式传 seed，next_command 必须 fail-closed（不伪造 obs_stamp_ms 或非活跃关节）。"""
    card = _make_card()
    card._post_acp = lambda *a, **kw: None
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"

    seed = [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0]
    res = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": 5.0}, "seed": seed})
    assert res["ok"] is True
    # 无实时观测 → next_command 必须返回 None，绝不伪造 obs_stamp_ms 或填充默认关节
    assert card.next_command() is None
    assert card._published == 0
    assert card._reject_count >= 1

    # 注入真实关节观测后，恢复下发且 obs_stamp_ms 严格等于实测时间戳
    live_ts = _now_ms(-25)
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": seed,
        "stamp_ms": live_ts,
    })))
    cmd = card.next_command()
    assert cmd is not None
    assert cmd["obs_stamp_ms"] == live_ts


def test_config_rejects_restart_only_keys_while_running():
    """运行中禁止热改 restart-only 字段，且不污染 info.topic；stop 后允许修改。"""
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"
    orig_topic = card.dispatch("ik", {"action": "info"})["topic"]

    bad = card.dispatch("ik", {"action": "config", "topic": "/fake/new_topic", "rate_hz": 100.0})
    assert bad["ok"] is False
    assert card.dispatch("ik", {"action": "info"})["topic"] == orig_topic

    # 运行中也必须拒绝 solver 构造期参数（如 damping），不能静默返回 ok 却不生效
    bad_solver = card.dispatch("ik", {"action": "config", "damping": 0.25})
    assert bad_solver["ok"] is False

    # 运行中允许热改非重启项（如 pose_rate_hz）
    ok_hot = card.dispatch("ik", {"action": "config", "pose_rate_hz": 10.0})
    assert ok_hot["status"] == "ok"

    # stop 后允许修改 topic
    card.dispatch("ik", {"action": "stop"})
    ok_stopped = card.dispatch("ik", {"action": "config", "topic": "/custom/ik/cmd"})
    assert ok_stopped["status"] == "ok"
    assert card.dispatch("ik", {"action": "info"})["topic"] == "/custom/ik/cmd"


def test_on_json_input_strict_eef_schema_and_missing_joint_diagnostics():
    """裸 pose 字段不得误触发 control/eef；skeleton 缺关节时记录具体缺失关节名。"""
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"

    # 裸 pose 字段（无 motus.control/1 + eef_pose）应被忽略
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "pose": [0.3, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
    })))
    assert card._stream_eef_pose is None

    # 缺少部分下游声明关节的 skeleton 帧应记录缺失关节名
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "joints": [{"name": "j1", "q": 0.0}, {"name": "j2", "q": 0.0}],
    })))
    info = card.dispatch("ik", {"action": "info"})
    assert info["reject_count"] >= 1
    assert "j7" in info["last_reject_reason"]

    # 缺少时间戳的关节与 eef 消息必须 fail-closed 丢弃，不能伪造为 now_ms
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": [0.0] * 7,
    })))
    assert card._joint_state is None
    assert "时间戳" in card.dispatch("ik", {"action": "info"})["last_reject_reason"]

    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": [0.3, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
    })))
    assert card._stream_eef_pose is None


def test_multi_arm_collision_checks_every_frame_without_striding():
    """多臂长轨迹（>120 帧）逐帧预检，中间单帧碰撞不可被抽帧跳过。"""
    card = _make_card()
    card._post_acp = lambda *a, **kw: None
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"

    visited = []

    class _PinpointChecker:
        def check(self, jmap):
            step = int(round(jmap["j1"] * 1000))
            visited.append(step)
            if step == 73:
                return types.SimpleNamespace(colliding=True, min_clearance_m=-0.015, reason="第73帧互碰")
            return types.SimpleNamespace(colliding=False, min_clearance_m=0.05, reason="")

    card._collision_checker = _PinpointChecker()
    traj = tuple((i / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) for i in range(180))
    ok, _, reason = card._check_multi_trajectory_collision({"arm_l": (card._solver, traj)})
    assert ok is False
    assert "73" in reason
    assert len(visited) == 74  # checked 0..73 continuously with zero striding


def test_interrupt_with_arm_alias_preserves_other_arm_queue_and_acp():
    """interrupt 传入别名（如 left）只停左臂，不得误停右臂队列与右臂 ACP。"""
    import threading

    dual_urdf = """<?xml version="1.0"?>
    <robot name="dual_alias">
      <link name="base_link"/>
      <link name="l1_l"/><link name="l2_l"/><link name="l3_l"/><link name="l_ee"/>
      <link name="r1_l"/><link name="r2_l"/><link name="r3_l"/><link name="r_ee"/>
      <joint name="l1" type="revolute"><parent link="base_link"/><child link="l1_l"/>
        <origin xyz="0 0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l2" type="revolute"><parent link="l1_l"/><child link="l2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l3" type="revolute"><parent link="l2_l"/><child link="l3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l_tip" type="fixed"><parent link="l3_l"/><child link="l_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
      <joint name="r1" type="revolute"><parent link="base_link"/><child link="r1_l"/>
        <origin xyz="0 -0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r2" type="revolute"><parent link="r1_l"/><child link="r2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r3" type="revolute"><parent link="r2_l"/><child link="r3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r_tip" type="fixed"><parent link="r3_l"/><child link="r_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
    </robot>
    """
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 6,
        "joint_names": ["l1", "l2", "l3", "r1", "r2", "r3"],
        "units": {"angle": "rad", "time": "s"},
        "limits": {
            "lower": [-2.5] * 6,
            "upper": [2.5] * 6,
            "max_velocity": [1.5] * 6,
        },
        "groups": [
            {"name": "arm_l", "offset": 0, "count": 3, "unit": "rad"},
            {"name": "arm_r", "offset": 3, "count": 3, "unit": "rad"},
        ],
        "rate": {"expected_hz": 30.0, "max_hz": 50.0, "watchdog_ms": 300, "max_obs_age_ms": 500},
        "force_torque": None,
    }
    card = IKPlugin({"urdf_xml": dual_urdf, "self_collision_check": False}, executor=None)
    events: list[tuple[str, str, dict]] = []
    ev = threading.Event()

    def _capture(aid, status, result):
        events.append((aid, status, result))
        ev.set()

    card._post_acp = _capture
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ["l1", "l2", "l3", "r1", "r2", "r3"],
        "positions": [0.0] * 6,
        "stamp_ms": _now_ms(),
    })))

    res_l = card.dispatch("ik", {"action": "move_joints", "arm": "arm_l", "deltas_deg": {"l1": 15.0}})
    res_r = card.dispatch("ik", {"action": "move_joints", "arm": "arm_r", "deltas_deg": {"r1": 15.0}})
    assert res_l["ok"] and res_r["ok"]

    # 传入别名 "left" 只停 arm_l，arm_r 队列和 ACP 必须完好保留
    ev.clear()
    int_res = card.dispatch("ik", {"action": "interrupt", "arm": "left"})
    assert int_res["interrupted"] is True
    assert ev.wait(timeout=2.0)
    assert events[-1][0] == res_l["action_id"] and events[-1][1] == "failed"
    assert "arm_l" not in card._queues
    assert "arm_r" in card._queues
    assert res_r["action_id"] in card._acp_actions


def test_stale_joint_state_aborts_queue_and_fails_acp():
    """关节观测超过 max_obs_age_ms 时，必须停止消耗队列并回报 ACP failed(stale_joint_state)。"""
    import threading

    card = _make_card()
    events: list[tuple[str, str, dict]] = []
    ev = threading.Event()

    def _capture(aid, status, result):
        events.append((aid, status, result))
        ev.set()

    card._post_acp = _capture
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/arm/joint_state",
    })["state"] == "running"
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS,
        "positions": [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0],
        "stamp_ms": _now_ms(),
    })))
    res = card.dispatch("ik", {"action": "move_joints", "deltas_deg": {"j7": 10.0}})
    assert res["ok"] is True

    # 模拟上游 joints 卡片停流（本机接收时间距今 5 秒，远超 max_obs_age_ms=300ms）
    card._joint_state_recv_mono = time.monotonic() - 5.0
    ev.clear()
    assert card.next_command() is None
    assert ev.wait(timeout=2.0)
    assert events[-1][0] == res["action_id"]
    assert events[-1][1] == "failed"
    assert events[-1][2]["reason"] == "stale_joint_state"
    assert not card._queues

    # 校验无名数组长度与 descriptor.dof 不匹配时 fail-closed 丢弃
    card._joint_state = None
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "values": [0.0] * 20,
        "stamp_ms": _now_ms(),
    })))
    assert card._joint_state is None
    assert "不匹配" in card.dispatch("ik", {"action": "info"})["last_reject_reason"]


def test_single_arm_precheck_aligns_with_other_in_flight_arm_queue():
    """规划单臂时若对侧臂正在飞行，必须按时间步对齐联合预检，不能只看对侧臂终点。"""
    dual_urdf = """<?xml version="1.0"?>
    <robot name="dual_inflight">
      <link name="base_link"/>
      <link name="l1_l"/><link name="l2_l"/><link name="l3_l"/><link name="l_ee"/>
      <link name="r1_l"/><link name="r2_l"/><link name="r3_l"/><link name="r_ee"/>
      <joint name="l1" type="revolute"><parent link="base_link"/><child link="l1_l"/>
        <origin xyz="0 0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l2" type="revolute"><parent link="l1_l"/><child link="l2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l3" type="revolute"><parent link="l2_l"/><child link="l3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l_tip" type="fixed"><parent link="l3_l"/><child link="l_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
      <joint name="r1" type="revolute"><parent link="base_link"/><child link="r1_l"/>
        <origin xyz="0 -0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r2" type="revolute"><parent link="r1_l"/><child link="r2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r3" type="revolute"><parent link="r2_l"/><child link="r3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r_tip" type="fixed"><parent link="r3_l"/><child link="r_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
    </robot>
    """
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 6,
        "joint_names": ["l1", "l2", "l3", "r1", "r2", "r3"],
        "units": {"angle": "rad", "time": "s"},
        "limits": {"lower": [-2.5] * 6, "upper": [2.5] * 6, "max_velocity": [1.5] * 6},
        "groups": [
            {"name": "arm_l", "offset": 0, "count": 3, "unit": "rad"},
            {"name": "arm_r", "offset": 3, "count": 3, "unit": "rad"},
        ],
        "rate": {"expected_hz": 30.0, "max_hz": 50.0, "watchdog_ms": 300, "max_obs_age_ms": 500},
        "force_torque": None,
    }
    card = IKPlugin({"urdf_xml": dual_urdf}, executor=None)
    card._post_acp = lambda *a, **kw: None
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ["l1", "l2", "l3", "r1", "r2", "r3"],
        "positions": [0.0] * 6,
        "stamp_ms": _now_ms(),
    })))

    # 模拟 arm_r 正在飞行：中段 r1=0.5，终点 r1=0.0（如果只看终点 r1=0.0 就会漏检中段碰撞）
    card._queues["arm_r"] = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.0, 0.0)]
    card._queue_indices["arm_r"] = 0

    class _MidFlightOverlapChecker:
        def check(self, jmap):
            if abs(jmap.get("r1", 0.0) - 0.5) < 1e-6 and jmap.get("l1", 0.0) > 0.05:
                return types.SimpleNamespace(colliding=True, min_clearance_m=-0.02, reason="与在途右臂中段互碰")
            return types.SimpleNamespace(colliding=False, min_clearance_m=0.08, reason="")

    card._collision_checker = _MidFlightOverlapChecker()
    traj_l = ((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.3, 0.0, 0.0))
    ok, _, reason = card._check_trajectory_collision("arm_l", traj_l, solver=card._solvers["arm_l"])
    assert ok is False
    assert "互碰" in reason


def test_finished_arm_holds_last_commanded_frame_and_hot_config_syncs_tracker():
    """异速双臂先完成的一臂必须保持上次下发末帧（不回退到滞后实测角）；热改 anchor_drift_rad 同步更新 StreamTracker。"""
    dual_urdf = """<?xml version="1.0"?>
    <robot name="dual_hold">
      <link name="base_link"/>
      <link name="l1_l"/><link name="l2_l"/><link name="l3_l"/><link name="l_ee"/>
      <link name="r1_l"/><link name="r2_l"/><link name="r3_l"/><link name="r_ee"/>
      <joint name="l1" type="revolute"><parent link="base_link"/><child link="l1_l"/>
        <origin xyz="0 0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l2" type="revolute"><parent link="l1_l"/><child link="l2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l3" type="revolute"><parent link="l2_l"/><child link="l3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="l_tip" type="fixed"><parent link="l3_l"/><child link="l_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
      <joint name="r1" type="revolute"><parent link="base_link"/><child link="r1_l"/>
        <origin xyz="0 -0.25 0.3"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r2" type="revolute"><parent link="r1_l"/><child link="r2_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="1 0 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r3" type="revolute"><parent link="r2_l"/><child link="r3_l"/>
        <origin xyz="0 0 -0.2"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5"/></joint>
      <joint name="r_tip" type="fixed"><parent link="r3_l"/><child link="r_ee"/>
        <origin xyz="0 0 -0.1"/></joint>
    </robot>
    """
    desc = {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 6,
        "joint_names": ["l1", "l2", "l3", "r1", "r2", "r3"],
        "units": {"angle": "rad", "time": "s"},
        "limits": {"lower": [-2.5] * 6, "upper": [2.5] * 6, "max_velocity": [1.5] * 6},
        "groups": [
            {"name": "arm_l", "offset": 0, "count": 3, "unit": "rad"},
            {"name": "arm_r", "offset": 3, "count": 3, "unit": "rad"},
        ],
        "rate": {"expected_hz": 30.0, "max_hz": 50.0, "watchdog_ms": 300, "max_obs_age_ms": 500},
        "force_torque": None,
    }
    card = IKPlugin({"urdf_xml": dual_urdf, "self_collision_check": False}, executor=None)
    card._post_acp = lambda *a, **kw: None
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"

    # 1. 热改 anchor_drift_rad 必须同步更新 StreamTracker
    assert card.dispatch("ik", {"action": "config", "anchor_drift_rad": 0.3})["status"] == "ok"
    assert card._tracker._anchor_drift == pytest.approx(0.3)

    # 2. 离线 get_pose(joints=...) 不伪造 stamp_ms
    gp_off = card.dispatch("ik", {"action": "get_pose", "arm": "arm_l", "joints": [0.0, 0.0, 0.0]})
    assert gp_off["ok"] is True
    assert "stamp_ms" not in gp_off

    # 3. 左臂短轨迹（2 帧）播完后，右臂长轨迹（4 帧）继续播时，左臂槽位应保持末帧 0.20 而非回退到滞后的实测 0.0
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ["l1", "l2", "l3", "r1", "r2", "r3"],
        "positions": [0.0] * 6,
        "stamp_ms": _now_ms(),
    })))
    card._enqueue_multi({
        "arm_l": ((0.10, 0.0, 0.0), (0.20, 0.0, 0.0)),
        "arm_r": ((0.05, 0.0, 0.0), (0.10, 0.0, 0.0), (0.15, 0.0, 0.0), (0.20, 0.0, 0.0)),
    })
    cmds = [card.next_command() for _ in range(4)]
    assert all(c is not None for c in cmds)
    assert cmds[2]["values"][0] == pytest.approx(0.20)
    assert cmds[3]["values"][0] == pytest.approx(0.20)
    assert cmds[3]["values"][3] == pytest.approx(0.20)

    # 4. execute_sequence.arms 兼容 {"poses": [...]} 字典写法
    card.dispatch("ik", {"action": "interrupt"})
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ["l1", "l2", "l3", "r1", "r2", "r3"],
        "positions": [0.2, 0.0, 0.6, 0.2, 0.0, 0.6],
        "stamp_ms": _now_ms(),
    })))
    p_l0 = list(card._solvers["arm_l"].forward([0.2, 0.0, 0.6])[:3])
    p_r0 = list(card._solvers["arm_r"].forward([0.2, 0.0, 0.6])[:3])
    res_seq = card.dispatch("ik", {
        "action": "execute_sequence",
        "arms": {
            "arm_l": {"poses": [[p_l0[0] + 0.02, p_l0[1], p_l0[2]], [p_l0[0] + 0.02, p_l0[1], p_l0[2] + 0.02]]},
            "arm_r": [[p_r0[0] + 0.02, p_r0[1], p_r0[2]]],
        },
    })
    assert res_seq["ok"] is True, res_seq


def test_streaming_eef_continues_between_updates_with_jitter_headroom_and_fresh_obs():
    """Verify streaming IK:
    1. Keeps stepping on 30 Hz ticks between 15 Hz `control/eef` updates while converging.
    2. Caps per-tick joint step to 0.85 * max_velocity / rate_hz (timer-jitter headroom)
       using proportional scaling so Cartesian direction is preserved.
    3. Reports fresh command/joint timestamp rather than a 500 ms-old raw vision `obs_stamp_ms`.
    """
    import time

    card = _make_card()
    desc = _single_arm_descriptor(30.0)
    desc["limits"]["max_velocity"] = [0.5] * 7
    desc["limits"]["max_delta_per_step"] = [0.5 / 30.0] * 7
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"

    now_ms = int(time.time() * 1000)
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    p0 = list(card._solver.forward(q0))
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q0, "stamp_ms": now_ms - 10})))

    p1 = [p0[0] + 0.04, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6]]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": p1,
        "stamp_ms": now_ms,
        "obs_stamp_ms": now_ms - 500,
        "ttl_ms": 200,
    })))

    cmd1 = card.next_command()
    assert cmd1 is not None
    assert cmd1["obs_stamp_ms"] == now_ms - 10
    step1 = max(abs(a - b) for a, b in zip(cmd1["values"], q0))
    assert step1 <= (0.5 / 30.0) * 0.85 + 1e-6

    # Second 30 Hz tick with NO new control/eef message still continues converging
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": cmd1["values"], "stamp_ms": now_ms + 30})))
    cmd2 = card.next_command()
    assert cmd2 is not None
    step2 = max(abs(a - b) for a, b in zip(cmd2["values"], cmd1["values"]))
    assert 0.0 < step2 <= (0.5 / 30.0) * 0.85 + 1e-6


def test_stream_collision_rejection_does_not_advance_tracker_last_q():
    """When stream IK's collision check rejects a solved step, StreamTracker.last_q must
    remain at the previous safe pose so the next tick cannot tunnel through the obstacle."""
    import time
    card = _make_card()
    desc = _single_arm_descriptor()
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"
    now_ms = int(time.time() * 1000)
    q0 = [0.0] * 7
    card._on_json_input(type("M", (), {"data": json.dumps({"values": q0, "stamp_ms": now_ms})})())
    pose0 = card._solver.forward(q0)
    target1 = [pose0[0] + 0.01, pose0[1], pose0[2], *pose0[3:7]]
    card._on_json_input(type("M", (), {"data": json.dumps({
        "schema": "motus.control/1", "mode": "eef_pose", "values": target1, "stamp_ms": now_ms,
    })})())
    cmd1 = card.next_command()
    assert cmd1 is not None
    safe_q = card._tracker.last_q
    assert safe_q is not None

    class _AlwaysCollide:
        def check(self, jmap):
            return type("C", (), {"colliding": True, "reason": "forced collision"})()

    card._collision_checker = _AlwaysCollide()
    target2 = [pose0[0] + 0.03, pose0[1], pose0[2], *pose0[3:7]]
    card._on_json_input(type("M", (), {"data": json.dumps({
        "schema": "motus.control/1", "mode": "eef_pose", "values": target2, "stamp_ms": now_ms + 30,
    })})())
    assert card.next_command() is None
    assert card._tracker.last_q == safe_q


def test_workspace_summary_cache_ignores_unrelated_full_body_joints_and_pose_status_is_fast(monkeypatch):
    """Full-body sensor/skeleton joints outside an arm's kinematic chain (legs/head)
    must NOT bypass solver._workspace_cache, and _publish_pose_status must run FK-only."""
    import sys
    import time

    card = _make_card()
    desc = _single_arm_descriptor()
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"
    card._solver.workspace_summary()

    now_ms = int(time.time() * 1000)
    joints = [{"name": n, "q": 0.0} for n in ARM_JOINTS] + [
        {"name": "leg_l1_joint", "q": 0.4},
        {"name": "head_yaw_joint", "q": -0.3},
    ]
    card._on_json_input(type("M", (), {"data": json.dumps({"joints": joints, "stamp_ms": now_ms})})())

    sample_calls = [0]
    orig_sample = card._solver._sample_workspace

    def _counting_sample(*a, **kw):
        sample_calls[0] += 1
        return orig_sample(*a, **kw)

    monkeypatch.setattr(card._solver, "_sample_workspace", _counting_sample)

    pose_res = card.dispatch("ik", {"action": "get_pose"})
    assert pose_res["ok"] is True
    assert sample_calls[0] == 0

    sent = []

    class _FakePub:
        def publish(self, msg):
            sent.append(json.loads(msg.data))

    std_msgs = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")
    std_msgs_msg.String = type("String", (), {"data": ""})
    std_msgs.msg = std_msgs_msg
    monkeypatch.setitem(sys.modules, "std_msgs", std_msgs)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", std_msgs_msg)

    card._pose_publisher = _FakePub()
    card._last_pose_pub_mono = 0.0
    card._publish_pose_status()
    assert len(sent) == 1
    assert "pose" in sent[0] and "workspace" in sent[0]
    assert sample_calls[0] == 0


def test_stream_tracker_escapes_straight_arm_asymmetric_elbow_limit():
    """A humanoid arm starting fully extended (q=0) with an anatomical elbow offset and
    asymmetric limit [-150 deg, +15 deg] must escape smoothly via rate-limited interior
    recovery instead of jamming against the +15 deg hyper-extension stop."""
    from plugins.ik.solver import IKSolver
    from plugins.ik.trajectory import StreamTracker

    offset_urdf = """<?xml version="1.0"?>
    <robot name="cad_arm_test">
      <link name="torso_link"/>
      <link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/>
      <link name="l5"/><link name="l6"/><link name="l7"/><link name="palm"/>
      <joint name="j1" type="revolute"><parent link="torso_link"/><child link="l1"/>
        <origin xyz="0 -0.145 -0.02" rpy="-0.087266 0 0"/><axis xyz="0 1 0"/><limit lower="-2.967" upper="2.967"/></joint>
      <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
        <origin xyz="0 -0.068 0"/><axis xyz="1 0 0"/><limit lower="-2.618" upper="0.262"/></joint>
      <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/>
        <origin xyz="0 0 -0.1025"/><axis xyz="0 0 1"/><limit lower="-2.967" upper="2.967"/></joint>
      <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/>
        <origin xyz="0.02 0 -0.1975"/><axis xyz="0 1 0"/><limit lower="-2.618" upper="0.262"/></joint>
      <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/>
        <origin xyz="-0.02 0 -0.0543"/><axis xyz="0 0 1"/><limit lower="-2.967" upper="2.967"/></joint>
      <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/>
        <origin xyz="0 -0.002 -0.1887"/><axis xyz="0 1 0"/><limit lower="-0.785" upper="1.047"/></joint>
      <joint name="j7" type="revolute"><parent link="l6"/><child link="l7"/>
        <origin xyz="0 0 -0.020"/><axis xyz="1 0 0"/><limit lower="-1.309" upper="1.658"/></joint>
      <joint name="j_palm" type="fixed"><parent link="l7"/><child link="palm"/>
        <origin xyz="0 0 -0.0848" rpy="0 0 1.570796"/></joint>
    </robot>"""
    solver = IKSolver(urdf_xml=offset_urdf, base_link="torso_link", tip_link="palm", joint_names=[f"j{i}" for i in range(1, 8)])
    tracker = StreamTracker(solver, max_pos_step=0.015, max_rot_step=0.15, max_joint_jump=0.35, max_delta_per_step=[0.014] * 7)
    q = [0.0] * 7
    p0 = solver.forward(q)
    target = (p0[0] + 0.01, p0[1] - 0.01, p0[2] + 0.025, *p0[3:7])
    for _ in range(60):
        res, reason = tracker.step(target, q)
        assert res is not None, reason
        assert max(abs(a - b) for a, b in zip(res, q)) <= 0.014 + 1e-6
        q = list(res)
    assert q[3] < -0.2
    end_p = solver.forward(q)
    assert math.dist(end_p[:3], target[:3]) < 0.003


def test_stream_ttl_headroom_bounded_by_watchdog_and_idle_resets_tracker():
    """IK streaming ttl_ms gets cross-bridge headroom (150 ms) bounded by watchdog_ms,
    and StreamTracker resets its anchor once the upstream control/eef stream goes idle."""
    import time

    card = _make_card()
    desc = _single_arm_descriptor(30.0)
    desc["rate"]["watchdog_ms"] = 200
    started = card.dispatch("ik", {"action": "start", "control_interface": desc})
    assert started["state"] == "running"
    assert started["ttl_ms"] == 150

    # Tighter watchdog must still cap ttl_ms
    desc_tight = _single_arm_descriptor(30.0)
    desc_tight["rate"]["watchdog_ms"] = 100
    started_tight = card.dispatch("ik", {"action": "start", "control_interface": desc_tight})
    assert started_tight["state"] == "running"
    assert started_tight["ttl_ms"] == 100

    # Active stream sets tracker.last_q; once stream expires, next_command resets tracker
    now_ms = int(time.time() * 1000)
    q0 = [0.1, 0.5, -0.1, 0.8, 0.1, -0.4, 0.0]
    p0 = list(card._solver.forward(q0))
    card._on_json_input(types.SimpleNamespace(data=json.dumps({"values": q0, "stamp_ms": now_ms})))
    p1 = [p0[0] + 0.02, p0[1], p0[2], *p0[3:7]]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": p1,
        "stamp_ms": now_ms,
        "ttl_ms": 200,
    })))
    assert card.next_command() is not None
    assert card._tracker.last_q is not None

    # Simulate stream idle (> max(250, ttl*2))
    with card._obs_lock:
        card._stream_eef_recv_ms = now_ms - 5000
        card._stream_eef_recv_mono = time.monotonic() - 5.0
    assert card.next_command() is None
    assert card._tracker.last_q is None


def test_get_pose_at_stamp_ms_interpolates_ring_buffer_and_fails_closed():
    """视觉曝光时间戳 at_stamp_ms 在关节历史环形缓冲区线性插值，超范围 fail-closed 拒外推。"""
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(50.0),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"

    t0 = _now_ms() - 40
    t1 = t0 + 20
    q0 = [0.0, 0.2, 0.0, 0.4, 0.0, -0.2, 0.0]
    q1 = [0.0, 0.4, 0.0, 0.6, 0.0, -0.4, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS, "positions": q0, "stamp_ms": t0,
    })))
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS, "positions": q1, "stamp_ms": t1,
    })))

    mid_ms = t0 + 10
    gp_mid = card.dispatch("ik", {"action": "get_pose", "at_stamp_ms": mid_ms})
    assert gp_mid["ok"] is True, gp_mid
    assert gp_mid["interpolated"] is True
    assert gp_mid["stamp_ms"] == mid_ms
    assert gp_mid["joints"][1] == pytest.approx(0.3, abs=1e-6)
    assert gp_mid["joints"][3] == pytest.approx(0.5, abs=1e-6)

    # 超出历史窗口（过旧或未来）必须 fail-closed
    gp_old = card.dispatch("ik", {"action": "get_pose", "at_stamp_ms": t0 - 5})
    assert gp_old["ok"] is False
    gp_future = card.dispatch("ik", {"action": "get_pose", "at_stamp_ms": t1 + 5})
    assert gp_future["ok"] is False


def test_execute_sequence_repeat_and_clean_kinematics_error():
    """execute_sequence 支持 repeat 连续重复，且非法四元数返回结构化错误而非裸异常。"""
    card = _make_card()
    assert card.dispatch("ik", {
        "action": "start",
        "control_interface": _single_arm_descriptor(30.0),
        "input_topic": "/robot/state/joints",
    })["state"] == "running"
    q0 = [0.0, 0.3, 0.0, 0.5, 0.0, -0.3, 0.0]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS, "positions": q0, "stamp_ms": _now_ms(),
    })))
    p0 = list(card._solver.forward(q0)[:3])
    pts = [
        [p0[0] - 0.05, p0[1], p0[2]],
        [p0[0] - 0.05, p0[1] + 0.05, p0[2]],
    ]
    res1 = card.dispatch("ik", {"action": "execute_sequence", "poses": pts, "repeat": 1, "speed_scale": 0.3})
    assert res1["ok"] is True, res1
    card.dispatch("ik", {"action": "interrupt"})
    res3 = card.dispatch("ik", {"action": "execute_sequence", "poses": pts, "repeat": 3, "speed_scale": 0.3})
    assert res3["ok"] is True, res3
    assert res3["steps"] > res1["steps"] * 1.5

    # 非法零四元数返回 ok=False 结构化错误而非抛 KinematicsError
    bad_q = card.dispatch("ik", {"action": "move_to", "pose": [p0[0], p0[1], p0[2], 0, 0, 0, 0]})
    assert bad_q["ok"] is False and "四元数" in bad_q["error"]
    # 轻微范数误差（0.986）自动归一化放行
    norm_ok = card.dispatch("ik", {"action": "move_to", "pose": [p0[0], p0[1], p0[2], 0, 0, 0.5, 0.85]})
    assert isinstance(norm_ok, dict) and "ok" in norm_ok

    # repeat=-1 + ping_pong=True 无限往返循环（不返回阻塞 action_id），并由 stop_motion 干净停止
    card.dispatch("ik", {"action": "stop_motion"})
    # Refresh joint-state observation before the emit loop so slow CI runners never trip
    # the 300 ms max_obs_age_ms fail-closed guard after the preceding sequence plans.
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS, "positions": q0, "stamp_ms": _now_ms(),
    })))
    loop_res = card.dispatch("ik", {
        "action": "execute_sequence",
        "poses": pts,
        "repeat": -1,
        "ping_pong": True,
        "speed_scale": 0.5,
    })
    assert loop_res["ok"] is True, loop_res
    assert loop_res.get("looping") is True
    assert "action_id" not in loop_res
    # 连续消费超过 3 个周期仍不断流（每 40 帧刷新一次关节状态观测，模拟实时反馈流）
    emitted = []
    for idx in range(120):
        if idx % 40 == 0:
            card._on_json_input(types.SimpleNamespace(data=json.dumps({
                "names": ARM_JOINTS, "positions": q0, "stamp_ms": _now_ms(),
            })))
        emitted.append(card.next_command())
    assert all(c is not None for c in emitted)
    # stop_motion 立即停止循环且不依赖 interrupt
    stop_res = card.dispatch("ik", {"action": "stop_motion"})
    assert stop_res["ok"] is True and stop_res.get("stopped") is True
    assert card.next_command() is None


def test_ik_next_command_and_interrupt_no_abba_deadlock():
    """Concurrent streaming `next_command()` (with collision checking) and `interrupt()`
    must preserve lock order `_lock -> _tracker_lock` and never AB-BA deadlock."""
    import threading

    card = IKPlugin({"urdf_xml": SEVEN_DOF_URDF, "self_collision_check": True}, executor=None)
    desc = _single_arm_descriptor()
    start_res = card.dispatch("ik", {"action": "start", "control_interface": desc})
    assert start_res["state"] == "running", start_res

    q0 = [0.0, 0.25, 0.0, -0.7, 0.0, 0.2, 0.0]
    p0 = list(card._solver.forward(q0))
    now_ms = _now_ms()
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "names": ARM_JOINTS, "positions": q0, "stamp_ms": now_ms,
    })))
    target = [p0[0] + 0.03, p0[1], p0[2], p0[3], p0[4], p0[5], p0[6]]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": target,
        "stamp_ms": now_ms,
        "ttl_ms": 500,
    })))

    errors: list[Exception] = []
    stop_flag = threading.Event()

    def _stream_worker():
        try:
            for i in range(60):
                t_ms = _now_ms()
                card._on_json_input(types.SimpleNamespace(data=json.dumps({
                    "names": ARM_JOINTS, "positions": q0, "stamp_ms": t_ms,
                })))
                card._on_json_input(types.SimpleNamespace(data=json.dumps({
                    "schema": "motus.control/1",
                    "mode": "eef_pose",
                    "values": [p0[0] + 0.01 * ((i % 3) + 1), p0[1], p0[2], p0[3], p0[4], p0[5], p0[6]],
                    "stamp_ms": t_ms,
                    "ttl_ms": 500,
                })))
                card.next_command()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop_flag.set()

    def _interrupt_worker():
        try:
            while not stop_flag.is_set():
                card.dispatch("ik", {"action": "interrupt"})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_stream_worker, daemon=True)
    t2 = threading.Thread(target=_interrupt_worker, daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not t1.is_alive() and not t2.is_alive(), "AB-BA deadlock between next_command and interrupt!"
    assert not errors, errors


def test_ik_config_validation_and_stream_scene_clear():
    """`_config` rejects non-finite/negative values atomically, and an explicit empty
    `scene` payload in `control/eef` immediately clears stale obstacles."""
    card = IKPlugin({"urdf_xml": SEVEN_DOF_URDF}, executor=None)
    desc = _single_arm_descriptor()
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"

    bad = card.dispatch("ik", {"action": "config", "max_pos_step_m": float("nan")})
    assert bad["ok"] is False
    bad2 = card.dispatch("ik", {"action": "config", "pose_rate_hz": -1.0})
    assert bad2["ok"] is False

    now_ms = _now_ms()
    p0 = list(card._solver.forward([0.0] * 7))
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": p0,
        "stamp_ms": now_ms,
        "scene": {"frame": "base_link", "table": None, "obstacles": [{"center": [0.3, 0.0, 0.2], "radius_m": 0.05}]},
    })))
    assert card._stream_scene is not None and len(card._stream_scene["obstacles"]) == 1

    # Explicit empty scene immediately clears stale cache instead of waiting 2.5 s
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "schema": "motus.control/1",
        "mode": "eef_pose",
        "values": p0,
        "stamp_ms": now_ms + 33,
        "scene": {"frame": "base_link", "table": None, "obstacles": []},
    })))
    assert card._stream_scene is None


def test_ik_ttl_floor_applies_consistently_when_driver_omits_watchdog_and_ttl_cap():
    """When downstream descriptor declares neither `watchdog_ms` nor `max_command_ttl_ms`
    (`ttl_cap == 0`), IK applies the configurable `min_ttl_ms` floor (default 150 ms)
    bounded at 250 ms, and honours `min_ttl_ms=0` to disable the floor."""
    desc = _single_arm_descriptor(expected_hz=30.0)
    desc["rate"].pop("watchdog_ms", None)
    desc["rate"].pop("max_command_ttl_ms", None)
    card = IKPlugin({"urdf_xml": SEVEN_DOF_URDF, "rate_hz": 30.0}, executor=None)
    res = card.dispatch("ik", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/robot/joints"],
    })
    assert res["state"] == "running", res
    info = card.dispatch("ik", {"action": "info"})
    assert 150 <= info["ttl_ms"] <= 250

    # Configurable min_ttl_ms=0 disables the floor (stays at nominal ~66 ms for 30 Hz)
    card_no_floor = IKPlugin({"urdf_xml": SEVEN_DOF_URDF, "rate_hz": 30.0, "min_ttl_ms": 0}, executor=None)
    res2 = card_no_floor.dispatch("ik", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/robot/joints"],
    })
    assert res2["state"] == "running", res2
    assert card_no_floor.dispatch("ik", {"action": "info"})["ttl_ms"] < 100

    # Even with an oversized min_ttl_ms and no downstream cap, TTL is capped at 250 ms
    card_high = IKPlugin({"urdf_xml": SEVEN_DOF_URDF, "rate_hz": 30.0, "min_ttl_ms": 999}, executor=None)
    assert card_high.dispatch("ik", {
        "action": "start",
        "control_interface": desc,
        "input_topics": ["/robot/joints"],
    })["state"] == "running"
    assert card_high.dispatch("ik", {"action": "info"})["ttl_ms"] == 250


def test_scene_table_wire_contract_round_trips_between_armnavi_and_ik_collision():
    """`armnavi.scene.TableSurface.to_wire_dict()` keys (`front_x_m`, `min_y_m`, `max_y_m`)
    must round-trip cleanly into `ik.collision.SelfCollisionChecker`, and legacy alias
    `x_min_m` must also be honoured."""
    from plugins.armnavi.scene import TableSurface
    from plugins.ik.collision import SelfCollisionChecker
    from plugins.ik.solver import IKSolver

    solver = IKSolver(urdf_xml=SEVEN_DOF_URDF, joint_names=ARM_JOINTS, tip_link="ee_link")
    checker = SelfCollisionChecker(urdf_xml=SEVEN_DOF_URDF)
    q = [0.0] * len(ARM_JOINTS)
    flange = solver.forward(q)
    fx, fy, fz = float(flange[0]), float(flange[1]), float(flange[2])

    # Place table right below flange but with front edge strictly AHEAD of the arm (x > fx + 0.5)
    # -> arm is behind the table front edge, so it MUST clear cleanly.
    tbl_ahead = TableSurface(
        z_m=fz + 0.20,
        front_x_m=fx + 0.50,
        back_x_m=fx + 1.20,
        min_y_m=fy - 0.50,
        max_y_m=fy + 0.50,
        inliers=200,
        confidence=1.0,
    )
    res_ahead = checker.check_environment(
        dict(zip(ARM_JOINTS, q)),
        table=tbl_ahead.to_wire_dict(),
        base_link=solver.base_link,
    )
    assert res_ahead.colliding is False

    # Now pull table front edge behind the flange -> MUST detect tabletop collision
    tbl_under = TableSurface(
        z_m=fz + 0.20,
        front_x_m=fx - 0.30,
        back_x_m=fx + 0.50,
        min_y_m=fy - 0.50,
        max_y_m=fy + 0.50,
        inliers=200,
        confidence=1.0,
    )
    res_under = checker.check_environment(
        dict(zip(ARM_JOINTS, q)),
        table=tbl_under.to_wire_dict(),
        base_link=solver.base_link,
    )
    assert res_under.colliding is True and "桌" in res_under.reason

    # Alias `x_min_m` must behave identically to `front_x_m`
    res_alias_ahead = checker.check_environment(
        dict(zip(ARM_JOINTS, q)),
        table={"z_m": fz + 0.20, "x_min_m": fx + 0.50, "y_min_m": fy - 0.50, "y_max_m": fy + 0.50},
        base_link=solver.base_link,
    )
    assert res_alias_ahead.colliding is False


def test_ik_skeleton_skips_unrelated_nonfinite_joints_but_fails_closed_on_controlled():
    """Whole-body `sensor/skeleton` messages containing an unrelated phantom motor with
    `q=inf` must not drop valid controlled arm joints, while a `NaN`/`inf` on any
    controlled joint in `descriptor.joint_names` must still fail closed."""
    card = IKPlugin({"urdf_xml": SEVEN_DOF_URDF}, executor=None)
    desc = _single_arm_descriptor()
    assert card.dispatch("ik", {"action": "start", "control_interface": desc})["state"] == "running"

    now_ms = _now_ms()
    good_joints = [{"name": n, "q": 0.1} for n in ARM_JOINTS]
    # 1. Unrelated phantom motor with `q=inf` -> controlled arm joints accepted cleanly!
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "joints": good_joints + [{"idx": 27745, "name": "motor_27745", "q": float("inf")}],
        "timestamp_ms": now_ms,
    })))
    gp = card.dispatch("ik", {"action": "get_pose"})
    assert gp["ok"] is True, gp

    # 2. Controlled arm joint with `q=inf` -> MUST fail closed and increment reject_count!
    bad_joints = [{"name": n, "q": (float("inf") if i == 0 else 0.1)} for i, n in enumerate(ARM_JOINTS)]
    prev_rej = card.dispatch("ik", {"action": "info"})["reject_count"]
    card._on_json_input(types.SimpleNamespace(data=json.dumps({
        "joints": bad_joints,
        "timestamp_ms": now_ms + 50,
    })))
    info = card.dispatch("ik", {"action": "info"})
    assert info["reject_count"] == prev_rej + 1
    assert ARM_JOINTS[0] in info["last_reject_reason"]


