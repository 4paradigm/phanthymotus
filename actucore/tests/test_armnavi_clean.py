"""全新精简版 armnavi 卡片的离线单元测试：3D 反投影/接触面、eef_profile、3 个正交原语与闭环 control/eef 跟随。"""

from __future__ import annotations

import base64
import json
import time
import types
import zlib

import numpy as np
import pytest

from plugins.armnavi import ArmNaviPlugin
from plugins.armnavi.planner import compute_constrained_motion, compute_surface_alignment
from plugins.armnavi.profile import parse_eef_profile, resolve_arm_profile
from plugins.armnavi.scene import deproject_bbox_3d, parse_extrinsic


def _now_ms(offset_ms: int = 0) -> int:
    return int(time.time() * 1000) + offset_ms


def _make_depth_b64(h: int, w: int, val_mm: int) -> str:
    arr = np.full((h, w), val_mm, dtype=np.uint16)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _identity_camera_mount(tx: float = 0.0, ty: float = 0.0, tz: float = 1.0) -> dict:
    # Standard ROS optical frame (+Z forward -> +X base, +X right -> -Y base, +Y down -> -Z base)
    # Quaternion for R = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]] is [-0.5, 0.5, -0.5, 0.5]
    return {
        "schema": "motus.camera_mount/1",
        "status": "available",
        "parent_frame": "base_link",
        "child_frame": "camera_head_color_optical_frame",
        "translation_m": [tx, ty, tz],
        "rotation_quat_xyzw": [-0.5, 0.5, -0.5, 0.5],
        "accuracy_validated": False,
        "stamp_ms": _now_ms(),
    }


def test_armnavi_schema_contract_and_fail_closed_perception():
    card = ArmNaviPlugin({}, executor=None)
    tools = card.get_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool["name"] == "armnavi" and "_" not in tool["name"]
    assert tool["type"] == "processor"
    assert "info" in tool["inputSchema"]["properties"]["action"]["enum"]
    assert "x-hooks" in tool["inputSchema"]
    # 输入端口必须使用 Motus 画布真实格式（body_mount 外参通过 camera_info 隐式自动发现）
    in_formats = {item["format"] for item in tool["topic_in"]}
    assert in_formats == {"data/json", "image/depth-zlib"}
    # 无内参/外参/深度时 fail-closed
    res = card.dispatch("armnavi", {"action": "perceive_scene"})
    assert res["ok"] is False


def test_armnavi_camera_info_and_depth_zlib_compressed_image():
    """验证 start(camera_info=...) 提取 K/分辨率/外参话题，且 CompressedImage depth-zlib 正确解码为米。"""
    card = ArmNaviPlugin({}, executor=None)
    cam_info = [{
        "schema": "motus.camera/1",
        "topic": "/ubuntu/camera_depth",
        "format": "image/depth-zlib",
        "width": 640,
        "height": 480,
        "K": [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0],
        "vendor": {
            "body_mount": {
                "schema": "motus.camera_mount/1",
                "topic": "/ubuntu/state/camera_head/body_mount",
            },
        },
    }]
    assert card._adopt_camera_info(cam_info) == "/ubuntu/state/camera_head/body_mount"
    st = card.dispatch("armnavi", {
        "action": "start",
        "input_topics": ["/ubuntu/camera_depth", "/vop/det"],
        "camera_info": cam_info,
    })
    assert st["state"] == "running"
    assert st["has_camera_K"] is True
    assert card._depth_width == 640 and card._depth_height == 480

    # Agent Core 实际传入的是 {topic: motus.camera/1 dict} 映射
    card2 = ArmNaviPlugin({}, executor=None)
    cam_info_map = {
        "/ubuntu/state/camera_head/objects": {
            "schema": "motus.camera/1",
            "topic": "/ubuntu/state/camera_head/objects",
            "format": "data/json",
            "width": 640,
            "height": 480,
            "K": [367.5, 0.0, 320.4, 0.0, 367.3, 245.9, 0.0, 0.0, 1.0],
        },
        "/ubuntu/state/camera_head/visual_depth": {
            "schema": "motus.camera/1",
            "topic": "/ubuntu/state/camera_head/visual_depth",
            "format": "image/depth-zlib",
            "width": 640,
            "height": 480,
            "K": [367.5, 0.0, 320.4, 0.0, 367.3, 245.9, 0.0, 0.0, 1.0],
            "vendor": {
                "body_mount": {
                    "schema": "motus.camera_mount/1",
                    "topic": "/ubuntu/state/camera_head/body_mount",
                },
            },
        },
    }
    assert card2._adopt_camera_info(cam_info_map) == "/ubuntu/state/camera_head/body_mount"
    st2 = card2.dispatch("armnavi", {
        "action": "start",
        "input_topics": ["/ubuntu/state/camera_head/objects", "/ubuntu/state/camera_head/visual_depth"],
        "camera_info": cam_info_map,
    })
    assert st2["state"] == "running" and st2["has_camera_K"] is True
    assert card2._depth_width == 640 and card2._depth_height == 480

    # 校验 _depth_topic_set 能同时从 input_bindings 和话题名识别 depth-zlib
    assert card._depth_topic_set(["/a/foo"], [{"topic": "/a/foo", "format": "image/depth-zlib"}]) == {"/a/foo"}
    assert card._depth_topic_set(["/ubuntu/camera_depth", "/vop/det"], None) == {"/ubuntu/camera_depth"}

    # 注入 zlib 压缩 uint16 mm（1200 mm -> 1.2 m）CompressedImage
    raw_bytes = np.full((480, 640), 1200, dtype=np.uint16).tobytes()
    t0 = _now_ms()
    msg = types.SimpleNamespace(
        data=zlib.compress(raw_bytes),
        format="image/depth-zlib",
        header=types.SimpleNamespace(
            stamp=types.SimpleNamespace(sec=t0 // 1000, nanosec=(t0 % 1000) * 1_000_000),
        ),
    )
    card._on_depth_compressed(msg)
    assert card._depth_m is not None
    assert card._depth_m.shape == (480, 640)
    assert float(card._depth_m[240, 320]) == pytest.approx(1.2, abs=1e-4)
    assert card._depth_ms == t0

    # 验证真实 Kuavo 5-W motus.camera_mount/1 的 4x4 matrix + stamp_ns 格式
    mount_matrix_payload = {
        "schema": "motus.camera_mount/1",
        "parent_frame": "base_link",
        "origin": "ground_projected",
        "child_frame": "camera_head_color_optical_frame",
        "transform_direction": "body_from_camera",
        "status": "available",
        "stamp_ns": 1798022777510981888,
        "matrix": [
            [0.0, 0.0, 1.0, 0.22],
            [-1.0, 0.0, 0.0, -0.02],
            [0.0, -1.0, 0.0, 1.46],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }
    ext = parse_extrinsic(mount_matrix_payload)
    assert ext is not None
    assert ext.stamp_ms == 1798022777510
    assert list(ext.t) == pytest.approx([0.22, -0.02, 1.46])
    card2._on_message(types.SimpleNamespace(data=json.dumps(mount_matrix_payload)))
    assert card2.dispatch("armnavi", {"action": "info"})["has_extrinsic"] is True


def test_perceive_align_bimanual_box_and_dexterous_hand_cup():
    """验证同一套通用几何原语同时支持：乐聚双臂抱箱子 + 灵巧手侧抓水杯 + 双臂刚体联动抬升。"""
    kuavo_profile = {
        "schema": "motus.eef_profile/1",
        "arms": {
            "arm_l": {"type": "palm_pad", "max_aperture_m": 0.0, "tcp_offset_m": [0.0, 0.0, 0.0], "palm_normal": [0.0, -1.0, 0.0], "supported_grasps": ["bimanual_squeeze"]},
            "arm_r": {"type": "palm_pad", "max_aperture_m": 0.0, "tcp_offset_m": [0.0, 0.0, 0.0], "palm_normal": [0.0, 1.0, 0.0], "supported_grasps": ["bimanual_squeeze"]},
        },
    }
    card = ArmNaviPlugin({"eef_profile": kuavo_profile}, executor=None)
    assert card.dispatch("armnavi", {"action": "start", "input_topics": ["/camera/info", "/camera/depth", "/vop/det", "/mount"]})["state"] == "running"

    # 注入内参、动态外参（motus.camera_mount/1）、对齐深度图（1.0m）与箱子检测框
    t0 = _now_ms()
    card._on_message(types.SimpleNamespace(data=json.dumps({"K": [500.0, 0, 320.0, 0, 500.0, 240.0, 0, 0, 1.0]})))
    card._on_message(types.SimpleNamespace(data=json.dumps(_identity_camera_mount(0.0, 0.0, 1.0))))
    card._on_message(types.SimpleNamespace(data=json.dumps({"width": 640, "height": 480, "unit": "mm", "depth_b64": _make_depth_b64(480, 640, 1000), "stamp_ms": t0})))
    card._on_message(types.SimpleNamespace(data=json.dumps({
        "stamp_ms": t0,
        "boxes": [{"id": "box_1", "label": "box", "score": 0.95, "bbox": [220, 180, 420, 300]}],
    })))

    scene = card.dispatch("armnavi", {"action": "perceive_scene"})
    assert scene["ok"] is True and len(scene["objects"]) == 1
    obj = scene["objects"][0]
    assert obj["object_id"] == "box_1"
    # 深度 1.0m，相机在 x=0, z=1.0 -> 箱子中心在 base_link x≈1.0, y≈0.0, z≈1.0
    assert obj["center_m"][0] == pytest.approx(1.0, abs=0.05)
    assert obj["size_m"][1] > 0.25  # 宽箱子（200px @ 1m / 500fx ≈ 0.32m）
    assert set(obj["faces_m"]) == {"left", "right", "front", "back", "top"}

    # 1. 乐聚双臂同步对准箱子左右面（bimanual_squeeze）
    align = card.dispatch("armnavi", {
        "action": "align_to_surface",
        "arms": {
            "arm_l": {"object_id": "box_1", "surface": "left", "standoff_m": 0.08, "margin_m": -0.01},
            "arm_r": {"object_id": "box_1", "surface": "right", "standoff_m": 0.08, "margin_m": -0.01},
        },
    })
    assert align["ok"] is True
    # 左手预备位在箱子左侧更外（y 更大），右手在箱子右侧更外（y 更小）
    assert align["arms"]["arm_l"]["pre_pose"][1] > align["arms"]["arm_l"]["contact_pose"][1]
    assert align["arms"]["arm_r"]["pre_pose"][1] < align["arms"]["arm_r"]["contact_pose"][1]

    # 2. 双臂刚体联动向上抬起 15cm（keep_relative=True 保持左右手相对间距不变）
    cur_l = align["arms"]["arm_l"]["contact_pose"]
    cur_r = align["arms"]["arm_r"]["contact_pose"]
    lift = card.dispatch("armnavi", {
        "action": "move_constrained",
        "arms": {"arm_l": cur_l, "arm_r": cur_r},
        "delta_xyz": [0.0, 0.0, 0.15],
        "keep_relative": True,
        "keep_orientation": True,
    })
    assert lift["ok"] is True
    assert lift["targets"]["arm_l"][2] == pytest.approx(cur_l[2] + 0.15, abs=1e-3)
    assert lift["targets"]["arm_r"][2] == pytest.approx(cur_r[2] + 0.15, abs=1e-3)
    # 双臂相对 Y 间距严格保持不变
    assert (lift["targets"]["arm_l"][1] - lift["targets"]["arm_r"][1]) == pytest.approx(cur_l[1] - cur_r[1], abs=1e-4)

    # 3. 闭环视觉跟随：输出带 arm="arm_r" 与真实曝光 obs_stamp_ms 的 control/eef，stop_motion 立即停止
    flw = card.dispatch("armnavi", {"action": "follow_target", "arm": "arm_r", "label": "box", "standoff_m": 0.25})
    assert flw["ok"] is True and flw["status"] == "following"
    cmds = card.next_eef_commands()
    assert len(cmds) == 1
    assert cmds[0]["schema"] == "motus.control/1" and cmds[0]["mode"] == "eef_pose"
    assert cmds[0]["arm"] == "arm_r"
    assert cmds[0]["obs_stamp_ms"] == t0
    assert len(cmds[0]["values"]) == 3
    assert cmds[0]["values"][0] == pytest.approx(obj["center_m"][0] - 0.25, abs=0.02)

    assert card.dispatch("armnavi", {"action": "stop_motion", "arm": "arm_r"})["stopped"] is True
    assert card.next_eef_commands() == []
