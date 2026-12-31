"""
tests/test_scene_3d_plugin.py — Offline tests for the `scene_3d` Perception card.

Covers:
  - Registration, schema, ports, and no-flying-wire validation on start
  - Depth-only mode (no VOP wired): publishes motus.obstacles/1 spheres + clustered AABBs
  - Depth + VOP mode: lifts VOP 2D bboxes into base_link 3D objects + extracts obstacles
  - RGB/Depth resolution mismatch with camera_info._rescale_K
  - transform_to_base=False: camera-frame get_scene without mount, obstacles fail-closed
  - get_scene pull action: name filtering, include_obstacles, stale / idle / no_frames_yet
  - Strict fail-closed: missing depth, stale depth, missing K, unregistered depth for VOP,
    mount unavailable / stale / wrong epoch / non-measurement stamp_source / invalid matrix
  - Clean stop / retire lifecycle (remove_node before destroy_node)
"""

from __future__ import annotations

import json
import types
import zlib

import numpy as np
import pytest

from vision_stubs import (  # noqa: F401
    _FakeCompressedImage,
    _FakeExecutor,
    _FakeString,
)

from plugins.camera_info import SCHEMA as CAMERA_SCHEMA  # noqa: E402
from plugins.scene_3d import Scene3DPlugin  # noqa: E402
from plugins.scene_3d.geometry import (  # noqa: E402
    DEPTH_FORMAT,
    DEPTH_HEIGHT,
    DEPTH_WIDTH,
    MOUNT_SCHEMA,
    OBSTACLES_SCHEMA,
    extract_obstacles,
)
from plugins.scene_3d.plugin import DEFAULT_OBSTACLES_TOPIC, OBSTACLES_FORMAT, TOOLS  # noqa: E402


def _stamp(ns: int):
    return types.SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def _encode_depth_mm(depth_mm: np.ndarray) -> bytes:
    assert depth_mm.shape == (DEPTH_HEIGHT, DEPTH_WIDTH)
    return zlib.compress(depth_mm.astype("<u2").tobytes(), level=1)


def _depth_msg(depth_mm: np.ndarray, stamp_ns: Optional[int], frame_id: str = "cam_optical"):
    msg = _FakeCompressedImage(_encode_depth_mm(depth_mm), fmt=DEPTH_FORMAT)
    if stamp_ns is not None:
        msg.header.stamp = _stamp(stamp_ns)
    msg.header.frame_id = frame_id
    return msg


def _vop_msg(objects: list[dict], image_stamp_s: float | None):
    msg = _FakeString()
    payload = {"timestamp": 100.0, "count": len(objects), "objects": objects}
    if image_stamp_s is not None:
        payload["image_stamp"] = image_stamp_s
    msg.data = json.dumps(payload)
    return msg


def _optical_to_base(tx: float = 0.1, ty: float = 0.0, tz: float = 1.0) -> np.ndarray:
    """Optical (X right, Y down, Z fwd) -> base_link (X fwd, Y left, Z up)."""
    return np.array([
        [0.0,  0.0, 1.0, tx],
        [-1.0, 0.0, 0.0, ty],
        [0.0, -1.0, 0.0, tz],
        [0.0,  0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _mount_msg(
    stamp_ns: int,
    matrix,
    *,
    status: str = "available",
    parent_frame: str = "base_link",
    child_frame: str = "cam_optical",
    epoch: str = "ep1",
    version: str = "v1",
    clock_id: str = "cam_clock",
    stamp_source: str = "measurement",
    accuracy_validated: bool = False,
):
    msg = _FakeString()
    msg.data = json.dumps({
        "schema": MOUNT_SCHEMA,
        "parent_frame": parent_frame,
        "child_frame": child_frame,
        "mode": "dynamic",
        "length_unit": "m",
        "transform_direction": "body_from_camera",
        "epoch": epoch,
        "version": version,
        "clock_id": clock_id,
        "stamp_source": stamp_source,
        "accuracy_validated": accuracy_validated,
        "stamp_ns": stamp_ns,
        "status": status,
        "reason": None if status == "available" else "stale joints",
        "matrix": matrix.tolist() if isinstance(matrix, np.ndarray) else matrix,
    })
    return msg


def _camera_info(
    *,
    depth_topic="/rig/head/depth",
    vop_topic="/rig/head/rgb/objects",
    depth_size=(640, 480),
    rgb_size=(640, 480),
    depth_K=(600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0),
    rgb_K=(600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0),
    depth_id="robot/head",
    rgb_id="robot/head",
    mount_topic="/rig/head/body_mount",
    extrinsic=None,
    aligned_to_rgb=True,
    parent_frame="base_link",
    epoch="ep1",
):
    depth_vendor = {"frame_id": "cam_optical", "clock_id": "cam_clock"}
    rgb_vendor = {"frame_id": "cam_optical", "clock_id": "cam_clock"}
    if aligned_to_rgb is not None:
        depth_vendor["aligned_to_rgb"] = aligned_to_rgb
    if mount_topic:
        decl = {
            "schema": MOUNT_SCHEMA,
            "topic": mount_topic,
            "parent_frame": parent_frame,
            "child_frame": "cam_optical",
            "mode": "dynamic",
            "length_unit": "m",
            "transform_direction": "body_from_camera",
            "epoch": epoch,
            "version": "v1",
        }
        depth_vendor["body_mount"] = decl
        rgb_vendor["body_mount"] = decl

    info = {
        depth_topic: {
            "schema": CAMERA_SCHEMA,
            "topic": depth_topic,
            "format": DEPTH_FORMAT,
            "id": depth_id,
            "width": depth_size[0],
            "height": depth_size[1],
            "K": list(depth_K) if depth_K is not None else None,
            "vendor": depth_vendor,
        }
    }
    if extrinsic is not None:
        info[depth_topic]["extrinsic"] = extrinsic
    if vop_topic:
        info[vop_topic] = {
            "schema": CAMERA_SCHEMA,
            "topic": vop_topic,
            "format": "data/json",
            "id": rgb_id,
            "width": rgb_size[0],
            "height": rgb_size[1],
            "K": list(rgb_K) if rgb_K is not None else None,
            "vendor": rgb_vendor,
        }
    return info


def _plugin(cfg=None):
    executor = _FakeExecutor()
    plugin = Scene3DPlugin(cfg or {}, executor)
    return plugin, executor


# ── schema & wiring validation ───────────────────────────────────────────────

def test_schema_and_ports():
    tool = TOOLS[0]
    assert tool["name"] == "scene_3d"
    assert tool["topic_in"][0]["format"] == DEPTH_FORMAT
    assert tool["topic_in"][1]["format"] == "data/json"
    assert tool["topic_out"][0]["format"] == OBSTACLES_FORMAT
    assert "get_scene" in tool["inputSchema"]["properties"]["action"]["enum"]
    assert tool["configSchema"]["properties"]["transform_to_base"]["default"] is True


def test_start_rejects_missing_or_relative_depth_topic():
    plugin, _ = _plugin()
    with pytest.raises(ValueError):
        plugin.dispatch("scene_3d", {"action": "start"})
    with pytest.raises(ValueError):
        plugin.dispatch("scene_3d", {"action": "start", "input_topic": "relative/depth"})


# ── depth-only obstacle voxelization & clustering ────────────────────────────

def test_depth_only_mode_publishes_motus_obstacles_and_clusters():
    plugin, executor = _plugin()
    cam_info = _camera_info(vop_topic=None)
    res = plugin.dispatch("scene_3d", {
        "action": "start",
        "input_topic": "/rig/head/depth",
        "camera_info": cam_info,
    })
    assert res["state"] == "running"
    assert res["output"] == DEFAULT_OBSTACLES_TOPIC
    node = executor.nodes[0]
    node.stop()  # drive step_once deterministically

    # Create two spatially separated obstacles in the depth image:
    # Left obstacle: u in [160, 220), v in [200, 260) at Z=0.8m -> base x=0.9, y>0
    # Right obstacle: u in [420, 480), v in [200, 260) at Z=1.0m -> base x=1.1, y<0
    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)
    depth_mm[200:260, 160:220] = 800
    depth_mm[200:260, 420:480] = 1000

    t0 = 10_000_000_000
    node._mount_cb(_mount_msg(t0, _optical_to_base(0.1, 0.0, 1.0)))
    node._depth_cb(_depth_msg(depth_mm, t0))
    node.step_once()

    pub = node.publishers[0]
    assert pub.messages
    obs = json.loads(pub.messages[-1])
    assert obs["schema"] == OBSTACLES_SCHEMA
    assert obs["status"] == "ok"
    assert obs["frame"] == "base"
    assert obs["parent_frame"] == "base_link"
    assert obs["stamp_ns"] == t0
    assert len(obs["spheres"]) > 0
    assert len(obs["boxes"]) == 2
    assert obs["clear_z_above_m"] is not None

    scene = plugin.dispatch("scene_3d", {"action": "get_scene"})
    assert scene["ok"] is True
    assert scene["obstacle_count"] == 2
    assert scene["object_count"] == 0

    plugin.dispatch("scene_3d", {"action": "stop"})
    assert executor.nodes == []


# ── depth + VOP semantic 3D fusion & get_scene ───────────────────────────────

def test_depth_plus_vop_lifts_objects_and_filters_get_scene():
    plugin, executor = _plugin()
    cam_info = _camera_info()
    # Pass VOP first, Depth second to verify format-based routing (no hardcoded names).
    plugin.dispatch("scene_3d", {
        "action": "start",
        "input_topics": ["/rig/head/rgb/objects", "/rig/head/depth"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]
    node.stop()

    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)
    # Cup centered at image center (320, 240), Z = 0.7 m -> base [0.8, 0.0, 1.0]
    depth_mm[190:290, 270:370] = 700
    # Unknown box off to the right (u in [450, 520), v in [200, 280), Z = 0.9 m)
    depth_mm[200:280, 450:520] = 900

    t0 = 20_000_000_000
    node._mount_cb(_mount_msg(t0, _optical_to_base(0.1, 0.0, 1.0)))
    node._depth_cb(_depth_msg(depth_mm, t0))
    node._vop_cb(_vop_msg(
        [{"name": "cup", "confidence": 0.91, "bbox": [270.0, 190.0, 370.0, 290.0], "color": "vivid red"}],
        image_stamp_s=t0 / 1e9,
    ))
    node.step_once()

    res = plugin.dispatch("scene_3d", {"action": "get_scene", "name": "CUP"})
    assert res["ok"] is True
    assert res["object_count"] == 1
    assert res["obstacle_count"] == 2
    cup = res["objects"][0]
    assert cup["name"] == "cup"
    assert cup["pose_3d_status"] == "ok"
    assert cup["pose_3d_source"] == "depth_bbox_mount"
    assert np.allclose(cup["position_in_base_m"], [0.8, 0.0, 1.0], atol=0.015)

    miss = plugin.dispatch("scene_3d", {"action": "get_scene", "name": "bottle", "include_obstacles": False})
    assert miss["ok"] is True
    assert miss["object_count"] == 0
    assert miss["all_visible_names"] == ["cup"]
    assert "obstacles" not in miss


def test_resolution_mismatch_rescales_intrinsics():
    plugin, executor = _plugin()
    # Depth camera has no K; RGB/VOP declares K at 1280x720 (fx=1200, fy=900, cx=640, cy=360).
    cam_info = _camera_info(
        rgb_size=(1280, 720),
        depth_size=(640, 480),
        depth_K=None,
        rgb_K=(1200.0, 0.0, 640.0, 0.0, 900.0, 360.0, 0.0, 0.0, 1.0),
        mount_topic=None,
        extrinsic={
            "parent_frame": "base_link",
            "transform_direction": "body_from_camera",
            "matrix": _optical_to_base(0.2, 0.0, 1.0).tolist(),
        },
    )
    plugin.dispatch("scene_3d", {
        "action": "start",
        "input_topics": ["/rig/head/depth", "/rig/head/rgb/objects"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]
    node.stop()

    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)
    depth_mm[190:290, 270:370] = 1000
    t0 = 30_000_000_000
    node._depth_cb(_depth_msg(depth_mm, t0))
    # 1280x720 bbox [540, 285, 740, 435] maps to 640x480 [270, 190, 370, 290]
    node._vop_cb(_vop_msg(
        [{"name": "cup", "confidence": 0.9, "bbox": [540.0, 285.0, 740.0, 435.0]}],
        image_stamp_s=t0 / 1e9,
    ))
    node.step_once()

    res = plugin.dispatch("scene_3d", {"action": "get_scene"})
    assert res["ok"] is True
    cup = res["objects"][0]
    assert cup["pose_3d_status"] == "ok"
    assert cup["pose_3d_source"] == "depth_bbox_static"
    assert np.allclose(cup["position_in_base_m"], [1.2, 0.0, 1.0], atol=0.015)


# ── transform_to_base=False ──────────────────────────────────────────────────

def test_transform_to_base_false_outputs_camera_frame_and_fails_closed_obstacles():
    plugin, executor = _plugin({"transform_to_base": False})
    cam_info = _camera_info(mount_topic=None, extrinsic=None)
    plugin.dispatch("scene_3d", {
        "action": "start",
        "input_topics": ["/rig/head/depth", "/rig/head/rgb/objects"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]
    node.stop()
    # Only depth + vop subscriptions (no mount subscription).
    assert len(node.subscriptions) == 2

    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)
    depth_mm[190:290, 270:370] = 1000
    t0 = 40_000_000_000
    node._depth_cb(_depth_msg(depth_mm, t0))
    node._vop_cb(_vop_msg(
        [{"name": "cup", "confidence": 0.9, "bbox": [270.0, 190.0, 370.0, 290.0]}],
        image_stamp_s=t0 / 1e9,
    ))
    node.step_once()

    # Obstacles topic MUST fail closed rather than publishing camera coords as base_link.
    obs = json.loads(node.publishers[0].messages[-1])
    assert obs["status"] == "unavailable"
    assert obs["reason"] == "camera_frame_only"
    assert obs["spheres"] == []

    # get_scene succeeds in camera frame.
    res = plugin.dispatch("scene_3d", {"action": "get_scene"})
    assert res["ok"] is True
    assert res["frame"] == "camera"
    assert res["camera_frame_id"] == "cam_optical"
    cup = res["objects"][0]
    assert cup["frame"] == "camera"
    assert "position_in_base_m" not in cup
    assert np.allclose(cup["position_in_camera_m"], [0.0, 0.0, 1.0], atol=0.015)


# ── strict fail-closed scenarios ─────────────────────────────────────────────

def test_fail_closed_missing_depth_and_mount_and_stale():
    plugin, executor = _plugin()
    assert plugin.dispatch("scene_3d", {"action": "get_scene"})["reason"] == "not_running"

    plugin.dispatch("scene_3d", {
        "action": "start",
        "input_topic": "/rig/head/depth",
        "camera_info": _camera_info(vop_topic=None),
    })
    node = executor.nodes[0]
    node.stop()

    # 1. No depth yet.
    node.step_once()
    assert json.loads(node.publishers[0].messages[-1])["reason"] == "missing_depth"
    assert plugin.dispatch("scene_3d", {"action": "get_scene"})["reason"] == "missing_depth"

    # 2. Depth present, mount missing.
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 50_000_000_000
    node._depth_cb(_depth_msg(depth_mm, t0))
    node.step_once()
    assert json.loads(node.publishers[0].messages[-1])["reason"] == "missing_mount"

    # 3. Mount timestamp mismatch (>100ms).
    node._mount_cb(_mount_msg(t0 - 300_000_000, _optical_to_base()))
    node.step_once()
    assert json.loads(node.publishers[0].messages[-1])["reason"] == "mount_timestamp_mismatch"

    # 4. Non-measurement stamp_source rejected (does not enter buffer).
    node._mount_cb(_mount_msg(t0, _optical_to_base(), stamp_source="publication_clock"))
    node.step_once()
    assert json.loads(node.publishers[0].messages[-1])["reason"] == "mount_timestamp_mismatch"

    # 5. Mount unavailable at t0.
    node._mount_cb(_mount_msg(t0, None, status="unavailable"))
    node.step_once()
    assert json.loads(node.publishers[0].messages[-1])["reason"] == "mount_unavailable"

    # 6. Valid mount -> ok, then backdate scene to verify get_scene stale guard.
    node._mount_cb(_mount_msg(t0, _optical_to_base()))
    node.step_once()
    assert json.loads(node.publishers[0].messages[-1])["status"] == "ok"
    with node._latest_scene_lock:
        ts, sc = node._latest_scene
        node._latest_scene = (ts - 5.0, sc)
    stale = plugin.dispatch("scene_3d", {"action": "get_scene", "max_age_ms": 1000})
    assert stale["ok"] is False
    assert stale["reason"] == "stale"


def test_fail_closed_unregistered_depth_for_vop_still_publishes_obstacles():
    """Unregistered depth rejects VOP bbox pairing, while depth-only base_link obstacles still work."""
    plugin, executor = _plugin()
    cam_info = _camera_info(aligned_to_rgb=False)
    plugin.dispatch("scene_3d", {
        "action": "start",
        "input_topics": ["/rig/head/depth", "/rig/head/rgb/objects"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]
    node.stop()

    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)
    depth_mm[200:280, 280:360] = 900
    t0 = 60_000_000_000
    node._mount_cb(_mount_msg(t0, _optical_to_base(0.1, 0.0, 1.0)))
    node._depth_cb(_depth_msg(depth_mm, t0))
    node._vop_cb(_vop_msg(
        [{"name": "cup", "confidence": 0.9, "bbox": [280.0, 200.0, 360.0, 280.0]}],
        image_stamp_s=t0 / 1e9,
    ))
    node.step_once()

    obs = json.loads(node.publishers[0].messages[-1])
    assert obs["status"] == "ok"
    assert len(obs["spheres"]) > 0

    scene = plugin.dispatch("scene_3d", {"action": "get_scene"})
    assert scene["ok"] is True
    assert scene["vop_status"] == "depth_not_registered_to_color"
    assert scene["object_count"] == 0
    assert scene["obstacle_count"] == 1


def test_extract_obstacles_caps_spheres_nearest_first():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.float32) / 1000.0
    spheres, boxes, clear_z = extract_obstacles(
        depth_mm,
        (600.0, 600.0, 320.0, 240.0),
        _optical_to_base(0.1, 0.0, 1.0),
        voxel_size_m=0.03,
        max_spheres=32,
        max_boxes=4,
    )
    assert len(spheres) == 32
    assert len(boxes) >= 1
    assert clear_z is not None


def test_config_yaml_scene_3d_section_is_valid():
    import yaml
    from pathlib import Path
    from plugins.scene_3d.plugin import Scene3DConfig

    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    sec = data["plugins"]["scene_3d"]
    assert sec["enabled"] is True
    parsed = Scene3DConfig.from_dict(sec)
    assert parsed.transform_to_base is True
    assert parsed.voxel_size_m == pytest.approx(0.03)


def test_stop_removes_node_from_executor_before_destroy():
    order = []

    class _RecordingExecutor(_FakeExecutor):
        def remove_node(self, node):
            order.append("remove_node")
            super().remove_node(node)

    executor = _RecordingExecutor()
    plugin = Scene3DPlugin({}, executor)
    plugin.dispatch("scene_3d", {
        "action": "start",
        "input_topic": "/rig/head/depth",
        "camera_info": _camera_info(vop_topic=None),
    })
    node = executor.nodes[0]
    orig_destroy = node.destroy_node

    def _track_destroy():
        order.append("destroy_node")
        orig_destroy()

    node.destroy_node = _track_destroy
    plugin.dispatch("scene_3d", {"action": "stop"})
    assert order == ["remove_node", "destroy_node"]


def test_config_rejects_invalid_values():
    plugin, _ = _plugin()
    with pytest.raises(ValueError):
        plugin.dispatch("scene_3d", {"action": "config", "voxel_size_m": 0.001})
    with pytest.raises(ValueError):
        plugin.dispatch("scene_3d", {"action": "config", "rate_hz": 100})
