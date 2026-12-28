"""
tests/test_vop_3d.py — Offline tests for VOP optional depth input & 3D localization.

Covers:
  - 100% 2D fallback when no depth port is wired
  - Seg mask decoding (both TRT output orders) + depth + dynamic motus.camera_mount/1 accuracy
  - Detection-only engine (no seg masks) bbox-interior fallback
  - RGB/Depth resolution mismatch with camera_info._rescale_K
  - Static extrinsic and base_footprint ground-projected mount support
  - Fail-closed guarantees (unregistered depth, non-zero pixel offset, missing depth,
    timestamp mismatch, missing K, camera_id mismatch, mount unavailable, mount
    epoch/child_frame/clock_id/timestamp mismatch, invalid matrix, insufficient
    depth pixels, unstamped frame)
  - Cached depth decompression for repeated frames with same depth stamp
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
    _wait_until,
    frame_bytes,
)

import plugins.vop as vop_plugin  # noqa: E402
from plugins.camera_info import SCHEMA as CAMERA_SCHEMA  # noqa: E402
from plugins.vision_runtime import LetterboxMeta, decode_detections_with_masks  # noqa: E402
from plugins.vop_3d import (  # noqa: E402
    DEPTH_FORMAT,
    DEPTH_HEIGHT,
    DEPTH_WIDTH,
    MOUNT_SCHEMA,
    decode_depth_zlib,
    resolve_intrinsics,
    validate_rigid_matrix,
)


def _stamp(ns: int):
    return types.SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def _stamped_image(data: bytes, ns: int, frame_id: str = "cam_optical", fmt: str = "jpeg"):
    msg = _FakeCompressedImage(data, fmt=fmt)
    msg.header.stamp = _stamp(ns)
    msg.header.frame_id = frame_id
    return msg


def _encode_depth_mm(depth_mm: np.ndarray) -> bytes:
    assert depth_mm.shape == (DEPTH_HEIGHT, DEPTH_WIDTH)
    return zlib.compress(depth_mm.astype("<u2").tobytes(), level=1)


def _optical_to_base_matrix(tx: float = 0.1, ty: float = 0.0, tz: float = 1.2) -> np.ndarray:
    """Standard camera optical frame (X right, Y down, Z forward) -> base (X fwd, Y left, Z up)."""
    return np.array([
        [0.0,  0.0, 1.0, tx],
        [-1.0, 0.0, 0.0, ty],
        [0.0, -1.0, 0.0, tz],
        [0.0,  0.0, 0.0, 1.0],
    ], dtype=np.float64)


class _FakeSegModel:
    """Mimics yoloe-26s-seg: emits (1, K, 38) rows + (1, 32, 160, 160) mask prototypes."""

    def __init__(self, rows, mask_boxes_norm, *, reverse_outputs: bool = False):
        self._reverse = reverse_outputs
        self._rows_orig = [list(r) for r in rows]
        self._mask_boxes_norm = list(mask_boxes_norm)

    @property
    def input_size(self):
        return (640, 640)

    def infer(self, frame):
        h, w = frame.shape[:2]
        in_w, in_h = self.input_size
        scale = min(in_w / float(w), in_h / float(h))
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        pad_x = (in_w - new_w) // 2
        pad_y = (in_h - new_h) // 2
        meta = LetterboxMeta(scale, float(pad_x), float(pad_y), w, h)

        n_mask = 32
        det_rows = []
        protos = np.full((1, n_mask, 160, 160), -4.0, dtype=np.float32)
        for idx, (row, (nx1, ny1, nx2, ny2)) in enumerate(zip(self._rows_orig, self._mask_boxes_norm)):
            x1, y1, x2, y2, score, cls_id = row
            lb_row = [
                x1 * scale + pad_x,
                y1 * scale + pad_y,
                x2 * scale + pad_x,
                y2 * scale + pad_y,
                score,
                cls_id,
            ]
            coeffs = np.zeros(n_mask, dtype=np.float32)
            coeffs[idx] = 1.0
            det_rows.append(lb_row + coeffs.tolist())

            px1 = int(round((nx1 * w * scale + pad_x) * 160.0 / in_w))
            px2 = int(round((nx2 * w * scale + pad_x) * 160.0 / in_w))
            py1 = int(round((ny1 * h * scale + pad_y) * 160.0 / in_h))
            py2 = int(round((ny2 * h * scale + pad_y) * 160.0 / in_h))
            protos[0, idx, py1:py2, px1:px2] = 4.0

        det = np.array(det_rows, dtype=np.float32).reshape(1, len(det_rows), 6 + n_mask)
        outputs = [protos, det] if self._reverse else [det, protos]
        return outputs, meta


class _FakeDetOnlyModel:
    """Mimics detection-only engine (e.g. ovdeim-m-768): (1, K, 6) with no mask prototypes."""

    def __init__(self, rows):
        self._det = np.array(list(rows), dtype=np.float32).reshape(1, -1, 6)

    @property
    def input_size(self):
        return (640, 640)

    def infer(self, frame):
        h, w = frame.shape[:2]
        return [self._det], LetterboxMeta(1.0, 0.0, 0.0, w, h)


def _make_plugin(model, cfg=None):
    executor = _FakeExecutor()
    plugin = vop_plugin.VideoObjectPerceptionPlugin(cfg or {}, "testns", executor)
    plugin._model = model
    plugin._vocabulary = ["cup", "bottle", "box"]
    return plugin, executor


def _camera_info_pair(
    *,
    rgb_topic="/rig/head/rgb",
    depth_topic="/rig/head/depth",
    rgb_size=(640, 480),
    depth_size=(640, 480),
    rgb_K=(600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0),
    depth_K=(600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0),
    rgb_id="robot/head_cam",
    depth_id="robot/head_cam",
    mount_topic="/rig/head/body_mount",
    parent_frame="base_link",
    mount_origin=None,
    epoch="ep1",
    version="v1",
    clock_id="cam_sys_clock",
    extrinsic=None,
    frame_id="cam_optical",
    aligned_to_rgb=True,
    depth_vendor_extra=None,
):
    rgb_vendor = {"frame_id": frame_id, "clock_id": clock_id}
    depth_vendor = {"frame_id": frame_id, "clock_id": clock_id}
    if aligned_to_rgb is not None:
        depth_vendor["aligned_to_rgb"] = aligned_to_rgb
    if depth_vendor_extra:
        depth_vendor.update(depth_vendor_extra)
    if mount_topic:
        mount_decl = {
            "schema": MOUNT_SCHEMA,
            "topic": mount_topic,
            "parent_frame": parent_frame,
            "child_frame": frame_id,
            "mode": "dynamic",
            "length_unit": "m",
            "transform_direction": "body_from_camera",
            "epoch": epoch,
            "version": version,
        }
        if mount_origin is not None:
            mount_decl["origin"] = mount_origin
        rgb_vendor["body_mount"] = mount_decl
        depth_vendor["body_mount"] = mount_decl

    rgb_entry = {
        "schema": CAMERA_SCHEMA,
        "topic": rgb_topic,
        "format": "image/jpeg",
        "id": rgb_id,
        "width": rgb_size[0],
        "height": rgb_size[1],
        "K": list(rgb_K) if rgb_K is not None else None,
        "vendor": rgb_vendor,
    }
    depth_entry = {
        "schema": CAMERA_SCHEMA,
        "topic": depth_topic,
        "format": DEPTH_FORMAT,
        "id": depth_id,
        "width": depth_size[0],
        "height": depth_size[1],
        "K": list(depth_K) if depth_K is not None else None,
        "vendor": depth_vendor,
    }
    if extrinsic is not None:
        depth_entry["extrinsic"] = extrinsic
    return {rgb_topic: rgb_entry, depth_topic: depth_entry}


def _mount_msg(
    stamp_ns: int,
    matrix,
    *,
    status: str = "available",
    reason=None,
    parent_frame: str = "base_link",
    child_frame: str = "cam_optical",
    epoch: str = "ep1",
    version: str = "v1",
    clock_id: str = "cam_sys_clock",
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
        "reason": reason,
        "matrix": matrix.tolist() if isinstance(matrix, np.ndarray) else matrix,
    })
    return msg


# ── schema & 2D fallback ─────────────────────────────────────────────────────

def test_topic_in_appends_optional_depth_port_after_rgb():
    ports = vop_plugin.TOOLS[0]["topic_in"]
    assert ports[0]["format"] == "image/jpeg"
    assert ports[1]["format"] == DEPTH_FORMAT
    cfg_props = vop_plugin.TOOLS[0]["configSchema"]["properties"]
    assert cfg_props["transform_to_base"]["type"] == "boolean"
    assert cfg_props["transform_to_base"]["default"] is True
    assert cfg_props["transform_to_base"]["scope"] == "instance"


def test_transform_to_base_false_outputs_camera_frame_without_mount():
    """With transform_to_base=False, VOP skips mount subscription and outputs camera optical coords."""
    model = _FakeSegModel(
        rows=[[260.0, 180.0, 380.0, 300.0, 0.92, 0]],
        mask_boxes_norm=[(260 / 640, 180 / 480, 380 / 640, 300 / 480)],
    )
    plugin, executor = _make_plugin(model)
    plugin.dispatch("vop", {
        "action": "config",
        "instance_id": "vop-cam",
        "transform_to_base": False,
    })
    cam_info = _camera_info_pair(mount_topic=None, extrinsic=None)
    plugin.dispatch("vop", {
        "action": "start",
        "instance_id": "vop-cam",
        "input_topics": ["/rig/head/rgb", "/rig/head/depth"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]
    # Only RGB + Depth subscriptions (no mount subscription).
    assert len(node.subscriptions) == 2
    info = plugin.dispatch("vop", {"action": "info", "instance_id": "vop-cam"})
    assert info["instances"]["vop-cam"]["transform_to_base"] is False

    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    node._depth_cb(_stamped_image(_encode_depth_mm(depth_mm), t0, fmt=DEPTH_FORMAT))
    node._image_cb(_stamped_image(frame_bytes(640, 480), t0))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    obj = json.loads(pub.messages[0])["objects"][0]
    assert obj["pose_3d_status"] == "ok"
    assert obj["frame"] == "camera"
    assert obj["camera_frame_id"] == "cam_optical"
    assert obj["pose_3d_source"] == "depth_mask_camera"
    assert "position_in_base_m" not in obj
    assert np.allclose(obj["position_in_camera_m"], [0.0, 0.0, 1.0], atol=0.01)


def test_no_depth_wired_keeps_exact_2d_behavior():
    model = _FakeSegModel(rows=[[100.0, 50.0, 200.0, 150.0, 0.9, 0]],
                          mask_boxes_norm=[(100 / 640, 50 / 480, 200 / 640, 150 / 480)])
    plugin, executor = _make_plugin(model)
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    assert len(node.subscriptions) == 1

    node._image_cb(_stamped_image(frame_bytes(640, 480), 1_000_000_000))
    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    obj = json.loads(pub.messages[0])["objects"][0]
    assert obj["name"] == "cup"
    assert "position_in_base_m" not in obj
    assert "pose_3d_status" not in obj
    assert "size_m" not in obj


def test_start_routes_reversed_input_topics_by_camera_info_format():
    model = _FakeSegModel(rows=[], mask_boxes_norm=[])
    plugin, executor = _make_plugin(model)
    cam_info = _camera_info_pair(rgb_topic="/a/stream0", depth_topic="/a/stream1")
    plugin.dispatch("vop", {
        "action": "start",
        "input_topics": ["/a/stream1", "/a/stream0"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]
    assert node._input_topic == "/a/stream0"
    assert node._depth_topic == "/a/stream1"

    info = plugin.dispatch("vop", {"action": "info"})
    assert info["topic_in"] == [
        {"topic": "/a/stream0", "format": "image/jpeg"},
        {"topic": "/a/stream1", "format": DEPTH_FORMAT},
    ]


# ── accurate 3D back-projection with seg mask + dynamic mount ────────────────

@pytest.mark.parametrize("reverse_outputs", [False, True])
def test_seg_mask_depth_dynamic_mount_backprojection_accuracy(reverse_outputs):
    """Verify 3D center, size_m, erosion of edge flying points, and TRT output ordering."""
    model = _FakeSegModel(
        rows=[[260.0, 180.0, 380.0, 300.0, 0.92, 0]],
        mask_boxes_norm=[(260 / 640, 180 / 480, 380 / 640, 300 / 480)],
        reverse_outputs=reverse_outputs,
    )
    plugin, executor = _make_plugin(model)
    cam_info = _camera_info_pair()
    plugin.dispatch("vop", {
        "action": "start",
        "input_topics": ["/rig/head/rgb", "/rig/head/depth"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]

    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 5000, dtype=np.uint16)
    depth_mm[180:300, 260:380] = 1000
    # Inject edge flying points right on the 1-px mask border to verify erosion strips them.
    depth_mm[180, 260:380] = 4500
    depth_mm[299, 260:380] = 4500
    depth_mm[180:300, 260] = 4500
    depth_mm[180:300, 379] = 4500

    t0 = 10_000_000_000
    node._mount_cb(_mount_msg(t0 + 10_000_000, _optical_to_base_matrix(0.1, 0.0, 1.2)))
    node._depth_cb(_stamped_image(_encode_depth_mm(depth_mm), t0 + 15_000_000, fmt=DEPTH_FORMAT))
    node._image_cb(_stamped_image(frame_bytes(640, 480), t0))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    obj = json.loads(pub.messages[0])["objects"][0]

    assert obj["pose_3d_status"] == "ok"
    assert obj["frame"] == "base"
    assert obj["parent_frame"] == "base_link"
    assert obj["mount_accuracy_validated"] is False
    assert obj["pose_3d_source"] == "depth_mask_mount"
    assert obj["depth_stamp_ms"] == (t0 + 15_000_000) // 1_000_000
    assert np.allclose(obj["position_in_base_m"], [1.1, 0.0, 1.2], atol=0.01)
    dx, dy, dz = obj["size_m"]
    assert dx < 0.02
    assert 0.14 <= dy <= 0.21
    assert 0.14 <= dz <= 0.21


def test_detection_only_model_uses_bbox_interior_fallback():
    """Detection-only engines (no mask prototypes) fall back to eroded bbox interior."""
    model = _FakeDetOnlyModel(rows=[[260.0, 180.0, 380.0, 300.0, 0.9, 1]])
    plugin, executor = _make_plugin(model)
    plugin.dispatch("vop", {
        "action": "start",
        "input_topics": ["/rig/head/rgb", "/rig/head/depth"],
        "camera_info": _camera_info_pair(),
    })
    node = executor.nodes[0]
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    node._mount_cb(_mount_msg(t0, _optical_to_base_matrix(0.1, 0.0, 1.2)))
    node._depth_cb(_stamped_image(_encode_depth_mm(depth_mm), t0, fmt=DEPTH_FORMAT))
    node._image_cb(_stamped_image(frame_bytes(640, 480), t0))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    obj = json.loads(pub.messages[0])["objects"][0]
    assert obj["pose_3d_status"] == "ok"
    assert obj["pose_3d_source"] == "depth_bbox_mount"
    assert np.allclose(obj["position_in_base_m"], [1.1, 0.0, 1.2], atol=0.01)


def test_base_footprint_mount_is_accepted_with_ground_projected_origin():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(parent_frame="base_footprint"),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix(0.1, 0.0, 1.4), parent_frame="base_footprint"),
        rgb_stamp_ns=t0,
    )
    assert obj["pose_3d_status"] == "ok"
    assert obj["parent_frame"] == "base_footprint"
    assert obj["frame_origin"] == "ground_projected"
    assert np.allclose(obj["position_in_base_m"], [1.1, 0.0, 1.4], atol=0.01)


# ── RGB / Depth resolution mismatch (_rescale_K) ─────────────────────────────

def test_resolution_mismatch_rescales_intrinsics_and_maps_bbox():
    """RGB is 1280x720 with K at 1280x720; depth is 640x480. K must be rescaled."""
    rgb_K = (1200.0, 0.0, 640.0, 0.0, 900.0, 360.0, 0.0, 0.0, 1.0)
    cam_info = _camera_info_pair(
        rgb_size=(1280, 720),
        depth_size=(640, 480),
        rgb_K=rgb_K,
        depth_K=None,
        mount_topic=None,
        extrinsic={
            "parent_frame": "base_link",
            "transform_direction": "body_from_camera",
            "matrix": _optical_to_base_matrix(0.2, -0.1, 1.0).tolist(),
        },
    )
    intr, err = resolve_intrinsics(
        cam_info["/rig/head/rgb"], cam_info["/rig/head/depth"], (480, 640)
    )
    assert err is None
    assert np.allclose(intr, (600.0, 600.0, 320.0, 240.0), atol=1e-6)

    model = _FakeSegModel(
        rows=[[520.0, 270.0, 760.0, 450.0, 0.9, 1]],
        mask_boxes_norm=[(520 / 1280, 270 / 720, 760 / 1280, 450 / 720)],
    )
    plugin, executor = _make_plugin(model)
    plugin.dispatch("vop", {
        "action": "start",
        "input_topics": ["/rig/head/rgb", "/rig/head/depth"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]

    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)
    depth_mm[180:300, 260:380] = 1500
    t0 = 20_000_000_000
    node._depth_cb(_stamped_image(_encode_depth_mm(depth_mm), t0, fmt=DEPTH_FORMAT))
    node._image_cb(_stamped_image(frame_bytes(1280, 720), t0))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    obj = json.loads(pub.messages[0])["objects"][0]
    assert obj["pose_3d_status"] == "ok"
    assert obj["pose_3d_source"] == "depth_mask_static"
    assert np.allclose(obj["position_in_base_m"], [1.7, -0.1, 1.0], atol=0.01)


# ── strict fail-closed scenarios ─────────────────────────────────────────────

def _run_one_frame(cam_info, *, depth_mm=None, depth_stamp_ns=None, mount_packet=None, rgb_stamp_ns=10_000_000_000):
    model = _FakeSegModel(
        rows=[[260.0, 180.0, 380.0, 300.0, 0.9, 0]],
        mask_boxes_norm=[(260 / 640, 180 / 480, 380 / 640, 300 / 480)],
    )
    plugin, executor = _make_plugin(model)
    plugin.dispatch("vop", {
        "action": "start",
        "input_topics": ["/rig/head/rgb", "/rig/head/depth"],
        "camera_info": cam_info,
    })
    node = executor.nodes[0]
    if mount_packet is not None:
        node._mount_cb(mount_packet)
    if depth_mm is not None:
        node._depth_cb(_stamped_image(_encode_depth_mm(depth_mm), depth_stamp_ns, fmt=DEPTH_FORMAT))
    msg = _FakeCompressedImage(frame_bytes(640, 480))
    if rgb_stamp_ns is not None:
        msg.header.stamp = _stamp(rgb_stamp_ns)
    node._image_cb(msg)
    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    return json.loads(pub.messages[0])["objects"][0]


@pytest.mark.parametrize("aligned_to_rgb,extra", [
    (False, None),
    (None, None),
    (None, {"registration_to_color": "unknown"}),
    (True, {"registration": "unverified"}),
])
def test_fail_closed_unregistered_depth(aligned_to_rgb, extra):
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(aligned_to_rgb=aligned_to_rgb, depth_vendor_extra=extra),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix()),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "depth_not_registered_to_color"


def test_fail_closed_nonzero_rgb_pixel_mapping_offset():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(
            depth_vendor_extra={"rgb_pixel_mapping": {"scale": [1.0, 4.0 / 3.0], "offset": [0.0, 1.0 / 6.0]}}
        ),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix()),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "unsupported_rgb_pixel_mapping"


def test_fail_closed_mount_epoch_or_clock_mismatch():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(epoch="ep1", clock_id="cam_sys_clock"),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix(), epoch="ep_other"),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "missing_mount"

    obj2 = _run_one_frame(
        _camera_info_pair(epoch="ep1", clock_id="cam_sys_clock"),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix(), clock_id="other_clock"),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj2
    assert obj2["pose_3d_status"] == "missing_mount"

    # Non-measurement stamp_source rejected.
    obj3 = _run_one_frame(
        _camera_info_pair(epoch="ep1", clock_id="cam_sys_clock"),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix(), stamp_source="publication_clock"),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj3
    assert obj3["pose_3d_status"] == "missing_mount"

    # Dynamic mount declaration omitting epoch rejected.
    obj4 = _run_one_frame(
        _camera_info_pair(epoch="", clock_id="cam_sys_clock"),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix(), epoch=""),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj4
    assert obj4["pose_3d_status"] == "missing_mount"


def test_fail_closed_missing_depth():
    obj = _run_one_frame(_camera_info_pair())
    assert obj["name"] == "cup"
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "missing_depth"


def test_fail_closed_depth_timestamp_mismatch():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(),
        depth_mm=depth_mm,
        depth_stamp_ns=t0 + 250_000_000,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix()),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "depth_timestamp_mismatch"


def test_fail_closed_missing_intrinsics():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(rgb_K=None, depth_K=None),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix()),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "missing_intrinsics"


def test_fail_closed_camera_id_mismatch():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(rgb_id="robot/cam_a", depth_id="robot/cam_b"),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix()),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "camera_id_mismatch"


def test_fail_closed_mount_unavailable():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, None, status="unavailable", reason="stale joints"),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "mount_unavailable"


def test_fail_closed_mount_timestamp_mismatch():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0 - 300_000_000, _optical_to_base_matrix()),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "mount_timestamp_mismatch"


def test_fail_closed_non_finite_mount_matrix():
    bad = _optical_to_base_matrix()
    bad[0, 3] = float("nan")
    assert validate_rigid_matrix(bad) is None

    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    non_rigid = np.diag([2.0, 1.0, 1.0, 1.0])
    obj = _run_one_frame(
        _camera_info_pair(),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, non_rigid),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "invalid_mount_matrix"


def test_fail_closed_insufficient_valid_depth_pixels():
    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)
    depth_mm[240:242, 320:322] = 1000
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix()),
        rgb_stamp_ns=t0,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "insufficient_depth_pixels"


def test_fail_closed_missing_rgb_timestamp():
    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    obj = _run_one_frame(
        _camera_info_pair(),
        depth_mm=depth_mm,
        depth_stamp_ns=t0,
        mount_packet=_mount_msg(t0, _optical_to_base_matrix()),
        rgb_stamp_ns=None,
    )
    assert "position_in_base_m" not in obj
    assert obj["pose_3d_status"] == "missing_timestamp"


def test_decode_depth_zlib_rejects_bad_payload():
    with pytest.raises(ValueError):
        decode_depth_zlib(b"not-zlib")
    with pytest.raises(ValueError):
        decode_depth_zlib(zlib.compress(b"\x00" * 100))


def test_decode_detections_with_masks_letterbox_crop():
    """Verify letterbox padding is cropped out of mask prototypes accurately."""
    meta = LetterboxMeta(1.0, 0.0, 80.0, 640, 480)
    protos = np.zeros((1, 4, 160, 160), dtype=np.float32)
    protos[0, 0, 20:140, :] = 1.0
    det = np.array([[[10.0, 90.0, 100.0, 180.0, 0.85, 0.0, 1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    boxes, scores, classes, logits = decode_detections_with_masks(
        [det, protos], meta, 0.5, input_size=(640, 640)
    )
    assert boxes.shape == (1, 4)
    assert logits is not None
    assert logits.shape == (1, 120, 160)
    assert np.all(logits == 1.0)


# ── get_latest_objects pull action ───────────────────────────────────────────

def test_get_latest_objects_advertised_in_schema():
    schema = vop_plugin.TOOLS[0]["inputSchema"]
    assert "get_latest_objects" in schema["properties"]["action"]["enum"]
    assert schema["x-action-params"]["get_latest_objects"]["params"] == [
        "input_topic", "name", "max_age_ms"
    ]


def test_get_latest_objects_returns_latest_3d_and_filters_by_name():
    model = _FakeSegModel(
        rows=[
            [260.0, 180.0, 380.0, 300.0, 0.92, 0],  # cup
            [100.0, 100.0, 200.0, 200.0, 0.88, 1],  # bottle
        ],
        mask_boxes_norm=[
            (260 / 640, 180 / 480, 380 / 640, 300 / 480),
            (100 / 640, 100 / 480, 200 / 640, 200 / 480),
        ],
    )
    plugin, executor = _make_plugin(model)
    # Not running yet -> fail closed.
    idle = plugin.dispatch("vop", {"action": "get_latest_objects"})
    assert idle["ok"] is False
    assert idle["reason"] == "not_running"

    plugin.dispatch("vop", {
        "action": "start",
        "input_topics": ["/rig/head/rgb", "/rig/head/depth"],
        "camera_info": _camera_info_pair(),
    })
    node = executor.nodes[0]
    # Running but no frame yet -> fail closed.
    no_frames = plugin.dispatch("vop", {"action": "get_latest_objects"})
    assert no_frames["ok"] is False
    assert no_frames["reason"] == "no_frames_yet"

    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 1000, dtype=np.uint16)
    t0 = 10_000_000_000
    node._mount_cb(_mount_msg(t0, _optical_to_base_matrix(0.1, 0.0, 1.2)))
    node._depth_cb(_stamped_image(_encode_depth_mm(depth_mm), t0, fmt=DEPTH_FORMAT))
    node._image_cb(_stamped_image(frame_bytes(640, 480), t0))
    assert _wait_until(lambda: bool(node.publishers[0].messages))

    # Full pull.
    res = plugin.dispatch("vop", {"action": "get_latest_objects"})
    assert res["ok"] is True
    assert res["depth_enabled"] is True
    assert res["transform_to_base"] is True
    assert res["count"] == 2
    assert res["objects"][0]["name"] == "cup"
    assert res["objects"][0]["pose_3d_status"] == "ok"
    assert np.allclose(res["objects"][0]["position_in_base_m"], [1.1, 0.0, 1.2], atol=0.01)

    # Filter by name (case-insensitive).
    filtered = plugin.dispatch("vop", {"action": "get_latest_objects", "name": "CUP"})
    assert filtered["ok"] is True
    assert filtered["count"] == 1
    assert filtered["objects"][0]["name"] == "cup"

    # Filter miss reports all_visible_names.
    miss = plugin.dispatch("vop", {"action": "get_latest_objects", "name": "box"})
    assert miss["ok"] is True
    assert miss["count"] == 0
    assert miss["all_visible_names"] == ["bottle", "cup"]


def test_get_latest_objects_fails_closed_when_stale_or_ambiguous():
    model = _FakeSegModel(
        rows=[[260.0, 180.0, 380.0, 300.0, 0.9, 0]],
        mask_boxes_norm=[(260 / 640, 180 / 480, 380 / 640, 300 / 480)],
    )
    plugin, executor = _make_plugin(model)
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/a"})
    node_a = executor.nodes[0]
    node_a._image_cb(_stamped_image(frame_bytes(640, 480), 1_000_000_000))
    assert _wait_until(lambda: bool(node_a.publishers[0].messages))

    # Backdate snapshot by 5 seconds to trigger stale rejection.
    with node_a._latest_lock:
        mono_ts, payload = node_a._latest_snapshot
        node_a._latest_snapshot = (mono_ts - 5.0, payload)
    stale = plugin.dispatch("vop", {"action": "get_latest_objects", "max_age_ms": 1000})
    assert stale["ok"] is False
    assert stale["reason"] == "stale"
    assert stale["age_ms"] >= 4500

    # Two running instances without input_topic -> ambiguous_instance.
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/b"})
    ambig = plugin.dispatch("vop", {"action": "get_latest_objects"})
    assert ambig["ok"] is False
    assert ambig["reason"] == "ambiguous_instance"
    assert ambig["instances"] == ["/cam/a", "/cam/b"]
