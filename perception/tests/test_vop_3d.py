"""
tests/test_vop_3d.py — Offline tests for VOP optional depth input & 3D localization.

Covers:
  - 100% 2D fallback when no depth port is wired
  - Seg mask decoding (both TRT output orders) + depth + dynamic motus.camera_mount/1 accuracy
  - RGB/Depth resolution mismatch with camera_info._rescale_K
  - Static extrinsic and multi-hop /tf + /tf_static fallback
  - Fail-closed guarantees (missing depth, timestamp mismatch, missing K,
    camera_id mismatch, mount unavailable, mount timestamp mismatch, invalid
    matrix, insufficient depth pixels, unstamped frame)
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
    TFBuffer,
    decode_depth_zlib,
    resolve_intrinsics,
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
    """Standard camera optical frame (X right, Y down, Z forward) -> base_link (X fwd, Y left, Z up)."""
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
    extrinsic=None,
    frame_id="cam_optical",
):
    rgb_vendor = {"frame_id": frame_id}
    depth_vendor = {"frame_id": frame_id}
    if mount_topic:
        mount_decl = {
            "schema": MOUNT_SCHEMA,
            "topic": mount_topic,
            "parent_frame": "base_link",
            "child_frame": frame_id,
            "mode": "dynamic",
            "length_unit": "m",
            "transform_direction": "body_from_camera",
        }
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


def _mount_msg(stamp_ns: int, matrix, *, status: str = "available", reason=None):
    msg = _FakeString()
    msg.data = json.dumps({
        "schema": MOUNT_SCHEMA,
        "parent_frame": "base_link",
        "child_frame": "cam_optical",
        "mode": "dynamic",
        "length_unit": "m",
        "transform_direction": "body_from_camera",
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
    # Pass depth FIRST in input_topics to verify classification uses format, never topic name.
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
    # Object occupies pixels u in [260, 380), v in [180, 300) at depth Z = 1.0 m.
    # With K: fx=fy=600, cx=320, cy=240:
    #   u in [260, 380) -> x_cam in [-0.10, +0.10] m, median ~ 0.0 m
    #   v in [180, 300) -> y_cam in [-0.10, +0.10] m, median ~ 0.0 m
    #   Z = 1.0 m
    # With optical->base (tx=0.1, ty=0.0, tz=1.2):
    #   base_x = Z + 0.1 = 1.1 m
    #   base_y = -x_cam + 0.0 = 0.0 m
    #   base_z = -y_cam + 1.2 = 1.2 m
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

    depth_mm = np.full((DEPTH_HEIGHT, DEPTH_WIDTH), 5000, dtype=np.uint16)  # 5m background
    depth_mm[180:300, 260:380] = 1000  # 1.0m object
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
    assert obj["pose_3d_source"] == "depth_mask_mount"
    assert obj["depth_stamp_ms"] == (t0 + 15_000_000) // 1_000_000
    assert np.allclose(obj["position_in_base_m"], [1.1, 0.0, 1.2], atol=0.01)
    # 120 px at 1m with f=600 -> 0.20 m width & height (5th-95th percentile ~ 0.18 m).
    dx, dy, dz = obj["size_m"]
    assert dx < 0.02
    assert 0.14 <= dy <= 0.21
    assert 0.14 <= dz <= 0.21


# ── RGB / Depth resolution mismatch (_rescale_K) ─────────────────────────────

def test_resolution_mismatch_rescales_intrinsics_and_maps_bbox():
    """RGB is 1280x720 with K at 1280x720; depth is 640x480. K must be rescaled."""
    # Declare K ONLY on RGB at 1280x720: fx=1200, fy=900, cx=640, cy=360.
    # Rescaled to 640x480: fx=600, fy=600, cx=320, cy=240.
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
    # Verify resolve_intrinsics directly.
    intr, err = resolve_intrinsics(
        cam_info["/rig/head/rgb"], cam_info["/rig/head/depth"], (480, 640)
    )
    assert err is None
    assert np.allclose(intr, (600.0, 600.0, 320.0, 240.0), atol=1e-6)

    # Box in 1280x720: [520, 270, 760, 450] -> in 640x480: [260, 180, 380, 300].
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
    depth_mm[180:300, 260:380] = 1500  # 1.5 m
    t0 = 20_000_000_000
    node._depth_cb(_stamped_image(_encode_depth_mm(depth_mm), t0, fmt=DEPTH_FORMAT))
    node._image_cb(_stamped_image(frame_bytes(1280, 720), t0))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    obj = json.loads(pub.messages[0])["objects"][0]
    assert obj["pose_3d_status"] == "ok"
    assert obj["pose_3d_source"] == "depth_mask_static"
    # Z=1.5, x_cam=0, y_cam=0 -> base = [1.5+0.2, 0-0.1, 0+1.0] = [1.7, -0.1, 1.0]
    assert np.allclose(obj["position_in_base_m"], [1.7, -0.1, 1.0], atol=0.01)


# ── TF fallback ──────────────────────────────────────────────────────────────

def test_tf_buffer_resolves_multihop_static_and_dynamic_chain():
    buf = TFBuffer()

    def _tf(parent, child, trans, quat, stamp_ns=0):
        return types.SimpleNamespace(
            header=types.SimpleNamespace(frame_id=parent, stamp=_stamp(stamp_ns)),
            child_frame_id=child,
            transform=types.SimpleNamespace(
                translation=types.SimpleNamespace(x=trans[0], y=trans[1], z=trans[2]),
                rotation=types.SimpleNamespace(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
            ),
        )

    # Static: base_link -> head_link (+0.1, 0, +1.0)
    buf.push_tf_message(
        types.SimpleNamespace(transforms=[_tf("base_link", "head_link", (0.1, 0.0, 1.0), (0, 0, 0, 1))]),
        is_static=True,
    )
    # Dynamic: head_link -> cam_optical (+0.0, 0.0, +0.2) at t=5s
    t0 = 5_000_000_000
    buf.push_tf_message(
        types.SimpleNamespace(transforms=[_tf("head_link", "cam_optical", (0.0, 0.0, 0.2), (0, 0, 0, 1), t0)]),
        is_static=False,
    )
    mat, err = buf.lookup("base_link", "cam_optical", t0 + 20_000_000)
    assert err is None
    assert np.allclose(mat[:3, 3], [0.1, 0.0, 1.2], atol=1e-6)

    # Stale timestamp fails closed.
    mat2, err2 = buf.lookup("base_link", "cam_optical", t0 + 500_000_000)
    assert mat2 is None
    assert err2 == "mount_timestamp_mismatch"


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
        depth_stamp_ns=t0 + 250_000_000,  # 250 ms > 100 ms tolerance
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
    from plugins.vop_3d import validate_rigid_matrix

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
    depth_mm = np.zeros((DEPTH_HEIGHT, DEPTH_WIDTH), dtype=np.uint16)  # all invalid (0)
    depth_mm[240:242, 320:322] = 1000  # only 4 pixels (< 15)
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
    # Original 640x480 fitted into 640x640 -> scale=1.0, pad_x=0, pad_y=80.
    # In 160x160 proto space, pad_y maps to 20..140 (height 120).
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
