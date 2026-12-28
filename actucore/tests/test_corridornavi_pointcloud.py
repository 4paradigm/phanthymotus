"""Tests for corridornavi point-cloud decoding and coordinate-frame presets."""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.corridornavi.pointcloud import (
    FRAME_PRESETS,
    decode_pointcloud,
    slice_xy,
)


def _pack_standard(points: list[tuple[float, float, float]], *, step: int = 22) -> bytes:
    """Pack points in Motus standard `<II` layout with arbitrary stride (e.g. G1 step=22)."""
    pad = b"\x00" * (step - 12)
    chunks = [struct.pack("<II", step, len(points))]
    for x, y, z in points:
        chunks.append(struct.pack("<fff", x, y, z) + pad)
    return b"".join(chunks)


def _pack_legacy(points: list[tuple[float, float, float]]) -> bytes:
    """Pack points in legacy `[u32 count][N * 16B]` layout (count >= 256)."""
    chunks = [struct.pack("<I", len(points))]
    for x, y, z in points:
        chunks.append(struct.pack("<ffff", x, y, z, 1.0))
    return b"".join(chunks)


def test_decode_standard_g1_step22_and_inverted_z():
    # Real Shanghai 009 G1 Mid-360 uses point_step=22 (not divisible by 4)
    # and +Z down (floor at z=+1.12 -> body z_up=-1.12).
    raw = _pack_standard([(2.0, 1.0, 1.12), (3.0, -0.8, -0.20)], step=22)
    xyz, info = decode_pointcloud(raw, frame_preset="g1_inverted")
    assert xyz is not None
    assert info["layout"] == "standard"
    assert info["point_step"] == 22
    assert xyz.shape == (2, 3)
    np.testing.assert_allclose(xyz[0], [2.0, 1.0, -1.12], atol=1e-5)
    np.testing.assert_allclose(xyz[1], [3.0, -0.8, 0.20], atol=1e-5)


def test_decode_all_frame_presets_exact_axes():
    pt = [(1.0, 2.0, 3.0)]
    raw = _pack_standard(pt, step=16)

    expected = {
        "g1_inverted": (1.0, 2.0, -3.0),
        "go2_renderer": (-1.0, 2.0, -3.0),
        "as2w_renderer": (2.0, -3.0, -1.0),
        "ros_rep103": (1.0, 2.0, 3.0),
    }
    assert set(FRAME_PRESETS) == set(expected)
    for preset, want in expected.items():
        xyz, _ = decode_pointcloud(raw, frame_preset=preset)
        assert xyz is not None
        np.testing.assert_allclose(xyz[0], want, atol=1e-5)


def test_decode_legacy_layout():
    pts = [(1.5, 0.5, -0.3) for _ in range(300)]
    raw = _pack_legacy(pts)
    xyz, info = decode_pointcloud(raw, frame_preset="ros_rep103")
    assert xyz is not None
    assert info["layout"] == "legacy"
    assert info["point_step"] == 16
    assert xyz.shape == (300, 3)
    np.testing.assert_allclose(xyz[0], [1.5, 0.5, -0.3], atol=1e-5)


def test_decode_fail_closed_on_truncated_and_bad_inputs():
    assert decode_pointcloud(b"", frame_preset="g1_inverted")[0] is None
    assert decode_pointcloud(b"\x00" * 8, frame_preset="g1_inverted")[0] is None
    # Empty preset without verified motus.scan/1 must fail closed (never silently default to G1)
    raw_ok = _pack_standard([(1.0, 0.5, 0.2)], step=16)
    xyz_unset, info_unset = decode_pointcloud(raw_ok)
    assert xyz_unset is None and "unset" in info_unset["error"]
    # Invalid step < 12 or > 64 (e.g. 2D polar 8B stride or bogus 128B stride)
    assert decode_pointcloud(struct.pack("<II", 8, 10) + b"\x00" * 80, frame_preset="g1_inverted")[0] is None
    assert decode_pointcloud(struct.pack("<II", 128, 2) + b"\x00" * 256, frame_preset="g1_inverted")[0] is None
    # Reject 2D scan_interface declarations
    for scan_2d in (
        {"schema": "motus.scan/1", "frame_id": "base_link", "dimensions": 2},
        {"schema": "motus.scan/1", "frame_id": "base_link", "scan_type": "2d"},
        {"schema": "motus.scan/1", "frame_id": "base_link", "angle_increment": 0.01},
    ):
        xyz_2d, info_2d = decode_pointcloud(raw_ok, frame_preset="ros_rep103", scan_interface=scan_2d)
        assert xyz_2d is None and "2D" in info_2d["error"]
    # Truncated payload
    truncated = struct.pack("<II", 22, 100) + b"\x00" * 50
    xyz, info = decode_pointcloud(truncated, frame_preset="g1_inverted")
    assert xyz is None
    assert "truncated" in info["error"]
    # Unknown preset
    xyz, info = decode_pointcloud(raw_ok, frame_preset="nonexistent")
    assert xyz is None
    assert "unknown" in info["error"]


def test_decode_filters_non_finite_and_out_of_range():
    raw = _pack_standard(
        [
            (1.0, 0.5, 0.0),
            (float("nan"), 0.5, 0.0),
            (float("inf"), 0.5, 0.0),
            (0.0, 0.0, 0.0),
            (25.0, 0.0, 0.0),
        ],
        step=16,
    )
    xyz, _ = decode_pointcloud(raw, frame_preset="ros_rep103", max_range_m=15.0)
    assert xyz is not None
    assert xyz.shape == (1, 3)
    np.testing.assert_allclose(xyz[0], [1.0, 0.5, 0.0], atol=1e-5)


def test_decode_respects_motus_scan_mount_transform():
    raw = _pack_standard([(1.0, 0.0, 0.2)], step=16)
    scan_iface = {
        "schema": "motus.scan/1",
        "frame_id": "lidar_link",
        "mount_to_base": {
            "source": "measured",
            "x": 0.15,
            "y": 0.0,
            "yaw": math.pi / 2.0,
        },
    }
    xyz, _ = decode_pointcloud(raw, frame_preset="g1_inverted", scan_interface=scan_iface)
    assert xyz is not None
    # Rotated +90 deg around Z then translated +0.15 in X -> (0.15, 1.0, 0.2)
    np.testing.assert_allclose(xyz[0], [0.15, 1.0, 0.2], atol=1e-5)


def test_slice_xy_filters_height_and_self_radius():
    xyz = np.array(
        [
            [0.10, 0.10, 0.0],    # inside self radius
            [1.00, 0.80, -1.10],  # floor (below z_min)
            [1.00, 0.80, 0.90],   # ceiling (above z_max)
            [1.00, 0.80, -0.20],  # valid wall point
        ],
        dtype=np.float32,
    )
    xy = slice_xy(xyz, z_min_m=-0.65, z_max_m=0.25, self_radius_m=0.30)
    assert xy.shape == (1, 2)
    np.testing.assert_allclose(xy[0], [1.0, 0.8], atol=1e-5)
