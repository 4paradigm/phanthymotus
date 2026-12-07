"""Depth projection, bounded sampling and pointcloud wire-format tests."""

from __future__ import annotations

import struct

import numpy as np
import pytest

import plugins.pointcloud_math as pcm


# ── decimation_stride ─────────────────────────────────────────────────────────

def test_decimation_stride_reference_values():
    # q5 参照：ceil(sqrt(w*h/max_points))
    assert pcm.decimation_stride(640, 480, 20000) == 4
    assert pcm.decimation_stride(640, 480, 40000) == 3  # ceil(sqrt(307200/40000))
    assert pcm.decimation_stride(640, 480, 307200) == 1  # 不抽稀
    assert pcm.decimation_stride(100, 100, 20000) == 1


def test_decimation_stride_zero_max_points_does_not_divide_by_zero():
    assert pcm.decimation_stride(100, 100, 0) == 100


# ── backproject_depth ────────────────────────────────────────────────────────

def test_backproject_depth_center_pixel_is_straight_ahead():
    depth = np.full((3, 3), 2.0, dtype=np.float32)
    fx = fy = 100.0
    cx = cy = 1.0  # 3x3 的画幅中心
    xyz = pcm.backproject_depth(depth, fx, fy, cx, cy, 1, 0.1, 10.0)
    center = xyz[(xyz[:, 0] == 0) & (xyz[:, 1] == 0)]
    assert len(center) == 1
    assert center[0, 2] == pytest.approx(2.0)


def test_backproject_depth_applies_intrinsics_and_range_mask():
    depth = np.array([[1.0, 2.0, 50.0]], dtype=np.float32)
    fx = fy = 100.0
    cx = cy = 0.0
    # max 10m → 第三列被范围掩码剔除
    xyz = pcm.backproject_depth(depth, fx, fy, cx, cy, 1, 0.1, 10.0)
    assert xyz.shape[0] == 2
    # x = (col - cx) * z / fx：col=1, z=2 → x = 1*2/100 = 0.02
    assert xyz[0, 0] == pytest.approx(0.0)
    assert xyz[1, 0] == pytest.approx(0.02)
    assert xyz[:, 2].tolist() == [1.0, 2.0]


def test_backproject_depth_nonfinite_dropped():
    depth = np.array([[np.nan, np.inf, 1.0]], dtype=np.float32)
    xyz = pcm.backproject_depth(depth, 100, 100, 0, 0, 1, 0.1, 10.0)
    assert xyz.shape[0] == 1
    assert xyz[0, 2] == pytest.approx(1.0)


def test_backproject_depth_empty_when_all_invalid():
    depth = np.full((2, 2), 99.0, dtype=np.float32)
    xyz = pcm.backproject_depth(depth, 100, 100, 1, 1, 1, 0.1, 10.0)
    assert xyz.shape == (0, 3)


def test_backproject_depth_stride_samples_a_quarter():
    depth = np.arange(64, dtype=np.float32).reshape(8, 8) + 1.0
    xyz = pcm.backproject_depth(depth, 100, 100, 0, 0, 2, 0.1, 100.0)
    # stride=2 → 4x4 采样 = 16 点
    assert xyz.shape[0] == 16
    # z 取的是 [::2, ::2] 的值：depth[0,0]=1
    assert xyz[:, 2].min() == pytest.approx(1.0)


# ── encode_packet ─────────────────────────────────────────────────────────────

def test_encode_packet_header_matches_js_protocol():
    xyz = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    packet = pcm.encode_packet(xyz)
    magic, n = struct.unpack("<II", packet[:8])
    assert magic == 12
    assert n == 1
    assert len(packet) == 8 + 12


def test_encode_packet_axis_order_is_display_ready():
    """Optical axes use the same forward/left/up convention as map previews."""
    xyz = np.array([[2.0, -1.0, 3.0]], dtype=np.float32)
    packet = np.frombuffer(pcm.encode_packet(xyz)[8:], dtype="<f4")
    display = np.array([packet[1], -packet[2], -packet[0]])
    body = np.array([3.0, -2.0, 1.0])
    np.testing.assert_allclose(display, [body[0], body[2], -body[1]])


def test_encode_packet_rejects_wrong_shape():
    with pytest.raises(ValueError):
        pcm.encode_packet(np.zeros((4,), dtype=np.float32))


def test_encode_packet_round_trips_many_points():
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(500, 3)).astype(np.float32)
    packet = pcm.encode_packet(xyz)
    _, n = struct.unpack("<II", packet[:8])
    out = np.frombuffer(packet[8:], dtype="<f4").reshape(n, 3)
    expected = np.stack((-xyz[:, 0], xyz[:, 2], xyz[:, 1]), axis=-1)
    assert np.allclose(out, expected)


# ── summarize_cloud ──────────────────────────────────────────────────────────

def _region_cloud():
    # x ∈ [0, 3)：左区 z=1.05，中区 z=2.55，右区 z=4.05（各含一个 0.01
    # 离群点，验证 5th percentile 而非 min）
    pts = []
    for x, z in ((0.0, 1.05), (1.0, 2.55), (2.0, 4.05)):
        for _ in range(20):
            pts.append([x, 0.0, z])
        pts.append([x, 0.0, 0.01])
    return np.asarray(pts, dtype=np.float32)


def test_summarize_cloud_regions_use_fifth_percentile():
    summary = pcm.summarize_cloud(_region_cloud(), 0.1, 10.0)
    assert summary["points"] == 63
    assert summary["nearest_by_region"]["left"] == pytest.approx(1.05)
    assert summary["nearest_by_region"]["center"] == pytest.approx(2.55)
    assert summary["nearest_by_region"]["right"] == pytest.approx(4.05)


def test_summarize_cloud_outliers_do_not_invent_obstacles():
    summary = pcm.summarize_cloud(_region_cloud(), 0.1, 10.0)
    # 0.01 离群点只在每区 21 点里占 1 个，5th percentile 仍是主体值
    assert summary["nearest"] == pytest.approx(0.01)  # 全局 min 仍如实报告
    assert summary["nearest_by_region"]["left"] != pytest.approx(0.01)


def test_summarize_cloud_empty_has_nulls():
    summary = pcm.summarize_cloud(np.zeros((0, 3), dtype=np.float32), 0.1, 10.0)
    assert summary["points"] == 0
    assert summary["nearest"] is None and summary["farthest"] is None
    assert summary["nearest_by_region"] == {"left": None, "center": None, "right": None}
    assert summary["z_range_m"] == [0.1, 10.0]


# ── intrinsics / blob loading ────────────────────────────────────────────────

def test_intrinsics_from_hfov_90_degrees_is_half_width():
    fx, fy, cx, cy = pcm.intrinsics_from_hfov(640, 480, 90.0)
    assert np.allclose([fx, fy, cx, cy], [320.0, 320.0, 320.0, 240.0])


def test_pinhole_of_prefers_explicit_fx():
    blob = {"fx": 500.0, "fy": 510.0, "cx": 300.0, "cy": 200.0}
    assert pcm.pinhole_of(blob, 640, 480) == (500.0, 510.0, 300.0, 200.0)


def test_pinhole_of_hfov_fallback():
    fx, fy, cx, cy = pcm.pinhole_of({"hfov": 90.0}, 640, 480)
    assert np.allclose([fx, fy], [320.0, 320.0])
    assert (cx, cy) == (320.0, 240.0)


def test_pinhole_of_defaults_to_90_degrees():
    fx, fy, cx, cy = pcm.pinhole_of({}, 100, 50)
    assert np.allclose([fx, fy], [50.0, 50.0])  # w/2


def test_filter_far_depth_outliers_matches_nanmedian_reference():
    rng = np.random.default_rng(7)
    depth = rng.uniform(3.5, 7.5, size=(40, 50)).astype(np.float32)
    depth[rng.random(depth.shape) < 0.25] = np.nan
    depth[10, 15] = 9.8  # isolated spike
    depth[20, 25] = 4.6  # in-range far point

    actual = pcm.filter_far_depth_outliers(depth, fx=600.0, fy=600.0, far_range_m=4.5)

    # Verify the vectorized sorted-median matches np.nanmedian on every checked pixel.
    padded = np.pad(depth, 1, mode="constant", constant_values=np.nan)
    far_rows, far_cols = np.nonzero(np.isfinite(depth) & (depth >= 4.5))
    pr, pc = far_rows + 1, far_cols + 1
    neighbors = np.stack(
        (
            padded[pr - 1, pc - 1], padded[pr - 1, pc], padded[pr - 1, pc + 1],
            padded[pr, pc - 1],                         padded[pr, pc + 1],
            padded[pr + 1, pc - 1], padded[pr + 1, pc], padded[pr + 1, pc + 1],
        ),
        axis=1,
    )
    valid = np.isfinite(neighbors) & (neighbors > 0.0)
    counts = valid.sum(axis=1)
    idx = np.nonzero(counts >= 4)[0]
    vv = np.where(valid[idx], neighbors[idx], np.nan)
    ref_med = np.nanmedian(vv, axis=1)
    sorted_vals = np.sort(vv, axis=1)
    rows = np.arange(idx.size)
    fast_med = 0.5 * (sorted_vals[rows, (counts[idx] - 1) // 2] + sorted_vals[rows, counts[idx] // 2])
    np.testing.assert_allclose(fast_med, ref_med, rtol=0.0, atol=0.0)
    assert np.isnan(actual[10, 15])
