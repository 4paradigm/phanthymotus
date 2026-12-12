#!/usr/bin/env python3
"""
plugins/pointcloud_math.py — pointcloud 插件的纯数学部分。

只依赖 numpy：不 import cv2 / rclpy，因此在本机（无 cv2）也能跑单元测试。
坐标约定：相机光学系 x 右 / y 下（图像行向下）/ z 前。
"""

from __future__ import annotations

import struct

import numpy as np


# pointcloud.js 的 MAX_POINTS / MAX_POINTS_PER_FRAME 上限
MAX_POINTS = 40000

def decimation_stride(w: int, h: int, max_points: int) -> int:
    """Bound depth-grid sampling; a single-column input uses a linear stride."""
    n = w * h
    if w == 1:  # 1-D：按点数抽稀，不是 sqrt；ceil(N/max(max_points,1))
        return max(1, -((-n) // max(max_points, 1)))
    return max(1, int((n / max(max_points, 1)) ** 0.5 + 0.999))


def filter_far_depth_outliers(
    depth_m: np.ndarray,
    *,
    fx: float | None = None,
    fy: float | None = None,
    far_range_m: float = 4.5,
    max_rel_gradient: float = 0.05,
    max_median_deviation_m: float = 0.12,
    min_grazing_cos: float = 0.2,
    min_valid_neighbors: int = 4,
) -> np.ndarray:
    """Suppress far-range depth spikes and extreme grazing-angle pixels without shifting surfaces.

    Pixels closer than ``far_range_m`` are preserved verbatim. Surviving far-range pixels keep
    their exact measured depth values; only isolated spikes, large local median deviations, and
    extreme grazing-angle / occlusion-edge pixels (when ``fx`` and ``fy`` are supplied) are masked
    to NaN.
    """
    out = np.array(depth_m, dtype=np.float32, copy=True)
    if out.ndim != 2 or out.shape[0] < 3 or out.shape[1] < 3:
        return out
    far_mask = np.isfinite(out) & (out >= float(far_range_m))
    if not far_mask.any():
        return out

    padded = np.pad(out, 1, mode="constant", constant_values=np.nan)
    far_rows, far_cols = np.nonzero(far_mask)
    pr, pc = far_rows + 1, far_cols + 1
    center = out[far_rows, far_cols]

    neighbors = np.stack(
        (
            padded[pr - 1, pc - 1], padded[pr - 1, pc], padded[pr - 1, pc + 1],
            padded[pr, pc - 1],                         padded[pr, pc + 1],
            padded[pr + 1, pc - 1], padded[pr + 1, pc], padded[pr + 1, pc + 1],
        ),
        axis=1,
    )
    valid_neighbors = np.isfinite(neighbors) & (neighbors > 0.0)
    neighbor_count = valid_neighbors.sum(axis=1)
    reject = neighbor_count < int(min_valid_neighbors)

    check_idx = np.nonzero(~reject)[0]
    if check_idx.size:
        valid_vals = np.where(valid_neighbors[check_idx], neighbors[check_idx], np.nan)
        # NaNs sort to the end; indexing by per-row valid counts is exact and
        # ~4-5x faster than np.nanmedian on large far-range masks.
        sorted_vals = np.sort(valid_vals, axis=1)
        counts = neighbor_count[check_idx]
        row_ids = np.arange(check_idx.size)
        med = 0.5 * (sorted_vals[row_ids, (counts - 1) // 2] + sorted_vals[row_ids, counts // 2])
        tol = np.maximum(float(max_median_deviation_m), float(max_rel_gradient) * center[check_idx])
        spike = np.abs(center[check_idx] - med) > tol
        reject[check_idx[spike]] = True

    if fx is not None and fy is not None and fx > 0.0 and fy > 0.0 and min_grazing_cos > 0.0:
        if reject.any():
            padded[pr[reject], pc[reject]] = np.nan
        check_idx = np.nonzero(~reject)[0]
        if check_idx.size:
            r_sub, c_sub = pr[check_idx], pc[check_idx]
            z_sub = center[check_idx]
            z_left = padded[r_sub, c_sub - 1]
            z_right = padded[r_sub, c_sub + 1]
            z_up = padded[r_sub - 1, c_sub]
            z_down = padded[r_sub + 1, c_sub]

            both_x = np.isfinite(z_left) & (z_left > 0.0) & np.isfinite(z_right) & (z_right > 0.0)
            both_y = np.isfinite(z_up) & (z_up > 0.0) & np.isfinite(z_down) & (z_down > 0.0)
            dz_du = np.where(both_x, 0.5 * (z_right - z_left), 0.0)
            dz_dv = np.where(both_y, 0.5 * (z_down - z_up), 0.0)
            slope_x = (float(fx) / z_sub) * dz_du
            slope_y = (float(fy) / z_sub) * dz_dv
            cos_theta = 1.0 / np.sqrt(1.0 + slope_x * slope_x + slope_y * slope_y)
            grazing = (both_x | both_y) & (cos_theta < float(min_grazing_cos))
            reject[check_idx[grazing]] = True

    if reject.any():
        out[far_rows[reject], far_cols[reject]] = np.nan
    return out


def backproject_depth(depth_m: np.ndarray, fx: float, fy: float,
                      cx: float, cy: float, stride: int,
                      min_depth_m: float, max_depth_m: float,
                      *, filter_far_outliers: bool = False,
                      far_range_m: float = 4.5) -> np.ndarray:
    """深度图 → 相机光学系点云 (N, 3)，列序 (x右, y下, z前)。

    同 q5 CameraPointCloudPlugin 的反投影：跳步抽样 + 有效值掩码。
    """
    z = depth_m[::stride, ::stride]
    if filter_far_outliers:
        z = filter_far_depth_outliers(z, fx=fx / stride, fy=fy / stride, far_range_m=far_range_m)
    valid = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32)
    rows, cols = np.indices(z.shape, dtype=np.float32)
    rows *= stride
    cols *= stride
    x = (cols - cx) * z / fx
    y = (rows - cy) * z / fy
    xyz = np.stack((x, y, z), axis=-1)
    return np.ascontiguousarray(xyz[valid], dtype=np.float32)


def encode_packet(xyz: np.ndarray) -> bytes:
    """点云 → pointcloud.js / ros2_bridge 的二进制协议。

    struct.pack("<II", 12, N) + N × float32 小端。

    轴序在此统一：入参是光学系 (x右, y下, z前)，出包 (p_x,p_y,p_z) =
    (−x, z, y_down)。渲染器默认映射 display = (p_y, −p_z, −p_x)，代入后
    display = (z_cam, −y_down, x_cam)，与地图的前/左/上坐标显示约定一致。
    仅用于预览；不声明机器人安装外参，不改变 metric PointCloud2。
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected (N, 3) cloud, got {xyz.shape}")
    x, y_down, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    packet_xyz = np.stack((-x, z, y_down), axis=-1).astype("<f4")
    return struct.pack("<II", 12, len(packet_xyz)) + packet_xyz.tobytes()


def summarize_cloud(xyz: np.ndarray, min_depth_m: float,
                    max_depth_m: float) -> dict:
    """摘要：点数、范围、三区最近（左/中/右按 x 三等分）。"""
    if xyz.shape[0] == 0:
        return {"points": 0, "nearest": None, "farthest": None, "average": None,
                "nearest_by_region": {"left": None, "center": None, "right": None},
                "z_range_m": [min_depth_m, max_depth_m]}
    z = xyz[:, 2]
    span = max(float(np.ptp(xyz[:, 0])), 1e-6)
    third = np.clip(np.floor((xyz[:, 0] - xyz[:, 0].min()) / span * 3).astype(int), 0, 2)
    regions = {"left": None, "center": None, "right": None}
    for i, name in enumerate(("left", "center", "right")):
        sel = z[third == i]
        if sel.size:
            regions[name] = round(float(np.percentile(sel, 5)), 3)
    return {
        "points": int(xyz.shape[0]),
        "nearest": round(float(z.min()), 3),
        "farthest": round(float(z.max()), 3),
        "average": round(float(z.mean()), 3),
        "nearest_by_region": regions,
        "z_range_m": [min_depth_m, max_depth_m],
    }


def intrinsics_from_hfov(w: int, h: int, hfov_deg: float) -> tuple:
    """hfov（度）→ (fx=fy, cx, cy)，画幅 w×h 中心。零配置兜底。"""
    fx = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return float(fx), float(fx), float(w) / 2.0, float(h) / 2.0


def pinhole_of(blob: dict, w: int, h: int) -> tuple:
    """从 blob 取 (fx, fy, cx, cy)；缺省按 hfov，再缺省 90°。"""
    fx = float(blob.get("fx") or 0.0)
    fy = float(blob.get("fy") or 0.0)
    if "hfov" in blob and fx == 0.0 and fy == 0.0:
        return intrinsics_from_hfov(w, h, float(blob["hfov"]))
    if fx == 0.0:
        fx, _, _, _ = intrinsics_from_hfov(w, h, 90.0)
    return fx, fy or fx, float(blob.get("cx", w / 2.0)), float(blob.get("cy", h / 2.0))
