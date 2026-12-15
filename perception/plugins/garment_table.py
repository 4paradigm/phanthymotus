"""Table-plane calibration for monocular garment landmarks. Review-only.

The site can calibrate a fixed camera with the printed plain checkerboard plus a
few touched square centres, without ChArUco and without depth. A table
calibration maps a color pixel to base millimetres on the table plane.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np


def _matrix(values, shape, name):
    m = np.asarray(values, dtype=float)
    if m.shape != shape or not np.isfinite(m).all():
        raise ValueError(f"Invalid {name}")
    return m


def load(path):
    """Load and validate the table calibration written by tools/garment_chessboard.py."""
    if not path or not Path(path).is_file():
        raise ValueError("Missing table calibration file")
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError("Table calibration is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise ValueError("Table calibration must be an object")
    result = dict(raw)
    homography = raw.get("H_pixel_to_board")
    base_board = raw.get("T_base_board")
    direct = raw.get("T_pixel_to_base")
    if homography is not None:
        result["H_pixel_to_board"] = _matrix(homography, (3, 3), "H_pixel_to_board")
    if base_board is not None:
        result["T_base_board"] = _matrix(base_board, (4, 4), "T_base_board")
        if result.get("H_pixel_to_board") is None:
            raise ValueError("T_base_board needs H_pixel_to_board")
    if direct is not None:
        result["T_pixel_to_base"] = _matrix(direct, (3, 3), "T_pixel_to_base")
    if raw.get("K") is not None:
        result["K"] = _matrix(raw["K"], (3, 3), "K")
    if raw.get("D") is not None:
        distortion = np.asarray(raw["D"], float)
        if (distortion.ndim != 1 or len(distortion) not in (0, 4, 5, 8, 12, 14)
                or not np.isfinite(distortion).all()):
            raise ValueError("Invalid D")
        result["D"] = distortion
    if result.get("T_base_board") is None and result.get("T_pixel_to_base") is None:
        raise ValueError("Table calibration needs a homography or T_pixel_to_base")
    z = raw.get("table_z_mm")
    if z is not None:
        if not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(z):
            raise ValueError("Invalid table_z_mm")
        result["table_z_mm"] = float(z)
    elif result.get("T_base_board") is None:
        raise ValueError("Monocular table calibration needs table_z_mm")
    return result


def pixel_to_base(table, points):
    """Map pixel landmarks to base millimetres on the table plane."""
    homography = table.get("H_pixel_to_board")
    base_board = table.get("T_base_board")
    direct = table.get("T_pixel_to_base")
    z = table.get("table_z_mm")
    k = table.get("K")
    d = table.get("D")
    out = {}
    for name, point in (points or {}).items():
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        u, v = float(point[0]), float(point[1])
        if k is not None and homography is not None:
            undistorted = cv2.undistortPoints(
                np.array([[[u, v]]], float), k,
                np.zeros(5) if d is None else d, P=k).reshape(2)
            u, v = float(undistorted[0]), float(undistorted[1])
        if base_board is not None:
            q = homography @ np.array([u, v, 1.0])
            if abs(q[2]) < 1e-9:
                continue
            board = np.array([q[0] / q[2], q[1] / q[2], 0.0, 1.0])
            base = (base_board @ board)[:3]
        else:
            q = direct @ np.array([u, v, 1.0])
            if abs(q[2]) < 1e-9:
                continue
            base = np.array([q[0] / q[2], q[1] / q[2], z])
        if not np.isfinite(base).all():
            continue
        out[name] = base.round(1).tolist()
    return out
