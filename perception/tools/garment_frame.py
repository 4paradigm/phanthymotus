"""Camera-to-robot-base extrinsics for garment review. No motion commands."""
import json
from pathlib import Path

import numpy as np


def load_extrinsics(path, serial=None):
    """Load an operator-calibrated 4x4 camera-to-base matrix in millimetres."""
    if not path or not Path(path).is_file():
        raise ValueError("Missing camera-to-base calibration file")
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if serial is not None and raw.get("camera_serial") not in (None, serial):
        raise ValueError("Calibration was recorded for a different camera")
    matrix = raw.get("T_base_camera")
    scale = 1.0
    if matrix is None:
        rotation, translation = raw.get("rotation"), raw.get("translation")
        if rotation is None or translation is None:
            raise ValueError("Calibration needs T_base_camera or rotation/translation")
        matrix = [[*rotation[r], translation[r]] for r in range(3)] + [[0, 0, 0, 1]]
        scale = 1000.0 if raw.get("translation_unit") == "m" else 1.0
    return parse_matrix(matrix, scale)


def parse_matrix(matrix, scale=1.0):
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError("Calibration matrix must be finite 4x4")
    if not np.allclose(m[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError("Calibration bottom row must be 0 0 0 1")
    rotation = m[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or np.linalg.det(rotation) < .99):
        raise ValueError("Calibration rotation is not orthonormal")
    result = m.copy()
    result[:3, 3] *= scale
    return result


def to_base(points_mm, matrix):
    """Apply a camera-to-base transform to optical XYZ points in millimetres."""
    if not points_mm:
        return {}
    names = list(points_mm)
    local = np.asarray([points_mm[name] for name in names], float)
    if not np.isfinite(local).all():
        raise ValueError("Non-finite point")
    base = local @ matrix[:3, :3].T + matrix[:3, 3]
    return {name: base[i].round(1).tolist() for i, name in enumerate(names)}
