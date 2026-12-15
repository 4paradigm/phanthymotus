#!/usr/bin/env python3
"""Fit T_base_camera from paired camera and robot-base points.

This is the touch-point (Kabsch) workflow: place or touch at least three
non-collinear points, read each point in the garment card's optical millimetres
(``raw_mm``/``stable_mm``) and record the same point in the robot base frame
with the teach pendant. No robot connection is made here.

Input JSON (millimetres, base frame = the configured ``base_frame``):

    [{"camera_mm": [x, y, z], "base_mm": [x, y, z]}, ...]

Output JSON is the camera-to-base file accepted by ``garment_frame``:

    {"camera_serial": "...", "translation_unit": "mm", "T_base_camera": [[...]]}
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def fit(pairs):
    """Least-squares rigid transform camera -> base and its RMS residual."""
    if not isinstance(pairs, list) or len(pairs) < 3:
        raise ValueError("Need at least three point pairs")
    try:
        camera = np.asarray([pair["camera_mm"] for pair in pairs], float)
        base = np.asarray([pair["base_mm"] for pair in pairs], float)
    except (KeyError, TypeError) as exc:
        raise ValueError("Each pair needs camera_mm and base_mm") from exc
    return fit_points(camera, base)


def fit_points(source, target):
    """Least-squares rigid transform mapping source points onto target points."""
    camera = np.asarray(source, float)
    base = np.asarray(target, float)
    if camera.ndim != 2 or camera.shape != base.shape or camera.shape[1:] != (3,):
        raise ValueError("Need matched three-number points")
    if not np.isfinite(camera).all() or not np.isfinite(base).all():
        raise ValueError("Point pairs must be finite")
    camera_center, base_center = camera.mean(axis=0), base.mean(axis=0)
    source, target = camera-camera_center, base-base_center
    if np.linalg.matrix_rank(source, tol=1e-6) < 2:
        raise ValueError("Camera points are collinear; use non-collinear points")
    if np.linalg.matrix_rank(target, tol=1e-6) < 2:
        raise ValueError("Base points are collinear; use non-collinear points")
    u, _, vt = np.linalg.svd(source.T @ target)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    translation = base_center - rotation @ camera_center
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    residual = camera @ rotation.T + translation - base
    rms = float(np.sqrt((residual ** 2).sum(axis=1).mean()))
    return matrix, rms


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", required=True, type=Path,
                        help="JSON list of camera_mm/base_mm pairs")
    parser.add_argument("--out", required=True, type=Path,
                        help="Output camera-to-base JSON")
    parser.add_argument("--serial", default="", help="RealSense serial to bind")
    parser.add_argument("--max-rms-mm", type=float, default=5.0,
                        help="Reject a fit above this RMS residual (default 5 mm)")
    args = parser.parse_args()
    pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    matrix, rms = fit(pairs)
    if not math.isfinite(rms) or rms > args.max_rms_mm:
        raise SystemExit(f"Fit RMS {rms:.2f} mm exceeds {args.max_rms_mm:.2f} mm; "
                         "re-check the points and do not deploy this file")
    payload = {"camera_serial": args.serial or None, "translation_unit": "mm",
               "T_base_camera": matrix.round(4).tolist(), "rms_mm": round(rms, 3),
               "point_pairs": len(pairs)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(pairs)} pairs, RMS {rms:.2f} mm)")


if __name__ == "__main__":
    main()
