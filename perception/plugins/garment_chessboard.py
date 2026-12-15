#!/usr/bin/env python3
"""Plain-checkerboard table calibration for the garment card.

The site has a printed black/white checkerboard taped flat on the table,
not a ChArUco marker board on the gripper. This tool therefore uses the ordinary
OpenCV chessboard detector (no contrib/aruco), builds a pixel-to-board
homography, and combines it with a few touched square centres to produce either:

  * a table calibration (``T_pixel_to_base`` plus ``table_z_mm``) for monocular
    pixel-to-base mapping, or
  * with camera intrinsics, ``T_base_camera`` for the existing depth path.

Nothing here connects to or moves the robot.

Example:

    python3 garment_chessboard.py --image top.jpg --cols 7 --rows 10 \
        --square-mm 25 --out table_calibration.json

    python3 garment_chessboard.py --image top.jpg --cols 7 --rows 10 \
        --square-mm 25 --touches touches.json --out table_calibration.json
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

try:
    from plugins.garment_camera_calibration import fit_points
except ImportError:  # direct execution from this directory
    from garment_camera_calibration import fit_points


def object_points(cols, rows, square_mm):
    """Inner corners in millimetres. Origin is the outer top-left pattern corner."""
    if not (isinstance(cols, int) and isinstance(rows, int)) or cols < 3 or rows < 3:
        raise ValueError("cols/rows are counted in squares and must be at least 3")
    if not math.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("square_mm must be a positive measured size")
    return np.array([[(c + 1) * square_mm, (r + 1) * square_mm, 0.]
                     for r in range(rows - 1) for c in range(cols - 1)], float)


def order_corners(corners, cols, rows):
    """Make corner 0 the top-left of the pattern, row-major as seen in the image.

    A plain chessboard has no marker to define its own orientation. Keep the
    printed board roughly upright (within about 45 degrees) and verify the
    preview: the origin is then the pattern corner nearest the image top-left.
    """
    grid = corners.reshape(rows - 1, cols - 1, 2)
    if np.mean(grid[0, :, 1]) > np.mean(grid[-1, :, 1]):
        grid = grid[::-1]
    if np.mean(grid[:, 0, 0]) > np.mean(grid[:, -1, 0]):
        grid = grid[:, ::-1]
    return grid.reshape(-1, 2).astype(float)


def find_corners(image, cols, rows):
    """Detect the inner corners of a plain checkerboard, row-major."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    pattern = (cols - 1, rows - 1)
    corners = None
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
    else:
        ok = False
    if not ok:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
        if ok:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
            corners = cv2.cornerSubPix(gray, corners, (9, 9), (-1, -1), criteria)
    if not ok or corners is None:
        raise ValueError(f"checkerboard {cols}x{rows} squares not found; "
                         "check the printed square count and lighting")
    return order_corners(corners.reshape(-1, 2), cols, rows)


def board_homography(corners, cols, rows, square_mm):
    """Pixel -> board millimetres (board Z is the table plane)."""
    obj = object_points(cols, rows, square_mm)
    if len(corners) != len(obj):
        raise ValueError("corner count does not match the board")
    homography, _ = cv2.findHomography(corners.reshape(-1, 1, 2), obj[:, :2], 0)
    if homography is None:
        raise ValueError("homography failed")
    projected = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), homography)
    error = np.linalg.norm(projected.reshape(-1, 2) - obj[:, :2], axis=1)
    return homography, float(np.sqrt((error ** 2).mean()))


def board_pose(corners, cols, rows, square_mm, K, D):
    """Board -> camera transform and pixel reprojection error."""
    obj = object_points(cols, rows, square_mm)
    ok, rvec, tvec = cv2.solvePnP(obj, corners.reshape(-1, 1, 2), K, D,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("board pose solve failed")
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    error = np.linalg.norm(projected.reshape(-1, 2) - corners, axis=1)
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, tvec.reshape(3)
    return transform, float(np.sqrt((error ** 2).mean()))


def fit_base_board(touches, cols, rows, square_mm):
    """Rigid board -> base transform from touched square centres."""
    if not isinstance(touches, list) or len(touches) < 3:
        raise ValueError("Need at least three touched squares")
    source, target = [], []
    for touch in touches:
        square = touch.get("square")
        base = touch.get("base_mm")
        if (not isinstance(square, (list, tuple)) or len(square) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in square)):
            raise ValueError("Each touch needs an integer [row, col] square")
        row, col = square
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError("Touched square is outside the board")
        if (not isinstance(base, (list, tuple)) or len(base) != 3
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in base)):
            raise ValueError("Each touch needs base_mm with three numbers")
        source.append([(col + .5) * square_mm, (row + .5) * square_mm, 0.])
        target.append(base)
    return fit_points(source, target)


def table_homography(homography, base_board):
    """Compose pixel->board with board->base XY into pixel->base XY."""
    rotation = np.asarray(base_board, float)[:3, :3]
    translation = np.asarray(base_board, float)[:3, 3]
    plane = np.array([[rotation[0, 0], rotation[0, 1], translation[0]],
                      [rotation[1, 0], rotation[1, 1], translation[1]],
                      [0., 0., 1.]])
    return plane @ homography


def preview(image, corners, cols, rows, output):
    canvas = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for index, (x, y) in enumerate(corners):
        point = (int(round(x)), int(round(y)))
        color = (0, 0, 255) if index == 0 else (0, 200, 0)
        cv2.circle(canvas, point, 5, color, 1)
        if index in (0, cols - 2, (rows - 2) * (cols - 1), len(corners) - 1):
            corner = (index // (cols - 1), index % (cols - 1))
            label = f"{corner[0]},{corner[1]}"
            cv2.putText(canvas, label, (point[0] + 6, point[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, "origin 0,0", tuple(np.rint(corners[0]).astype(int) + [10, 20]),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output), canvas):
        raise ValueError(f"Cannot write {output}")


def intrinsics(args):
    values = (args.fx, args.fy, args.ppx, args.ppy)
    if all(value is None for value in values):
        return None, None
    if any(value is None for value in values):
        raise SystemExit("give all of --fx --fy --ppx --ppy, or none")
    K = np.array([[args.fx, 0, args.ppx], [0, args.fy, args.ppy], [0, 0, 1.]])
    D = np.asarray([float(v) for v in args.distortion.split(",")], float)
    if len(D) not in (4, 5, 8, 12, 14):
        raise SystemExit("--distortion needs 4, 5, 8, 12 or 14 comma-separated values")
    return K, D


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--cols", type=int, default=7, help="squares across the pattern")
    parser.add_argument("--rows", type=int, default=10, help="squares down the pattern")
    parser.add_argument("--square-mm", type=float, default=25.0,
                        help="measured printed square size (default 25 mm)")
    parser.add_argument("--touches", type=Path,
                        help='JSON [{"square":[row,col],"base_mm":[x,y,z]}, ...]')
    parser.add_argument("--out", type=Path, default=Path("table_calibration.json"))
    parser.add_argument("--preview", type=Path, help="annotated corner image")
    parser.add_argument("--fx", type=float)
    parser.add_argument("--fy", type=float)
    parser.add_argument("--ppx", type=float)
    parser.add_argument("--ppy", type=float)
    parser.add_argument("--distortion", default="0,0,0,0,0")
    parser.add_argument("--camera-out", type=Path,
                        help="write camera_to_base.json for the depth path")
    parser.add_argument("--serial", default="", help="RealSense serial for --camera-out")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"Cannot read {args.image}")
    corners = find_corners(image, args.cols, args.rows)
    homography, board_error = board_homography(corners, args.cols, args.rows,
                                               args.square_mm)
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        preview(image, corners, args.cols, args.rows, args.preview)

    result = {
        "schema": "piper_garment_table_v1",
        "image": str(args.image),
        "board": {"cols": args.cols, "rows": args.rows, "square_mm": args.square_mm},
        "H_pixel_to_board": homography.round(6).tolist(),
        "reprojection_mm": round(board_error, 3),
        "corners_px": np.rint(corners).astype(int).tolist(),
        "T_base_board": None, "T_pixel_to_base": None, "table_z_mm": None,
        "rmse_mm": None, "T_camera_board": None, "T_base_camera": None,
    }

    K, D = intrinsics(args)
    if K is not None:
        transform, pose_error = board_pose(corners, args.cols, args.rows,
                                           args.square_mm, K, D)
        result["T_camera_board"] = transform.round(6).tolist()
        result["reprojection_px"] = round(pose_error, 3)
        result["intrinsics"] = {"K": K.tolist(), "D": D.tolist()}

    if args.touches:
        touches = json.loads(args.touches.read_text(encoding="utf-8"))
        base_board, rms = fit_base_board(touches, args.cols, args.rows, args.square_mm)
        result["T_base_board"] = base_board.round(6).tolist()
        result["T_pixel_to_base"] = table_homography(homography, base_board).round(6).tolist()
        result["table_z_mm"] = round(float(np.median([t["base_mm"][2] for t in touches])), 3)
        result["rmse_mm"] = round(rms, 3)
        result["touches"] = len(touches)
        if result["T_camera_board"] is not None:
            camera_board = np.asarray(result["T_camera_board"], float)
            base_camera = base_board @ np.linalg.inv(camera_board)
            result["T_base_camera"] = base_camera.round(6).tolist()
            if args.camera_out:
                args.camera_out.parent.mkdir(parents=True, exist_ok=True)
                args.camera_out.write_text(json.dumps(
                    {"camera_serial": args.serial or None, "translation_unit": "mm",
                     "T_base_camera": result["T_base_camera"],
                     "rmse_mm": result["rmse_mm"],
                     "source": "garment_chessboard"}, indent=2) + "\n", encoding="utf-8")
        elif args.camera_out:
            raise SystemExit("--camera-out needs --fx --fy --ppx --ppy")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result.get(key) for key in
                      ("reprojection_mm", "reprojection_px", "rmse_mm", "table_z_mm")}))


if __name__ == "__main__":
    main()
