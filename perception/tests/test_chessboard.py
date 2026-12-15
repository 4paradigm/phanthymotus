import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from plugins.garment_chessboard import (board_homography, fit_base_board,
                                                   find_corners, object_points,
                                                   table_homography)
from plugins.garment_table import load, pixel_to_base

COLS, ROWS, SQUARE_MM, SQUARE_PX, MARGIN = 7, 10, 25.0, 50, 50


def board_image():
    width = COLS * SQUARE_PX + 2 * MARGIN
    height = ROWS * SQUARE_PX + 2 * MARGIN
    image = np.full((height, width, 3), 255, np.uint8)
    for row in range(ROWS):
        for col in range(COLS):
            if (row + col) % 2 == 0:
                cv2.rectangle(image, (MARGIN + col * SQUARE_PX, MARGIN + row * SQUARE_PX),
                              (MARGIN + (col + 1) * SQUARE_PX - 1,
                               MARGIN + (row + 1) * SQUARE_PX - 1), (0, 0, 0), -1)
    return image


def board_transform():
    transform = np.eye(4)
    angle = .2
    transform[:3, :3] = [[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    transform[:3, 3] = [300, -40, 15]
    return transform


class BoardDetectionTests(unittest.TestCase):
    def setUp(self):
        self.corners = find_corners(board_image(), COLS, ROWS)

    def test_corner_origin_is_the_image_top_left(self):
        self.assertEqual(self.corners.shape, ((COLS - 1) * (ROWS - 1), 2))
        self.assertLess(self.corners[0][0], self.corners[-1][0])
        self.assertLess(self.corners[0][1], self.corners[-1][1])

    def test_homography_uses_measured_square_size(self):
        homography, error = board_homography(self.corners, COLS, ROWS, SQUARE_MM)
        self.assertLess(error, .1)
        point = homography @ np.array([*self.corners[0], 1.])
        point /= point[2]
        np.testing.assert_allclose(point[:2], [SQUARE_MM, SQUARE_MM], atol=.01)

    def test_object_points_are_row_major(self):
        points = object_points(COLS, ROWS, SQUARE_MM)
        np.testing.assert_allclose(points[0], [SQUARE_MM, SQUARE_MM, 0])
        np.testing.assert_allclose(points[1], [2 * SQUARE_MM, SQUARE_MM, 0])


class TableCalibrationTests(unittest.TestCase):
    def test_touched_squares_recover_the_table_transform(self):
        true = board_transform()
        touches = []
        for row, col in ((0, 0), (0, COLS - 1), (ROWS - 1, 0), (ROWS - 1, COLS - 1)):
            board = np.array([(col + .5) * SQUARE_MM, (row + .5) * SQUARE_MM, 0., 1.])
            base = true @ board
            touches.append({"square": [row, col], "base_mm": base[:3].tolist()})
        matrix, rms = fit_base_board(touches, COLS, ROWS, SQUARE_MM)
        self.assertLess(rms, .01)
        np.testing.assert_allclose(matrix, true, atol=1e-6)

    def test_pixel_to_base_uses_the_board_plane(self):
        corners = find_corners(board_image(), COLS, ROWS)
        homography, _ = board_homography(corners, COLS, ROWS, SQUARE_MM)
        true = board_transform()
        touches = []
        for row, col in ((0, 0), (2, 4), (ROWS - 1, COLS - 1)):
            board = np.array([(col + .5) * SQUARE_MM, (row + .5) * SQUARE_MM, 0., 1.])
            touches.append({"square": [row, col], "base_mm": (true @ board)[:3].tolist()})
        base_board, _ = fit_base_board(touches, COLS, ROWS, SQUARE_MM)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "table.json")
            path.write_text(json.dumps({
                "H_pixel_to_board": homography.tolist(),
                "T_base_board": base_board.tolist(),
                "table_z_mm": 15.0}))
            table = load(path)
        pixel = corners[0].tolist()
        point = pixel_to_base(table, {"corner": pixel})["corner"]
        expected = (true @ np.array([SQUARE_MM, SQUARE_MM, 0., 1.]))[:3]
        np.testing.assert_allclose(point, expected.round(1), atol=.1)

    def test_direct_pixel_to_base_needs_table_z(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "table.json")
            path.write_text(json.dumps({"T_pixel_to_base": np.eye(3).tolist()}))
            with self.assertRaisesRegex(ValueError, "table_z_mm"):
                load(path)
            path.write_text(json.dumps({"T_pixel_to_base": np.eye(3).tolist(),
                                        "table_z_mm": 12}))
            table = load(path)
            self.assertEqual(pixel_to_base(table, {"a": [3, 4]})["a"], [3.0, 4.0, 12.0])

    def test_missing_file_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing table"):
            load("missing-table.json")


if __name__ == "__main__":
    unittest.main()
