import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from plugins.garment_camera_calibration import fit
from plugins.garment_frame import load_extrinsics, to_base


def rotation(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


class FitTests(unittest.TestCase):
    def pairs(self, transform, points):
        result = []
        for point in points:
            base = transform[:3, :3] @ point + transform[:3, 3]
            result.append({"camera_mm": point.tolist(), "base_mm": base.tolist()})
        return result

    def test_recovers_rigid_transform(self):
        transform = np.eye(4)
        transform[:3, :3] = rotation([0, 0, 1], .4)
        transform[:3, 3] = [120, -35, 410]
        points = np.array([[-60, 20, 500], [30, -45, 480], [10, 60, 520],
                           [80, 10, 460]])
        matrix, rms = fit(self.pairs(transform, points))
        np.testing.assert_allclose(matrix, transform, atol=1e-6)
        self.assertAlmostEqual(rms, 0, places=6)

    def test_rejects_insufficient_or_collinear(self):
        with self.assertRaisesRegex(ValueError, "three"):
            fit([{"camera_mm": [0, 0, 0], "base_mm": [0, 0, 0]}])
        collinear = [{"camera_mm": [i, 0, 500], "base_mm": [i, 0, 0]} for i in range(4)]
        with self.assertRaisesRegex(ValueError, "collinear"):
            fit(collinear)

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            fit([{"camera_mm": [0, 0, float("nan")], "base_mm": [0, 0, 0]}] * 3)

    def test_written_file_is_consumed_by_the_card(self):
        transform = np.eye(4)
        transform[:3, 3] = [10, 20, 30]
        points = np.array([[0, 0, 500], [100, 0, 500], [0, 100, 500]])
        matrix, _ = fit(self.pairs(transform, points))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "camera_to_base.json")
            path.write_text(json.dumps({"camera_serial": "S", "translation_unit": "mm",
                                        "T_base_camera": matrix.tolist()}))
            loaded = load_extrinsics(path, "S")
            self.assertEqual(to_base({"a": [0, 0, 500]}, loaded)["a"], [10.0, 20.0, 530.0])


if __name__ == "__main__":
    unittest.main()
