import json
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from plugins.garment_detection import (back_project, inspect_outline,
                                            upright_angle)
from plugins.garment_depth import Stability, calibration, measure

from plugins.garment_fold2d import plan, plan_from_outline, reflect
from tools.garment_frame import load_extrinsics, parse_matrix, to_base
from unittest.mock import patch

SHIRT = [[60, 20], [140, 20], [180, 40], [180, 70], [140, 70], [140, 180],
         [60, 180], [60, 70], [20, 70], [20, 40]]

POINTS = {"left_sleeve_tip": [20, 55], "right_sleeve_tip": [180, 55],
          "left_hem": [60, 180], "right_hem": [140, 180]}


class TestDetectorGeometry(unittest.TestCase):
    shirt = SHIRT

    def test_flat(self):
        result = inspect_outline(self.shirt, 200, 200)
        self.assertEqual(result["candidates_px"]["right_hem"], [140, 180])
        self.assertEqual(result["candidates_px"]["left_sleeve_tip"][0], 20)

    def test_crop(self):
        result = inspect_outline(self.shirt, 200, 181)
        self.assertEqual(result["edges"], ["bottom"])
        self.assertNotIn("candidates_px", result)

    def test_missing(self):
        self.assertEqual(inspect_outline([], 200, 200)["status"], "invalid_mask")

    def test_rectangle(self):
        self.assertEqual(
            inspect_outline([[20, 20], [180, 20], [180, 180], [20, 180]], 200, 200)["status"],
            "ambiguous_shape")

    def test_shoulder_reference(self):
        result = inspect_outline(self.shirt[::-1], 200, 200)
        self.assertEqual(result["references_px"]["left_shoulder"], [60, 20])
        x, y = result["candidates_px"]["left_sleeve_tip"]
        self.assertEqual(x, 20)
        self.assertAlmostEqual(y, 55, delta=2)

    def test_foreshortened_sleeves_end_below_midline(self):
        import cv2
        outline = [[110, 25], [215, 25], [310, 55], [320, 106], [282, 101],
                   [294, 180], [42, 180], [60, 101], [28, 110], [20, 62]]
        result = inspect_outline(outline, 340, 210)
        points = result['candidates_px']
        self.assertLess(points['left_sleeve_tip'][0], 30)
        self.assertGreater(points['right_sleeve_tip'][0], 300)
        mask = np.zeros((210, 340), np.uint8)
        cv2.fillPoly(mask, [np.int32(outline)], 1)
        self.assertFalse(plan(mask, 'video_flat', points)['robot_command'])

    def test_one_sleeve_hidden(self):
        partial = [[60, 20], [140, 20], [180, 40], [180, 70], [140, 70],
                   [140, 180], [60, 180]]
        self.assertEqual(inspect_outline(partial, 200, 200)["status"], "ambiguous_shape")

    def test_remove_island(self):
        from plugins.garment_detection import main_outline
        outline = self.shirt[:7] + [[60, 120], [20, 120], [20, 145], [40, 145],
                                    [40, 120], [20, 120], [60, 120]] + self.shirt[7:]
        clean = main_outline(outline, 200, 200)
        self.assertFalse(any(x < 50 and y > 100 for x, y in clean))
        self.assertEqual(inspect_outline(clean, 200, 200)["status"], "review_candidates")

    def test_underarms_without_neck(self):
        from plugins.garment_detection import extra_landmarks
        refs = inspect_outline(self.shirt, 200, 200)["references_px"]
        extra, notch = extra_landmarks(self.shirt, refs)
        self.assertEqual(extra, {"left_armpit": [60, 70], "right_armpit": [140, 70]})
        self.assertIsNone(notch)

    def test_missing_seam(self):
        from plugins.garment_detection import collar_center
        self.assertIsNone(collar_center(np.zeros((200, 200, 3), np.uint8), [100, 20], 160))


class TestUpright(unittest.TestCase):
    def test_angle_undoes_tilt(self):
        import cv2
        pts = np.float32(SHIRT)
        m = cv2.getRotationMatrix2D(tuple(pts.mean(axis=0)), 15.0, 1.0)
        tilted = (m @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :2]
        self.assertAlmostEqual(upright_angle(tilted), -15.0, delta=2)

    def test_back_projection(self):
        identity = (np.eye(2, 3), 0, 0)
        self.assertEqual(back_project({"c": [1.2, 2.6]}, identity), {"c": [1, 3]})
        shifted = (np.eye(2, 3), 5, 7)
        self.assertEqual(back_project({"c": [10, 20]}, shifted), {"c": [5, 13]})


class TestFold2D(unittest.TestCase):
    def mask(self):
        import cv2
        mask = np.zeros((240, 260), np.uint8)
        cv2.fillPoly(mask, [np.int32(SHIRT)], 1)
        return mask

    def test_video_sequence(self):
        mask = self.mask()
        for stage, side in (("video_flat", "right"), ("right_in", "left")):
            step = plan(mask, stage, POINTS)
            self.assertEqual(step["moves"][0]["feature"], side+"_sleeve_tip")
            self.assertIsNone(step["robot_command"])

    def test_stages(self):
        mask = self.mask()
        self.assertEqual(plan(mask, "flat", POINTS)["moves"][0]["to_px"], [100, 55])
        self.assertEqual(plan(mask, "left_in", POINTS)["moves"][0]["to_px"], [100, 55])
        moves = plan(mask, "both_in", POINTS)["moves"]
        self.assertEqual([m["to_px"][0] for m in moves], [60, 140])
        self.assertEqual(moves[0]["to_px"][1], moves[1]["to_px"][1])
        self.assertLess(moves[0]["to_px"][1], 100)

    def test_rejects(self):
        mask = self.mask()
        for stage in ("both_in", "unknown", "finished"):
            with self.assertRaises(ValueError):
                plan(mask, stage, POINTS, False)
        with self.assertRaises(ValueError):
            plan(mask, "flat", {})
        with self.assertRaises(ValueError):
            plan(mask, "flat", {"left_sleeve_tip": [5, 5]})

    def test_diagonal(self):
        np.testing.assert_allclose(reflect([2, 5], [[0, 0], [10, 10]]), [5, 2])

    def test_from_outline(self):
        plan_ = plan_from_outline(SHIRT, POINTS, (200, 200), "flat")
        self.assertTrue(plan_["preview_only"])
        self.assertIsNone(plan_["robot_command"])
        self.assertEqual(plan_["moves"][0]["feature"], "left_sleeve_tip")


class StubDetector:
    def __init__(self, data):
        self.data = data

    def detect(self, frame):
        return dict(self.data)


def stub_data():
    return {"status": "review_candidates", "image_size": [200, 200],
            "candidates_px": dict(POINTS),
            "references_px": {"left_shoulder": [60, 20], "right_shoulder": [140, 20]},
            "collar_px": [100, 30], "rotation_deg": 0.0,
            "objects": [{"category": "short_sleeved_shirt", "confidence": .9,
                         "bbox_xyxy": [20, 20, 180, 180]}],
            "outline_px": SHIRT}


def depth_calibration(size=(200, 200)):
    k = [200., 0, 100., 0, 200., 100., 0, 0, 1]
    width, height = size
    intrinsics = {"K": k, "D": [0.] * 5, "distortion_model": "pinhole",
                  "width": width, "height": height}
    return {"depth": dict(intrinsics), "color": dict(intrinsics),
            "depth_to_color": {"rotation": np.eye(3).reshape(9, order="F").tolist(),
                               "rotation_order": "column-major",
                               "translation": [0., 0., 0.], "translation_unit": "m"}}


def depth_payload(size=(200, 200), millimetres=500):
    width, height = size
    depth = np.full((height, width), millimetres, np.uint16)
    return zlib.compress(depth.astype("<u2").tobytes(), 1)


class Runtime:
    topic = "/site/piper/rgb"


class TestDepth(unittest.TestCase):
    def test_measure_reports_optical_millimetres(self):
        points, raw = measure(stub_data(), depth_payload(), depth_calibration())
        self.assertTrue({"left_sleeve_tip", "right_sleeve_tip", "left_hem",
                         "right_hem", "collar"} <= set(raw))
        self.assertTrue(set(points) >= {"left_sleeve_tip", "right_sleeve_tip"})
        x, y, z = raw["left_sleeve_tip"]
        self.assertAlmostEqual(z, 500, delta=1)
        self.assertAlmostEqual(x, -200, delta=8)
        self.assertAlmostEqual(y, -112.5, delta=8)

    def test_calibration_must_match_color_size(self):
        with self.assertRaisesRegex(ValueError, "color frame size"):
            calibration(depth_calibration(), (320, 240))

    def test_calibration_rejects_other_extrinsics_layouts(self):
        for key, value in (("rotation_order", "row-major"), ("translation_unit", "mm")):
            with self.subTest(key=key):
                data = depth_calibration()
                data["depth_to_color"][key] = value
                with self.assertRaisesRegex(ValueError, "Unsupported depth-to-color"):
                    calibration(data, (200, 200))

    def test_bad_depth_payload(self):
        with self.assertRaises(ValueError):
            measure(stub_data(), zlib.compress(b"short"), depth_calibration())

    def test_depth_zlib_bomb_is_bounded_before_inflating(self):
        data = depth_calibration()
        size = 2 * data["depth"]["width"] * data["depth"]["height"]
        bomb = zlib.compress(b"\0" * (size * 2), 9)
        self.assertLess(len(bomb), 2000)
        with self.assertRaisesRegex(ValueError, "Invalid compressed depth frame"):
            measure(stub_data(), bomb, data)
        self.assertEqual(len(zlib.decompress(bomb)), size * 2)

    def test_stability_requires_three_consistent_samples(self):
        stable = Stability()
        for stamp in (1, 2):
            self.assertEqual(stable.update(stamp, {"collar": [0, 0, 500]}), {})
        self.assertEqual(stable.update(3, {"collar": [0, 0, 500]}),
                         {"collar": [0.0, 0.0, 500.0]})


class TestFrame(unittest.TestCase):
    def test_identity_and_rotation(self):
        self.assertEqual(to_base({"a": [1, 2, 3]}, np.eye(4)), {"a": [1.0, 2.0, 3.0]})
        turn = np.eye(4)
        turn[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.assertEqual(to_base({"a": [1, 0, 0]}, turn)["a"], [0.0, 1.0, 0.0])

    def test_millimetre_file_and_serial(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "cal.json")
            path.write_text(json.dumps(dict(camera_serial="S", T_base_camera=np.eye(4).tolist())))
            self.assertEqual(to_base({"a": [0, 0, 0]}, load_extrinsics(path, "S"))["a"],
                             [0.0, 0.0, 0.0])
            with self.assertRaises(ValueError):
                load_extrinsics(path, "other")

    def test_rejects_bad_matrix(self):
        for matrix in ([0] * 15, np.diag([2, 1, 1, 1]).tolist()):
            with self.assertRaises(ValueError):
                parse_matrix(matrix)


class TestGarmentModel(unittest.TestCase):
    def test_invalid_cache_is_not_loaded(self):
        from utils import model_downloader as md
        with tempfile.TemporaryDirectory() as root, patch.object(md, 'MODELS_ROOT', root), \
                patch.dict('os.environ', {'GARMENT_MODEL_BASE_URL': ''}):
            path = Path(root) / 'garment' / 'garment.onnx'
            path.parent.mkdir()
            path.write_bytes(b'truncated')
            with self.assertRaisesRegex(ValueError, 'Missing or invalid'):
                md.ensure_garment_model()

    def test_mask_and_box_map_back_after_padding_and_nms(self):
        from plugins.garment_detection import decode_instances
        from plugins.vision_runtime import letterbox
        _, meta = letterbox(np.zeros((240, 320, 3), np.uint8), 640, 640)
        rows = np.zeros((1, 49, 8400), np.float32)
        rows[0, :4, :2] = np.array([[320], [320], [400], [200]])
        rows[0, 4, :2] = [.9, .8]
        rows[0, 17, :2] = 1
        proto = np.ones((1, 32, 160, 160), np.float32)
        obj, = decode_instances([proto, rows], meta)
        self.assertEqual(obj['bbox_xyxy'], [60, 70, 260, 170])
        np.testing.assert_allclose(np.min(obj['contour_px'], axis=0), [60, 70], atol=2)


if __name__ == "__main__":
    unittest.main()
