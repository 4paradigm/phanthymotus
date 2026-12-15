import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from plugins.garment import Stream, input_topic
from plugins.garment_detection import (back_project, collar_center, decode_instances,
    extra_landmarks, inspect_outline, main_outline, upright_angle)
from plugins.vision_runtime import letterbox

SHIRT = [[60, 20], [140, 20], [180, 40], [180, 70], [140, 70], [140, 180],
         [60, 180], [60, 70], [20, 70], [20, 40]]


class TestDetectorGeometry(unittest.TestCase):
    def test_flat_and_reversed(self):
        for outline in (SHIRT, SHIRT[::-1]):
            result = inspect_outline(outline, 200, 200)
            self.assertEqual(result['candidates_px']['right_hem'], [140, 180])
            self.assertEqual(result['candidates_px']['left_sleeve_tip'], [20, 55])
            self.assertEqual(result['references_px']['left_shoulder'], [60, 20])
            extra, notch = extra_landmarks(outline, result['references_px'])
            self.assertEqual(extra, {'left_armpit': [60, 70], 'right_armpit': [140, 70]})
            self.assertIsNone(notch)
        self.assertIsNone(collar_center(np.zeros((200, 200, 3), np.uint8), [100, 20], 160))

    def test_foreshortened_sleeves_end_below_midline(self):
        outline = [[110, 25], [215, 25], [310, 55], [320, 106], [282, 101],
                   [294, 180], [42, 180], [60, 101], [28, 110], [20, 62]]
        points = inspect_outline(outline, 340, 210)['candidates_px']
        self.assertLess(points['left_sleeve_tip'][0], 30)
        self.assertGreater(points['right_sleeve_tip'][0], 300)

    def test_reject_incomplete_shapes(self):
        self.assertEqual(inspect_outline(SHIRT, 200, 181)['edges'], ['bottom'])
        self.assertEqual(inspect_outline([], 200, 200)['status'], 'invalid_mask')
        for outline in (SHIRT[:7], [[20, 20], [180, 20], [180, 180], [20, 180]]):
            self.assertEqual(inspect_outline(outline, 200, 200)['status'], 'ambiguous_shape')

    def test_remove_island(self):
        outline = SHIRT[:7] + [[60, 120], [20, 120], [20, 145], [40, 145],
                              [40, 120], [20, 120], [60, 120]] + SHIRT[7:]
        clean = main_outline(outline, 200, 200)
        self.assertFalse(any(x < 50 and y > 100 for x, y in clean))
        self.assertEqual(inspect_outline(clean, 200, 200)['status'], 'review_candidates')

    def test_tilt_and_back_projection(self):
        pts = np.float32(SHIRT)
        m = cv2.getRotationMatrix2D(tuple(pts.mean(axis=0)), 15., 1.)
        tilted = cv2.transform(pts[None], m)[0]
        self.assertAlmostEqual(upright_angle(tilted), -15., delta=2)
        self.assertEqual(back_project({'c': [10, 20]}, (np.eye(2, 3), 5, 7)), {'c': [5, 13]})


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
        _, meta = letterbox(np.zeros((240, 320, 3), np.uint8), 640, 640)
        rows = np.zeros((1, 49, 8400), np.float32)
        rows[0, :4, :2] = np.array([[320], [320], [400], [200]])
        rows[0, 4, :2] = [.9, .8]
        rows[0, 17, :2] = 1
        proto = np.ones((1, 32, 160, 160), np.float32)
        obj, = decode_instances([proto, rows], meta)
        self.assertEqual(obj['bbox_xyxy'], [60, 70, 260, 170])
        np.testing.assert_allclose(np.min(obj['contour_px'], axis=0), [60, 70], atol=2)


class TestVisualCard(unittest.TestCase):
    def test_canvas_contract(self):
        with patch.dict(sys.modules, {'rclpy': MagicMock(), 'rclpy.executors': MagicMock()}):
            from main import PerceptionBundle
        bundle = PerceptionBundle({'plugins': {'echo_cancellation': {'enabled': False},
            'audio_mixer': {'enabled': False}, 'garment': {'enabled': True}}}, None)
        tool, = [t for t in bundle.get_all_tools() if t['name'].startswith('garment')]
        self.assertEqual(tool['name'], 'garment_detection')
        self.assertEqual([p['format'] for p in tool['topic_in']], ['image/jpeg'])
        info = bundle.dispatch(tool['name'], {'action': 'info', 'input_topic': '/top'})
        self.assertEqual([p['topic'] for p in info['topic_out']], ['/top/garment', '/top/garment/overlay_img'])
        for args in ({'input_topics': ['/a', '/b']}, {'input_topic': '/depth',
                     'camera_info': {'/depth': {'format': 'image/depth-zlib'}}}):
            with self.assertRaises(ValueError):
                input_topic(args)

    def test_analyze_outputs_original_pixels_and_freshness(self):
        stream = Stream('/top')
        stream.loading = None
        stream.detector = MagicMock()
        stream.detector.detect.return_value = dict(inspect_outline(SHIRT, 200, 200),
            objects=[], outline_px=SHIRT, image_size=[200, 200])
        msg = SimpleNamespace(data=cv2.imencode('.jpg', np.zeros((200, 200, 3), np.uint8))[1].tobytes(),
            header=SimpleNamespace(stamp=SimpleNamespace(sec=123, nanosec=456)))
        data, jpeg = stream.analyze(msg)
        self.assertEqual(json.loads(json.dumps(data))['stamp_ns'], 123000000456)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (200, 200, 3))
        self.assertGreater(image[55, 20, 2], 150)
        stream.latest = data
        self.assertIsNone(stream.info()['latest'])
        data['stamp_ns'] = time.time_ns()
        self.assertTrue(stream.info()['fresh'])
        msg.data = b'bad'
        with self.assertRaises(ValueError):
            stream.analyze(msg)
