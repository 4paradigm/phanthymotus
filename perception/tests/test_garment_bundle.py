import json
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from plugins.garment import Stream, bind
from test_garment_folding import frame


class BundleTest(unittest.TestCase):
    def test_canvas_preview(self):
        with patch.dict(sys.modules, {'rclpy': MagicMock(), 'rclpy.executors': MagicMock()}):
            from main import PerceptionBundle
        cfg = {'plugins': {'echo_cancellation': {'enabled': False},
                           'audio_mixer': {'enabled': False},
                           'garment': {'enabled': True, 'weights': 'offline'}}}
        bundle = PerceptionBundle(cfg, None)
        name = 'garment_folding'
        self.assertIn(name, [t['name'] for t in bundle.get_all_tools()])
        with patch.object(Stream, 'start', autospec=True) as start:
            bundle.dispatch(name, {'action': 'start', 'input_topic': '/front/garment'})
        stream = start.call_args.args[0]

        def send(i, source='/front', age=0):
            data = dict(frame(i), schema='garment/1', stamp_ns=time.time_ns()-age,
                        review_only=True, executable=False, source=source)
            stream.receive(SimpleNamespace(data=json.dumps(data)))

        def call(action):
            return bundle.dispatch(name, {'action': action})

        send(0, '/wrist')
        with self.assertRaises(ValueError):
            call('preview')
        send(0, age=4_000_000_000)
        with self.assertRaises(ValueError):
            call('preview')
        send(0)
        self.assertEqual(call('preview_right')['next_check'], 'video_flat')
        self.assertFalse(call('preview')['executable'])
        self.assertEqual(call('info')['next_check'], 'right_in')
        send(1)
        self.assertEqual(call('check_next')['step'], 'fold_left_sleeve')
        self.assertEqual(call('reset')['next_check'], 'video_flat')

    def test_same_device_required(self):
        args = {'input_topics': ['/depth', '/front'], 'camera_info': {
            '/depth': {'format': 'image/depth-zlib', 'vendor': {'realsense_rgbd': {'serial': 'A'}}},
            '/front': {'vendor': {'serial': 'B'}}}}
        with self.assertRaises(ValueError):
            bind(args)
        args['camera_info']['/front']['vendor']['serial'] = 'A'
        self.assertEqual(bind(args)[:2], ('/front', '/depth'))
