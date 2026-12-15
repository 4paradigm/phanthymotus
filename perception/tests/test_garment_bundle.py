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
                           'garment': {'enabled': True}}}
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

    def test_same_usb_serial_and_factory_calibration_required(self):
        calibration = {'color': {'K': [200., 0, 100., 0, 200., 100., 0, 0, 1]},
                       'depth_to_color': {'rotation': [1., 0, 0, 0, 1., 0, 0, 0, 1.],
                                          'rotation_order': 'column-major',
                                          'translation': [0., 0., 0.], 'translation_unit': 'm'}}
        args = {'input_topics': ['/depth', '/front'], 'camera_info': {
            '/depth': {'format': 'image/depth-zlib', 'K': calibration['color']['K'],
                       'width': 200, 'height': 200, 'D': [0.] * 5, 'vendor': {
                'serial': 'USB-A', 'sdk_serial': 'SDK-DIFFERENT-A', 'realsense_rgbd': calibration}},
            '/front': {'vendor': {'serial': 'USB-B'}}}}
        with self.assertRaisesRegex(ValueError, 'matching RGB/depth USB serial'):
            bind(args)
        args['camera_info']['/front']['vendor']['serial'] = 'USB-A'
        from plugins.garment_depth import decode
        import zlib
        calibration['color'].update(width=200, height=200)
        rgb, depth, bound = bind(args)
        self.assertEqual((rgb, depth), ('/front', '/depth'))
        self.assertEqual(decode(zlib.compress(bytes(80000)), bound).shape, (200, 200))
        self.assertNotIn('depth', calibration)
        # The SDK serial is not the pairing key, and factory calibration is mandatory.
        args['camera_info']['/depth']['vendor'] = {'sdk_serial': 'USB-A', 'realsense_rgbd': calibration}
        with self.assertRaisesRegex(ValueError, 'matching RGB/depth USB serial'):
            bind(args)
        args['camera_info']['/depth']['vendor'] = {'serial': 'USB-A'}
        with self.assertRaisesRegex(ValueError, 'factory RGB-D calibration'):
            bind(args)
