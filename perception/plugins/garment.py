"""Optional garment detector and manual, read-only silhouette preview."""
import json
import logging
import threading
import time
import zlib

import cv2
import numpy as np

from plugins.camera_info import for_topic
from plugins.garment_depth import measure, Stability, SKEW_NS
from plugins.garment_folding import Preview
from plugins.garment_model import load_detector, stamp_ns

log = logging.getLogger(__name__)
TTL = 3_000_000_000
JSON_PORT = {'format': 'data/json', 'desc': 'Garment silhouette and landmarks'}


def tool(name, description, actions, inputs):
    return {'name': name, 'type': 'processor' if name == 'detection' else 'actuator',
            'description': description, 'topic_in': inputs,
            'inputSchema': {'type': 'object', 'required': ['action'], 'properties': {
                'action': {'type': 'string', 'enum': ['start', 'stop', 'info', *actions]},
                'input_topic': {'type': 'string'}}}}


def topics(args):
    inputs = list(args.get('input_topics') or [])
    first = args.get('input_topic')
    if first and first not in inputs:
        inputs.insert(0, first)
    if not inputs or any(not t.startswith('/') for t in inputs):
        raise ValueError('Connect a canvas input')
    return inputs


def bind(args):
    inputs = topics(args)
    declarations = args.get('camera_info')
    if len(inputs) == 1:
        if for_topic(declarations, inputs[0]).get('format') == 'image/depth-zlib':
            raise ValueError('JPEG required')
        return inputs[0], None, None
    depth = [t for t in inputs if for_topic(declarations, t).get('format') == 'image/depth-zlib']
    if len(inputs) != 2 or len(depth) != 1:
        raise ValueError('Expected one JPEG and at most one calibrated depth input')
    depth = depth[0]
    rgb = next(t for t in inputs if t != depth)
    rgb_port = for_topic(declarations, rgb)
    depth_port = for_topic(declarations, depth)
    cal = depth_port.get('vendor', {}).get('realsense_rgbd')
    if (not isinstance(cal, dict) or not cal.get('color') or not cal.get('depth_to_color')):
        raise ValueError('Depth port has no factory RGB-D calibration; use JPEG alone')
    # Both driver ports publish the USB descriptor serial as vendor.serial;
    # vendor.sdk_serial is a different identifier and is never compared with it.
    # V4L2 and SDK devices can be different even under the same namespace.
    rgb_serial = rgb_port.get('vendor', {}).get('serial')
    depth_serial = depth_port.get('vendor', {}).get('serial')
    if not rgb_serial or rgb_serial != depth_serial:
        raise ValueError('Cannot verify matching RGB/depth USB serial; use JPEG alone')
    # The driver publishes depth intrinsics on the port, not in the RGB-D extension.
    geometry = {k: depth_port.get(k) for k in ('width', 'height', 'K', 'D', 'distortion_model')}
    if not geometry['K'] or not geometry['width'] or not geometry['height']:
        raise ValueError('Missing depth intrinsics; start the depth sensor first')
    geometry['D'] = geometry['D'] or []
    return rgb, depth, dict(cal, depth=geometry)


class Stream:
    def __init__(self, name, args, cfg):
        self.preview = Preview() if name == 'folding' else None
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.closed = threading.Event()
        self.error = self.latest = self.pending = self.depth = self.worker = None
        self.cfg = cfg
        if self.preview:
            self.topic, = topics(args)
            self.depth_topic = None
        else:
            self.topic, self.depth_topic, self.cal = bind(args)
            self.loading = 'Preparing garment model'
            self.stability = Stability()

    def start(self, executor):
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String
        from utils.qos import CAMERA_QOS
        self.node = Node('garment_folding' if self.preview else 'garment_detection')
        try:
            if self.preview:
                self.node.create_subscription(String, self.topic, self.receive, 1)
            else:
                self.publisher = self.node.create_publisher(String, self.topic + '/garment', 1)
                if self.depth_topic:
                    self.node.create_subscription(CompressedImage, self.depth_topic, self.on_depth, CAMERA_QOS)
                self.node.create_subscription(CompressedImage, self.topic, self.on_rgb, CAMERA_QOS)
                self.worker = threading.Thread(target=self.run, args=(String,), daemon=True)
                self.worker.start()
            executor.add_node(self.node)
        except Exception:
            self.stop(executor)
            raise

    def stop(self, executor):
        from utils.ros_lifecycle import dispose_node
        self.closed.set()
        self.event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join()
        dispose_node(executor, self.node, label=self.topic)

    def receive(self, msg):
        with self.lock:
            self.latest = None
            try:
                data = json.loads(msg.data)
                if (not isinstance(data, dict) or data.get('schema') != 'garment/1'
                        or data['source'] + '/garment' != self.topic
                        or data['review_only'] is not True or data['executable'] is not False
                        or type(data['stamp_ns']) is not int
                        or not all(type(n) is int and 0 < n <= 4096 for n in data['image_size'])
                        or len(data['image_size']) != 2):
                    return
                self.latest = data
            except (TypeError, KeyError, ValueError):
                return

    def on_depth(self, msg):
        with self.lock:
            self.depth = msg

    def on_rgb(self, msg):
        with self.lock:
            self.pending = msg
            self.event.set()

    def analyze(self, msg, depth):
        stamp = stamp_ns(msg)
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Invalid JPEG')
        data = self.detector.detect(image)
        for obj in data['objects']:
            obj.pop('contour_px', None)
        data.update(schema='garment/1', source=self.topic, stamp_ns=stamp,
                    review_only=True, executable=False, depth_status='not_connected')
        if self.depth_topic:
            data['depth_status'] = 'missing_or_out_of_sync'
            if depth is not None and abs(stamp_ns(depth) - stamp) <= SKEW_NS:
                try:
                    _, raw = measure(data, bytes(depth.data), self.cal)
                    data.update(depth_status='paired', camera_points_mm=raw,
                                stable_mm=self.stability.update(stamp, raw))
                except (KeyError, ValueError, IndexError, zlib.error) as exc:
                    data.update(depth_status='unavailable', depth_error=str(exc))
        return data

    def run(self, message):
        try:
            self.detector = load_detector(lambda text: setattr(self, 'loading', text))
        except Exception as exc:
            self.error = str(exc)
            log.exception('Garment model unavailable')
            return
        finally:
            self.loading = None
        try:
            self._process_frames(message)
        finally:
            self.detector.model.unload()

    def _process_frames(self, message):
        while self.event.wait():
            with self.lock:
                if self.closed.is_set():
                    return
                msg, depth = self.pending, self.depth
                self.event.clear()
            try:
                data = self.analyze(msg, depth)
                if self.closed.is_set():
                    return
                self.publisher.publish(message(data=json.dumps(data, allow_nan=False)))
                with self.lock:
                    self.latest, self.error = data, None
            except Exception as exc:
                with self.lock:
                    if self.error is None:
                        log.exception('Garment inference failed on %s', self.topic)
                    self.latest, self.error = None, str(exc)

    def call(self, action):
        with self.lock:
            data = self.latest
            fresh = data and 0 <= time.time_ns() - data['stamp_ns'] <= TTL
            result = {'state': 'error' if self.error else 'running', 'error': self.error,
                      'fresh': bool(fresh), 'input_topic': self.topic}
            if self.preview:
                frame = (data['stamp_ns'], data) if fresh else None
                table = self.cfg.get('tables', {}).get(self.topic, {})
                result.update(self.preview.evaluate(action, frame, table.get('path'), table.get('frame')))
            elif action == 'info':
                if self.loading:
                    result.update(state='loading', desc=self.loading)
                result.update(topic_out=[dict(JSON_PORT, topic=self.topic + '/garment')],
                              depth_topic=self.depth_topic, latest=data if fresh else None)
            else:
                raise ValueError('Unsupported detection action')
            return result


class GarmentPlugin:
    PREFIX = 'garment'

    def __init__(self, cfg, executor):
        self.cfg, self.executor = cfg, executor
        self.streams = {}
        self.lock = threading.Lock()

    def get_tools(self):
        detection = tool('detection', 'Detect garment landmarks for manual review', [], [
            {'format': 'image/jpeg', 'desc': 'Camera'},
            {'format': 'image/depth-zlib', 'desc': 'Optional same-camera depth', 'optional': True}])
        detection['topic_out'] = [JSON_PORT]
        folding = tool('folding', 'Review silhouette after each manual fold; no motion',
                       ['preview_right', 'preview', 'check_next', 'reset'], [JSON_PORT])
        return [detection, folding]

    def dispatch(self, name, args):
        if name not in ('detection', 'folding'):
            return None
        action = args.get('action', 'info')
        with self.lock:
            if action in ('start', 'stop') and name in self.streams:
                self.streams.pop(name).stop(self.executor)
            if action == 'start':
                stream = Stream(name, args, self.cfg)
                stream.start(self.executor)
                self.streams[name] = stream
                action = 'info'
            stream = self.streams.get(name)
            if not stream:
                if action in ('stop', 'info'):
                    return {'state': 'idle'}
                raise ValueError('Start the card first')
            if args.get('input_topic') and args['input_topic'] not in (stream.topic, stream.depth_topic):
                raise ValueError('Restart after changing the canvas input')
            return stream.call(action)

    def shutdown(self):
        for name in ('folding', 'detection'):
            self.dispatch(name, {'action': 'stop'})
