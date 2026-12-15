"""Single-camera garment recognition and visual landmarks in image pixels."""
import json
import threading
import time

import cv2
import numpy as np

from plugins.camera_info import for_topic
from plugins.garment_model import load_detector, stamp_ns
from utils.latest_frame import LatestFrame


def outputs(topic):
    return [dict(format='data/json', topic=topic + '/garment'),
            dict(format='image/jpeg', topic=topic + '/garment/overlay_img')]


def input_topic(args):
    topics = args.get('input_topics') or []
    if not isinstance(topics, (list, tuple)):
        raise ValueError('Expected one JPEG topic')
    names = [name for name in [args.get('input_topic'), *topics] if name]
    if not names:
        return None
    topic = names[0]
    if (not isinstance(topic, str) or not topic.startswith('/') or topic.endswith('/')
            or any(name != topic for name in names)
            or for_topic(args.get('camera_info'), topic).get('format') not in (None, '', 'image/jpeg')):
        raise ValueError('Expected one JPEG topic')
    return topic


def annotate(image, data):
    for obj in data['objects']:
        if obj['confidence'] < .6:
            continue
        x, y, x2, y2 = obj['bbox_xyxy']
        cv2.rectangle(image, (x, y), (x2, y2), (255, 220, 90), 1)
        cv2.putText(image, f"{obj['category']} {obj['confidence']:.2f}",
                    (x, max(18, y-5)), cv2.FONT_HERSHEY_SIMPLEX, .48, (30, 225, 255), 1, cv2.LINE_AA)
    if data.get('outline_px'):
        cv2.polylines(image, [np.int32(data['outline_px'])], True, (70, 225, 90), 2)
    for field, color in (('references_px', (255, 210, 30)), ('candidates_px', (25, 105, 255))):
        for point in data[field].values():
            cv2.circle(image, tuple(point), 5, color, -1)
    if data.get('collar_px'):
        cv2.circle(image, tuple(data['collar_px']), 5, (180, 40, 255), -1)
    ok, encoded = cv2.imencode('.jpg', image)
    if not ok:
        raise ValueError('Cannot encode garment overlay')
    return encoded.tobytes()


class Stream:
    def __init__(self, topic):
        self.topic = topic
        self.frames = LatestFrame()
        self.latest = self.error = None
        self.loading = 'Preparing garment model'
        self.thread = threading.Thread(target=self.run, daemon=True, name='garment_detection')

    def start(self, executor):
        from rclpy.node import Node
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String
        from utils.qos import CAMERA_QOS
        self.node = Node('garment_detection')
        try:
            result, overlay = outputs(self.topic)
            self.publisher = self.node.create_publisher(String, result['topic'], 1)
            self.overlay = self.node.create_publisher(CompressedImage, overlay['topic'], CAMERA_QOS)
            self.node.create_subscription(CompressedImage, self.topic, self.frames.push, CAMERA_QOS)
            executor.add_node(self.node)
            self.thread.start()
        except Exception:
            self.stop(executor)
            raise

    def stop(self, executor):
        from utils.ros_lifecycle import dispose_node
        self.frames.close()
        if self.thread.is_alive():
            self.thread.join()
        dispose_node(executor, self.node, label=self.topic)

    def analyze(self, msg):
        if not bytes(msg.data[:2]) == b'\xff\xd8':
            raise ValueError('Invalid JPEG')
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Invalid JPEG')
        data = self.detector.detect(image)
        for obj in data['objects']:
            obj.pop('contour_px', None)
        data.update(schema='garment/1', source=self.topic, stamp_ns=stamp_ns(msg),
                    review_only=True, executable=False)
        return data, annotate(image, data)

    def run(self):
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String
        try:
            self.detector = load_detector(lambda text: setattr(self, 'loading', text))
        except Exception as exc:
            self.error = str(exc)
            return
        finally:
            self.loading = None
        try:
            while not self.frames.closed:
                msg = self.frames.pop()
                if msg is None:
                    continue
                try:
                    data, overlay = self.analyze(msg)
                    if self.frames.closed:
                        return
                    self.publisher.publish(String(data=json.dumps(data, allow_nan=False)))
                    self.overlay.publish(CompressedImage(header=msg.header, format='jpeg', data=overlay))
                    self.latest, self.error = data, None
                except Exception as exc:
                    self.latest, self.error = None, str(exc)
        finally:
            self.detector.model.unload()

    def info(self):
        data = self.latest
        fresh = data is not None and 0 <= time.time_ns() - data['stamp_ns'] <= 3_000_000_000
        state = 'loading' if self.loading else ('error' if self.error else 'running')
        return dict(state=state, error=self.error, desc=self.loading, fresh=fresh,
                    input_topic=self.topic, topic_out=outputs(self.topic), latest=data if fresh else None)


class GarmentPlugin:
    PREFIX = 'garment_detection'

    def __init__(self, cfg, executor):
        self.executor = executor
        self.stream = None
        self.lock = threading.Lock()

    def get_tools(self):
        return [{'name': self.PREFIX, 'type': 'processor',
                 'description': '识别衣物类别、位置和置信度，提取平铺短袖轮廓与二维关键点',
                 'topic_in': [{'format': 'image/jpeg', 'desc': 'RGB camera'}],
                 'topic_out': [{'format': 'data/json', 'desc': 'Garment detections'},
                               {'format': 'image/jpeg', 'desc': 'Annotated camera frame'}],
                 'inputSchema': {'type': 'object', 'required': ['action'], 'properties': {
                     'action': {'type': 'string', 'enum': ['start', 'stop', 'info']},
                     'input_topic': {'type': 'string'}}}}]

    def dispatch(self, name, args):
        if name != self.PREFIX:
            return None
        action = args.get('action', 'info')
        if action not in ('start', 'stop', 'info'):
            raise ValueError('Unsupported garment detection action')
        topic = input_topic(args) if action != 'stop' else None
        if action == 'start' and not topic:
            raise ValueError('Connect a JPEG camera')
        with self.lock:
            if self.stream and action in ('start', 'stop'):
                self.stream.stop(self.executor)
                self.stream = None
            if action == 'start':
                stream = Stream(topic)
                stream.start(self.executor)
                self.stream = stream
            if self.stream:
                if topic and self.stream.topic != topic:
                    raise ValueError('Restart after changing the canvas input')
                return self.stream.info()
            return dict(state='idle', topic_out=outputs(topic) if topic else [])

    def shutdown(self):
        self.dispatch(self.PREFIX, {'action': 'stop'})
