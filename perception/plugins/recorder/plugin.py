"""Perception MCP recorder. The project owns subscriptions; actions own episodes."""
from __future__ import annotations

from copy import deepcopy
import json
import logging
from pathlib import Path
import threading
import time

from .bindings import resolve_streams
from .storage import Episode

log = logging.getLogger(__name__)
PREFIX = 'recorder'
DEFAULT_DATA_DIR = '/models/recorder'

_ACTIONS = {
    'record': {'params': ['task'], 'required': [], 'readOnly': False,
               'description': '开始录制，可填写任务文本。已有录制时请先保存或丢弃。'},
    'save': {'params': [], 'required': [], 'readOnly': False,
             'description': '停止并保存当前录制，返回本地归档路径。无需参数。'},
    'discard': {'params': [], 'required': [], 'readOnly': False,
                'description': '停止并丢弃当前录制。无需参数。'},
}


TOOL = {
    'name': PREFIX, 'type': 'processor', 'multiInstance': False,
    'description': '将已连接的多路相机与关节消息按来源录制为一次操作示范。',
    'topic_in': [{'format': 'image/jpeg', 'desc': '相机图像，可接多路'},
                 {'format': 'sensor/skeleton', 'desc': '关节状态，可接多路'}],
    'topic_out': [],
    'inputSchema': {
        'type': 'object', 'required': ['action'],
        'properties': {
            'action': {'type': 'string', 'enum': ['start', 'stop', 'info', *_ACTIONS]},
            'task': {'type': 'string', 'description': '可选的原始语言任务描述'},
            'input_topic': {'type': 'string'}, 'input_topics': {'type': 'array'},
            'input_bindings': {'type': 'array'},
        },
        'x-action-params': _ACTIONS,
    },
}


def _open_node(streams, callback):
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    node = Node('perception_recorder')
    try:
        graph = dict(node.get_topic_names_and_types())
        qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE)
        for topic, stream in streams.items():
            ros_type = stream['ros_type']
            if topic in graph and set(graph[topic]) != {ros_type}:
                raise ValueError(f'{topic}: expected {ros_type}, discovered {graph[topic]}')
            msg_type = CompressedImage if stream['format'] == 'image/jpeg' else String

            def receive(raw, *, source=topic):
                callback(node, source, raw, time.time_ns())

            node.create_subscription(msg_type, topic, receive, qos, raw=True)
        return node
    except BaseException:
        node.destroy_node()
        raise


def _metadata(fmt, raw):
    # Deserialize a copy for diagnostics only; the writer always gets the original CDR.
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String
    if fmt == 'image/jpeg':
        msg = deserialize_message(raw, CompressedImage)
        return {'frame_id': msg.header.frame_id}
    msg = deserialize_message(raw, String)
    try:
        data = json.loads(msg.data)
    except (TypeError, ValueError):
        return {'joint_sample': 'invalid_json'}
    joints = data.get('joints') if isinstance(data, dict) else None
    if isinstance(joints, list):
        return {'joint_sample': 'nonempty' if joints else 'empty'}
    return {'joint_sample': 'unknown_shape'}


class RecorderPlugin:
    PREFIX = PREFIX

    def __init__(self, plugin_cfg, executor):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._operations = threading.Lock()
        self._lock = threading.RLock()
        self._node = None
        self._streams = {}
        self._live = {}
        self._episode = None
        self._observed = {}
        self._opening = False
        self._finalizing = False
        self._fault = ''
        self._finish_error = ''
        self._last = None

    def get_tools(self):
        return [TOOL]

    def _info(self):
        with self._lock:
            episode = self._episode
            stats = episode.stats() if episode else {}
            error = self._fault or stats.get('error') or self._finish_error
            phase, actions = 'idle', ['record'] if self._node is not None else []
            if self._opening:
                phase, actions = 'starting', []
            elif self._finalizing:
                phase, actions = 'finalizing', []
            elif episode:
                phase = 'error' if error else 'recording'
                actions = ['discard'] if self._fault or stats.get('error') else ['save', 'discard']
            return {
                'state': 'running' if self._node is not None else 'idle',
                'recording_state': phase,
                'episode_id': episode.episode_id if episode else None,
                'available_actions': actions,
                'topic_in': [{**stream, **self._live[topic]} for topic, stream in self._streams.items()],
                'topic_out': [], 'error_message': error,
                'stats': stats,
                'last_episode': self._last,
            }

    def _on_raw(self, node, topic, raw, recv_ns):
        at_receipt = self._episode
        with self._lock:
            if node is not self._node:
                return
            stream, live = self._streams[topic], self._live[topic]
            recording = (at_receipt is not None and at_receipt is self._episode
                         and not (self._finalizing or self._finish_error or self._fault))
            live['received'] += 1
            live['last_recv_ns'] = recv_ns
            try:
                meta = _metadata(stream['format'], raw)
                live.update(meta)
                if 'frame_id' in meta:
                    expected = stream.get('expected_frame_id') or live.get('first_frame_id')
                    frame_id = meta['frame_id']
                    if expected is not None and frame_id != expected:
                        raise ValueError(f'{topic}: expected frame_id {expected!r}, got {frame_id!r}')
                    if frame_id:
                        live.setdefault('first_frame_id', frame_id)
                if meta.get('joint_sample') == 'empty':
                    live['empty_joint_messages'] = live.get('empty_joint_messages', 0) + 1
                live['validation_error'] = ''
            except Exception as error:
                live['validation_error'] = str(error)
                if recording:
                    self._fault = f'{topic}: {error}'
                return
            if recording:
                observed = self._observed[topic]
                if 'frame_id' in meta:
                    observed['observed_frame_id'] = meta['frame_id']
                elif meta.get('joint_sample') != 'nonempty':
                    field = 'joint_messages_' + meta['joint_sample']
                    observed[field] = observed.get(field, 0) + 1
                # A queue overflow is reported in the per-topic counters.
                try:
                    at_receipt.write(topic, raw, recv_ns)
                except Exception as error:
                    self._fault = f'{topic}: {error}'

    def _start(self, args):
        streams = resolve_streams(args, self._cfg.get('camera_map', {}),
                                  self._cfg.get('expected_frame_ids', {}))
        with self._lock:
            if self._node is not None and self._streams == streams:
                return self._info()
            if self._episode:
                raise ValueError('finish the active recording before changing inputs')
        node = _open_node(streams, self._on_raw)
        try:
            self._executor.add_node(node)
        except BaseException:
            node.destroy_node()
            raise
        with self._lock:
            old = self._node
            self._node, self._streams = node, streams
            self._live = {topic: {'received': 0, 'last_recv_ns': None,
                                  'validation_error': ''} for topic in streams}
        self._dispose(old)
        return self._info()

    def _dispose(self, node):
        if node is not None:
            try:
                self._executor.remove_node(node)
            finally:
                node.destroy_node()

    def _check_camera_inputs(self):
        for topic, live in self._live.items():
            if self._streams[topic]['format'] == 'image/jpeg' and live['validation_error']:
                raise ValueError(live['validation_error'])

    def _record(self, task):
        with self._lock:
            if self._node is None:
                raise ValueError('start the recorder card first')
            if self._episode is not None:
                raise ValueError('a recording is already active; save or discard it first')
            self._check_camera_inputs()
            streams = deepcopy(list(self._streams.values()))
            self._opening = True
        try:
            for stream in streams:
                stream['subscription_qos'] = {'reliability': 'best_effort', 'durability': 'volatile',
                                              'history': 'keep_last', 'depth': 20}
                stream['receipt_clock'] = 'recorder_callback_unix_ns'
            episode = Episode(self._cfg.get('data_dir', DEFAULT_DATA_DIR), task, streams)
            try:
                with self._lock:
                    self._check_camera_inputs()
                    self._observed = {s['topic']: {} for s in streams}
                    self._fault, self._finish_error = '', ''
                    self._episode = episode
            except Exception:
                episode.discard()
                raise
        finally:
            with self._lock:
                self._opening = False
        return {'state': 'recording', 'episode_id': episode.episode_id,
                'available_actions': ['save', 'discard']}

    def _finish(self, action, episode):
        with self._lock:
            if episode is None or episode is not self._episode:
                raise ValueError('no active recording to ' + action)
            if self._fault and action == 'save':
                raise ValueError(f'cannot save an invalid recording: {self._fault}')
            self._finalizing = True
        episode_id = episode.episode_id
        try:
            episode.update_stream_metadata(self._observed)
            result = {'state': 'saved' if action == 'save' else 'discarded',
                      'episode_id': episode_id, 'action': action}
            if action == 'save':
                result['path'] = episode.save()
            else:
                episode.discard()
        except Exception as error:
            with self._lock:
                self._finalizing = False
                self._finish_error = str(error)
            raise
        if action == 'save':
            # The ZIP has been published. Optional diagnostics cannot re-open it.
            path = Path(result['path'])
            result['filename'] = path.name
            host_dir = self._cfg.get('host_data_dir')
            try:
                if isinstance(host_dir, str) and host_dir:
                    data_dir = Path(self._cfg.get('data_dir', DEFAULT_DATA_DIR)).expanduser().resolve()
                    relative = path.relative_to(data_dir) if path.is_absolute() else path
                    result['host_path'] = str(Path(host_dir) / relative)
                stats = episode.stats()
                result['duration_ns'] = stats['duration_ns']
                result['written_by_topic'] = {t: c['written'] for t, c in stats['streams'].items()}
                result['queue_dropped'] = sum(c.get('queue_dropped', 0) for c in stats['streams'].values())
                if stats.get('warnings'):
                    result['warnings'] = list(stats['warnings'])
            except Exception as error:
                log.warning('recorder saved %s but could not report diagnostics: %s', episode_id, error)
                result['summary_error'] = str(error)
        with self._lock:
            self._episode, self._finalizing = None, False
            self._fault, self._finish_error = '', ''
            result['available_actions'] = ['record']
            self._last = result
        return dict(result)

    def _stop(self):
        with self._lock:
            node, episode = self._node, self._episode
            reason = self._fault or self._finish_error or 'project stopped'
            self._node, self._episode = None, None
            self._streams, self._live = {}, {}
            self._fault, self._finish_error = '', ''
        try:
            if episode:
                try:
                    episode.update_stream_metadata(self._observed)
                finally:
                    episode.interrupt(reason)
                with self._lock:
                    self._last = {'episode_id': episode.episode_id, 'action': 'stop',
                                  'state': 'interrupted', 'reason': reason}
        finally:
            self._dispose(node)
        return self._info()

    def dispatch(self, name, args):
        action = args.get('action', 'info') if name == PREFIX else name
        if action == 'info':
            return self._info()
        # Identify an ending call's target before waiting on another HTTP action.
        # A delayed duplicate must never finish a subsequent recording.
        with self._lock:
            at_request = self._episode
            already_recording = self._opening or at_request is not None
        with self._operations:
            if action in _ACTIONS:
                # The stock canvas submits the hidden task field and populates
                # topic arguments from rendered ports on every button click.
                # Wiring remains the immutable configuration from start().
                extra = args.keys() - {'action', 'instance_id', '_trace_id', 'task',
                                       'input_topic', 'input_topics'}
                if extra:
                    raise ValueError(f'{action}: unexpected argument(s): {", ".join(sorted(extra))}')
                for field in ('input_topic', 'input_topics'):
                    if field in args:
                        value = args[field]
                        if not isinstance(value, str) or value not in self._streams:
                            raise ValueError(f'{field}: expected a connected canvas topic')
                task = args.get('task', '')
                if action == 'record':
                    if not isinstance(task, str):
                        raise ValueError('task must be a string')
                    if already_recording:
                        raise ValueError('a recording is already active; save or discard it first')
                    return self._record(task)
                # The browser can coerce the hidden strings "true"/"false" to bool.
                if not isinstance(task, (str, bool)):
                    raise ValueError('unexpected finish parameter: task')
                return self._finish(action, at_request)
            if action == 'start':
                return self._start(args)
            if action == 'stop':
                return self._stop()
            return None

    def shutdown(self):
        with self._operations:
            self._stop()
