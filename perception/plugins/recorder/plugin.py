"""Perception MCP recorder. The project owns subscriptions; actions own episodes."""
from __future__ import annotations

import logging
from pathlib import Path
import threading

from .bindings import resolve_streams
from .ros_topics import open_node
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
    'description': '按真实 ROS 类型和原始频率录制已连接的话题。',
    'topic_in': [{'format': '*', 'desc': 'ROS 话题，可接多路'}],
    'topic_out': [],
    'inputSchema': {
        'type': 'object', 'required': ['action'],
        'properties': {
            'action': {'type': 'string', 'enum': ['start', 'stop', 'info', *_ACTIONS]},
            'task': {'type': 'string', 'description': '可选的原始语言任务描述'},
            'input_topic': {'type': 'string'}, 'input_topics': {'type': 'array'},
        },
        'x-action-params': _ACTIONS,
    },
}


def _image_frame_id(raw):
    # Both ROS image messages start with std_msgs/Header. Read that prefix only;
    # decoding the image would copy the largest part of every camera sample.
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import Header
    return deserialize_message(raw, Header).frame_id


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
        self._discovery = {}
        self._observed = {}
        self._episode_types = {}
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
                'topic_in': [{**stream, **self._discovery[topic], **self._live[topic]}
                             for topic, stream in self._streams.items()],
                'topic_out': [], 'error_message': error,
                'stats': stats,
                'last_episode': self._last,
            }

    def _bind_discovered(self, episode, topic, fields):
        observed = self._observed[topic]
        for key in ('subscription_status', 'publisher_count', 'subscription_error'):
            if key in fields:
                observed[key] = fields[key]
        if fields.get('subscription_error'):
            observed['discovery_warning'] = fields['subscription_error']
        ros_type = fields.get('ros_type')
        if fields.get('subscription_status') != 'subscribed':
            if ros_type:
                observed['discovered_ros_type'] = ros_type
            return
        recorded_type = self._episode_types.get(topic)
        if recorded_type and ros_type != recorded_type:
            observed['discovered_ros_type'] = ros_type
            observed['discovery_warning'] = f'ROS type changed from {recorded_type} to {ros_type}'
            return
        episode.bind_stream({'topic': topic, **fields})
        self._episode_types[topic] = ros_type

    def _on_discovery(self, node, topic, fields):
        with self._lock:
            if node is not self._node:
                return
            self._discovery[topic] = fields
            if self._episode and not (self._finalizing or self._finish_error):
                self._bind_discovered(self._episode, topic, fields)

    def _on_raw(self, node, topic, raw, recv_ns):
        at_receipt = self._episode
        with self._lock:
            if node is not self._node:
                return
            live = self._live[topic]
            live['received'] += 1
            live['last_recv_ns'] = recv_ns
            fields = self._discovery[topic]
            ros_type = fields.get('ros_type')
            recording = (at_receipt is not None and at_receipt is self._episode
                         and not (self._finalizing or self._finish_error or self._fault))
            observed = self._observed[topic] if recording else None
            if recording:
                if ros_type != self._episode_types.get(topic):
                    observed['type_mismatch_messages'] = observed.get('type_mismatch_messages', 0) + 1
                    return
                try:
                    at_receipt.write(topic, raw, recv_ns)
                except Exception as exc:
                    self._fault = f'{topic}: {exc}'
            if ros_type in ('sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage'):
                try:
                    frame = _image_frame_id(raw)
                    live['observed_frame_id'] = frame
                    expected = self._streams[topic].get('expected_frame_id') or live.get('first_frame_id')
                    if frame:
                        live.setdefault('first_frame_id', frame)
                    if expected and frame != expected:
                        raise ValueError(f'expected frame_id {expected!r}, got {frame!r}')
                    live['identity_error'] = ''
                    if observed is not None:
                        observed.setdefault('observed_frame_id', frame)
                except Exception as exc:
                    live['identity_error'] = str(exc)
                    if observed is not None:
                        observed['identity_error'] = str(exc)

    def _start(self, args):
        streams = resolve_streams(args, self._cfg.get('camera_map', {}),
                                  self._cfg.get('expected_frame_ids', {}))
        with self._lock:
            if self._node is not None and self._streams == streams:
                return self._info()
            if self._episode:
                raise ValueError('finish the active recording before changing inputs')
        node = open_node(streams, self._on_raw, self._on_discovery)
        with self._lock:
            old = self._node
            try:
                # Callbacks may start as soon as the executor sees the node.
                self._executor.add_node(node)
            except BaseException:
                node.destroy_node()
                raise
            self._node, self._streams = node, streams
            self._live = {t: {'received': 0, 'last_recv_ns': None} for t in streams}
            self._discovery = {t: {'subscription_status': 'waiting', 'ros_type': None} for t in streams}
        self._dispose(old)
        return self._info()

    def _dispose(self, node):
        if node is not None:
            try:
                self._executor.remove_node(node)
            finally:
                node.destroy_node()

    def _record(self, task):
        with self._lock:
            if self._node is None:
                raise ValueError('start the recorder card first')
            if self._episode is not None:
                raise ValueError('a recording is already active; save or discard it first')
            streams = [dict(stream, receipt_clock='recorder_callback_unix_ns')
                       for stream in self._streams.values()]
            self._opening = True
        try:
            episode = Episode(self._cfg.get('data_dir', DEFAULT_DATA_DIR), task, streams)
            try:
                with self._lock:
                    self._observed = {s['topic']: {} for s in streams}
                    self._episode_types = {}
                    for topic, fields in self._discovery.items():
                        self._bind_discovered(episode, topic, fields)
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
                warnings = list(stats.get('warnings', []))
                for topic, metadata in self._observed.items():
                    for key in ('identity_error', 'discovery_warning'):
                        if metadata.get(key):
                            warnings.append(f'{topic}: {metadata[key]}')
                if warnings:
                    result['warnings'] = warnings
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
            self._streams, self._live, self._discovery = {}, {}, {}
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
