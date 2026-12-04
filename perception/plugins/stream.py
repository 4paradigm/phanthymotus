"""stream — 把机器人看到和听到的送出画布。

画布能看到机器人的相机和麦克风，但只有**打开画布的那个人**能看到。投大屏、访客
手机、公司里的副屏、异地同事，全都没有出口。这件事此前只有 `noetix/bumi` 一台
做过（`live_stream`），另外几台机器人有相机有麦克风却播不出去——不是因为做不到，
而是因为当初"谁的机器人，卡就写进谁的目录"。

它属于感知层、且是通用能力：只认两类平台标准流（`image/jpeg` + `audio/pcm-16k`），
不关心机器人长什么样、相机装在哪。判据和 `tts` 一样——输入输出都是标准流，与本体
无关。

三个出口，差别只在 ffmpeg 的最后一小段：

* ``rtmp`` —— 推到直播平台（B站 / 虎牙 / 小红书 / YouTube）
* ``tcp`` —— MPEG-TS over TCP，本机监听，局域网里 `tcp://host:port` 直接拉
* ``file`` —— 存成带声音的 MP4（和 `vision_capture` 的区别：这个是"边播边存"的
  一路连续输出，那个是"录一段"）

不做的：双向语音、剪辑、同时推多路、保证弱网画质。

音画同步的做法抄的是 Bumi 那张卡的实测结论，不是我自己想的：视频走 ffmpeg 的
stdin、音频走一个 `pass_fds` 传进去的 fd，并且必须 `-probesize 32 -analyzeduration 0`
——否则 ffmpeg 会轮流探测两路管道，另一路填满、喂数据的线程直接卡死。
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

PREFIX = 'stream'
CARD = 'stream'

IMAGE_FORMAT = 'image/jpeg'
AUDIO_FORMAT = 'audio/pcm-16k'
IMAGE_TYPE = 'sensor_msgs/msg/CompressedImage'
AUDIO_TYPE = 'audio_msgs/msg/AudioChunk'
AUDIO_FORMATS = frozenset((AUDIO_FORMAT, 'pcm_16k_16bit_mono'))

SAMPLE_RATE = 16000
DEFAULT_FPS = 15
DEFAULT_BITRATE_KBPS = 2500
DEFAULT_STALL_TIMEOUT_S = 10.0
# Boot ordering: the driver's publisher usually appears after perception starts.
DISCOVERY_TIMEOUT_S = 10.0
# File recordings live under one configured root, never wherever a caller points.
DEFAULT_OUTPUT_DIR = '/models/stream'
FIRST_FRAME_TIMEOUT_S = 5.0
STARTUP_CHECK_S = 3.0
TARGETS = ('rtmp', 'tcp', 'file')
FILE_SUFFIXES = ('.mp4', '.mkv', '.mov')

# 0.5 s of PCM; older audio is dropped rather than growing without bound.
_MAX_AUDIO_BACKLOG = SAMPLE_RATE // 2   # samples; 0.5 s of S16LE mono
# A frame older than this is not "the current picture" any more.
_MAX_FRAME_AGE_S = 3.0

CONFIG_PARAMS = ('target', 'destination', 'fps', 'bitrate_kbps',
                 'stall_timeout_s', 'destinations', 'accounts')   # output_dir is deployment-only; max_duration_s: not implemented


# ── 纯逻辑（没有 ROS 也能测） ────────────────────────────────────────────────

def pcm_bytes_per_tick(fps, carry):
    """Whole 16-bit samples for this tick, carrying the fraction forward.

    `int(32000 / fps)` alone drifts: at 15 fps it writes 31,995 bytes per second
    instead of 32,000, so a long stream slowly starves its own audio clock.
    """
    exact = carry + (SAMPLE_RATE * 2.0) / float(fps)
    whole = int(exact)
    whole -= whole % 2                      # never split a 16-bit sample
    return whole, exact - whole

def looks_like_address(value):
    """A URL or an absolute path; anything else is a saved name."""
    text = str(value or '')
    return '://' in text or text.startswith('/')

def validate_destinations(table):
    """Every saved target must be usable before it is stored.

    A name that points at a malformed address would only fail at go_live, with
    the operator looking in the wrong place.
    """
    if not isinstance(table, dict):
        raise ValueError('destinations 应该是一个对象：{名字: {kind, url}}')
    for name, entry in table.items():
        if not str(name).strip():
            raise ValueError('destinations 里有空名字')
        if isinstance(entry, str):                 # {name: url}
            validate_destination('rtmp', entry)
            continue
        if not isinstance(entry, dict):
            raise ValueError(f'目标 {name!r} 应该是 {{kind, url}}')
        kind = str(entry.get('kind') or 'rtmp')
        if kind not in TARGETS:
            raise ValueError(f'目标 {name!r} 的 kind={kind!r} 不可用；可用：{list(TARGETS)}')
        validate_destination(kind, str(entry.get('url') or ''))

def pick_inputs(graph, topics):
    """Which declared topic is the camera and which is the microphone.

    Exact type match: a foreign `other_msgs/msg/CompressedImage` is not the type
    the subscription is created with, so DDS would deliver nothing and the stream
    would silently have no input.
    """
    image_topic = audio_topic = ''
    for topic in topics:
        kinds = graph.get(topic) or []
        if not image_topic and IMAGE_TYPE in kinds:
            image_topic = topic
        elif not audio_topic and AUDIO_TYPE in kinds:
            audio_topic = topic
    return image_topic, audio_topic

def validate_destination(target: str, value: str) -> str:
    """Reject a destination that cannot work before ffmpeg is ever started."""
    value = str(value or '').strip()
    if not value:
        raise ValueError('请先填写推流目标')
    if target == 'rtmp':
        parts = urlsplit(value)
        if parts.scheme not in ('rtmp', 'rtmps') or not parts.hostname or len(parts.path) < 2:
            raise ValueError('推流地址应为 rtmp:// 或 rtmps:// 开头，并带上推流码')
        return value
    if target == 'tcp':
        # MPEG-TS over TCP, because this image's ffmpeg is 4.4 and its rtsp
        # *muxer* has no listen mode at all (`-h muxer=rtsp` lists no rtsp_flags),
        # so "this machine serves rtsp" cannot be done with the binary we ship.
        # A client opens `tcp://<host>:<port>`; nothing else has to run.
        parts = urlsplit(value)
        if parts.scheme != 'tcp' or not parts.hostname or not parts.port:
            raise ValueError('局域网地址应为 tcp://host:port，例如 tcp://0.0.0.0:8600')
        if parts.query:
            # ?listen=1 is appended for the listener; a query already in the
            # address would produce '?listen=0?listen=1', which enables nothing.
            raise ValueError('局域网地址不要带查询参数，监听开关由本卡控制')
        return value
    if target == 'file':
        if not os.path.isabs(value):
            raise ValueError('保存路径必须是绝对路径')
        if not value.lower().endswith(FILE_SUFFIXES):
            raise ValueError(f'保存路径的后缀应为 {" / ".join(FILE_SUFFIXES)}')
        return value
    raise ValueError(f'未知的推流目标 {target!r}；可用：{list(TARGETS)}')


def build_command(target: str, destination: str, *, fps: int,
                  bitrate_kbps: int, audio_fd: int) -> list:
    """The ffmpeg command line; the only part that differs between outlets."""
    command = [
        'ffmpeg', '-hide_banner', '-nostdin', '-y', '-loglevel', 'error',
        # Probe neither input: ffmpeg otherwise reads seconds from each pipe in
        # turn, the other pipe fills up, and the pacing thread blocks. Both
        # formats are given explicitly, so there is nothing to probe.
        '-probesize', '32', '-analyzeduration', '0',
        '-thread_queue_size', '64',
        '-f', 'mjpeg', '-framerate', str(fps), '-i', 'pipe:0',
        '-probesize', '32', '-analyzeduration', '0',
        '-thread_queue_size', '64',
        '-f', 's16le', '-ar', str(SAMPLE_RATE), '-ac', '1', '-i', f'pipe:{audio_fd}',
        '-map', '0:v', '-map', '1:a',
        '-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'zerolatency',
        '-pix_fmt', 'yuv420p', '-b:v', f'{bitrate_kbps}k',
        '-maxrate', f'{bitrate_kbps}k', '-bufsize', f'{bitrate_kbps * 2}k',
        '-g', str(max(1, fps * 2)),
        '-c:a', 'aac', '-ar', '44100', '-b:a', '96k',
    ]
    if target == 'rtmp':
        command += ['-f', 'flv', destination]
    elif target == 'tcp':
        # Listen, so a plain VLC/monitor can pull without any server of ours.
        command += ['-f', 'mpegts', f'{destination}?listen=1']
    elif target == 'file':
        # The muxer has to match the suffix; forcing mp4 wrote an mp4 under
        # .mkv/.mov names, which the operator then found unplayable.
        lower = destination.lower()
        if lower.endswith('.mov'):
            muxer = 'mov'
        elif lower.endswith('.mkv'):
            muxer = 'matroska'
        else:
            muxer = 'mp4'
        command += ['-movflags', '+faststart', '-f', muxer, destination]
    else:                                        # pragma: no cover - validated earlier
        raise ValueError(f'unknown target {target!r}')
    return command


def clamp_int(raw, low: int, high: int, default: int) -> int:
    # bool is an int subclass; True here would silently mean one fps.
    if isinstance(raw, bool):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def clamp_float(raw, low: float, high: float, default: float) -> float:
    if isinstance(raw, bool):
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if value != value or value in (float('inf'), float('-inf')):   # NaN / inf
        return default
    return max(low, min(high, value))


def redact(destination: str) -> str:
    """Anything after the last path segment is a stream key: never log it."""
    if not destination:
        return ''
    parts = urlsplit(destination)
    if parts.scheme and parts.hostname:
        return f'{parts.scheme}://{parts.hostname}{parts.path.rsplit("/", 1)[0]}/***'
    return '***'


# ── MCP 声明 ────────────────────────────────────────────────────────────────

ACTIONS = ['start', 'stop', 'go_live', 'end_live', 'info', 'config']

TOOLS = [{
    'name': CARD,
    'type': 'actuator',
    'multiInstance': False,
    'description': ('直播 — 把连到本卡的摄像头画面和麦克风声音送出去：推到直播平台、'
                    '自己开一路局域网拉流、或存成带声音的视频。'
                    '接法：相机 → 本卡、麦克风 → 本卡，然后开播。'),
    'inputSchema': {
        'type': 'object',
        'required': ['action'],
        'properties': {
            'action': {'type': 'string', 'enum': ACTIONS},
            'input_topic': {'type': 'string'},
            'input_topics': {'type': 'array', 'items': {'type': 'string'}},
            'target': {'type': 'string', 'enum': list(TARGETS)},
            'destination': {'type': 'string',
                            'description': '保存的目标名字，或直接填完整地址'},
            'account': {'type': 'string',
                        'description': '同 destination，旧写法'},
            'fps': {'type': 'integer', 'minimum': 1, 'maximum': 30},
            'bitrate_kbps': {'type': 'integer', 'minimum': 200, 'maximum': 20000},
        },
        'x-action-params': {
            'start': {'params': ['input_topics'], 'description': '接上画布连进来的画面和声音，但不开播。'},
            'go_live': {'params': ['destination', 'account'],
                       'description': '开始直播。可填「播到哪里（可保存多个）」里的名字；'
                                      '留空则用卡片设置里的地址。'},
            'end_live': {'params': [], 'description': '结束直播。'},
            'info': {'params': [], 'description': '查看直播状态、已播时长、两路输入是否在更新。'},
            'stop': {'params': [], 'description': '结束直播并断开输入。'},
            'config': {'params': ['target', 'destination', 'fps', 'bitrate_kbps'],
                       'description': '修改推流目标与质量（由卡片设置页调用）。'},
        },
    },
    'configSchema': {
        'type': 'object', 'additionalProperties': False,
        'properties': {
            'target': {'type': 'string', 'enum': list(TARGETS), 'default': 'rtmp',
                       'title': '播到哪里',
                       'description': 'rtmp = 直播平台；tcp = 自己开一路，局域网里用播放器拉 tcp://host:port；'
                                      'file = 存成带声音的视频'},
            'destination': {'type': 'string', 'format': 'password', 'x-sensitive': True,
                            'scope': 'shared', 'default': '', 'title': '地址',
                            'description': 'rtmp 填完整地址（含推流码），tcp 填 tcp://host:port，file 填绝对路径。'
                                           '这一项是敏感设置，导出方案时会被清空。'},
            'destinations': {'type': 'object', 'x-sensitive': True, 'scope': 'shared',
                             'title': '播到哪里（可保存多个）',
                             'additionalProperties': {
                                 'type': 'object',
                                 'properties': {'kind': {'type': 'string', 'enum': list(TARGETS)},
                                                'url': {'type': 'string'}},
                                 'required': ['kind', 'url']},
                             'description': '名字 → {kind, url}。kind 是 rtmp/tcp/file，'
                                            'url 是该类型的完整地址。开播时只报名字，推流码不进对话；'
                                            '导出方案时整项清空。'},            'accounts': {'type': 'object', 'x-sensitive': True, 'scope': 'shared',
                    'additionalProperties': {'type': 'string'}, 'title': '推送账号',
                    'description': '命名好的目的地址：键是账号名（如 company），值是完整推流地址。'
                                   'agent 只说账号名，推流码不进对话；导出方案时整项清空。'},
            'fps': {'type': 'integer', 'minimum': 1, 'maximum': 30, 'default': DEFAULT_FPS,
                    'title': '帧率', 'advanced': True},
            'bitrate_kbps': {'type': 'integer', 'minimum': 200, 'maximum': 20000,
                             'default': DEFAULT_BITRATE_KBPS, 'title': '码率（kbps）',
                             'advanced': True},
        },
    },
    'topic_in': [{'format': IMAGE_FORMAT, 'desc': '摄像头画面'},
                 {'format': AUDIO_FORMAT, 'desc': '麦克风声音'}],
}]


class _Inputs:
    """The two subscriptions and the topics the ROS graph resolved them to."""

    def __init__(self, node, image_topic, audio_topic):
        self.node = node
        self.image_topic = image_topic
        self.audio_topic = audio_topic


class StreamPlugin:
    PREFIX = PREFIX

    def __init__(self, plugin_cfg, executor):
        cfg = dict(plugin_cfg or {})
        self._cfg = {k: cfg[k] for k in CONFIG_PARAMS if k in cfg}
        # Deployment-controlled, deliberately not reachable through MCP config:
        # a caller that could widen this root could then have ffmpeg overwrite
        # any file the service can write.
        self._output_dir = str(cfg.get('output_dir') or DEFAULT_OUTPUT_DIR)
        self._executor = executor
        self._lock = threading.RLock()
        # One launch at a time: two overlapping go_live calls would both pass the
        # `_stream is None` check, both spawn ffmpeg, and the second would
        # overwrite the first — which then keeps consuming the camera for ever.
        self._lifecycle_lock = threading.Lock()
        # Bumped by every stop, so a start that was still discovering the graph
        # can tell it has been superseded instead of installing its node.
        self._generation = 0
        self._hint = ''      # one-shot note for the next go_live result
        self._stalled_writes = 0
        self._inputs = None
        self._stream = None
        self._jpeg = None
        self._jpeg_at = 0.0
        self._pcm = bytearray()
        self._pcm_lock = threading.Lock()
        self._pcm_at = 0.0
        self._frames = 0
        self._started_at = 0.0
        self._last_error = ''

    # ── 参数 ────────────────────────────────────────────────────────────────

    def _fps(self):
        return clamp_int(self._cfg.get('fps'), 1, 30, DEFAULT_FPS)

    def _bitrate(self):
        return clamp_int(self._cfg.get('bitrate_kbps'), 200, 20000, DEFAULT_BITRATE_KBPS)

    def _target(self):
        return str(self._cfg.get('target') or 'rtmp')

    def _destination(self):
        return str(self._cfg.get('destination') or '')

    def get_tools(self):
        from copy import deepcopy
        # Never seed the schema with the configured address: tools/list is
        # readable by any MCP caller, and the address carries the stream key.
        return deepcopy(TOOLS)

    # ── 输入 ────────────────────────────────────────────────────────────────

    def _topics_from(self, args):
        topics = args.get('input_topics')
        if isinstance(topics, list):
            return [t for t in dict.fromkeys(topics) if isinstance(t, str) and t]
        one = args.get('input_topic')
        return [one] if isinstance(one, str) and one else []

    def _build_inputs(self, topics):
        """One node, two subscriptions, topics chosen by exact message type.

        The canvas hands over the connections it resolved; which one is the
        camera and which is the microphone is decided from the ROS graph rather
        than from the order they arrived in.

        The graph is polled for a bounded time: at boot the driver's publisher
        often appears after perception, and a single lookup would leave this card
        bound to nothing for the life of the process.
        """
        from audio_msgs.msg import AudioChunk
        from rclpy.node import Node
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                               ReliabilityPolicy)
        from sensor_msgs.msg import CompressedImage

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1,
                         durability=DurabilityPolicy.VOLATILE)
        node = Node('perception_stream')
        image_topic, audio_topic = self._resolve_inputs(node, topics)
        if image_topic:
            node.create_subscription(CompressedImage, image_topic,
                                     lambda msg: self._on_jpeg(bytes(msg.data)), qos)
        if audio_topic:
            node.create_subscription(AudioChunk, audio_topic,
                                     lambda msg: self._on_pcm(bytes(msg.data),
                                                              getattr(msg, 'format', '')), qos)
        return _Inputs(node, image_topic, audio_topic)

    def _resolve_inputs(self, node, topics, timeout=None):
        """Poll the graph until both inputs are known, or the deadline passes."""
        if timeout is None:
            timeout = DISCOVERY_TIMEOUT_S
        deadline = time.monotonic() + timeout
        while True:
            image_topic, audio_topic = pick_inputs(
                dict(node.get_topic_names_and_types()), topics)
            if (image_topic and audio_topic) or time.monotonic() > deadline:
                return image_topic, audio_topic
            time.sleep(0.25)

    def _on_jpeg(self, data):
        if data:
            self._jpeg, self._jpeg_at = data, time.monotonic()

    def _on_pcm(self, data, fmt):
        if fmt not in AUDIO_FORMATS or not data or len(data) % 2:
            return
        with self._pcm_lock:
            self._pcm += data
            if len(self._pcm) > _MAX_AUDIO_BACKLOG * 2:
                del self._pcm[:len(self._pcm) - _MAX_AUDIO_BACKLOG * 2]
            self._pcm_at = time.monotonic()

    def _take_pcm(self, nbytes):
        with self._pcm_lock:
            chunk = bytes(self._pcm[:nbytes])
            del self._pcm[:nbytes]
        return chunk + bytes(nbytes - len(chunk))      # 迟到就补静音

    def _destroy_inputs_locked(self):
        inputs, self._inputs = self._inputs, None
        if inputs is not None:
            try:
                self._executor.remove_node(inputs.node)
            finally:
                inputs.node.destroy_node()
        self._jpeg, self._jpeg_at = None, 0.0
        with self._pcm_lock:
            self._pcm.clear()
            self._pcm_at = 0.0

    # ── 生命周期 ────────────────────────────────────────────────────────────

    def _stop_locked(self):
        self._generation += 1
        stream, self._stream = self._stream, None
        if stream is not None:
            stream['cancel'].set()
            self._stop_proc(stream['proc'], stream.get('close', ()))
            try:
                stream['log'].close()
            except Exception:
                pass
        return stream

    @staticmethod
    def _stop_proc(proc, fds=()):
        """Finish one ffmpeg process: close both inputs, then wait for it.

        Closing the pipes is what lets ffmpeg write the mp4 trailer — SIGTERM
        before that leaves a file ffprobe refuses with "moov atom not found"
        (measured on Q5: 2.8 MB, unplayable). Only kill it if it will not go.
        """
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=8)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _stop(self):
        # Bump first, then take the launch lock: a go_live that is still waiting
        # for its first frame must see that it has been stopped and tear its own
        # ffmpeg down, instead of installing a stream after this returns idle.
        with self._lock:
            self._generation += 1
        held = self._lifecycle_lock.acquire(timeout=15)
        try:
            with self._lock:
                self._stop_locked()
                self._destroy_inputs_locked()
        finally:
            if held:
                self._lifecycle_lock.release()
        return {'state': 'idle'}

    def start(self, args):
        return self._start(args)

    def shutdown(self):
        # The service calls this on SIGTERM. Without it ffmpeg is left to the
        # container teardown, and a file recording loses its moov atom.
        with self._lock:
            self._stop_locked()
            self._destroy_inputs_locked()

    def stop(self):
        self._stop()

    def _start(self, args):
        topics = self._topics_from(args or {})
        if not topics:
            raise ValueError('没有接入画面：请把相机和麦克风连到直播卡片')
        # Serialized with stop and go_live: building the inputs polls the graph for
        # up to DISCOVERY_TIMEOUT_S, and a stop landing inside that window used to
        # be undone by this call installing its node afterwards — the card kept
        # consuming the camera after the caller had explicitly stopped it.
        if not self._lifecycle_lock.acquire(blocking=False):
            return {'state': 'starting', 'message': '上一次操作还在进行中，请稍候'}
        try:
            with self._lock:
                self._stop_locked()
                self._destroy_inputs_locked()
                generation = self._generation
            inputs = self._build_inputs(topics)
            with self._lock:
                if generation != self._generation:
                    stale = True
                else:
                    stale = False
                    self._executor.add_node(inputs.node)
                    self._inputs = inputs
            if stale:
                inputs.node.destroy_node()
                return {'state': 'superseded', 'message': '启动已被后续的 stop 取消'}
        finally:
            self._lifecycle_lock.release()
        missing = [name for name, topic in (('摄像头', inputs.image_topic),
                                            ('麦克风', inputs.audio_topic)) if not topic]
        result = {'state': 'ready', 'topic_in': self._topic_in()}
        if missing:
            result['warning'] = f'没有找到{"和".join(missing)}输入；画布上把它们连到本卡'
        return result

    def _file_root(self):
        return os.path.realpath(self._output_dir)

    def _topic_in(self):
        inputs = self._inputs
        entries = []
        for topic, fmt in ((inputs.image_topic if inputs else '', IMAGE_FORMAT),
                           (inputs.audio_topic if inputs else '', AUDIO_FORMAT)):
            if topic:
                entries.append({'topic': topic, 'format': fmt})
        return entries

    # ── 直播 ────────────────────────────────────────────────────────────────

    def _destinations(self):
        """The saved table: name -> {kind, url}. `accounts` is the old shape."""
        table = self._cfg.get('destinations')
        if isinstance(table, dict) and table:
            return table
        legacy = self._cfg.get('accounts')
        if isinstance(legacy, dict):
            # Old shape: name -> url, all rtmp. Kept so an existing canvas keeps
            # working instead of silently losing its destination.
            return {name: {'kind': 'rtmp', 'url': url}
                    for name, url in legacy.items() if isinstance(url, str)}
        return {}

    def _resolve_named(self, name):
        """(target, url) for a saved name, or an error that never echoes the url."""
        table = self._destinations()
        entry = table.get(name)
        if isinstance(entry, str):          # tolerate {name: url}
            entry = {'kind': 'rtmp', 'url': entry}
        if not isinstance(entry, dict):
            known = ', '.join(sorted(table))
            return None, {'state': 'error',
                          'error': f'没有名为 {name!r} 的目标'
                                   + (f'；已配置：{known}' if known else '；请先在设置里添加')}
        kind = str(entry.get('kind') or 'rtmp')
        url = entry.get('url')
        if kind not in TARGETS or not isinstance(url, str) or not url:
            return None, {'state': 'error',
                          'error': f'目标 {name!r} 的 kind/url 不完整'}
        try:
            return (kind, validate_destination(kind, url)), None
        except ValueError as exc:
            return None, {'state': 'error', 'error': f'目标 {name!r}：{exc}'}

    def _apply_live_args(self, args):
        """One-call go_live: a saved name, or `target`+`destination`, or nothing.

        A saved name lets an agent say "push to the company account" without the
        stream key ever entering the conversation or its history — which
        `x-sensitive` cannot protect.
        """
        name = str(args.get('account') or '').strip()
        # `destination` is also accepted as a name; a URL or an absolute path is
        # never a key, so the two cases cannot be confused.
        literal = args.get('destination')
        if not name and isinstance(literal, str) and literal.strip() \
                and not looks_like_address(literal):
            # Not a URL and not an absolute path, so it can only be a name.
            name, literal = literal.strip(), None
        if name:
            resolved, error = self._resolve_named(name)
            if error:
                return error
            kind, url = resolved
            refused = self._refuse_while_live({'target': kind, 'destination': url})
            if refused:
                return refused
            with self._lock:
                self._cfg['target'] = kind
                self._cfg['destination'] = url
            return None
        target = args.get('target')
        destination = literal
        if target is None and destination is None:
            return None
        if target is not None:
            target = str(target)
            if target not in TARGETS:
                return {'state': 'error',
                        'error': f'未知的推流目标 {target!r}；可用：{list(TARGETS)}'}
            if destination is None:
                # The canvas replays the whole card config on every call and
                # never sends the sensitive destination back, so "target without
                # a destination" is the normal shape of a canvas call — it is not
                # a request to change outlet. Ignore the target and keep the
                # stored outlet, but say so: a real outlet switch has to carry the
                # address that goes with it.
                self._hint = (f'未提供 destination，{target!r} 未生效；'
                              f'仍使用已存的 {self._target()!r}')
                target = self._target()
        else:
            target = self._target()
        if destination is not None:
            try:
                destination = validate_destination(target, str(destination))
            except ValueError as exc:
                return {'state': 'error', 'error': str(exc)}
            refused = self._refuse_while_live({'target': target,
                                               'destination': destination})
            if refused:
                return refused
            with self._lock:
                self._cfg['target'] = target
                self._cfg['destination'] = destination
        return None

    def _refuse_while_live(self, changes):
        """An outlet cannot change under a live encoder — say so instead of lying.

        ffmpeg's command line was built when the stream started, so storing a new
        destination would make `info` report a redirect that never happened, and
        for an RTMP key that is the wrong kind of surprise.
        """
        with self._lock:
            stream = self._stream
        if stream is None or stream['proc'].poll() is not None:
            return None
        differ = [key for key, value in changes.items()
                  if value is not None and str(self._cfg.get(key)) != str(value)]
        if not differ:
            return None
        return {'state': 'error',
                'error': '直播进行中，{} 不会生效；先 end_live 再改'.format('、'.join(differ))}

    def _go_live(self, args=None):
        # The lock is taken BEFORE the arguments are applied: _apply_live_args
        # writes _cfg['destination'], and a concurrent call that managed to slip
        # in there would have this launch stream to *its* address — for RTMP a
        # different stream key than the caller asked for.
        if not self._lifecycle_lock.acquire(blocking=False):
            return {'state': 'starting', 'message': '上一次开播还在准备中，请稍候'}
        try:
            error = self._apply_live_args(args or {})
            if error is not None:
                return error
            return self._go_live_body()
        finally:
            self._lifecycle_lock.release()

    def _go_live_body(self):
        with self._lock:
            # Captured before the first-frame wait: a stop landing inside that
            # wait bumps the counter, and this launch must not install itself.
            generation = self._generation
        with self._lock:
            if self._stream is not None and self._stream['proc'].poll() is None:
                return self._info()
            destination = self._destination()
            target = self._target()
            inputs = self._inputs
            if inputs is None or not inputs.image_topic:
                return {'state': 'error',
                        'error': '还没有接入画面：先启动本卡（start）再开播'}
            if not inputs.audio_topic:
                # Silent video is not what this card promises: without a
                # microphone the stream would publish padded zeroes and still
                # call itself live.
                return {'state': 'error',
                        'error': '还没有接入麦克风：先启动本卡（start）再开播'}
        try:
            destination = validate_destination(target, destination)
        except ValueError as exc:
            return {'state': 'error', 'error': str(exc)}

        if target == 'file':
            root = self._file_root()
            try:
                inside = os.path.commonpath([root, os.path.realpath(destination)]) == root
            except ValueError:
                inside = False
            if not inside or os.path.islink(destination):
                # The destination arrives from a tool call. Without this, any
                # caller could have ffmpeg overwrite any file the service can
                # write, or follow a symlink out of the recordings directory.
                return {'state': 'error',
                        'error': f'保存路径必须位于 {root} 之内（且不能是符号链接）'}
            parent = os.path.dirname(destination)
            if parent:
                try:
                    os.makedirs(parent, exist_ok=True)
                except OSError as exc:
                    return {'state': 'error', 'error': f'无法创建目录：{exc}'}

        deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
        while time.monotonic() - self._jpeg_at > _MAX_FRAME_AGE_S:
            if time.monotonic() > deadline:
                return {'state': 'error', 'error': '摄像头还没有画面，无法开播'}
            time.sleep(0.05)

        audio_r, audio_w = os.pipe()
        log_file = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(
                build_command(target, destination, fps=self._fps(),
                              bitrate_kbps=self._bitrate(), audio_fd=audio_r),
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_file,
                pass_fds=(audio_r,), bufsize=0)
        except OSError as exc:
            os.close(audio_w)
            log_file.close()
            return {'state': 'error', 'error': f'无法启动编码器：{exc}'}
        finally:
            os.close(audio_r)
        os.set_blocking(proc.stdin.fileno(), False)
        os.set_blocking(audio_w, False)

        stream = {'proc': proc, 'cancel': threading.Event(), 'log': log_file,
                  'destination': destination, 'target': target,
                  'close': (audio_w,)}
        with self._lock:
            if self._generation != generation:
                # A stop landed while this launch was waiting for its first
                # frame: honour it instead of installing a stream nobody asked
                # for any more.
                self._stop_proc(proc, (audio_w,))
                log_file.close()
                return {'state': 'superseded', 'message': '启动已被停播取消'}
            self._stream = stream
            self._frames, self._started_at = 0, time.monotonic()
            self._last_error = ''      # a new stream must not inherit an old failure
        thread = threading.Thread(target=self._pump, args=(stream, audio_w),
                                  daemon=True, name='perception-stream')
        stream['thread'] = thread
        thread.start()

        # Give a wrong address or a rejected key a chance to fail now rather than
        # reporting "live" and never sending a byte.
        time.sleep(STARTUP_CHECK_S)
        if proc.poll() not in (None, 0):
            self._last_error = self._read_log(log_file, destination)
            with self._lock:
                self._stop_locked()
            return {'state': 'error', 'error': f'开播失败：{self._last_error}'}
        return self._info()

    @staticmethod
    def _read_log(log_file, destination=''):
        """The last ffmpeg line, with the destination's key taken back out.

        ffmpeg prints its output URL in diagnostics, so returning stderr
        verbatim would leak the very stream key the rest of the card redacts.
        """
        try:
            log_file.seek(0)
            text = log_file.read().decode('utf-8', 'replace').strip()
        except Exception:
            return ''
        line = text.splitlines()[-1] if text else ''
        if destination:
            line = line.replace(destination, redact(destination))
        return line[:300]

    def _pump(self, stream, audio_w):
        """One clock feeds both pipes: fixed cadence, silence padded, frames repeated."""
        proc = stream['proc']
        cancel = stream['cancel']
        tick = 1.0 / self._fps()
        pcm_carry = 0.0
        stall_timeout = clamp_float(self._cfg.get('stall_timeout_s'), 1.0, 600.0,
                                    DEFAULT_STALL_TIMEOUT_S)
        # One threshold, not two. Skipping only the video between the stale limit
        # and the stall timeout left up to seven seconds of audio with no matching
        # pictures, and still counted those ticks as frames.
        stall_timeout = min(stall_timeout, _MAX_FRAME_AGE_S)
        failed = False
        last_write_at = time.monotonic()
        try:
            while not cancel.is_set() and proc.poll() is None:
                started = time.monotonic()
                if started - self._jpeg_at > stall_timeout:
                    self._last_error = '摄像头超过 {} 秒没有新画面，已停止直播'.format(
                        int(round(stall_timeout)))
                    break
                if not self._write(proc.stdin, self._jpeg):
                    failed, self._last_error = True, '写视频给编码器失败'
                    break
                pcm_per_tick, pcm_carry = pcm_bytes_per_tick(self._fps(), pcm_carry)
                pcm = self._take_pcm(pcm_per_tick)
                if not self._write_fd(audio_w, pcm):
                    failed, self._last_error = True, '写音频给编码器失败'
                    break
                last_write_at = time.monotonic()
                self._frames += 1
                remaining = tick - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
        finally:
            # An encoder that stops without `end_live` must say so; otherwise
            # `info` shows neither live nor a reason. Exit code 0 counts too — a
            # TCP client that goes away ends ffmpeg cleanly, and the stream is
            # over just the same. Only a cancellation requested by the stop path
            # is a normal ending. Read the log before the stop path closes it.
            if failed or not cancel.is_set():
                detail = self._read_log(stream['log'], stream.get('destination', ''))
                if detail:
                    self._last_error = f'{self._last_error}：{detail}' if self._last_error else detail
                elif not self._last_error:
                    self._last_error = '编码器已退出，直播结束'
            stream['ended_at'] = last_write_at
            # Leaving the loop is not enough: ffmpeg stays blocked on pipes that
            # are still open, and `info` keeps answering `live` because the
            # process never exits. Every way out of this thread has to finish the
            # stream the same way `end_live` does.
            with self._lock:
                if self._stream is stream:
                    self._stop_locked()

    def _write(self, handle, data, budget=0.5):
        """Write the whole frame or fail the stream — never leave half of one.

        A pipe only guarantees atomicity up to PIPE_BUF, and a JPEG is far
        larger, so a nonblocking write can accept a prefix. Dropping the rest
        would corrupt the MJPEG byte stream while the frame counter still moved;
        instead the remainder is retried for a bounded time, and if it cannot be
        finished the stream is torn down rather than poisoned.
        """
        if not data:
            return True
        view = memoryview(data)
        sent = 0
        deadline = time.monotonic() + budget
        while sent < len(data):
            try:
                wrote = handle.write(view[sent:]) or 0
            except BlockingIOError:
                wrote = 0
            except (BrokenPipeError, ValueError, OSError):
                return False
            if wrote:
                sent += wrote
                continue
            # A zero-length write makes no progress and raises nothing; without
            # this branch the loop spins forever instead of honouring the
            # deadline.
            if time.monotonic() > deadline:
                # The encoder is alive but not reading — a listening tcp outlet
                # only reads once a client connects. Dropping this frame is the
                # right answer; tearing the stream down is not.
                self._stalled_writes += 1
                return True
            time.sleep(0.002)
        return True

    def _write_fd(self, fd, data, budget=0.5):
        if not data:
            return True
        view = memoryview(data)
        sent = 0
        deadline = time.monotonic() + budget
        while sent < len(data):
            try:
                wrote = os.write(fd, view[sent:])
            except BlockingIOError:
                wrote = 0
            except OSError:
                return False
            if wrote:
                sent += wrote
                continue
            if time.monotonic() > deadline:
                self._stalled_writes += 1       # backpressure, not a failure
                return True
            time.sleep(0.002)
        return True

    def _end_live(self):
        # Read the counters BEFORE stopping: the stream's lifetime belongs to
        # the run that is ending, and stopping used to zero it — the card then
        # answered with duration_s=672738 and frames=0 (measured on Q5).
        with self._lock:
            frames, started_at = self._frames, self._started_at
            stream = self._stop_locked()
            self._frames, self._started_at = 0, 0.0
        if stream is None:
            return {'state': 'idle', 'message': '当前没有在直播'}
        duration = round(time.monotonic() - started_at, 1) if started_at else 0.0
        return {'state': 'idle', 'duration_s': duration,
                'frames': frames, 'destination': redact(stream['destination']),
                'error': self._last_error or None}

    # ── 查询 ────────────────────────────────────────────────────────────────

    def _info(self):
        now = time.monotonic()
        with self._lock:
            stream = self._stream
            running = stream is not None and stream['proc'].poll() is None
            frames, started_at = self._frames, self._started_at
        inputs = self._inputs
        info = {
            'state': 'live' if running else ('ready' if inputs else 'idle'),
            'target': self._target(),
            'destination': redact(self._destination()) if self._destination() else '',
            'topic_in': self._topic_in(),
            'fps': self._fps(),
            'bitrate_kbps': self._bitrate(),
            'video_age_s': round(max(0.0, now - self._jpeg_at), 2) if self._jpeg_at else None,
            'audio_age_s': round(max(0.0, now - self._pcm_at), 2) if self._pcm_at else None,
        }
        if running:
            info.update({'duration_s': round(now - started_at, 1), 'frames': frames})
        if self._last_error:
            info['last_error'] = self._last_error
        names = sorted(self._destinations())
        if names:
            info['destinations'] = names
        if self._hint:
            info['warning'] = self._hint
            self._hint = ''
        return info

    # ── MCP ─────────────────────────────────────────────────────────────────

    def dispatch(self, name, args):
        if name != PREFIX:
            return None
        args = args or {}
        action = str(args.get('action') or 'info')
        try:
            if action == 'start':
                return self._start(args)
            if action == 'stop':
                return self._stop()
            if action == 'go_live':
                return self._go_live(args)
            if action == 'end_live':
                return self._end_live()
            if action in ('info', 'status'):
                return self._info()
            if action == 'config':
                return self._config(args)
            raise ValueError(f'未知的 stream 动作：{action}')
        except (ValueError, TypeError) as error:
            return {'state': 'error', 'error': str(error)}

    def _config(self, args):
        refused = self._refuse_while_live({k: args.get(k) for k in
                                              ('target', 'destination', 'fps',
                                               'bitrate_kbps')})
        if refused:
            raise ValueError(refused['error'])
        if args.get('destinations') is not None:
            validate_destinations(args['destinations'])
        if args.get('target') is not None and str(args['target']) not in TARGETS:
            # The schema enum is not a validator: an out-of-enum target used to
            # be stored and then broke every later go_live until repaired by hand.
            raise ValueError(f'未知的推流目标 {args["target"]!r}；可用：{list(TARGETS)}')
        allowed = set(CONFIG_PARAMS) | {'action', 'instance_id', '_trace_id'}
        unknown = [k for k in args if k not in allowed]
        if unknown:
            raise ValueError(f'未知的 stream 设置：{unknown[0]}')
        # Validate BEFORE storing: a rejected address must not linger in memory
        # and surprise the next go_live.
        target = str(args.get('target') or self._target())
        destination = args.get('destination')
        if destination:
            validate_destination(target, str(destination))
        with self._lock:
            for key in CONFIG_PARAMS:
                if key in args and args[key] is not None:
                    self._cfg[key] = args[key]
        return self._info()
