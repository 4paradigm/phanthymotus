"""stream — 把机器人看到和听到的送出画布。

画布能看到机器人的相机和麦克风，但只有**打开画布的那个人**能看到。投大屏、访客
手机、公司里的副屏、异地同事，全都没有出口。这件事此前只有 `noetix/bumi` 一台
做过（`live_stream`），另外几台机器人有相机有麦克风却播不出去——不是因为做不到，
而是因为当初"谁的机器人，卡就写进谁的目录"。

它属于感知层、且是通用能力：只认两类平台标准流（`image/jpeg` + `audio/pcm-16k`），
不关心机器人长什么样、相机装在哪。判据和 `tts` 一样——输入输出都是标准流，与本体
无关。

两种出口，根据推流地址前缀自动识别，差别只在 ffmpeg 的最后一小段：

* ``rtmp`` —— 推到直播平台（B站 / 虎牙 / 斗鱼 / YouTube / Twitch 等支持 RTMP 的平台）
* ``tcp`` —— MPEG-TS over TCP，本机监听，局域网里 `tcp://host:port` 直接拉

不做的：本地存盘、双向语音、剪辑、同时推多路、保证弱网画质。

音画同步的做法抄的是 Bumi 那张卡的实测结论，不是我自己想的：视频走 ffmpeg 的
stdin、音频走一个 `pass_fds` 传进去的 fd，并且必须 `-probesize 32 -analyzeduration 0`
——否则 ffmpeg 会轮流探测两路管道，另一路填满、喂数据的线程直接卡死。
"""

from __future__ import annotations

import os
import select
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit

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
DEFAULT_WRITE_BUDGET_S = 5.0
TCP_WRITE_BUDGET_S = 0.5
# Boot ordering: the driver's publisher usually appears after perception starts.
DISCOVERY_TIMEOUT_S = 10.0
FIRST_FRAME_TIMEOUT_S = 5.0
STARTUP_CHECK_S = 3.0
TARGETS = ('rtmp', 'tcp')

# 0.5 s of PCM; older audio is dropped rather than growing without bound.
_MAX_AUDIO_BACKLOG = SAMPLE_RATE // 2   # samples; 0.5 s of S16LE mono
# A frame older than this is not fresh enough to start a new stream.
_MAX_FRAME_AGE_S = 3.0

CONFIG_PARAMS = ('fps', 'bitrate_kbps', 'stall_timeout_s')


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
    """Reject a stream URL that cannot work before ffmpeg is ever started."""
    value = str(value or '').strip()
    if not value:
        raise ValueError('请先填写推流地址')
    if target == 'rtmp':
        parts = urlsplit(value)
        # Stream keys usually live in the final path segment, except platforms
        # like Bilibili public RTMP where `/live-bvc/?streamname=...&key=...`
        # passes the key in the query string.
        has_path = bool(parts.path.strip('/'))
        has_key = bool(parts.path.rsplit('/', 1)[-1] or parts.query)
        if parts.scheme not in ('rtmp', 'rtmps') or not parts.hostname or not (has_path and has_key):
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
    raise ValueError(f'未知的推流协议 {target!r}；可用：{list(TARGETS)}')


def parse_stream_url(value: str) -> tuple[str, str]:
    """Infer target kind ('rtmp' or 'tcp') from the user-entered URL and validate it."""
    url = str(value or '').strip()
    if not url:
        raise ValueError('请先填写推流地址（rtmp://.../<推流码> 或 tcp://0.0.0.0:8600）')
    scheme = urlsplit(url).scheme.lower()
    if scheme in ('rtmp', 'rtmps'):
        return 'rtmp', validate_destination('rtmp', url)
    if scheme == 'tcp':
        return 'tcp', validate_destination('tcp', url)
    raise ValueError('推流地址仅支持 rtmp://、rtmps://（含推流码）或 tcp://host:port')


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
    """Mask an RTMP stream key — and only that.

    `tcp://host:port` carries no secret, and its port is the one thing a viewer
    has to be told, so it is reported as entered. Masking it too left `info`
    saying `tcp://0.0.0.0/***`, which nobody can pull from.
    """
    parts = urlsplit(destination or '')
    if parts.scheme not in ('rtmp', 'rtmps'):
        return destination or ''
    host = parts.hostname or ''
    if parts.port:                      # userinfo is dropped, not masked
        host = f'{host}:{parts.port}'
    return f'{parts.scheme}://{host}{parts.path.rsplit("/", 1)[0]}/***'


# ── MCP 声明 ────────────────────────────────────────────────────────────────

ACTIONS = ['start', 'stop', 'start_stream', 'stop_stream', 'info']

# `readOnly` per action, because `peer/tools.py` takes the whole perception layer
# as read-only to a `viewer` peer — true of ASR/TTS/OCR, which only compute on
# data, and false here: `start_stream` sends this robot's live camera and
# microphone to an address the caller chooses. Without these flags a viewer —
# the default role for a newly paired peer — could start that with no local LLM
# and no human in the path. Same reason `table_db` declares them.
TOOLS = [{
    'name': CARD,
    'type': 'actuator',
    'multiInstance': False,
    'annotations': {'readOnlyHint': False},
    'description': ('直播推流 — 把连到本卡的摄像头画面和麦克风声音推到直播平台（RTMP/RTMPS）'
                    '或开启局域网 TCP 拉流。接法：相机 → 本卡、麦克风 → 本卡，'
                    '填写推流地址后执行 start_stream 开播，stop_stream 停播。'),
    'inputSchema': {
        'type': 'object',
        'required': ['action'],
        'properties': {
            'action': {'type': 'string', 'enum': ACTIONS},
            'input_topic': {'type': 'string'},
            'input_topics': {'type': 'array', 'items': {'type': 'string'}},
            'url': {
                'type': 'string',
                'format': 'password',
                'x-sensitive': True,
                'description': '完整推流地址：平台 RTMP（如 rtmp://host/live/<推流码>）或局域网拉流（tcp://0.0.0.0:8600）',
            },
            'fps': {
                'type': 'integer',
                'minimum': 1,
                'maximum': 30,
                'default': DEFAULT_FPS,
                'description': f'帧率（1-30，留空默认 {DEFAULT_FPS}）',
            },
            'bitrate_kbps': {
                'type': 'integer',
                'minimum': 200,
                'maximum': 20000,
                'default': DEFAULT_BITRATE_KBPS,
                'description': f'码率 kbps（200-20000，留空默认 {DEFAULT_BITRATE_KBPS}）',
            },
        },
        'x-action-params': {
            'start': {'params': ['input_topics'], 'readOnly': False,
                      'description': '接上画布连进来的画面和声音，但不开播。'},
            'start_stream': {
                'params': ['url', 'fps', 'bitrate_kbps'], 'readOnly': False,
                'description': '开始推流。填写完整推流地址（rtmp://.../<推流码> 或 tcp://0.0.0.0:8600），可选指定帧率与码率。',
            },
            'stop_stream': {'params': [], 'readOnly': False, 'description': '停止推流。'},
            'info': {'params': [], 'readOnly': True,
                     'description': '查看推流状态、已播时长、两路输入是否在更新。'},
            'stop': {'params': [], 'readOnly': False, 'description': '停止推流并断开输入。'},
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
        self._active = None      # (kind, url)
        self._executor = executor
        self._lock = threading.RLock()
        # One launch at a time: two overlapping start_stream calls would both
        # pass the `_stream is None` check, both spawn ffmpeg, and the second
        # would overwrite the first — which then keeps consuming the camera.
        self._lifecycle_lock = threading.Lock()
        # Bumped by every stop, so a start that was still discovering the graph
        # can tell it has been superseded instead of installing its node.
        self._generation = 0
        self._stalled_writes = 0
        self._truncated_writes = 0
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

    def _fps(self, override=None):
        raw = override if override not in (None, '') else self._cfg.get('fps')
        return clamp_int(raw, 1, 30, DEFAULT_FPS)

    def _bitrate(self, override=None):
        raw = override if override not in (None, '') else self._cfg.get('bitrate_kbps')
        return clamp_int(raw, 200, 20000, DEFAULT_BITRATE_KBPS)

    def _target(self):
        with self._lock:
            return self._active[0] if self._active else ''

    def _destination(self):
        with self._lock:
            return self._active[1] if self._active else ''

    def get_tools(self):
        from copy import deepcopy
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

    def _detach_stream_locked(self, *, user_stopped=False):
        self._generation += 1
        stream, self._stream = self._stream, None
        if stream is not None:
            if user_stopped:
                stream['user_stopped'] = True
            stream['cancel'].set()
        return stream

    @classmethod
    def _finish_stream(cls, stream):
        if stream is None:
            return
        cls._stop_proc(stream['proc'], stream.get('close', ()))
        try:
            stream['log'].close()
        except Exception:
            pass

    @staticmethod
    def _stop_proc(proc, fds=()):
        """Finish one ffmpeg process: close both inputs, then wait for it."""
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
        # Bump first, then take the launch lock: a start_stream that is still
        # waiting for its first frame must see that it has been stopped and tear
        # its own ffmpeg down, instead of installing a stream after idle.
        with self._lock:
            self._generation += 1
        held = self._lifecycle_lock.acquire(timeout=15)
        stream = None
        try:
            with self._lock:
                stream = self._detach_stream_locked(user_stopped=True)
                self._destroy_inputs_locked()
        finally:
            if held:
                self._lifecycle_lock.release()
        self._finish_stream(stream)
        return {'state': 'idle'}

    def shutdown(self):
        with self._lock:
            stream = self._detach_stream_locked(user_stopped=True)
            self._destroy_inputs_locked()
        self._finish_stream(stream)

    def _start(self, args):
        topics = self._topics_from(args or {})
        if not topics:
            raise ValueError('没有接入画面：请把相机和麦克风连到直播卡片')
        if not self._lifecycle_lock.acquire(blocking=False):
            return {'state': 'starting', 'message': '上一次操作还在进行中，请稍候'}
        try:
            with self._lock:
                old_stream = self._detach_stream_locked(user_stopped=True)
                self._destroy_inputs_locked()
                generation = self._generation
            self._finish_stream(old_stream)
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

    def _topic_in(self):
        inputs = self._inputs
        entries = []
        for topic, fmt in ((inputs.image_topic if inputs else '', IMAGE_FORMAT),
                           (inputs.audio_topic if inputs else '', AUDIO_FORMAT)):
            if topic:
                entries.append({'topic': topic, 'format': fmt})
        return entries

    # ── 推流 ────────────────────────────────────────────────────────────────

    def _parse_live_args(self, args):
        """Parse and validate url / fps / bitrate_kbps from start_stream args."""
        raw_url = str(args.get('url') or '').strip()
        candidate = None
        if raw_url:
            try:
                candidate = parse_stream_url(raw_url)
            except ValueError as exc:
                return None, None, None, {'state': 'error', 'error': str(exc)}

        fps_arg = args.get('fps')
        bitrate_arg = args.get('bitrate_kbps')
        fps = self._fps(fps_arg)
        bitrate = self._bitrate(bitrate_arg)

        changes = {}
        if candidate is not None:
            changes['target'], changes['url'] = candidate
        if fps_arg not in (None, ''):
            changes['fps'] = fps
        if bitrate_arg not in (None, ''):
            changes['bitrate_kbps'] = bitrate

        refused = self._refuse_while_live(changes)
        if refused:
            return None, None, None, refused
        return candidate, fps, bitrate, None

    def _refuse_while_live(self, changes):
        """An outlet or encoder setting cannot change under a live encoder."""
        with self._lock:
            stream = self._stream
            active = self._active
        if stream is None or stream['proc'].poll() is not None:
            return None

        def current(key):
            if key == 'target':
                return active[0] if active else None
            if key == 'url':
                return active[1] if active else None
            if key == 'fps':
                return stream.get('fps', self._fps())
            if key == 'bitrate_kbps':
                return stream.get('bitrate_kbps', self._bitrate())
            return None

        differ = [key for key, value in changes.items()
                  if value is not None and str(current(key)) != str(value)]
        if not differ:
            return None
        return {'state': 'error',
                'error': '推流进行中，{} 不会生效；先 stop_stream 再改'.format('、'.join(differ))}

    def _start_stream(self, args=None):
        if not self._lifecycle_lock.acquire(blocking=False):
            return {'state': 'starting', 'message': '上一次推流还在准备中，请稍候'}
        try:
            candidate, fps, bitrate, error = self._parse_live_args(args or {})
            if error is not None:
                return error
            return self._start_stream_body(candidate, fps, bitrate)
        finally:
            self._lifecycle_lock.release()

    def _start_stream_body(self, candidate=None, fps=None, bitrate=None):
        fps = self._fps(fps)
        bitrate = self._bitrate(bitrate)
        with self._lock:
            # Captured before the first-frame wait: a stop landing inside that
            # wait bumps the counter, and this launch must not install itself.
            generation = self._generation
            if self._stream is not None and self._stream['proc'].poll() is None:
                return self._info()
            if candidate is not None:
                target, destination = candidate
            else:
                destination = self._destination()
                target = self._target()
            if not destination:
                return {'state': 'error',
                        'error': '请先填写推流地址（rtmp://.../<推流码> 或 tcp://0.0.0.0:8600）'}
            inputs = self._inputs
            if inputs is None or not inputs.image_topic:
                return {'state': 'error',
                        'error': '还没有接入画面：先启动本卡（start）再开始推流'}
            if not inputs.audio_topic:
                # Silent video is not what this card promises: without a
                # microphone the stream would publish padded zeroes and still
                # call itself live.
                return {'state': 'error',
                        'error': '还没有接入麦克风：先启动本卡（start）再开始推流'}
        try:
            destination = validate_destination(target, destination)
        except ValueError as exc:
            return {'state': 'error', 'error': str(exc)}

        if candidate is not None:
            with self._lock:
                self._active = (target, destination)

        deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
        while self._jpeg is None or (time.monotonic() - self._jpeg_at > _MAX_FRAME_AGE_S):
            if time.monotonic() > deadline:
                return {'state': 'error', 'error': '摄像头还没有画面，无法开播'}
            time.sleep(0.05)

        audio_r, audio_w = os.pipe()
        log_file = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(
                build_command(target, destination, fps=fps,
                              bitrate_kbps=bitrate, audio_fd=audio_r),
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
                  'fps': fps, 'bitrate_kbps': bitrate,
                  'close': (audio_w,)}
        with self._lock:
            superseded = self._generation != generation
            if not superseded:
                self._stream = stream
                self._frames, self._started_at = 0, time.monotonic()
                self._last_error = ''      # a new stream must not inherit an old failure
        if superseded:
            self._finish_stream(stream)
            return {'state': 'superseded', 'message': '启动已被停播取消'}
        thread = threading.Thread(target=self._pump, args=(stream, audio_w),
                                  daemon=True, name='perception-stream')
        stream['thread'] = thread
        thread.start()

        # Give a wrong address or a rejected key a chance to fail now rather than
        # reporting "live" and never sending a byte.
        stream['cancel'].wait(STARTUP_CHECK_S)
        with self._lock:
            user_stopped = bool(stream.get('user_stopped'))
            still_active = self._stream is stream
            existing_err = self._last_error
        if user_stopped:
            return {'state': 'idle', 'message': '启动已被停播取消'}
        if not still_active or proc.poll() is not None:
            detail = self._read_log(log_file, destination)
            code = proc.returncode
            with self._lock:
                existing_err = self._last_error or existing_err
                detached = self._detach_stream_locked() if self._stream is stream else None
            self._finish_stream(detached)
            self._last_error = existing_err or detail or f'编码器退出（退出码 {code}）'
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
        fps = stream.get('fps', self._fps())
        tick = 1.0 / fps
        pcm_carry = 0.0
        stall_timeout = clamp_float(self._cfg.get('stall_timeout_s'), 1.0, 600.0,
                                    DEFAULT_STALL_TIMEOUT_S)
        is_tcp = stream.get('target') == 'tcp'
        write_budget = TCP_WRITE_BUDGET_S if is_tcp else DEFAULT_WRITE_BUDGET_S
        failed = False
        try:
            while not cancel.is_set() and proc.poll() is None:
                started = time.monotonic()
                if self._jpeg is None or (started - self._jpeg_at > stall_timeout):
                    self._last_error = '摄像头超过 {} 秒没有新画面，已停止推流'.format(
                        int(round(stall_timeout)))
                    break
                if not self._write(proc.stdin, self._jpeg, budget=write_budget,
                                   allow_drop=is_tcp, cancel=cancel, proc=proc):
                    if not cancel.is_set():
                        failed, self._last_error = True, '写视频给编码器失败'
                    break
                pcm_per_tick, pcm_carry = pcm_bytes_per_tick(fps, pcm_carry)
                pcm = self._take_pcm(pcm_per_tick)
                if not self._write_fd(audio_w, pcm, budget=write_budget,
                                      allow_drop=is_tcp, cancel=cancel, proc=proc):
                    if not cancel.is_set():
                        failed, self._last_error = True, '写音频给编码器失败'
                    break
                self._frames += 1
                remaining = tick - (time.monotonic() - started)
                if remaining > 0:
                    cancel.wait(remaining)
        finally:
            if failed or not cancel.is_set():
                detail = self._read_log(stream['log'], stream.get('destination', ''))
                if detail:
                    self._last_error = f'{self._last_error}：{detail}' if self._last_error else detail
                elif not self._last_error:
                    self._last_error = '编码器已退出，推流结束'
            detached = None
            with self._lock:
                if self._stream is stream:
                    detached = self._detach_stream_locked()
            self._finish_stream(detached)

    def _write(self, handle, data, budget=DEFAULT_WRITE_BUDGET_S,
               allow_drop=True, cancel=None, proc=None):
        """Write the whole frame or fail the stream — never leave half of one.

        A pipe only guarantees atomicity up to PIPE_BUF, and a JPEG is far
        larger, so a nonblocking write can accept a prefix. Dropping the rest
        would corrupt the MJPEG byte stream while the frame counter still moved;
        instead the remainder is retried for a bounded time (5s for RTMP to
        survive handshake and encoder warmup), and if it cannot be finished the
        stream is torn down rather than poisoned.
        """
        if not data:
            return True
        fd = None
        if hasattr(handle, 'fileno'):
            try:
                fd = handle.fileno()
            except Exception:
                fd = None
        if isinstance(fd, int) and fd >= 0:
            return self._write_fd(fd, data, budget=budget, allow_drop=allow_drop,
                                  cancel=cancel, proc=proc)
        view = memoryview(data)
        sent = 0
        deadline = time.monotonic() + budget
        while sent < len(view):
            if cancel is not None and cancel.is_set():
                return False
            if proc is not None and proc.poll() is not None:
                return False
            try:
                wrote = handle.write(view[sent:])
            except BlockingIOError:
                wrote = 0
            except OSError:
                return False
            if wrote:
                sent += wrote
                continue
            if time.monotonic() >= deadline:
                if sent == 0 and allow_drop:
                    self._stalled_writes += 1
                    return True
                self._truncated_writes += 1
                return False
            time.sleep(0.01)
        return True

    def _write_fd(self, fd, data, budget=DEFAULT_WRITE_BUDGET_S,
                  allow_drop=True, cancel=None, proc=None):
        """Nonblocking write to a raw fd, waiting for writability via select."""
        if not data:
            return True
        view = memoryview(data)
        sent = 0
        deadline = time.monotonic() + budget
        while sent < len(view):
            if cancel is not None and cancel.is_set():
                return False
            if proc is not None and proc.poll() is not None:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if sent == 0 and allow_drop:
                    self._stalled_writes += 1
                    return True
                self._truncated_writes += 1
                return False
            try:
                _, ready, _ = select.select([], [fd], [], min(0.05, remaining))
            except (OSError, ValueError):
                return False
            except Exception:
                ready = [fd]
            if not ready:
                continue
            try:
                wrote = os.write(fd, view[sent:])
            except BlockingIOError:
                wrote = 0
            except OSError:
                return False
            if wrote:
                sent += wrote
        return True

    def _stop_stream(self):
        # Read the counters BEFORE stopping: the stream's lifetime belongs to
        # the run that is ending.
        with self._lock:
            frames, started_at = self._frames, self._started_at
            stream = self._detach_stream_locked(user_stopped=True)
            self._frames, self._started_at = 0, 0.0
        self._finish_stream(stream)
        if stream is None:
            return {'state': 'idle', 'message': '当前没有在推流'}
        duration = round(time.monotonic() - started_at, 1) if started_at else 0.0
        return {'state': 'idle', 'duration_s': duration,
                'frames': frames, 'url': redact(stream['destination']),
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
            'url': redact(self._destination()) if self._destination() else '',
            'topic_in': self._topic_in(),
            'fps': stream.get('fps', self._fps()) if running else self._fps(),
            'bitrate_kbps': stream.get('bitrate_kbps', self._bitrate()) if running else self._bitrate(),
            'video_age_s': round(max(0.0, now - self._jpeg_at), 2) if self._jpeg_at else None,
            'audio_age_s': round(max(0.0, now - self._pcm_at), 2) if self._pcm_at else None,
        }
        if running:
            info.update({'duration_s': round(now - started_at, 1), 'frames': frames})
        if self._last_error:
            info['last_error'] = self._last_error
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
            if action == 'start_stream':
                return self._start_stream(args)
            if action == 'stop_stream':
                return self._stop_stream()
            if action in ('info', 'status'):
                return self._info()
            return None
        except (ValueError, TypeError) as error:
            return {'state': 'error', 'error': str(error)}
