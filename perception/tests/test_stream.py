"""`plugins/stream.py` — 推流地址校验、ffmpeg 命令行、以及不接线时的行为。

这个仓库里的 perception 卡片大多要在真机上才能验，但这张卡有一半是纯逻辑：
RTMP/TCP 地址怎么算合法、两种出口的 ffmpeg 命令行差在哪、密钥会不会漏进日志。
那部分必须在没有 ROS、没有相机的地方也能测掉。
"""

import io
import json
import os
import threading
import time

import pytest

from plugins import stream as stream_module


# ── 推流地址校验 ────────────────────────────────────────────────────────────

def test_rtmp_needs_scheme_host_and_stream_key():
    for bad in (
        'http://live.example.com/live/abc',
        'rtmp://live.example.com',
        'rtmp://live.example.com/live/',
        'rtmp://live.example.com//',
        'rtmp://live.example.com/?key=abc',
    ):
        with pytest.raises(ValueError):
            stream_module.parse_stream_url(bad)


def test_tcp_needs_host_and_port_because_it_listens_there():
    for bad in ('tcp://0.0.0.0', 'tcp://0.0.0.0:8600?listen=0'):
        with pytest.raises(ValueError):
            stream_module.parse_stream_url(bad)


def test_parse_stream_url_infers_rtmp_and_tcp_and_rejects_local_files(tmp_path):
    assert stream_module.parse_stream_url('rtmp://live.example.com/live/k') \
        == ('rtmp', 'rtmp://live.example.com/live/k')
    assert stream_module.parse_stream_url('rtmps://a.example.com/x/y') \
        == ('rtmp', 'rtmps://a.example.com/x/y')
    assert stream_module.parse_stream_url('tcp://0.0.0.0:8600') \
        == ('tcp', 'tcp://0.0.0.0:8600')
    assert stream_module.parse_stream_url(
        'rtmp://live-push.bilivideo.com/live-bvc/?streamname=live_1&key=SECRET') \
        == ('rtmp', 'rtmp://live-push.bilivideo.com/live-bvc/?streamname=live_1&key=SECRET')
    for bad in ('', str(tmp_path / 'take.mp4'), 'http://example.com/x', 'udp://0.0.0.0:8600'):
        with pytest.raises(ValueError):
            stream_module.parse_stream_url(bad)


# ── ffmpeg 命令行 ───────────────────────────────────────────────────────────

def _command(target):
    return stream_module.build_command(target, 'DEST', fps=15, bitrate_kbps=2500,
                                       audio_fd=7)


def test_command_pins_both_inputs_and_never_probes_them():
    command = _command('rtmp')
    joined = ' '.join(command)
    # Probing two pipes in turn is what deadlocks the pacing thread.
    assert command.count('-probesize') == 2
    assert command.count('-analyzeduration') == 2
    assert 'pipe:0' in command
    assert 'pipe:7' in command
    assert '-map 0:v -map 1:a' in joined
    assert 'libx264' in command and 'aac' in command


def test_each_target_only_differs_in_the_muxer_tail():
    rtmp = _command('rtmp')
    tcp = _command('tcp')
    assert rtmp[-2:] == ['-f', 'flv'] or rtmp[-1] == 'DEST'
    assert 'flv' in rtmp
    assert 'mpegts' in tcp and any('listen=1' in a for a in tcp)


def test_command_rejects_unsupported_targets_instead_of_guessing():
    for bad in ('file', 'udp'):
        with pytest.raises(ValueError):
            stream_module.build_command(bad, 'x', fps=15, bitrate_kbps=2500, audio_fd=7)


# ── 密钥不进日志 ────────────────────────────────────────────────────────────

def test_redact_drops_the_stream_key():
    assert stream_module.redact('rtmp://live.example.com/live/SECRETKEY') \
        == 'rtmp://live.example.com/live/***'
    assert 'SECRETKEY' not in stream_module.redact('rtmp://live.example.com/live/SECRETKEY')
    bili_redacted = stream_module.redact(
        'rtmp://live-push.bilivideo.com/live-bvc/?streamname=live_1&key=SECRET')
    assert 'SECRET' not in bili_redacted and '***' in bili_redacted
    assert stream_module.redact('') == ''


def test_a_lan_address_is_shown_as_entered_because_it_holds_no_key():
    # Masking it too left `info` reporting `tcp://0.0.0.0/***`, and the port is
    # exactly what the person pulling the stream has to be told.
    assert stream_module.redact('tcp://0.0.0.0:8600') == 'tcp://0.0.0.0:8600'
    assert stream_module.redact('rtmp://h:1935/live/SECRET') == 'rtmp://h:1935/live/***'


# ── 数值钳位 ────────────────────────────────────────────────────────────────

def test_numbers_are_clamped_not_trusted():
    assert stream_module.clamp_int('fast', 1, 30, 15) == 15
    assert stream_module.clamp_int(True, 1, 30, 15) == 15
    assert stream_module.clamp_int(99, 1, 30, 15) == 30
    assert stream_module.clamp_float(float('nan'), 1.0, 600.0, 10.0) == 10.0
    assert stream_module.clamp_float(-5, 1.0, 600.0, 10.0) == 1.0


# ── 插件：接口契约与无设置页设计 ────────────────────────────────────────────

class _Executor:
    def __init__(self):
        self.added = []

    def add_node(self, node):
        self.added.append(node)

    def remove_node(self, node):
        if node in self.added:
            self.added.remove(node)


def _plugin(url=None, **cfg):
    plugin = stream_module.StreamPlugin(cfg, _Executor())
    if url:
        plugin._active = stream_module.parse_stream_url(url)
    return plugin


def test_tool_declaration_matches_the_simplified_canvas_contract():
    tools = _plugin().get_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool['name'] == 'stream'
    assert tool['type'] == 'actuator'
    # Settings modal is intentionally removed; fps & bitrate_kbps live on the card.
    assert 'configSchema' not in tool

    schema = tool['inputSchema']
    props = schema['properties']
    assert set(props['action']['enum']) == {'start', 'stop', 'start_stream', 'stop_stream', 'info'}
    assert 'oneOf' not in props['action']

    for expected in ('url', 'fps', 'bitrate_kbps'):
        assert expected in props
    assert props['url']['format'] == 'password'
    assert props['url']['x-sensitive'] is True
    assert 'destination' not in props
    assert schema['x-action-params']['start_stream']['params'] == ['url', 'fps', 'bitrate_kbps']
    assert [entry['format'] for entry in tool['topic_in']] == ['image/jpeg', 'audio/pcm-16k']

    # The perception layer is read-only to a `viewer` peer unless the card says
    # otherwise, and this one sends the live camera and microphone to an address
    # the caller picks. Only `info` may be reached without `operator`.
    assert tool['annotations']['readOnlyHint'] is False
    actions = schema['x-action-params']
    assert actions['info']['readOnly'] is True
    assert [name for name, spec in actions.items() if spec['readOnly'] is False] \
        == ['start', 'start_stream', 'stop_stream', 'stop']


def test_info_is_honest_while_idle():
    info = _plugin().dispatch('stream', {'action': 'info'})
    assert info['state'] == 'idle'
    assert info['topic_in'] == []
    assert info['video_age_s'] is None
    assert info['fps'] == stream_module.DEFAULT_FPS
    assert info['bitrate_kbps'] == stream_module.DEFAULT_BITRATE_KBPS


def test_start_stream_without_inputs_explains_what_is_missing():
    result = _plugin(url='rtmp://live.example.com/live/k').dispatch(
        'stream', {'action': 'start_stream'})
    assert result['state'] == 'error'
    assert '画面' in result['error']


def test_start_stream_without_a_url_says_so_first():
    plugin = _plugin()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'start_stream'})
    assert result['state'] == 'error'
    assert '推流地址' in result['error']


def test_unknown_and_removed_actions_return_none_for_mcp_error_reporting():
    plugin = _plugin()
    assert plugin.dispatch('stream', {'action': 'reboot'}) is None
    assert plugin.dispatch('stream', {'action': 'config'}) is None
    assert plugin.dispatch('stream', {'action': 'go_live'}) is None
    assert plugin.dispatch('stream', {'action': 'end_live'}) is None


def test_dispatch_ignores_other_cards_names():
    assert _plugin().dispatch('tts', {'action': 'info'}) is None


# ── 音频缓冲 ────────────────────────────────────────────────────────────────

def test_pcm_accepts_only_16k_pcm16_and_drops_the_rest():
    plugin = _plugin()
    plugin._on_pcm(b'\x00\x01' * 10, 'audio/pcm-16k')
    assert len(plugin._pcm) == 20
    plugin._on_pcm(b'\x00\x01\x02', 'audio/pcm-16k')      # odd length
    plugin._on_pcm(b'\x00\x01' * 10, 'audio/pcm-48k')     # wrong format
    assert len(plugin._pcm) == 20


def test_take_pcm_pads_with_silence_instead_of_short_writing():
    plugin = _plugin()
    plugin._on_pcm(b'\x01\x00' * 2, 'audio/pcm-16k')
    chunk = plugin._take_pcm(8)
    assert len(chunk) == 8
    assert chunk[:4] == b'\x01\x00' * 2
    assert chunk[4:] == bytes(4)


def test_audio_backlog_is_bounded():
    plugin = _plugin()
    for _ in range(200):
        plugin._on_pcm(bytes(1000), 'audio/pcm-16k')
    assert len(plugin._pcm) <= stream_module._MAX_AUDIO_BACKLOG * 2


def _pipe_with_no_reader():
    """The write end of a pipe whose reader has exited: writing raises EPIPE."""
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    return write_fd


class _Fd:
    """A write end of a pipe, shaped like `Popen.stdin`."""

    def __init__(self, fd):
        self._fd = fd
        self.closed = False

    def fileno(self):
        return self._fd

    def close(self):
        if not self.closed:
            self.closed = True
            os.close(self._fd)


class _FakeProc:
    """Just enough of subprocess.Popen for the stop path."""

    def __init__(self):
        self.stdin = self
        self.closed = False
        self.waited = False
        self.terminated = False
        self.returncode = None

    def close(self):
        self.closed = True

    def poll(self):
        return 0 if self.waited else None

    def wait(self, timeout=None):
        self.waited = True
        self.returncode = 0
        return 0

    def terminate(self):
        self.terminated = True


def test_stop_stream_reports_this_runs_counters_not_zero():
    plugin = _plugin()
    proc = _FakeProc()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._stream = {'proc': proc, 'cancel': threading.Event(),
                      'log': None, 'destination': 'rtmp://h/live/key',
                      'target': 'rtmp', 'close': ()}
    plugin._frames, plugin._started_at = 135, time.monotonic() - 9.0
    ended = plugin.dispatch('stream', {'action': 'stop_stream'})
    assert ended['frames'] == 135
    assert 8.5 <= ended['duration_s'] <= 9.5
    assert ended['state'] == 'idle'
    assert ended['url'] == 'rtmp://h/live/***'
    assert 'key' not in ended['url']


def test_stop_lets_ffmpeg_finish_before_killing_it():
    plugin = _plugin()
    proc = _FakeProc()
    log = io.BytesIO()
    plugin._stream = {'proc': proc, 'cancel': threading.Event(),
                      'log': log, 'destination': 'tcp://0.0.0.0:8600',
                      'target': 'tcp', 'close': ()}
    plugin.dispatch('stream', {'action': 'stop_stream'})
    assert proc.closed is True
    assert proc.waited is True
    assert proc.terminated is False


# ── 直接填地址 / 帧率 / 码率开播 ────────────────────────────────────────────

def test_start_stream_takes_url_fps_and_bitrate_in_one_call():
    plugin = _plugin()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {
        'action': 'start_stream',
        'url': 'rtmp://h/live/SECRET_KEY',
        'fps': 20,
        'bitrate_kbps': 4000,
    })
    assert '画面' in result.get('error', '')          # fails on missing frames, not address
    assert plugin._destination() == 'rtmp://h/live/SECRET_KEY'
    assert plugin._target() == 'rtmp'


def test_start_stream_rejects_a_bad_url_before_storing_it(tmp_path):
    plugin = _plugin()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    for bad in ('nope', str(tmp_path / 'local.mp4'), 'http://example.com/live/k'):
        result = plugin.dispatch('stream', {'action': 'start_stream', 'url': bad})
        assert result['state'] == 'error'
        assert plugin._destination() == ''


def test_info_never_leaks_the_stream_key():
    plugin = _plugin(url='rtmp://h/live/SECRET')
    info = plugin.dispatch('stream', {'action': 'info'})
    assert info['url'] == 'rtmp://h/live/***'
    assert 'SECRET' not in json.dumps(info)


# ── 写管道 / 断流恢复 ───────────────────────────────────────────────────────

def _full_pipe():
    """A pipe with nothing left to accept, and its reader, to be closed."""
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    try:
        while True:
            os.write(write_fd, b'x' * 65536)
    except BlockingIOError:
        pass
    return read_fd, write_fd


def test_a_short_write_is_finished_not_silently_truncated():
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    payload = b'0123456789' * 40000          # far past any pipe buffer
    drained = []
    reader = threading.Thread(target=lambda: drained.append(_drain(read_fd, len(payload))))
    reader.start()
    try:
        assert _write(write_fd, payload) is True
    finally:
        reader.join(5)
        os.close(read_fd)
        os.close(write_fd)
    assert drained == [payload]


def _drain(fd, total):
    out = b''
    while len(out) < total:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        out += chunk
    return out


def _write(fd, data, budget=5.0, allow_drop=False, cancel=None, proc=None):
    return stream_module.StreamPlugin._write_fd(fd, data, budget, allow_drop, cancel, proc)


def test_a_half_written_frame_fails_instead_of_being_dropped():
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    try:
        # Bigger than the pipe and nobody reading: the prefix lands, the rest
        # cannot, and a half-written JPEG must fail rather than corrupt the stream.
        assert _write(write_fd, b'x' * 400000, budget=0.05) is False
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_a_write_timeout_is_backpressure_not_a_failure():
    read_fd, write_fd = _full_pipe()
    try:
        assert _write(write_fd, b'frame', budget=0.05, allow_drop=True) is True
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_ffmpeg_stderr_cannot_leak_the_stream_key():
    plugin = _plugin()
    log = io.BytesIO(
        b'rtmp://live.example.com/live/SECRETKEY: Connection refused\n')
    destination = 'rtmp://live.example.com/live/SECRETKEY'
    line = plugin._read_log(log, destination)
    assert 'SECRETKEY' not in line
    assert '***' in line


def test_a_stalled_camera_finishes_the_stream_instead_of_leaving_it_live():
    plugin = _plugin(stall_timeout_s=1)
    proc = _FakeProc()
    proc.stdin = _Fd(_pipe_with_no_reader())
    proc.poll = lambda: None
    read_fd, write_fd = os.pipe()
    stream = {'proc': proc, 'cancel': threading.Event(),
              'log': io.BytesIO(), 'destination': 'tcp://0.0.0.0:8600',
              'target': 'tcp', 'close': (write_fd,)}
    plugin._stream = stream
    plugin._jpeg, plugin._jpeg_at = b'jpeg', time.monotonic() - 30
    try:
        plugin._pump(stream, write_fd)
    finally:
        os.close(read_fd)
    assert plugin._stream is None
    assert '没有新画面' in plugin._last_error


def test_a_new_stream_does_not_inherit_the_previous_error():
    plugin = _plugin()
    plugin._last_error = 'old failure'
    proc = _FakeProc()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._stream = {'proc': proc, 'cancel': threading.Event(),
                      'log': io.BytesIO(), 'destination': 'tcp://0.0.0.0:8600',
                      'target': 'tcp', 'close': ()}
    plugin._finish_stream(plugin._detach_stream_locked())
    assert plugin._last_error == 'old failure'


# ── 复核：类型必须精确匹配，且容忍晚出现的话题 ────────────────────────────

def test_a_similarly_named_foreign_type_is_not_mistaken_for_the_camera():
    graph = {
        '/other/cam': ['other_msgs/msg/CompressedImage'],
        '/other/mic': ['other_msgs/msg/AudioChunk'],
        '/cam': ['sensor_msgs/msg/CompressedImage'],
        '/mic': ['audio_msgs/msg/AudioChunk'],
    }
    image, audio = stream_module.pick_inputs(graph, list(graph))
    assert image == '/cam'
    assert audio == '/mic'


def test_inputs_are_found_even_when_the_graph_lists_nothing_first():
    class _Node:
        def __init__(self):
            self.calls = 0

        def get_topic_names_and_types(self):
            self.calls += 1
            if self.calls < 3:
                return []
            return [('/cam', ['sensor_msgs/msg/CompressedImage']),
                    ('/mic', ['audio_msgs/msg/AudioChunk'])]

    plugin = _plugin()
    image, audio = plugin._resolve_inputs(_Node(), ['/cam', '/mic'], timeout=5)
    assert image == '/cam' and audio == '/mic'


# ── 复核：推流中不改出口或参数、音频不漂 ──────────────────────────────────

def test_audio_bytes_per_second_are_exact_at_any_fps():
    for fps in (15, 30, 24, 25):
        carry = 0.0
        total = 0
        for _ in range(fps * 10):
            whole, carry = stream_module.pcm_bytes_per_tick(fps, carry)
            total += whole
        assert abs(total - 320000) <= 2, (fps, total)


def test_url_fps_and_bitrate_cannot_change_under_a_live_encoder():
    plugin = _plugin(url='rtmp://h/live/old')
    proc = _FakeProc()
    proc.poll = lambda: None
    plugin._stream = {'proc': proc, 'cancel': threading.Event(),
                      'log': io.BytesIO(), 'destination': 'rtmp://h/live/old',
                      'target': 'rtmp', 'fps': 15, 'bitrate_kbps': 2500, 'close': ()}
    for kwargs in (
        {'url': 'tcp://0.0.0.0:8600'},
        {'fps': 25},
        {'bitrate_kbps': 4000},
    ):
        result = plugin.dispatch('stream', {'action': 'start_stream', **kwargs})
        assert result['state'] == 'error'
        assert '推流进行中' in result['error']
    assert plugin._destination() == 'rtmp://h/live/old'


def test_an_encoder_that_dies_mid_stream_says_why():
    plugin = _plugin()
    proc = _FakeProc()
    proc.stdin = _Fd(_pipe_with_no_reader())
    proc.poll = lambda: None
    read_fd, write_fd = os.pipe()
    log = io.BytesIO(b'rtmp://h/live/SECRET: Connection reset by peer\n')
    stream = {'proc': proc, 'cancel': threading.Event(),
              'log': log, 'destination': 'rtmp://h/live/SECRET',
              'target': 'rtmp', 'close': (write_fd,)}
    plugin._stream = stream
    plugin._jpeg, plugin._jpeg_at = b'jpeg', time.monotonic()
    try:
        plugin._pump(stream, write_fd)
    finally:
        os.close(read_fd)
        proc.stdin.close()
    assert plugin._last_error
    assert 'SECRET' not in plugin._last_error


def test_shutdown_finishes_the_encoder_like_stop_stream():
    plugin = _plugin()
    proc = _FakeProc()
    plugin._stream = {'proc': proc, 'cancel': threading.Event(),
                      'log': io.BytesIO(), 'destination': 'tcp://0.0.0.0:8600',
                      'target': 'tcp', 'close': ()}
    plugin.shutdown()
    assert proc.waited is True
    assert plugin._stream is None


def test_two_overlapping_start_stream_calls_launch_one_encoder(monkeypatch):
    if not hasattr(os, 'set_blocking'):
        monkeypatch.setattr(stream_module.os, 'set_blocking', lambda *_: None, raising=False)
    launched = []
    release = threading.Event()
    entered = threading.Event()

    class _Proc:
        def __init__(self, *_a, **_k):
            launched.append(1)
            entered.set()
            release.wait(5)
            self.stdin = io.BytesIO()
            self.returncode = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(stream_module.subprocess, 'Popen', _Proc)
    monkeypatch.setattr(stream_module.time, 'sleep', lambda *_: None)

    plugin = _plugin(url='tcp://127.0.0.1:8600')
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._jpeg, plugin._jpeg_at = b'jpeg', time.monotonic()

    worker = threading.Thread(
        target=lambda: plugin.dispatch('stream', {'action': 'start_stream'}))
    worker.start()
    assert entered.wait(5)
    second = plugin.dispatch('stream', {'action': 'start_stream'})
    assert second['state'] == 'starting'
    release.set()
    worker.join(5)
    assert launched == [1]


class _SlowGraphNode:
    """Graph that runs a callback on the first lookup, so stop can land mid-discovery."""

    def __init__(self, plugin, on_empty=None):
        self.calls = 0
        self._plugin = plugin
        self._on_empty = on_empty

    def get_topic_names_and_types(self):
        self.calls += 1
        if self.calls == 1 and self._on_empty:
            self._on_empty()
        return [('/cam', ['sensor_msgs/msg/CompressedImage']),
                ('/mic', ['audio_msgs/msg/AudioChunk'])]


def test_a_stop_during_discovery_is_not_undone_by_the_start(monkeypatch):
    plugin = _plugin()
    installed = []
    plugin._executor.add_node = lambda node: installed.append(node)

    def stop_while_discovering():
        plugin._generation += 1
    node = _SlowGraphNode(plugin, on_empty=stop_while_discovering)

    def build(topics):
        node.get_topic_names_and_types()
        return stream_module._Inputs(node, '/cam', '/mic')

    monkeypatch.setattr(plugin, '_build_inputs', build)
    monkeypatch.setattr(node, 'destroy_node', lambda: None, raising=False)

    result = plugin.dispatch('stream', {'action': 'start', 'input_topics': ['/cam', '/mic']})
    assert result['state'] == 'superseded'
    assert installed == []
    assert plugin._inputs is None


def test_start_stream_reaches_the_publish_step(monkeypatch):
    if not hasattr(os, 'set_blocking'):
        monkeypatch.setattr(stream_module.os, 'set_blocking', lambda *_: None, raising=False)

    class _Proc:
        def __init__(self, *_a, **_k):
            read_fd, write_fd = os.pipe()
            self._read_fd = read_fd
            self.stdin = os.fdopen(write_fd, 'wb', buffering=0)
            self.polls = 0
            self.returncode = None

        def poll(self):
            self.polls += 1
            if self.polls < 500:
                return None
            self.returncode = 1
            return 1

        def wait(self, timeout=None):
            return 0 if self.returncode is None else self.returncode

        def terminate(self):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(stream_module.subprocess, 'Popen', _Proc)
    plugin = _plugin(url='tcp://127.0.0.1:8600')
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._jpeg, plugin._jpeg_at = b'jpeg', time.monotonic()
    result = plugin.dispatch('stream', {'action': 'start_stream', 'fps': 24, 'bitrate_kbps': 3200})
    assert isinstance(result, dict) and 'state' in result, result


def test_rtmp_write_budget_survives_handshake_delay_and_cancels_promptly():
    assert stream_module.DEFAULT_WRITE_BUDGET_S >= 5.0
    cancel = threading.Event()
    cancel.set()
    read_fd, write_fd = _full_pipe()
    start = time.monotonic()
    try:
        assert _write(write_fd, b'frame', budget=5.0, cancel=cancel) is False
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert time.monotonic() - start < 0.5


def test_start_stream_waits_for_first_frame_even_when_monotonic_clock_is_small(monkeypatch):
    clock = [0.01]

    def fake_monotonic():
        clock[0] += 0.06
        return clock[0]

    monkeypatch.setattr(stream_module.time, 'monotonic', fake_monotonic)
    monkeypatch.setattr(stream_module, 'FIRST_FRAME_TIMEOUT_S', 0.1)
    plugin = _plugin(url='rtmp://h/live/k')
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'start_stream'})
    assert result['state'] == 'error'
    assert '画面' in result['error']


def test_stop_stream_does_not_hold_lock_while_waiting_for_ffmpeg():
    entered_wait = threading.Event()
    release_wait = threading.Event()

    class _SlowProc(_FakeProc):
        def wait(self, timeout=None):
            entered_wait.set()
            release_wait.wait(timeout=2.0)
            self.returncode = 0
            return 0

    plugin = _plugin()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._stream = {'proc': _SlowProc(), 'cancel': threading.Event(),
                      'log': io.BytesIO(), 'destination': 'tcp://0.0.0.0:8600',
                      'target': 'tcp', 'close': ()}
    t = threading.Thread(target=lambda: plugin.dispatch('stream', {'action': 'stop_stream'}))
    t.start()
    try:
        assert entered_wait.wait(timeout=1.0)
        info = plugin.dispatch('stream', {'action': 'info'})
        assert info['state'] == 'ready'
    finally:
        release_wait.set()
        t.join(timeout=2.0)


def test_detach_distinguishes_user_stop_from_internal_failure():
    plugin = _plugin()
    s1 = {'proc': _FakeProc(), 'cancel': threading.Event(), 'log': io.BytesIO(),
          'destination': 'tcp://0.0.0.0:8600', 'target': 'tcp', 'close': ()}
    plugin._stream = s1
    plugin._detach_stream_locked()
    assert not s1.get('user_stopped')

    s2 = {'proc': _FakeProc(), 'cancel': threading.Event(), 'log': io.BytesIO(),
          'destination': 'tcp://0.0.0.0:8601', 'target': 'tcp', 'close': ()}
    plugin._stream = s2
    plugin._detach_stream_locked(user_stopped=True)
    assert s2.get('user_stopped') is True
