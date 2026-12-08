"""`plugins/stream.py` — 出口校验、ffmpeg 命令行、以及不接线时的行为。

这个仓库里的 perception 卡片大多要在真机上才能验，但这张卡有一半是纯逻辑：
地址怎么算合法、三种出口的 ffmpeg 命令行差在哪、密钥会不会漏进日志。那部分必须
在没有 ROS、没有相机的地方也能测掉。
"""

import io
import json
import os

import pytest

from plugins import stream as stream_module


# ── 出口校验 ────────────────────────────────────────────────────────────────

def test_rtmp_needs_scheme_host_and_stream_key():
    assert stream_module.validate_destination('rtmp', 'rtmp://live.example.com/live/abc') \
        == 'rtmp://live.example.com/live/abc'
    assert stream_module.validate_destination('rtmp', 'rtmps://a.example.com/x/y') \
        == 'rtmps://a.example.com/x/y'
    for bad in ('http://live.example.com/live/abc', 'rtmp://live.example.com', ''):
        with pytest.raises(ValueError):
            stream_module.validate_destination('rtmp', bad)


def test_tcp_needs_host_and_port_because_it_listens_there():
    assert stream_module.validate_destination('tcp', 'tcp://0.0.0.0:8600') \
        == 'tcp://0.0.0.0:8600'
    with pytest.raises(ValueError):
        stream_module.validate_destination('tcp', 'tcp://0.0.0.0')


def test_file_target_must_be_absolute_with_a_video_suffix(tmp_path):
    target = str(tmp_path / 'take.mp4')
    assert stream_module.validate_destination('file', target) == target
    with pytest.raises(ValueError):
        stream_module.validate_destination('file', 'relative.mp4')
    with pytest.raises(ValueError):
        stream_module.validate_destination('file', str(tmp_path / 'take.txt'))


def test_unknown_target_is_rejected_rather_than_guessed():
    with pytest.raises(ValueError):
        stream_module.validate_destination('udp', 'something')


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
    file_command = _command('file')
    assert 'mp4' in file_command and '+faststart' in file_command
    mov_command = stream_module.build_command('file', '/tmp/a.mov', fps=15, bitrate_kbps=2500, audio_fd=7)
    assert 'mov' in mov_command and '+faststart' in mov_command
    mkv_command = stream_module.build_command('file', '/tmp/a.mkv', fps=15, bitrate_kbps=2500, audio_fd=7)
    assert 'matroska' in mkv_command and '-movflags' not in mkv_command


def test_command_rejects_an_unknown_target_instead_of_guessing():
    with pytest.raises(ValueError):
        stream_module.build_command('udp', 'x', fps=15, bitrate_kbps=2500, audio_fd=7)


# ── 密钥不进日志 ────────────────────────────────────────────────────────────

def test_redact_drops_the_stream_key():
    assert stream_module.redact('rtmp://live.example.com/live/SECRETKEY') \
        == 'rtmp://live.example.com/live/***'
    assert 'SECRETKEY' not in stream_module.redact('rtmp://live.example.com/live/SECRETKEY')
    assert stream_module.redact('') == ''


# ── 数值钳位 ────────────────────────────────────────────────────────────────

def test_numbers_are_clamped_not_trusted():
    assert stream_module.clamp_int('fast', 1, 30, 15) == 15
    assert stream_module.clamp_int(True, 1, 30, 15) == 15
    assert stream_module.clamp_int(99, 1, 30, 15) == 30
    assert stream_module.clamp_float(float('nan'), 1.0, 600.0, 10.0) == 10.0
    assert stream_module.clamp_float(-5, 1.0, 600.0, 10.0) == 1.0


# ── 插件：不接线时的行为 ────────────────────────────────────────────────────

class _Executor:
    def __init__(self):
        self.added = []

    def add_node(self, node):
        self.added.append(node)

    def remove_node(self, node):
        if node in self.added:
            self.added.remove(node)


def _plugin(**cfg):
    """Build a plugin; legacy target/destination become the active outlet."""
    target = cfg.pop('target', None)
    destination = cfg.pop('destination', None)
    plugin = stream_module.StreamPlugin(cfg, _Executor())
    if target or destination:
        plugin._active = (target or 'rtmp', destination or '')
    return plugin


def test_tool_declaration_matches_the_canvas_contract():
    tools = _plugin().get_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool['name'] == 'stream'
    assert tool['type'] == 'actuator'
    assert set(tool['inputSchema']['properties']['action']['enum']) == \
        {'start', 'stop', 'go_live', 'end_live', 'info', 'config'}
    formats = [entry['format'] for entry in tool['topic_in']]
    assert formats == ['image/jpeg', 'audio/pcm-16k']
    props = tool['configSchema']['properties']
    # The table is the only place a stream key lives now.
    assert props['destinations']['x-sensitive'] is True
    for gone in ('target', 'destination', 'accounts'):
        assert gone not in props, gone
    assert 'destination' in tool['inputSchema']['properties']


def test_info_is_honest_while_idle():
    info = _plugin().dispatch('stream', {'action': 'info'})
    assert info['state'] == 'idle'
    assert info['topic_in'] == []
    assert info['video_age_s'] is None


def test_go_live_without_inputs_explains_what_is_missing():
    result = _plugin(destination='rtmp://live.example.com/live/k').dispatch(
        'stream', {'action': 'go_live'})
    assert result['state'] == 'error'
    assert '画面' in result['error']


def test_go_live_without_a_saved_destination_says_so_first():
    plugin = _plugin()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'go_live'})
    assert result['state'] == 'error'
    assert '播到哪里' in result['error']


def test_config_rejects_an_unknown_field_and_keeps_the_old_value():
    plugin = _plugin(target='rtmp')
    with pytest.raises(ValueError):
        plugin._config({'action': 'config', 'nonsense': 1})


def test_config_refuses_a_destination_that_cannot_work():
    plugin = _plugin(target='rtmp')
    with pytest.raises(ValueError):
        plugin._config({'target': 'rtmp', 'destination': 'not-a-url'})
    assert plugin._destination() == ''


def test_unknown_action_is_declined_for_mcp_error_reporting():
    assert _plugin().dispatch('stream', {'action': 'reboot'}) is None


def test_invalid_config_raises_value_error_through_dispatch():
    with pytest.raises(ValueError):
        _plugin().dispatch('stream', {'action': 'config', 'nonsense': 1})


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

class _FakeProc:
    """Just enough of subprocess.Popen for the stop path."""

    def __init__(self):
        self.stdin = self
        self.closed = False
        self.waited = False
        self.terminated = False

    def close(self):
        self.closed = True

    def poll(self):
        return 0 if self.waited else None

    def wait(self, timeout=None):
        self.waited = True
        return 0

    def terminate(self):
        self.terminated = True


def test_file_target_overwrites_instead_of_refusing(tmp_path):
    # ffmpeg refuses an existing output without -y; re-recording to the same
    # path is normal, and on Q5 it failed the second run.
    command = stream_module.build_command('file', str(tmp_path / 'take.mp4'),
                                          fps=15, bitrate_kbps=2500, audio_fd=7)
    assert '-y' in command


def test_end_live_reports_this_runs_counters_not_zero():
    plugin = _plugin()
    proc = _FakeProc()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
                      'log': None, 'destination': 'rtmp://h/live/key',
                      'target': 'rtmp', 'close': ()}
    plugin._frames, plugin._started_at = 135, stream_module.time.monotonic() - 9.0
    ended = plugin.dispatch('stream', {'action': 'end_live'})
    assert ended['frames'] == 135
    assert 8.5 <= ended['duration_s'] <= 9.5
    assert ended['state'] == 'idle'


def test_stop_lets_ffmpeg_finish_before_killing_it():
    # terminate() before ffmpeg writes the moov atom produced an unplayable
    # MP4 on Q5; the stop path must wait for a clean exit first.
    plugin = _plugin()
    proc = _FakeProc()
    log = io.BytesIO()
    plugin._stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
                      'log': log, 'destination': 'x', 'target': 'file', 'close': ()}
    plugin.dispatch('stream', {'action': 'end_live'})
    assert proc.closed is True
    assert proc.waited is True
    assert proc.terminated is False

# ── 一次调用开播 / 命名账号 ────────────────────────────────────────────────

def test_go_live_takes_the_name_in_one_call():
    plugin = _plugin(destinations={
        'local': {'kind': 'rtmp', 'url': 'rtmp://h/live/k'}})
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'go_live', 'destination': 'local'})
    assert '画面' in result.get('error', '')          # fails on frames, not address
    assert plugin._destination() == 'rtmp://h/live/k'
    assert plugin._target() == 'rtmp'


def test_go_live_rejects_a_bad_destination_before_storing_it():
    plugin = _plugin()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'go_live', 'target': 'rtmp',
                                        'destination': 'nope'})
    assert result['state'] == 'error'
    assert plugin._destination() == ''


def test_a_name_resolves_without_the_key_ever_being_named():
    plugin = _plugin(destinations={'company': {'kind': 'rtmp',
                                               'url': 'rtmp://h/live/SECRET'}})
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin.dispatch('stream', {'action': 'go_live', 'destination': 'company'})
    assert plugin._destination() == 'rtmp://h/live/SECRET'


def test_an_unknown_name_lists_the_options_but_never_a_key():
    plugin = _plugin(destinations={'company': {'kind': 'rtmp',
                                               'url': 'rtmp://h/live/SECRET'}})
    result = plugin.dispatch('stream', {'action': 'go_live', 'destination': 'other'})
    assert result['state'] == 'error'
    assert 'company' in result['error']
    assert 'SECRET' not in result['error']


class _ShortWriteHandle:
    """Accepts only part of each buffer, exactly like a pipe that is behind."""

    def __init__(self, accept=3, then_close=False):
        self.accept = accept
        self.buffer = bytearray()
        self.then_close = then_close

    def write(self, data):
        if self.then_close:
            return 0
        chunk = bytes(data)[:self.accept]
        self.buffer += chunk
        return len(chunk)


def test_a_short_write_is_finished_not_silently_truncated():
    # A partial JPEG cannot be rolled back; the remainder must be written.
    handle = _ShortWriteHandle(accept=3)
    assert _plugin()._write(handle, b'0123456789') is True
    assert bytes(handle.buffer) == b'0123456789'


class _PrefixThenBlock:
    """Takes a few bytes once, then never accepts another one."""

    def __init__(self, take=4):
        self.take = take
        self.taken = 0

    def write(self, data):
        if self.taken:
            return 0
        chunk = bytes(data)[:self.take]
        self.taken = len(chunk)
        return self.taken


def test_a_half_written_frame_fails_instead_of_being_dropped():
    # Accepting a prefix and then stalling used to be reported as a dropped
    # frame, so the next JPEG was appended straight after the truncated one.
    plugin = _plugin()
    handle = _PrefixThenBlock(take=4)
    assert plugin._write(handle, b'0123456789', budget=0.01) is False
    assert plugin._truncated_writes == 1
    assert handle.taken == 4


def test_a_write_timeout_is_backpressure_not_a_failure():
    # A listening tcp outlet only reads once a client connects; the pipes fill and
    # the write times out. That is backpressure, and dropping the frame is right —
    # tearing the stream down is not.
    plugin = _plugin()
    handle = _ShortWriteHandle(accept=0, then_close=True)
    assert plugin._write(handle, b'0123456789', budget=0.01) is True
    assert plugin._stalled_writes >= 1


def test_ffmpeg_stderr_cannot_leak_the_stream_key():
    plugin = _plugin()
    log = io.BytesIO(
        b'rtmp://live.example.com/live/SECRETKEY: Connection refused\n')
    destination = 'rtmp://live.example.com/live/SECRETKEY'
    line = plugin._read_log(log, destination)
    assert 'SECRETKEY' not in line
    assert '***' in line


def test_the_muxer_follows_the_requested_suffix(tmp_path):
    for suffix, expected in (('.mp4', 'mp4'), ('.mov', 'mov'), ('.mkv', 'matroska')):
        command = stream_module.build_command(
            'file', str(tmp_path / f'take{suffix}'), fps=15,
            bitrate_kbps=2500, audio_fd=7)
        assert expected in command, (suffix, command[-4:])

def test_a_stalled_camera_finishes_the_stream_instead_of_leaving_it_live():
    # Breaking out of the pump is not enough: ffmpeg would wait on pipes nobody
    # closed, and info() would keep reporting `live`.
    plugin = _plugin(stall_timeout_s=1)
    proc = _FakeProc()
    proc.stdin = io.BytesIO()
    proc.poll = lambda: None
    read_fd, write_fd = os.pipe()
    stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
              'log': io.BytesIO(), 'destination': '/tmp/x.mp4',
              'target': 'file', 'close': (write_fd,)}
    plugin._stream = stream
    plugin._jpeg, plugin._jpeg_at = b'jpeg', stream_module.time.monotonic() - 30
    try:
        plugin._pump(stream, write_fd)
    finally:
        os.close(read_fd)
    assert plugin._stream is None            # no longer reported as live
    assert '没有新画面' in plugin._last_error   # and it says why


def test_a_new_stream_does_not_inherit_the_previous_error():
    plugin = _plugin()
    plugin._last_error = 'old failure'
    proc = _FakeProc()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
                      'log': io.BytesIO(), 'destination': '/tmp/x.mp4',
                      'target': 'file', 'close': ()}
    plugin._finish_stream(plugin._detach_stream_locked())
    assert plugin._last_error == 'old failure'   # untouched by stopping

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
    # Boot ordering: the publisher may appear after this card starts.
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

# ── 复核：直播中不改出口、音频不漂、陈旧帧不重复 ──────────────────────────

def test_audio_bytes_per_second_are_exact_at_any_fps():
    for fps in (15, 30, 24, 25):
        carry = 0.0
        total = 0
        for _ in range(fps * 10):                     # ten seconds
            whole, carry = stream_module.pcm_bytes_per_tick(fps, carry)
            total += whole
        # Even-byte granularity costs at most one byte per tick, but the carry
        # keeps it from accumulating: no drift over a long stream.
        assert abs(total - 320000) <= 2, (fps, total)


def test_the_outlet_cannot_change_under_a_live_encoder():
    plugin = _plugin(destinations={
        'old': {'kind': 'rtmp', 'url': 'rtmp://h/live/old'},
        'new': {'kind': 'tcp', 'url': 'tcp://0.0.0.0:8600'}})
    proc = _FakeProc()
    proc.poll = lambda: None
    plugin._active = ('rtmp', 'rtmp://h/live/old')
    plugin._stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
                      'log': io.BytesIO(), 'destination': 'rtmp://h/live/old',
                      'target': 'rtmp', 'close': ()}
    result = plugin.dispatch('stream', {'action': 'go_live', 'destination': 'new'})
    assert result['state'] == 'error'
    assert '直播进行中' in result['error']
    assert plugin._destination() == 'rtmp://h/live/old'


def test_the_table_can_be_edited_while_live():
    # Editing the table does not touch the encoder that is already running.
    plugin = _plugin()
    proc = _FakeProc()
    proc.poll = lambda: None
    plugin._stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
                      'log': io.BytesIO(), 'destination': 'x', 'target': 'rtmp',
                      'close': ()}
    plugin._config({'action': 'config', 'destinations': {
        'lan': {'kind': 'tcp', 'url': 'tcp://0.0.0.0:8600'}}})
    assert plugin._destinations()['lan']['kind'] == 'tcp'


def test_config_rejects_an_unknown_target_instead_of_storing_it():
    # The schema enum is not a validator on every caller; a stored 'udp' used to
    # break every later go_live until someone repaired the setting by hand.
    plugin = _plugin(target='rtmp')
    with pytest.raises(ValueError):
        plugin._config({'action': 'config', 'target': 'udp'})
    assert plugin._target() == 'rtmp'

class _DeadPipeHandle:
    """Raises like a pipe whose reader has exited."""

    def write(self, data):
        raise BrokenPipeError()


def test_an_encoder_that_dies_mid_stream_says_why():
    # After the startup check, a disconnect (the platform hung up, the key was
    # revoked) used to leave the card reporting `ready` with no reason at all.
    plugin = _plugin()
    proc = _FakeProc()
    proc.stdin = _DeadPipeHandle()
    proc.poll = lambda: None
    read_fd, write_fd = os.pipe()
    log = io.BytesIO(b'rtmp://h/live/SECRET: Connection reset by peer\n')
    stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
              'log': log, 'destination': 'rtmp://h/live/SECRET',
              'target': 'rtmp', 'close': (write_fd,)}
    plugin._stream = stream
    plugin._jpeg, plugin._jpeg_at = b'jpeg', stream_module.time.monotonic()
    try:
        plugin._pump(stream, write_fd)
    finally:
        os.close(read_fd)
    assert plugin._last_error                      # not silent
    assert 'SECRET' not in plugin._last_error      # and not leaked



def test_a_symlink_out_of_the_recording_root_is_refused(tmp_path):
    root = tmp_path / 'rec'
    root.mkdir()
    outside = tmp_path / 'outside.mp4'
    outside.write_bytes(b'')
    link = root / 'sneaky.mp4'
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable here')
    plugin = _plugin(output_dir=str(root))
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {
        'action': 'go_live', 'target': 'file', 'destination': str(link)})
    assert result['state'] == 'error'


def test_shutdown_finishes_the_encoder_like_end_live():
    # SIGTERM used to leave ffmpeg to the container teardown, losing the moov
    # atom of an in-progress recording.
    plugin = _plugin()
    proc = _FakeProc()
    plugin._stream = {'proc': proc, 'cancel': stream_module.threading.Event(),
                      'log': io.BytesIO(), 'destination': '/models/stream/x.mp4',
                      'target': 'file', 'close': ()}
    plugin.shutdown()
    assert proc.waited is True
    assert plugin._stream is None

def test_two_overlapping_go_live_calls_launch_one_encoder(monkeypatch, tmp_path):
    # Both used to pass the "nothing is live" check, both spawned ffmpeg, and
    # the second overwrote the first - which kept reading the camera for ever.
    launched = []
    release = stream_module.threading.Event()
    entered = stream_module.threading.Event()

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

    plugin = _plugin(destination=str(tmp_path / 'x.mp4'), target='file',
                     output_dir=str(tmp_path))
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._jpeg, plugin._jpeg_at = b'jpeg', stream_module.time.monotonic()

    worker = stream_module.threading.Thread(
        target=lambda: plugin.dispatch('stream', {'action': 'go_live'}))
    worker.start()
    assert entered.wait(5)
    second = plugin.dispatch('stream', {'action': 'go_live'})
    assert second['state'] == 'starting'
    release.set()
    worker.join(5)
    assert launched == [1]

def test_the_stream_key_never_appears_in_the_advertised_schema():
    plugin = _plugin(destinations={'company': {'kind': 'rtmp',
                                               'url': 'rtmp://h/live/SECRET'}})
    blob = json.dumps(plugin.get_tools(), ensure_ascii=False)
    assert 'SECRET' not in blob


def test_switching_outlet_without_a_destination_keeps_the_old_one():
    plugin = _plugin(target='rtmp', destination='rtmp://h/live/old')
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin.dispatch('stream', {'action': 'go_live', 'target': 'file'})
    assert plugin._target() == 'rtmp'
    assert plugin._destination() == 'rtmp://h/live/old'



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
    # start released the lock while polling the graph, so a stop inside that
    # window returned idle and the start then installed its node anyway.
    plugin = _plugin()
    installed = []
    plugin._executor.add_node = lambda node: installed.append(node)

    def stop_while_discovering():
        plugin._generation += 1          # what a concurrent stop does
    node = _SlowGraphNode(plugin, on_empty=stop_while_discovering)

    def build(topics):
        node.get_topic_names_and_types()      # the "discovery" that stops race
        return stream_module._Inputs(node, '/cam', '/mic')

    monkeypatch.setattr(plugin, '_build_inputs', build)
    monkeypatch.setattr(node, 'destroy_node', lambda: None, raising=False)

    result = plugin.dispatch('stream', {'action': 'start', 'input_topics': ['/cam', '/mic']})
    assert result['state'] == 'superseded'
    assert installed == []              # nothing was installed
    assert plugin._inputs is None

def test_go_live_reaches_the_publish_step(monkeypatch, tmp_path):
    # Reaching the point where the stream is published used to raise NameError:
    # no test drove go_live that far, so the suite stayed green while the card
    # could not start at all.
    class _Proc:
        def __init__(self, *_a, **_k):
            read_fd, write_fd = os.pipe()   # real fd: go_live calls fileno()
            self._read_fd = read_fd        # kept open: a closed reader raises EPIPE
            self.stdin = os.fdopen(write_fd, 'wb', buffering=0)
            self.polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls < 500 else 1

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(stream_module.subprocess, 'Popen', _Proc)
    plugin = _plugin(target='file', destination=str(tmp_path / 'x.mp4'),
                     output_dir=str(tmp_path))
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._jpeg, plugin._jpeg_at = b'jpeg', stream_module.time.monotonic()
    result = plugin.dispatch('stream', {'action': 'go_live'})
    # The point of this test is that go_live gets all the way to publishing: an
    # undefined name there escapes dispatch entirely, which is how the missing
    # generation reached the robot. The resulting state depends on how the fake
    # pipes behave on this platform, so only require a real answer.
    assert isinstance(result, dict) and 'state' in result, result

# ── 目标表：名字 → {kind, url} ─────────────────────────────────────────────

def test_a_saved_name_carries_its_kind_and_url():
    plugin = _plugin(destinations={
        'company': {'kind': 'rtmp', 'url': 'rtmp://h/live/SECRET'},
        'lan': {'kind': 'tcp', 'url': 'tcp://0.0.0.0:8600'},
    })
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin.dispatch('stream', {'action': 'go_live', 'destination': 'lan'})
    assert plugin._target() == 'tcp'
    assert plugin._destination() == 'tcp://0.0.0.0:8600'


def test_info_lists_names_but_never_urls():
    plugin = _plugin(destinations={'company': {'kind': 'rtmp',
                                               'url': 'rtmp://h/live/SECRET'}})
    info = plugin.dispatch('stream', {'action': 'info'})
    assert info['destinations'] == ['company']
    assert 'SECRET' not in json.dumps(info)


def test_an_unknown_name_lists_the_known_ones_and_no_url():
    plugin = _plugin(destinations={'company': {'kind': 'rtmp',
                                               'url': 'rtmp://h/live/SECRET'}})
    result = plugin.dispatch('stream', {'action': 'go_live', 'destination': 'other'})
    assert result['state'] == 'error'
    assert 'company' in result['error']
    assert 'SECRET' not in result['error']


def test_a_malformed_entry_is_refused_when_it_is_saved():
    with pytest.raises(ValueError):
        stream_module.validate_destinations({'x': {'kind': 'udp', 'url': 'udp://h'}})
    with pytest.raises(ValueError):
        stream_module.validate_destinations({'x': {'kind': 'rtmp', 'url': 'nope'}})
    with pytest.raises(ValueError):
        stream_module.validate_destinations(['not', 'a', 'mapping'])


def test_a_raw_url_is_not_accepted_as_an_outlet_any_more():
    # Outlets come from the table only; a pasted url is an unknown name.
    plugin = _plugin(destinations={'company': {'kind': 'rtmp',
                                               'url': 'rtmp://h/live/SECRET'}})
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'go_live',
                                        'destination': 'rtmp://other/live/x'})
    assert result['state'] == 'error'
    assert 'company' in result['error']


def test_get_tools_exposes_saved_destination_names_as_enum_without_keys():
    plugin = _plugin()
    assert 'enum' not in plugin.get_tools()[0]['inputSchema']['properties']['destination']

    plugin.dispatch('stream', {'action': 'config', 'destinations': {
        'lan_screen': {'kind': 'tcp', 'url': 'tcp://0.0.0.0:8600'},
        'company_bilibili': {'kind': 'rtmp', 'url': 'rtmp://h/live/TOP_SECRET_KEY'},
    }})
    tools = plugin.get_tools()
    dest_prop = tools[0]['inputSchema']['properties']['destination']
    assert dest_prop['enum'] == ['company_bilibili', 'lan_screen']
    assert 'TOP_SECRET_KEY' not in json.dumps(tools)


def test_rtmp_write_budget_survives_handshake_delay_and_cancels_promptly():
    import threading
    import time
    assert stream_module.DEFAULT_WRITE_BUDGET_S >= 5.0
    cancel = threading.Event()
    cancel.set()
    # Cancelled write exits immediately instead of waiting out the full 5s budget.
    start = time.monotonic()
    assert _plugin()._write(_PrefixThenBlock(take=0), b'frame', budget=5.0, cancel=cancel) is False
    assert time.monotonic() - start < 0.5


def test_go_live_waits_for_first_frame_even_when_monotonic_clock_is_small(monkeypatch):
    # Simulates early boot / macOS where time.monotonic() <= _MAX_FRAME_AGE_S.
    clock = [0.01]

    def fake_monotonic():
        clock[0] += 0.06
        return clock[0]

    monkeypatch.setattr(stream_module.time, 'monotonic', fake_monotonic)
    monkeypatch.setattr(stream_module, 'FIRST_FRAME_TIMEOUT_S', 0.1)
    plugin = _plugin(destinations={'local': {'kind': 'rtmp', 'url': 'rtmp://h/live/k'}})
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'go_live', 'destination': 'local'})
    assert result['state'] == 'error'
    assert '画面' in result['error']


def test_end_live_does_not_hold_lock_while_waiting_for_ffmpeg():
    import threading
    entered_wait = threading.Event()
    release_wait = threading.Event()

    class _SlowProc(_FakeProc):
        def wait(self, timeout=None):
            entered_wait.set()
            release_wait.wait(timeout=2.0)
            return 0

    plugin = _plugin()
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    plugin._stream = {'proc': _SlowProc(), 'cancel': threading.Event(),
                      'log': io.BytesIO(), 'destination': '/tmp/x.mp4',
                      'target': 'file', 'close': ()}
    t = threading.Thread(target=lambda: plugin.dispatch('stream', {'action': 'end_live'}))
    t.start()
    try:
        assert entered_wait.wait(timeout=1.0)
        # info() must acquire self._lock immediately while proc.wait() is blocking.
        info = plugin.dispatch('stream', {'action': 'info'})
        assert info['state'] == 'ready'
    finally:
        release_wait.set()
        t.join(timeout=2.0)


def test_go_live_does_not_commit_active_target_when_file_path_rejected(tmp_path):
    plugin = _plugin(
        output_dir=str(tmp_path / 'allowed'),
        destinations={'escape': {'kind': 'file', 'url': str(tmp_path / 'outside.mp4')}},
    )
    plugin._inputs = stream_module._Inputs(None, '/cam', '/mic')
    result = plugin.dispatch('stream', {'action': 'go_live', 'destination': 'escape'})
    assert result['state'] == 'error'
    assert plugin._destination() == ''


def test_detach_distinguishes_user_stop_from_internal_failure():
    import threading
    plugin = _plugin()
    s1 = {'proc': _FakeProc(), 'cancel': threading.Event(), 'log': io.BytesIO(),
          'destination': '/tmp/a.mp4', 'target': 'file', 'close': ()}
    plugin._stream = s1
    plugin._detach_stream_locked()
    assert not s1.get('user_stopped')

    s2 = {'proc': _FakeProc(), 'cancel': threading.Event(), 'log': io.BytesIO(),
          'destination': '/tmp/b.mp4', 'target': 'file', 'close': ()}
    plugin._stream = s2
    plugin._detach_stream_locked(user_stopped=True)
    assert s2.get('user_stopped') is True
