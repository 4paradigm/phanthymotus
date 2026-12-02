"""MCP lifecycle and camera identity tests; the ROS bag format is tested separately."""
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from plugins.recorder import plugin
from plugins.recorder.bindings import resolve_streams


def image(topic, ident=None):
    wire = {'topic': topic, 'format': 'image/jpeg'}
    if ident:
        wire['camera_info'] = {'schema': 'motus.camera/1', 'topic': topic, 'id': ident}
    return wire


def joint(topic='/joints'):
    return {'topic': topic, 'format': 'sensor/skeleton'}


def mapped(key):
    return {'camera_id': 'cam/' + key, 'role': key, 'cam_key': key}


def start(card, *wires):
    result = card.dispatch('recorder', dict(action='start', input_bindings=list(wires),
                                            input_topics=[w['topic'] for w in wires]))
    for w in wires:
        typ = ('sensor_msgs/msg/CompressedImage' if w['format'] == 'image/jpeg'
               else 'std_msgs/msg/String')
        card._node.discover(w['topic'], typ)
    return result


class FakeEpisode:
    def __init__(self, data_dir, task, streams):
        self.episode_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.task = task
        self.streams, self.messages, self.metadata = streams, [], {}
        self.final = None

    def bind_stream(self, stream):
        next(s for s in self.streams if s['topic'] == stream['topic']).update(stream)

    def write(self, topic, raw, recv_ns):
        self.messages.append((topic, raw, recv_ns))
        return True

    def update_stream_metadata(self, changes):
        self.metadata = changes

    def stats(self):
        counts = {stream['topic']: {'written': 0} for stream in self.streams}
        for topic, *_ in self.messages:
            counts[topic]['written'] += 1
        return {'streams': counts, 'duration_ns': 999 if self.final == 'saved' else None}

    def save(self):
        assert self.final is None
        self.final = 'saved'
        return 'record-' + self.episode_id + '.zip'

    def discard(self):
        assert self.final is None
        self.final = 'discarded'

    def interrupt(self, reason):
        self.final = reason


@pytest.fixture
def card(monkeypatch):
    def open_node(streams, callback, discovery):
        node = SimpleNamespace(destroy_node=lambda: None)
        node.deliver = lambda topic, payload, ns: callback(node, topic, payload, ns)
        node.discover = lambda topic, typ: discovery(node, topic, {
            'ros_type': typ, 'subscription_status': 'subscribed', 'subscription_error': ''})
        node.inputs = streams
        return node

    monkeypatch.setattr(plugin, 'open_node', open_node)
    monkeypatch.setattr(plugin, '_image_frame_id', lambda raw: raw.split(b'|')[0].decode())
    monkeypatch.setattr(plugin, 'Episode', FakeEpisode)
    cfg = {'camera_map': {'/a': mapped('left'), '/b': mapped('right'), '/missing': mapped('rear')},
           'expected_frame_ids': {'/a': 'left_optical'}}
    executor = SimpleNamespace(add_node=lambda node: True, remove_node=lambda node: True)
    return plugin.RecorderPlugin(cfg, executor)


def test_reversed_connections_raw_bytes_and_sparse_cameras(card):
    assert start(card, image('/b'), joint(), image('/a'))['state'] == 'running'
    node = card._node
    assert start(card, image('/a'), image('/b'), joint())['state'] == 'running'
    assert card._node is node
    ident = card.dispatch('recorder', {'action': 'record', 'task': ' 拿起杯子 '})['episode_id']
    ep = card._episode
    assert ep.task == ' 拿起杯子 '
    node.deliver('/b', b'right_optical|untouched', 111)
    node.deliver('/joints', b'[]', 112)
    node.deliver('/a', b'left_optical|untouched', 113)
    assert ep.messages == [('/b', b'right_optical|untouched', 111), ('/joints', b'[]', 112),
                           ('/a', b'left_optical|untouched', 113)]
    assert [(s['topic'], s['cam_key']) for s in ep.streams if 'cam_key' in s] == [
        ('/a', 'left'), ('/b', 'right')]
    saved = card.dispatch('recorder', {'action': 'save'})
    assert saved['episode_id'] == ident
    assert saved['state'] == 'saved' and saved['filename'] == saved['path']
    assert saved['duration_ns'] == 999
    assert saved['written_by_topic'] == {'/a': 1, '/b': 1, '/joints': 1}
    assert ep.metadata['/a']['observed_frame_id'] == 'left_optical'
    assert ep.metadata['/joints']['subscription_status'] == 'subscribed'
    with pytest.raises(ValueError):
        card.dispatch('recorder', {'action': 'discard', 'episode_id': ident})


@pytest.mark.parametrize('wires', [[], [image('/a')], [joint()], [image('/unknown'), joint()]])
def test_no_first_frame_required_and_unused_config_is_ignored(card, wires):
    assert start(card, *wires)['state'] == 'running'
    ident = card.dispatch('recorder', {'action': 'record'})['episode_id']
    assert card._episode.task == ''
    with pytest.raises(ValueError):
        card.dispatch('recorder', {'action': 'record'})
    saved = card.dispatch('recorder', {'action': 'save'})
    assert saved['episode_id'] == ident
    assert saved['state'] == 'saved'
    assert saved['written_by_topic'] == {w['topic']: 0 for w in wires}


def test_camera_identity_conflict_marks_archive_and_keeps_raw_data(card):
    start(card, image('/a'), image('/b'))
    card.dispatch('recorder', {'action': 'record'})
    ep = card._episode
    card._node.deliver('/b', b'first', 100)
    card._node.deliver('/a', b'right_optical', 110)
    with pytest.raises(ValueError):
        start(card, joint())
    card._node.deliver('/a', b'left_optical', 120)
    assert card.dispatch('recorder', {'action': 'save'})['state'] == 'saved'
    assert len(ep.messages) == 3
    assert 'right_optical' in ep.metadata['/a']['identity_error']


def test_unmapped_camera_topic_preserved_without_training_role():
    stream = resolve_streams({'input_bindings': [image('/front')]}, {}, {})['/front']
    assert stream['id_source'] == 'raw_topic' and 'cam_key' not in stream
    wires = [image('/a', 'top'), image('/b', 'top')]
    with pytest.raises(ValueError, match='duplicate'):
        resolve_streams({'input_bindings': wires}, {}, {})
    with pytest.raises(ValueError, match='conflicts'):
        resolve_streams({'input_bindings': wires[:1]}, {'/a': mapped('left')}, {})
    with pytest.raises(ValueError, match='disagree'):
        resolve_streams({'input_bindings': [joint()], 'input_topics': ['/other']}, {}, {})


@pytest.mark.parametrize('actions', [('save', 'discard'), ('save', 'save'), ('discard', 'discard')])
def test_competing_finish_calls_only_succeed_once(card, actions):
    start(card, joint())
    assert card.dispatch('recorder', {'action': 'record'})['state'] == 'recording'
    ep = card._episode
    barrier = threading.Barrier(2)

    def finish(action):
        barrier.wait(timeout=5)
        try:
            return card.dispatch('recorder', {'action': action})['state']
        except ValueError as exc:
            assert 'no active recording' in str(exc)
            return 'error'

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(finish, actions))
    assert set(results) == {'error', ep.final}
    assert ep.final in ('saved', 'discarded')


def test_save_diagnostics_do_not_undo_publication(card, monkeypatch):
    card._cfg['host_data_dir'] = '/mnt/demo'
    start(card, joint())
    ident = card.dispatch('recorder', {'action': 'record'})['episode_id']
    ep = card._episode

    def unavailable():
        raise RuntimeError('unavailable counters')

    monkeypatch.setattr(ep, 'stats', unavailable)
    args = {'action': 'save'}
    response = card.dispatch('recorder', args)
    assert response['state'] == 'saved'
    assert response['host_path'] == '/mnt/demo/' + response['filename']
    assert response['summary_error'] == 'unavailable counters'
    assert response['episode_id'] == ident
    with pytest.raises(ValueError):
        card.dispatch('recorder', args)


def test_standard_core_inputs_and_equivalent_duplicate_wires_are_one_subscription(card):
    result = card.dispatch('recorder', {'action': 'start', 'input_topic': '/a',
                                       'input_topics': ['/a', '/a', '/position']})
    assert [s['topic'] for s in result['topic_in']] == ['/a', '/position']
    assert resolve_streams({'input_bindings': [joint(), joint()]}, {}, {}).keys() == {'/joints'}
    with pytest.raises(ValueError, match='conflicting'):
        resolve_streams({'input_bindings': [image('/a', 'left'), image('/a', 'right')]}, {}, {})
    card._node.discover('/position', 'geometry_msgs/msg/Pose')
    card.dispatch('recorder', {'action': 'record'})
    ep = card._episode
    card._node.deliver('/position', b'original-cdr', 42)
    card._node.discover('/position', 'geometry_msgs/msg/Twist')
    card._node.deliver('/position', b'another-type', 43)
    card.dispatch('recorder', {'action': 'save'})
    assert ep.messages == [('/position', b'original-cdr', 42)]
    assert ep.metadata['/position']['type_mismatch_messages'] == 1


@pytest.mark.parametrize('finish,success', [('save', 'saved'), ('discard', 'discarded')])
def test_single_record_lifecycle_and_utc_identifier(card, finish, success):
    assert card.dispatch('recorder', {'action': 'info'})['available_actions'] == []
    assert start(card, joint())['available_actions'] == ['record']
    for action in ('save', 'discard'):
        with pytest.raises(ValueError):
            card.dispatch('recorder', {'action': action})

    task = {'action': 'record', 'task': 'move the mug'}
    recorded = card.dispatch('recorder', task)
    ident = recorded['episode_id']
    assert datetime.strptime(ident, '%Y%m%dT%H%M%SZ').strftime('%Y%m%dT%H%M%SZ') == ident
    assert recorded['state'] == 'recording'
    assert set(recorded['available_actions']) == {'save', 'discard'}
    with pytest.raises(ValueError):
        card.dispatch('recorder', {'action': finish, 'episode_id': ident})
    with pytest.raises(ValueError):
        card.dispatch('recorder', task)
    with pytest.raises(ValueError):
        card.dispatch('recorder', dict(task, task='other'))
    assert card.dispatch('recorder', {'action': 'info'})['episode_id'] == ident
    response = card.dispatch('recorder', {'action': finish})
    assert response['state'] == success and response['episode_id'] == ident
    assert response['available_actions'] == ['record']
    assert card.dispatch('recorder', {'action': 'info'})['available_actions'] == ['record']
    for action in ('save', 'discard'):
        with pytest.raises(ValueError):
            card.dispatch('recorder', {'action': action})
        with pytest.raises(ValueError):
            card.dispatch('recorder', {'action': action, 'episode_id': ident})
    assert card.dispatch('recorder', {'action': 'record'})['state'] == 'recording'


@pytest.mark.parametrize('action', ['save', 'discard'])
@pytest.mark.parametrize('extra', [
    {'episode_id': '20261202T000000Z'}, {'episode_id': ''}, {'episode_id': None},
    {'task': ['bad']}, {'extra_field': True}, {'input_topic': '/another'}, {'input_topics': []},
])
def test_unexpected_finish_argument_preserves_active_episode(card, action, extra):
    start(card, joint())
    ident = card.dispatch('recorder', {'action': 'record'})['episode_id']
    with pytest.raises(ValueError):
        card.dispatch('recorder', {'action': action, **extra})
    assert card.dispatch('recorder', {'action': 'info'})['episode_id'] == ident
    assert card.dispatch('recorder', {'action': 'save'})['episode_id'] == ident


def test_mcp_schema_and_core_metadata(card):
    tool, = card.get_tools()
    schema = tool['inputSchema']
    actions = schema['x-action-params']
    assert 'x-available-actions' not in schema
    assert [port['format'] for port in tool['topic_in']] == ['*']
    assert 'input_bindings' not in schema['properties']
    assert 'episode_id' not in schema['properties']
    assert actions['record']['params'] == ['task'] and not actions['record']['required']
    for action in ('save', 'discard'):
        assert not actions[action]['params'] and not actions[action]['required']
    start(card, joint())
    metadata = {'instance_id': 'canvas-recorder', '_trace_id': 'core-request-id'}
    for extra in ({'other': 1}, {'episode_id': ''}, {'task': None}, {'task': True}, {'task': False}):
        with pytest.raises(ValueError):
            card.dispatch('recorder', {'action': 'record', **extra})
    assert card.dispatch('recorder', {'action': 'record', **metadata})['state'] == 'recording'
    assert card.dispatch('recorder', {'action': 'discard', **metadata})['state'] == 'discarded'


def test_failed_save_can_retry_without_reopening_or_recording_after_stop(card, monkeypatch):
    start(card, joint())
    ident = card.dispatch('recorder', {'action': 'record'})['episode_id']
    episode = card._episode
    card._node.deliver('/joints', b'before', 10)
    save = episode.save

    def fail():
        raise OSError('archive destination unavailable')

    monkeypatch.setattr(episode, 'save', fail)
    with pytest.raises(OSError, match='unavailable'):
        card.dispatch('recorder', {'action': 'save'})
    assert card.dispatch('recorder', {'action': 'info'})['episode_id'] == ident
    with pytest.raises(ValueError):
        card.dispatch('recorder', {'action': 'record'})
    card._node.deliver('/joints', b'after', 11)
    monkeypatch.setattr(episode, 'save', save)
    response = card.dispatch('recorder', {'action': 'save'})
    assert response['state'] == 'saved' and response['episode_id'] == ident
    assert response['written_by_topic'] == {'/joints': 1}
    with pytest.raises(ValueError):
        card.dispatch('recorder', {'action': 'save'})


def test_two_simultaneous_record_calls_can_open_only_one_episode(card):
    start(card, joint())
    barrier = threading.Barrier(2)

    def record(_):
        barrier.wait(timeout=5)
        try:
            return card.dispatch('recorder', {'action': 'record', 'task': 'same task'})
        except ValueError as exc:
            assert 'already active' in str(exc)
            return {'state': 'error'}

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(record, range(2)))
    assert sorted(r['state'] for r in results) == ['error', 'recording']
    ident = next(r['episode_id'] for r in results if r['state'] == 'recording')
    assert card.dispatch('recorder', {'action': 'discard'})['episode_id'] == ident


@pytest.mark.parametrize('finish,stale_task', [('save', 'hidden task'), ('discard', False)])
def test_stock_canvas_can_submit_resolved_ports_and_hidden_task(card, finish, stale_task):
    start(card, image('/a'), joint())
    # Old canvases can still include topic-like fields on an action call.
    ports = {'input_topic': '/a', 'input_topics': '/joints'}
    original = card.dispatch('recorder', {'action': 'record', 'task': 'false', **ports})
    episode = card._episode
    result = card.dispatch('recorder', {'action': finish, 'task': stale_task, **ports})
    assert result['episode_id'] == original['episode_id']
    assert episode.task == 'false'
    with pytest.raises(ValueError, match='no active recording'):
        card.dispatch('recorder', {'action': finish, 'task': stale_task, **ports})


def test_core_camera_info_only_applies_to_wired_images():
    optics = {'schema': 'motus.camera/1', 'id': 'left', 'topic': '/cam', 'fov_deg': 61}
    source = {'input_bindings': [image('/cam'), joint()],
              'camera_info': {'/cam': optics, '/unwired': {}}}
    streams = resolve_streams(source, {}, {})
    assert streams['/cam']['cam_key'] == 'left'
    assert streams['/cam']['camera_info'] == optics
    assert 'camera_info' not in streams['/joints'] and '/unwired' not in streams
    source['input_bindings'] = [image('/cam', 'right'), joint()]
    with pytest.raises(ValueError, match='conflicting camera_info'):
        resolve_streams(source, {}, {})


def test_business_failure_surfaces_as_top_level_jsonrpc_error(card, monkeypatch):
    import importlib.util
    import io
    import json
    from pathlib import Path
    import sys
    from types import ModuleType

    from utils import logsafe

    monkeypatch.setattr(logsafe, 'install', lambda: None)
    try:
        import rclpy.executors
    except ImportError:
        ros = ModuleType('rclpy')
        ros.executors = ModuleType('rclpy.executors')
        monkeypatch.setitem(sys.modules, 'rclpy', ros)
        monkeypatch.setitem(sys.modules, 'rclpy.executors', ros.executors)
    spec = importlib.util.spec_from_file_location('recorder_http_test_bundle',
                                                  Path(__file__).resolve().parents[1] / 'main.py')
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    bundle = main.PerceptionBundle.__new__(main.PerceptionBundle)
    bundle._plugins = [card]
    main._bundle = bundle
    handler_type = main.make_handler()
    handler = handler_type.__new__(handler_type)
    request = json.dumps({'jsonrpc': '2.0', 'id': 47, 'method': 'tools/call',
                          'params': {'name': 'recorder', 'arguments': {'action': 'save'}}}).encode()
    handler.path = '/mcp'
    handler.headers = {'Content-Length': str(len(request))}
    handler.rfile = io.BytesIO(request)
    sent = []
    handler._send = lambda status, body: sent.append((status, json.loads(body)))
    handler.do_POST()
    (status, response), = sent
    assert status == 200 and response['id'] == 47
    assert 'result' not in response
    assert response['error']['code'] == -32603
    assert 'no active recording' in response['error']['message']
