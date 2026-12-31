"""Card lifecycle with real catalog persistence and a stand-in native process."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import struct
import threading
import time

import pytest

from plugins import pointcloud_slam_plugin as module
from vision_stubs import _FakeExecutor, _FakeNode, _wait_until


def settings():
    return {'cloud_frame': 'sensor', 'child_frame': '{segment_id}_base', 'clock_id': 'ros',
            'child_from_cloud': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            'reserve_bytes': 0}


def arguments():
    return {'action': 'start', 'input_topics': ['/cloud', '/pose'],
            'input_bindings': {'/cloud': 'sensor/pointcloud2', '/pose': 'state/odom'},
            'odom_interfaces': {'/pose': {'schema': 'motus.odom/1', 'slam_pose': {
                'available': True, 'profile': 'motus_slam/1'}}}}


class Session(_FakeNode):
    def __init__(self, odom_topic, cloud_topic, config, *, session_dir,
                 input_contract=None, capture_stop=None, input_registry=None, input_declarations=None):
        super().__init__('fake_native_session')
        self.inputs = (odom_topic, cloud_topic)
        self.directory = Path(session_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / 'native.db'
        with sqlite3.connect(self.database) as db:
            db.executescript('CREATE TABLE Node(id INTEGER); INSERT INTO Node VALUES(1);'
                             'CREATE TABLE Data(id INTEGER); INSERT INTO Data VALUES(1);')
        self.capture_stop = capture_stop
        self.frozen = False
        self.closed = False
        self.before_close = None
        self.failure = None

    def start(self):
        pass

    def freeze_capture(self):
        self.frozen = True

    def close(self):
        self.freeze_capture()
        if self.before_close:
            self.before_close()
        if self.failure:
            raise OSError(self.failure)
        self.closed = True

    def outputs(self):
        return [{'topic': '/pointcloud_slam/map', 'format': 'sensor/mapping'}]

    def status(self):
        return {'backend': 'rtabmap', 'odometry': 'tracking', 'accepted_clouds': 1}

    def artifacts(self):
        assert self.closed
        return {'segments': [{'segment_id': 'run', 'frame_id': 'run_map',
                 'database': str(self.database),
                 'snapshot': struct.pack('<fffBIfff', 1, 2, .5, 3, 1, -1, 2, 3)}],
                'statistics': {'accepted_clouds': 1}}


@pytest.fixture
def card(tmp_path, monkeypatch):
    monkeypatch.setattr(module, '_ARCHIVE_DIR', str(tmp_path))
    monkeypatch.setattr(module, 'RtabmapNode', Session, raising=False)
    monkeypatch.setattr(module, 'require_runtime', lambda: None, raising=False)
    plugin = module.PointCloudSlamPlugin(settings(), _FakeExecutor())
    yield plugin
    if plugin._pending is not None:
        plugin._pending.failure = None
    plugin.shutdown()


def call(card, action, **args):
    return card.dispatch('pointcloud_slam', {'action': action, **args})


def ready(card):
    assert card.dispatch('pointcloud_slam', arguments())['state'] == 'ready'


def capture(card):
    ready(card)
    assert call(card, 'start_mapping', map_name='Hall')['state'] == 'running'
    return card._node


def test_card_starts_mapping_with_cloud_and_existing_odom_without_rgbd(card):
    ready(card)
    info = call(card, 'info')
    assert {item['format'] for item in info['topic_in']} == {
        'sensor/pointcloud2', 'state/odom', 'image/jpeg', 'image/depth-zlib'}
    assert [item['format'] for item in info['topic_in'] if not item.get('optional')] == ['state/odom']
    assert info['backend'] == 'rtabmap'
    assert call(card, 'start_mapping', map_name='Hall')['state'] == 'running'
    assert card._node.inputs == ('/pose', '/cloud')
    assert call(card, 'info')['topic_out'] == card.get_tools()[0]['topic_out']
    assert [port['format'] for port in card.get_tools()[0]['topic_out']] == [
            'sensor/mapping', 'data/json', 'data/navigation-map']


def test_duplicate_start_reports_the_current_mapping_session(card):
    node = capture(card)
    response = call(card, 'start_mapping', map_name='Hall')
    assert response['state'] == 'running'
    assert response['map_name'] == 'Hall'
    assert card._node is node and not node.closed
    other = call(card, 'start_mapping', map_name='Other')
    assert other['state'] == 'error'
    assert 'mapping is already running' in other['message']
    assert card._node is node


def test_action_identifiers_match_canvas_display_names(card):
    tool = card.get_tools()[0]
    action = tool['inputSchema']['properties']['action']
    options = action['oneOf']

    assert [item['const'] for item in options] == action['enum']
    assert all(item['title'] == item['const'] for item in options)

    params = tool['inputSchema']['x-action-params']
    assert set(params) == set(module._ACTIONS)
    assert {name: item['params'] for name, item in params.items()} == module._ACTIONS


def test_legacy_core_roles_use_native_publisher_discovery(card, monkeypatch):
    monkeypatch.setattr(module, 'discover_input_bindings', lambda topics:
        {'/cloud': 'sensor/pointcloud2', '/pose': 'state/odom'})
    assert call(card, 'start', input_topics=['/cloud', '/pose'], input_topic='/cloud')['state'] == 'ready'
    assert len(call(card, 'info')['topic_in']) == 4


def test_missing_native_runtime_prevents_false_ready(card, monkeypatch):
    def missing():
        raise RuntimeError('rtabmap_slam executable unavailable')
    monkeypatch.setattr(module, 'require_runtime', missing)
    result = card.dispatch('pointcloud_slam', arguments())
    assert result['state'] == 'error'
    assert 'rtabmap' in result['message']
    assert not card._executor.nodes


def test_budget_defaults_are_generic_and_not_robot_preset_values(tmp_path):
    # Legacy deployment keys must never replace the connected sensor frame.
    plugin = module.PointCloudSlamPlugin({'robot': 'Bumi'}, _FakeExecutor())
    try:
        assert 'robot' not in plugin._settings()
        assert plugin._settings()['max_working_nodes'] == 3000
        assert plugin._settings()['max_update_ms'] == 3000
        assert 'cloud_frame' not in plugin._settings()
        assert list(plugin.get_tools()[0]['configSchema']['properties']) == ['child_from_cloud', 'force_3dof', 'filter_dynamic_objects']
    finally:
        plugin.shutdown()
    tuned = module.PointCloudSlamPlugin(
        {'robot': 'Bumi', 'max_working_nodes': 1500, 'max_update_ms': 2000},
        _FakeExecutor())
    try:
        assert tuned._settings()['max_working_nodes'] == 1500
        assert tuned._settings()['max_update_ms'] == 2000
        assert 'cloud_frame' not in tuned._settings()
    finally:
        tuned.shutdown()

def test_native_database_save_is_idempotent_and_old_geometry_config_is_not_exposed(card):
    node = capture(card)
    saved = call(card, 'stop_mapping', request_id='save1')
    assert saved['state'] == 'saved'
    assert node.closed and node.destroyed
    replay = call(card, 'stop_mapping', request_id='save1')
    for key in ('state', 'map_id', 'map_name', 'revision', 'request_id'):
        assert replay[key] == saved[key]
    maps = call(card, 'list_maps')['maps']
    assert len(maps) == 1 and maps[0]['name'] == 'Hall'
    assert list(Path(module._ARCHIVE_DIR).glob('maps/*/revisions/*/*.db'))
    props = card.get_tools()[0]['configSchema']['properties']
    assert set(props) == {'child_from_cloud', 'force_3dof', 'filter_dynamic_objects'}


def test_places_use_current_session_and_persist_in_selected_map(card):
    node = capture(card)
    places = [dict(name='入口', segment_id='run', node_id=1, x=2., y=-1., z=.2)]
    node.change_place = lambda name, remove: places if name == '入口' and not remove else []
    original = node.artifacts

    def marked_artifacts():
        data = original()
        data['segments'][0]['places'] = places
        return data

    node.artifacts = marked_artifacts
    for action in ('tag_place', 'untag_place'):
        assert card.get_tools()[0]['inputSchema']['x-action-params'][action]['params'] == ['tag_name']
    assert call(card, 'tag_place', tag_name='入口')['places'] == places
    assert call(card, 'stop_mapping')['state'] == 'saved'
    assert call(card, 'select_map', map_name='Hall')['state'] == 'map_selected'
    packets = card._view.publishers[0].messages
    assert struct.unpack_from('<I', packets[-1], 13)[0] == 1 + 480
    assert struct.unpack_from('<fff', packets[-1], 29) == pytest.approx((2.14, -1., .24))
    assert call(card, 'tag_place', tag_name='旧位置')['state'] == 'error'
    assert call(card, 'untag_place', tag_name='入口')['places'] == []
    assert len(packets[-1]) == 29
    card._close_view()
    assert call(card, 'select_map', map_name='Hall')['state'] == 'map_selected'
    assert len(card._view.publishers[0].messages[-1]) == 29


def test_old_annotation_setting_does_not_prevent_project_start(card):
    plugin = module.PointCloudSlamPlugin({**settings(), 'map_plane': 'xy'}, _FakeExecutor())
    try:
        ready(plugin)
        assert 'map_plane' not in plugin._settings()
        assert call(plugin, 'config', map_plane='xy')['state'] == 'configured'
    finally:
        plugin.shutdown()


def test_project_stop_acknowledges_before_native_close_and_preserves_saving_state(card):
    node = capture(card)
    entered, release = threading.Event(), threading.Event()
    node.before_close = lambda: (entered.set(), release.wait(5))
    try:
        before = time.monotonic()
        result = call(card, 'stop')
        assert time.monotonic() - before < .5
        assert result['state'] == 'idle' and result['capture_stopped'] is True
        assert node.frozen and entered.wait(1)
        assert call(card, 'info')['save_state'] == 'saving'
        assert card.dispatch('pointcloud_slam', arguments())['state'] == 'error'
        assert call(card, 'stop')['save_state'] == 'saving'
    finally:
        release.set()
    card.stop()
    assert call(card, 'info')['save_state'] == 'saved'


def test_failed_save_retains_staging_database_for_retry(card):
    node = capture(card)
    node.failure = 'database finalization failed'
    result = call(card, 'stop_mapping', request_id='retry1')
    assert result['state'] == 'error'
    assert card._pending is node and node.database.exists()
    assert call(card, 'start_mapping', map_name='Other')['state'] == 'error'
    with pytest.raises(RuntimeError, match='finalization'):
        card.shutdown()
    node.failure = None
    saved = call(card, 'stop_mapping', request_id='retry1')
    assert saved['state'] == 'saved'
    assert len(call(card, 'list_maps')['maps']) == 1


def test_new_project_start_saves_stale_mapping_before_repreparing(card):
    # Intelligent control may stop without calling this card's stop action.
    old_session = capture(card)
    result = card.dispatch('pointcloud_slam', arguments())
    assert result['state'] == 'ready'
    assert old_session.closed and old_session.destroyed
    assert call(card, 'list_maps')['maps'][0]['name'] == 'Hall'
    assert call(card, 'info')['state'] == 'ready'
    assert call(card, 'start_mapping', map_name='Second')['state'] == 'running'


def test_crashed_writer_retains_session_and_allows_a_new_project(card):
    session = capture(card)

    def crashed():
        raise module.NativeWriterExited('RTAB-Map exited before graceful stop (exit -6)')

    session.before_close = crashed
    result = card.dispatch('pointcloud_slam', arguments())
    assert result['state'] == 'error' and str(session.directory) in result['message']
    assert 'retry stop_mapping' not in result['message']
    assert session.database.exists() and session.destroyed
    assert call(card, 'list_maps')['maps'] == []
    assert call(card, 'stop_mapping')['state'] == 'error'
    assert card.dispatch('pointcloud_slam', arguments())['state'] == 'ready'
    assert call(card, 'start_mapping', map_name='Second')['state'] == 'running'
    assert session.database.exists()


def test_new_project_start_retries_prior_failed_save(card):
    session = capture(card)
    session.failure = 'transient close error'
    assert call(card, 'stop_mapping', request_id='previous')['state'] == 'error'
    assert session.database.exists()
    session.failure = None
    result = card.dispatch('pointcloud_slam', arguments())
    assert result['state'] == 'ready'
    assert session.closed
    assert call(card, 'list_maps')['maps'][0]['name'] == 'Hall'


@pytest.mark.parametrize('removed', ['abandon_pending', 'operation_status'])
def test_removed_actions_are_neither_advertised_nor_dispatched(card, removed):
    schema = card.get_tools()[0]['inputSchema']
    assert removed not in schema['properties']['action']['enum']
    assert removed not in schema['x-action-params']
    assert call(card, removed) is None


def test_rejected_configuration_does_not_poison_the_previous_valid_extrinsic(card):
    ready(card)
    assert call(card, 'config', child_from_cloud='invalid')['state'] == 'error'
    # The rejected value never entered the config, so the previous valid
    # matrix is still what mapping uses.
    assert call(card, 'start_mapping', map_name='Hall')['state'] == 'running'
    assert card._node is not None


@pytest.mark.parametrize('interfaces', [
    ['invalid'],
    {'/pose': 'invalid'},
    {'/pose': {'slam_pose': 'invalid'}},
    {'/pose': {'schema': 'motus.odom/1',
               'slam_pose': {'available': False, 'profile': 'motus_slam/1'}}},
    {'/pose': {'schema': 'motus.odom/1',
               'slam_pose': {'available': True, 'profile': 'pose_drift/1'}}},
])
def test_malformed_explicit_capability_returns_error_without_starting(card, interfaces):
    result = card.dispatch('pointcloud_slam', {**arguments(), 'odom_interfaces': interfaces})
    if not isinstance(interfaces, dict):
        assert result['state'] == 'error'
    else:
        assert result['state'] == 'ready'
        assert call(card, 'start_mapping', map_name='NumericPose')['state'] == 'running'


@pytest.mark.parametrize('interfaces_present', [False, True])
def test_missing_odom_capability_is_pending_not_malformed(card, interfaces_present):
    args = arguments()
    if interfaces_present:
        args['odom_interfaces'] = {}
    else:
        args.pop('odom_interfaces')
    result = card.dispatch('pointcloud_slam', args)
    assert result['state'] == 'ready'
    diagnostic = call(card, 'info')['input_diagnostics']
    assert any(item['field'] == 'odom_interface' for item in diagnostic)
    assert not card._executor.nodes


def test_running_configuration_replay_cannot_change_mapping_or_poison_save(card):
    node = capture(card)
    assert call(card, 'config', child_from_cloud='invalid')['state'] == 'error'
    assert card._node is node
    assert call(card, 'stop_mapping', request_id='save')['state'] == 'saved'


@pytest.mark.parametrize('phase', ['mapping', 'pending', 'saving'])
def test_stale_canvas_configuration_replay_is_noop_through_mapping_and_save(card, phase):
    node = capture(card)
    original = card._config
    entered, release = threading.Event(), threading.Event()
    if phase == 'pending':
        node.failure = 'retryable save failure'
        assert call(card, 'stop_mapping', request_id='replay')['state'] == 'error'
        node.failure = None
    elif phase == 'saving':
        node.before_close = lambda: (entered.set(), release.wait(5))
        assert call(card, 'stop_mapping', request_id='replay', background=True)['state'] == 'working'
        assert entered.wait(1)
    try:
        # A stale saved-canvas robot (and removed keys) is ignored and cannot
        # alter active deployment settings while a map session is live.
        result = call(card, 'config', robot='Bumi', input_policy='experimental',
                      preview_enabled=True, instance_id='existing-slam-card')
        assert result['state'] == 'configured'
        assert result['config'] == original
        assert card._config is original
        assert 'robot' not in card._config
        assert (card._node or card._pending) is node
    finally:
        release.set()
        if phase == 'pending' and card._pending is not None:
            call(card, 'stop_mapping', request_id='replay')
    if phase == 'saving':
        assert _wait_until(lambda: call(card, 'info', request_id='replay')['state'] == 'saved')
        saved = call(card, 'info', request_id='replay')
    else:
        saved = call(card, 'stop_mapping', request_id='replay')
    assert saved['state'] == 'saved'
    assert call(card, 'list_maps')['maps'][0]['id'] == saved['map_id']
    assert call(card, 'start_mapping', map_name='After replay')['state'] == 'running'


@pytest.mark.parametrize('pending', [False, True])
def test_active_extrinsic_change_is_rejected_without_poisoning_valid_settings(card, pending):
    node = capture(card)
    original = dict(card._config)
    if pending:
        node.failure = 'retryable save failure'
        assert call(card, 'stop_mapping', request_id='unchanged')['state'] == 'error'
        node.failure = None
    matrix = json.dumps([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    assert call(card, 'config', child_from_cloud=matrix)['state'] == 'error'
    assert card._config == original
    assert call(card, 'stop_mapping', request_id='unchanged')['state'] == 'saved'
    assert call(card, 'start_mapping', map_name='Still valid')['state'] == 'running'


@pytest.mark.parametrize('pending', [False, True])
def test_stale_canvas_robot_is_ignored_even_while_mapping(card, pending):
    node = capture(card)
    original = dict(card._config)
    if pending:
        node.failure = 'retryable save failure'
        assert call(card, 'stop_mapping', request_id='stale')['state'] == 'error'
        node.failure = None
    assert call(card, 'config', robot='Bumi', input_policy='experimental',
                clock_relation_verified=True)['state'] == 'configured'
    assert card._config == original and 'robot' not in card._config
    assert call(card, 'stop_mapping', request_id='stale')['state'] == 'saved'
    assert call(card, 'start_mapping', map_name='Still valid')['state'] == 'running'


def test_native_revision_records_input_provenance_without_policy_flags(card):
    capture(card)
    saved = call(card, 'stop_mapping', request_id='evidence')
    path = Path(module._ARCHIVE_DIR) / 'maps' / saved['map_id'] / '1.json'
    resolved = json.loads(path.read_text())['resolved']
    assert resolved['resolved_inputs'] == {}
    assert 'input_validation' not in resolved
    assert 'extrinsic_calibrated' not in resolved and 'clock_relation_verified' not in resolved


def test_saving_displayed_defaults_preserves_loaded_resource_budgets():
    plugin = module.PointCloudSlamPlugin({**settings(), 'max_cloud_points': 20000,
                                          'preview_interval_s': 2}, _FakeExecutor())
    try:
        props = plugin.get_tools()[0]['configSchema']['properties']
        assert set(props) == {'child_from_cloud', 'force_3dof', 'filter_dynamic_objects'}
        displayed = {key: value['default'] for key, value in props.items() if 'default' in value}
        result = call(plugin, 'config', **displayed)
        assert result['state'] == 'configured'
        assert result['config']['max_cloud_points'] == 20000
        assert result['config']['preview_interval_s'] == 2
        # Frame values come from deployment config or live inputs, not stale canvas fields.
        assert result['config']['cloud_frame'] == 'sensor'
    finally:
        plugin.shutdown()


def test_legacy_robot_name_cannot_override_explicit_installation_geometry(card):
    plugin = module.PointCloudSlamPlugin({**settings(), 'robot': 'Bumi'}, _FakeExecutor())
    try:
        assert 'robot' not in plugin._config
        assert plugin._settings()['cloud_frame'] == 'sensor'
        assert plugin._settings()['child_from_cloud'] == settings()['child_from_cloud']
        assert call(plugin, 'config', child_from_cloud='invalid', robot='Bumi')['state'] == 'error'
        assert call(plugin, 'config', robot='Tianyi')['state'] == 'configured'
        assert plugin._settings()['child_from_cloud'] == settings()['child_from_cloud']
        ready(plugin)
    finally:
        plugin.shutdown()

def test_stale_robot_canvas_value_has_no_effect_on_geometry(card):
    plugin = module.PointCloudSlamPlugin({**settings(), 'robot': 'Bumi'}, _FakeExecutor())
    try:
        result = call(plugin, 'config', robot='其他')
        assert result['state'] == 'configured'
        assert 'robot' not in plugin._config
        assert plugin._settings()['cloud_frame'] == 'sensor'
        assert plugin._settings()['child_frame'] == '{segment_id}_base'
        assert plugin._settings()['clock_id'] == 'ros'
        assert plugin._settings()['child_from_cloud'] == settings()['child_from_cloud']
        ready(plugin)
    finally:
        plugin.shutdown()

@pytest.mark.parametrize('robot', ['G1', 'Tianyi'])
def test_retired_robot_selector_does_not_supply_missing_runtime_inputs(card, robot, monkeypatch):
    plugin = module.PointCloudSlamPlugin({'robot': robot}, _FakeExecutor())
    def no_live_inputs(*args, **kwargs):
        raise ValueError('tracking odometry and capture-timed PointCloud2 unavailable')
    monkeypatch.setattr(module, 'discover_runtime_geometry', no_live_inputs)
    try:
        assert plugin.dispatch('pointcloud_slam', arguments())['state'] == 'ready'
        assert 'robot' not in plugin._config
        result = call(plugin, 'start_mapping', map_name='Hall')
        assert result['state'] == 'error'
        assert 'tracking odometry' in result['message']
        assert plugin._node is None
        assert call(plugin, 'config', robot='Bumi')['state'] == 'configured'
        assert 'robot' not in plugin._config
    finally:
        plugin.shutdown()

def test_unknown_deployment_robot_is_ignored():
    # Deprecated robot model selectors are ignored rather than required.
    plugin = module.PointCloudSlamPlugin({'robot': 'unknown'}, _FakeExecutor())
    try:
        assert 'robot' not in plugin._settings()
        assert plugin.get_tools()[0]['topic_out'][0]['format'] == 'sensor/mapping'
    finally:
        plugin.shutdown()

def test_stale_canvas_robot_cannot_move_a_ready_deployment_preset(card):
    plugin = module.PointCloudSlamPlugin({**settings(), 'robot': 'Bumi'}, _FakeExecutor())
    try:
        ready(plugin)
        assert call(plugin, 'config', robot='G1')['state'] == 'configured'
        assert 'robot' not in plugin._config
        assert plugin._settings()['cloud_frame'] == 'sensor'
        assert call(plugin, 'start_mapping', map_name='Hall')['state'] == 'running'
    finally:
        plugin.shutdown()

def test_stale_canvas_robot_cannot_change_the_其他_deployment(card):
    result = call(card, 'config', robot='Bumi')
    assert result['state'] == 'configured'
    assert 'robot' not in result['config']
    assert result['config']['cloud_frame'] == 'sensor'
    assert card.dispatch('pointcloud_slam', arguments())['state'] == 'ready'


@pytest.mark.parametrize('action', ['start', 'stop', 'info', 'config'])
def test_core_json_schema_validation_accepts_lifecycle_actions(card, action):
    jsonschema = pytest.importorskip('jsonschema')
    jsonschema.validate({'action': action}, card.get_tools()[0]['inputSchema'])


@pytest.mark.parametrize('manual_pending', [False, True])
def test_project_stop_preserves_acknowledged_save_request_id(card, monkeypatch, manual_pending):
    capture(card)
    entered, release = threading.Event(), threading.Event()
    if manual_pending:
        original = card._dispatch
        def paused(action, args):
            if action == 'stop_mapping':
                entered.set()
                assert release.wait(5)
            return original(action, args)
        monkeypatch.setattr(card, '_dispatch', paused)
        assert call(card, 'stop_mapping', request_id='manual', background=True)['state'] == 'working'
        assert entered.wait(1)
    try:
        ack = call(card, 'stop')
        request = ack['save_result']['request_id']
    finally:
        release.set()
    card.stop()
    assert call(card, 'info')['save_result']['request_id'] == request
    assert call(card, 'info', request_id=request)['state'] == 'saved'


def test_later_mapping_does_not_reuse_completed_background_save_id(card):
    capture(card)
    assert call(card, 'stop_mapping', request_id='first', background=True)['state'] == 'working'
    assert _wait_until(lambda: call(card, 'info', request_id='first')['state'] == 'saved')
    assert call(card, 'start_mapping', map_name='Other')['state'] == 'running'
    ack = call(card, 'stop')
    card.stop()
    assert ack['save_result']['request_id'] != 'first'
    assert call(card, 'info')['save_state'] == 'saved'
    assert len(call(card, 'list_maps')['maps']) == 2


def test_stop_during_later_constructor_does_not_inherit_previous_map_save_id(card, monkeypatch):
    capture(card)
    assert call(card, 'stop_mapping', request_id='first')['state'] == 'saved'
    entered, release = threading.Event(), threading.Event()
    class SlowSession(Session):
        def __init__(self, *args, **kwargs):
            entered.set()
            assert release.wait(5)
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(module, 'RtabmapNode', SlowSession)
    starter = threading.Thread(target=lambda: call(card, 'start_mapping', map_name='Second'))
    starter.start()
    try:
        assert entered.wait(1)
        ack = call(card, 'stop')
    finally:
        release.set()
        starter.join(2)
        card.stop()
    assert ack['save_result']['request_id'] != 'first'
    assert call(card, 'info')['save_state'] == 'saved'
    assert len(call(card, 'list_maps')['maps']) == 2


def test_stop_before_later_mapping_admission_cancels_constructor(card, monkeypatch):
    from plugins import pointcloud_slam_library as library
    capture(card)
    assert call(card, 'stop_mapping', request_id='first')['state'] == 'saved'
    entered, release = threading.Event(), threading.Event()
    original = library.map_entries
    pause = [True]
    def slow(root):
        if pause[0]:
            pause[0] = False
            entered.set()
            assert release.wait(5)
        return original(root)
    monkeypatch.setattr(library, 'map_entries', slow)
    results = []
    starter = threading.Thread(target=lambda: results.append(call(card, 'start_mapping', map_name='Canceled')))
    starter.start()
    try:
        assert entered.wait(1)
        call(card, 'stop')
    finally:
        release.set()
        starter.join(2)
        card.stop()
    assert results[0]['state'] == 'idle'
    assert call(card, 'info')['save_state'] == 'saved'
    assert len(call(card, 'list_maps')['maps']) == 1


def test_saved_view_opened_after_project_stop_is_visible_and_closes_on_repeated_stop(card):
    capture(card)
    call(card, 'stop')
    card.stop()
    saved = call(card, 'list_maps')['maps'][0]
    selected = call(card, 'select_map', map_name=saved['name'])
    assert selected == {'state': 'map_selected', 'map_id': saved['id'], 'map_name': saved['name'], 'revision': saved['revision']}
    info_out = call(card, 'info')['topic_out']
    assert info_out and info_out[0]['format'] == 'sensor/mapping'
    view = card._view
    call(card, 'stop')
    card.stop()
    assert card._view is None and view.destroyed


def test_project_stop_cancels_mapping_constructor_that_has_not_returned(card, monkeypatch):
    ready(card)
    entered, release = threading.Event(), threading.Event()
    class SlowSession(Session):
        def __init__(self, *args, **kwargs):
            entered.set()
            assert release.wait(5)
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(module, 'RtabmapNode', SlowSession)
    results = []
    starter = threading.Thread(target=lambda: results.append(call(card, 'start_mapping', map_name='Late')))
    starter.start()
    try:
        assert entered.wait(1)
        before = time.monotonic()
        result = call(card, 'stop')
        assert time.monotonic() - before < .5
        assert result['capture_stopped'] is True
    finally:
        release.set()
        starter.join(2)
        card.stop()
    assert results[0]['state'] == 'idle'
    assert not card._executor.nodes and card._node is None


def test_shutdown_waits_for_manual_database_save_without_holding_plugin_lock(card):
    node = capture(card)
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    node.before_close = lambda: (entered.set(), release.wait(5))
    saving = threading.Thread(target=lambda: call(card, 'stop_mapping', request_id='manual'))
    closing = threading.Thread(target=lambda: (card.shutdown(), closed.set()))
    saving.start()
    try:
        assert entered.wait(1)
        closing.start()
        assert not closed.wait(.05)
    finally:
        release.set()
        saving.join(2)
        closing.join(2)
    assert closed.is_set() and node.destroyed
    assert len(call(card, 'list_maps')['maps']) == 1


def test_fresh_card_can_view_native_map_without_requiring_backend_or_live_inputs(card, monkeypatch):
    capture(card)
    saved = call(card, 'stop_mapping', request_id='save')
    def missing():
        raise RuntimeError('backend unavailable')
    monkeypatch.setattr(module, 'require_runtime', missing)
    fresh = module.PointCloudSlamPlugin({}, _FakeExecutor())
    try:
        selected = call(fresh, 'select_map', map_name=saved['map_name'])
        assert selected['state'] == 'map_selected' and 'tracking' not in selected
        assert fresh._view is not None
        assert call(fresh, 'info')['topic_out'][0]['format'] == 'sensor/mapping'
    finally:
        fresh.shutdown()


@pytest.mark.parametrize('stop_method', ['dispatch', 'stop', 'shutdown'])
def test_stop_waits_for_view_already_admitted_before_selection_lock(card, monkeypatch, stop_method):
    capture(card)
    call(card, 'stop')
    card.stop()
    saved = call(card, 'list_maps')['maps'][0]
    entered, release = threading.Event(), threading.Event()
    original = card._dispatch
    def paused(action, args):
        if action == 'select_map':
            entered.set()
            assert release.wait(5)
        return original(action, args)
    monkeypatch.setattr(card, '_dispatch', paused)
    select = threading.Thread(target=lambda: call(card, 'select_map', map_name=saved['name']))
    select.start()
    assert entered.wait(1)
    finished = threading.Event()
    stop = threading.Thread(target=lambda: (call(card, 'stop') if stop_method == 'dispatch'
        else getattr(card, stop_method)(), finished.set()))
    stop.start()
    try:
        if stop_method == 'dispatch':
            assert finished.wait(.5)
        else:
            assert not finished.wait(.05)
        assert call(card, 'select_map', map_name=saved['name'])['state'] == 'error'
    finally:
        release.set()
        select.join(2)
        stop.join(2)
        card.stop()
    assert not card._executor.nodes and card._view is None


def test_canvas_config_surface_is_child_from_cloud_only(card):
    props = card.get_tools()[0]['configSchema']['properties']
    assert list(props) == ['child_from_cloud', 'force_3dof', 'filter_dynamic_objects']
    assert props['child_from_cloud']['scope'] == 'instance'
    assert props['child_from_cloud']['title'] and props['child_from_cloud']['description']
    assert props['force_3dof']['type'] == 'boolean' and props['force_3dof']['default'] is True
    assert call(card, 'config', force_3dof=False)['config']['force_3dof'] is False
    assert call(card, 'config', force_3dof=True)['config']['force_3dof'] is True
    assert call(card, 'config', force_3dof='yes')['state'] == 'error'
    assert 'advanced' not in props['child_from_cloud']
    for removed in ('robot', 'cloud_frame', 'child_frame', 'clock_id', 'voxel_size_m',
                    'max_working_nodes', 'max_update_ms', 'preview_interval_s',
                    'preview_max_points', 'input_policy', 'clock_relation_verified',
                    'extrinsic_calibrated'):
        assert removed not in props


def test_retired_and_stale_canvas_config_keys_are_ignored_not_fatal(card):
    original = deepcopy(card._config)
    result = call(card, 'config', robot='Bumi', input_policy='experimental',
                  clock_relation_verified=True, extrinsic_calibrated=False,
                  preview_enabled=True, cloud_frame='old')
    assert result['state'] == 'configured'
    assert result['config'] == original
    assert 'robot' not in result['config']
    for key in ('input_policy', 'clock_relation_verified', 'extrinsic_calibrated', 'preview_enabled'):
        assert key not in card._config


def test_deployment_resource_overrides_survive_stale_canvas_robot(card):
    plugin = module.PointCloudSlamPlugin({**settings(), 'max_gap_ms': 123,
                                          'voxel_size_m': .05,
                                          'preview_max_points': 20000}, _FakeExecutor())
    props = plugin.get_tools()[0]['configSchema']['properties']
    assert set(props) == {'child_from_cloud', 'force_3dof', 'filter_dynamic_objects'}
    displayed = {key: value['default'] for key, value in props.items() if 'default' in value}
    try:
        assert plugin._settings()['max_gap_ms'] == 123
        assert call(plugin, 'config', **displayed)['state'] == 'configured'
        assert plugin._settings()['max_gap_ms'] == 123
        # A stale robot-model field is ignored; deployment overrides remain authoritative.
        assert call(plugin, 'config', robot='Bumi')['state'] == 'configured'
        assert 'robot' not in plugin._config
        assert plugin._settings()['max_gap_ms'] == 123
        assert plugin._settings()['voxel_size_m'] == .05
        assert plugin._settings()['preview_max_points'] == 20000
    finally:
        plugin.shutdown()


def test_missing_frames_and_extrinsic_fail_at_mapping_start_only(tmp_path, monkeypatch):
    monkeypatch.setattr(module, '_ARCHIVE_DIR', str(tmp_path))
    monkeypatch.setattr(module, 'RtabmapNode', Session, raising=False)
    monkeypatch.setattr(module, 'require_runtime', lambda: None, raising=False)
    def no_samples(*args, **kwargs):
        raise ValueError('cloud_frame cannot be inferred without valid live data')
    monkeypatch.setattr(module, 'discover_runtime_geometry', no_samples)
    card = module.PointCloudSlamPlugin({}, _FakeExecutor())
    try:
        assert call(card, 'config', child_from_cloud=json.dumps(settings()['child_from_cloud']))['state'] == 'configured'
        assert card.dispatch('pointcloud_slam', arguments())['state'] == 'ready'
        result = call(card, 'start_mapping', map_name='Hall')
        assert result['state'] == 'error' and 'cloud_frame' in result['message']
        assert card._node is None
    finally:
        card.shutdown()
    def no_mount(*args, **kwargs):
        raise ValueError('child_from_cloud requires measured sensor mounting')
    monkeypatch.setattr(module, 'discover_runtime_geometry', no_mount)
    framed = module.PointCloudSlamPlugin(
        {'cloud_frame': 'sensor', 'child_frame': '{segment_id}_base', 'clock_id': 'ros'},
        _FakeExecutor())
    try:
        assert framed.dispatch('pointcloud_slam', arguments())['state'] == 'ready'
        result = call(framed, 'start_mapping', map_name='Hall')
        assert result['state'] == 'error' and 'child_from_cloud' in result['message']
    finally:
        framed.shutdown()

def test_input_metadata_route_still_prepares_and_starts(card):
    from test_pointcloud_slam_input import declarations
    declared = declarations()
    metadata = {'/pose': declared['/o'], '/cloud': declared['/c']}
    metadata['/pose'] = {**metadata['/pose'], 'topic': '/pose'}
    metadata['/cloud'] = {**metadata['/cloud'], 'topic': '/cloud'}
    for port in metadata.values():
        port['clock'] = {'mapping': 'shared_camera_mapper', 'verified': True, 'uncertainty_ns': 10}
    metadata['/cloud']['extrinsic']['calibrated'] = True
    result = card.dispatch('pointcloud_slam', {**arguments(), 'input_metadata': metadata})
    assert result['state'] == 'ready'
    settings = card._settings()
    assert settings['cloud_frame'] == 'camera'
    assert settings['child_frame'] == 'body'
    assert settings['clock_id'] == 'clock'
    assert call(card, 'start_mapping', map_name='Declared')['state'] == 'running'
    assert 'input_validation' not in call(card, 'info')


def test_manual_matrix_priority_survives_live_producer_sidecars(card):
    from test_pointcloud_slam_input import declarations
    from test_pointcloud_slam_stream import stream,odom
    from test_pointcloud_slam_dynamic import tf_packet
    manual=settings()['child_from_cloud'];manual[0][3]=.6
    assert call(card,'config',child_from_cloud=manual)['state']=='configured'
    values=declarations()
    metadata={'/pose':values['/o'],'/cloud':values['/c']}
    assert card.dispatch('pointcloud_slam',{**arguments(),'input_metadata':metadata})['state']=='ready'
    selected=card._settings()
    s=stream(input_contract=card._resolved_inputs,child_from_cloud=selected['child_from_cloud'],
             extrinsic_mode=selected['extrinsic_mode'])
    s.odom(odom(1000),now=1.)
    s.cloud_metadata(tf_packet(1000,x=2),now=1.)
    s.cloud(1_000_000_000,'camera',[[1,0,0]],now=1.)
    assert len(s.accepted)==1 and s.accepted[0].child_from_cloud[0,3]==.6



def test_initializing_source_declarations_do_not_block_project_start(card):
    args = arguments()
    args['input_metadata'] = {}
    args['odom_interfaces'] = {}
    result = card.dispatch('pointcloud_slam', args)
    assert result['state'] == 'ready'
    assert card._resolved_inputs is None
    diagnostics = call(card, 'info')['input_diagnostics']
    assert {d['field'] for d in diagnostics} >= {'odom_interface', 'input_metadata'}
    # Session geometry was provided through the unchanged deployment config.
    assert call(card, 'start_mapping', map_name='Initializing')['state'] == 'running'


def test_different_clock_labels_do_not_gate_project_start(card):
    from test_pointcloud_slam_input import declarations
    declared = declarations()
    pose = {**declared['/o'], 'topic': '/pose'}
    cloud = {**declared['/c'], 'topic': '/cloud', 'clock_id': 'different_clock'}
    result = card.dispatch('pointcloud_slam', {
        **arguments(), 'input_metadata': {'/pose': pose, '/cloud': cloud}})
    assert result['state'] == 'ready'
    assert call(card, 'start_mapping', map_name='ProducerAligned')['state'] == 'running'


def test_retired_robot_selector_does_not_affect_legacy_core(card, monkeypatch):
    # Old deployment robot names are ignored; explicit geometry stays valid.
    plugin = module.PointCloudSlamPlugin({**settings(), 'robot': 'Bumi'}, _FakeExecutor())
    try:
        monkeypatch.setattr(module, 'discover_input_bindings', lambda topics:
                            {'/cloud': 'sensor/pointcloud2', '/pose': 'state/odom'})
        assert call(plugin, 'start', input_topics=['/cloud', '/pose'])['state'] == 'ready'
        assert plugin._legacy_core is True
        assert call(plugin, 'info')['input_compatibility']['mode'] == 'legacy_core'
        assert call(plugin, 'start_mapping', map_name='Legacy')['state'] == 'running'
        session = plugin._session_settings
        assert session['cloud_frame'] == 'sensor'
        assert session['child_frame'] == '{segment_id}_base'
        assert session['clock_id'] == 'ros'
        assert session['child_from_cloud'] == settings()['child_from_cloud']
        assert 'robot' not in session
    finally:
        plugin.shutdown()

def test_retired_robot_selector_is_ignored_on_replay(card):
    plugin = module.PointCloudSlamPlugin({'robot': 'Bumi'}, _FakeExecutor())
    try:
        props = plugin.get_tools()[0]['configSchema']['properties']
        assert set(props) == {'child_from_cloud', 'force_3dof', 'filter_dynamic_objects'}
        assert 'default' not in props['child_from_cloud']
        result = call(plugin, 'config', robot='G1', input_policy='experimental',
                      max_frames=5, clock_relation_verified=False)
        assert result['state'] == 'configured'
        assert 'robot' not in result['config']
        assert 'cloud_frame' not in result['config']
        assert 'input_policy' not in result['config']
    finally:
        plugin.shutdown()

def test_stable_mapping_output_for_live_and_saved_views(card):
    from plugins.pointcloud_slam_navigation_ros import MAP_TOPIC
    from plugins.pointcloud_slam_preview import PREVIEW_TOPIC
    expected = card.get_tools()[0]['topic_out']
    assert [(port['topic'], port['format']) for port in expected] == [
        (PREVIEW_TOPIC, 'sensor/mapping'), ('/pointcloud_slam/status', 'data/json'),
        (MAP_TOPIC, 'data/navigation-map')]
    assert call(card, 'info')['topic_out'] == expected
    assert card.dispatch('pointcloud_slam', arguments())['topic_out'] == expected
    running = call(card, 'start_mapping', map_name='Hall')
    assert running['topic_out'] == expected
    assert call(card, 'select_map', map_name='Missing')['state'] == 'error'
    saved = call(card, 'stop_mapping')
    assert saved['state'] == 'saved'
    selected = call(card, 'select_map', map_name=saved['map_name'])
    assert selected['state'] == 'map_selected'
    assert card._view.segment_count == 1
    assert card._view.publishers[0].topic == PREVIEW_TOPIC
    assert call(card, 'info')['topic_out'] == expected
    previous_view = card._view
    # Starting another session switches back to the live stream.
    resumed = call(card, 'start_mapping', map_name='Next')
    assert resumed['state'] == 'running' and resumed['topic_out'] == expected
    assert previous_view.destroyed and card._view is None
    assert call(card, 'info')['topic_out'] == expected
    assert 'closed_topics' not in resumed


def test_bundle_publishes_slam_status_through_mapping_and_saved_view(card, monkeypatch):
    from main import PerceptionBundle

    timers = {}
    create_timer = _FakeNode.create_timer

    def record_timer(node, interval, callback):
        timer = create_timer(node, interval, callback)
        timers[node] = timer
        return timer

    monkeypatch.setattr(_FakeNode, 'create_timer', record_timer)
    executor = _FakeExecutor()
    bundle = PerceptionBundle({'plugins': {'pointcloud_slam': {'enabled': True, **settings()}}}, executor)
    try:
        plugin = next(p for p in bundle._plugins if p.PREFIX == 'pointcloud_slam')
        tool = next(t for t in bundle.get_all_tools() if t['name'] == 'pointcloud_slam')
        topic = tool['topic_out'][1]['topic']
        node, publisher = next((n, p) for n in executor.nodes for p in n.publishers if p.topic == topic)
        timer = timers[node]
        assert timer.interval == 1

        def sample():
            timer.callback()
            return json.loads(publisher.messages[-1])

        idle = sample()
        assert idle['state'] == 'idle'
        assert idle['relocalization']['can_attempt'] is False
        ready(plugin)
        assert sample()['state'] == 'ready'

        session = capture(plugin)
        health = {'odometry': 'lost', 'cloud': 'active', 'integration': 'waiting_for_tracking',
                  'admitted_frames': 3, 'native_updates': 0, 'backend_progress': {'state': 'processing'}}
        monkeypatch.setattr(session, 'status', lambda: health)
        waiting = sample()
        assert (waiting['state'], waiting['map_name'], waiting['odometry']) == ('running', 'Hall', 'lost')
        assert waiting['admitted_frames'] == 3 and waiting['native_updates'] == 0
        assert waiting['relocalization']['can_attempt'] is False

        health.update(native_updates=1, native_recovery_fresh=True,
                      backend_progress={'state': 'responsive_without_new_nodes', 'connected_nodes': 1},
                      native_recovery={'state': 'searching', 'relocalizations': 0})
        searching = sample()['relocalization']
        assert searching['state'] == 'searching' and searching['can_attempt'] is True
        assert searching['localized'] is False

        health['native_recovery'] = {'state': 'localized', 'relocalizations': 1, 'relocalization_source': 'scan'}
        localized = sample()['relocalization']
        assert localized['localized'] is True and localized['successes'] == 1 and localized['source'] == 'scan'

        health['native_recovery_fresh'] = False
        stale = sample()['relocalization']
        assert stale['state'] == 'localized' and stale['fresh'] is False
        assert stale['can_attempt'] is None and stale['localized'] is None

        health.update(state='storage_limit', capture_stopped=True, stop_reason='map disk budget reached')
        session.capture_stop.set()
        stopped = sample()
        assert stopped['state'] == 'storage_limit' and stopped['reason'] == health['stop_reason']
        assert stopped['relocalization']['can_attempt'] is False and stopped['relocalization']['localized'] is False

        saving = []
        session.before_close = lambda: saving.append(sample()['state'])
        saved = call(plugin, 'stop_mapping')
        assert saving and set(saving) == {'saving'}
        assert sample()['save_state'] == 'saved'
        call(plugin, 'select_map', map_name='Hall')
        archive = sample()
        assert archive['state'] == 'map_selected' and archive['map_id'] == saved['map_id']
        assert archive['map_name'] == 'Hall' and archive['revision'] == saved['revision']
        assert archive['relocalization']['state'] == 'unavailable'
        assert archive['relocalization']['can_attempt'] is False and archive['relocalization']['localized'] is False
    finally:
        bundle.shutdown()
    assert not executor.nodes and node.destroyed
    count = len(publisher.messages)
    timer.callback()
    assert len(publisher.messages) == count


def test_reselect_saved_map_is_idempotent_and_renames_without_ports(card):
    capture(card)
    saved = call(card, 'stop_mapping')
    selected = call(card, 'select_map', map_name=saved['map_name'])
    view = card._view
    assert call(card, 'select_map', map_name=saved['map_name']) == selected
    assert card._view is view
    renamed = call(card, 'rename_map', map_id=saved['map_id'], map_name='Lobby')
    assert renamed['topic_out'] == call(card, 'info')['topic_out']
    assert view.outputs()[0]['metadata']['map_view']['name'] == 'Lobby'
    assert 'closed_topics' not in renamed


def test_core_main_topics_can_resolve_generic_geometry_without_robot_name(card, monkeypatch):
    from copy import deepcopy
    inferred = {key: deepcopy(settings()[key]) for key in
                ('cloud_frame', 'child_frame', 'clock_id', 'child_from_cloud')}
    def discover(executor, odom_topic, cloud_topic, **kwargs):
        assert (odom_topic, cloud_topic) == ('/pose', '/cloud')
        assert kwargs['manual'] is None
        return inferred, {'resolution': 'observed_ros_messages',
                          'extrinsic_source': 'producer_calibrated'}
    monkeypatch.setattr(module, 'discover_runtime_geometry', discover)
    plugin = module.PointCloudSlamPlugin({'reserve_bytes': 0}, _FakeExecutor())
    try:
        assert plugin.dispatch('pointcloud_slam', arguments())['state'] == 'ready'
        result = call(plugin, 'start_mapping', map_name='Generic')
        assert result['state'] == 'running'
        assert plugin._session_settings['cloud_frame'] == 'sensor'
        assert plugin._session_settings['child_frame'] == '{segment_id}_base'
        assert call(plugin, 'info')['input_provenance']['resolution'] == 'observed_ros_messages'
        assert [port['format'] for port in plugin.get_tools()[0]['topic_out']] == [
            'sensor/mapping', 'data/json', 'data/navigation-map']
    finally:
        plugin.shutdown()


@pytest.mark.parametrize('start_fails', [False, True])
def test_runtime_discovery_keeps_inputs_alive_until_gateway_subscribes(card, monkeypatch, start_fails):
    inferred = settings()
    del inferred['reserve_bytes']
    subscriptions = set()
    def discover(executor, odom_topic, cloud_topic, *, input_registry, handoff=None, **kwargs):
        assert input_registry is registry
        subscriptions.update((odom_topic, cloud_topic))
        if handoff is None:
            subscriptions.clear()
        else:
            handoff.callback(subscriptions.clear)
        return inferred, {}
    class Gateway(Session):
        def __init__(self, *args, input_registry, input_declarations, **kwargs):
            assert subscriptions == {'/pose', '/cloud'}
            super().__init__(*args, **kwargs)

        def start(self):
            if start_fails:
                raise RuntimeError('native startup failed')

    registry = object()
    monkeypatch.setattr(module, 'discover_runtime_geometry', discover)
    monkeypatch.setattr(module, 'RtabmapNode', Gateway)
    plugin = module.PointCloudSlamPlugin({'reserve_bytes': 0}, _FakeExecutor(), input_registry=registry)
    try:
        ready(plugin)
        result = call(plugin, 'start_mapping', map_name='Generic')
        assert result['state'] == ('error' if start_fails else 'running')
        if start_fails:
            assert 'native startup failed' in result['message']
        assert not subscriptions
    finally:
        plugin.shutdown()


@pytest.mark.parametrize('legacy', [False, True])
def test_card_passes_only_connected_camera_evidence_to_runtime_discovery(card, monkeypatch, legacy):
    from test_pointcloud_slam_capture_mount import camera, pose
    from plugins.pointcloud_slam_capture_mount import resolve_capture_mount
    c = camera()
    cfg, evidence = resolve_capture_mount(pose(), c, 'camera_optical')
    def discover(executor, odom_topic, cloud_topic, **kwargs):
        assert kwargs['camera_info'] == c
        return cfg, evidence
    monkeypatch.setattr(module, 'discover_runtime_geometry', discover)
    plugin = module.PointCloudSlamPlugin({'reserve_bytes': 0}, _FakeExecutor())
    try:
        args = arguments()
        cameras = {'/cloud': c, '/unconnected': {'invalid': True}}
        if legacy:
            bindings = args.pop('input_bindings')
            monkeypatch.setattr(module, 'discover_input_bindings', lambda topics: bindings)
            args['camera_info'] = cameras
        else:
            args['camera_infos'] = cameras
        assert plugin.dispatch('pointcloud_slam', args)['state'] == 'ready'
        assert call(plugin, 'start_mapping', map_name='Dynamic')['state'] == 'running'
        assert plugin._session_settings['child_from_cloud'] is None
        assert plugin._session_settings['capture_mount']['declaration'] == c['vendor']['body_mount']
        assert plugin._session_settings['input_provenance']['clock_accuracy_validated'] is False
    finally:
        plugin.shutdown()


def rgb_camera():
    return {'schema': 'motus.camera/1', 'topic': '/rgb', 'format': 'image/jpeg',
            'width': 640, 'height': 480, 'distortion_model': 'pinhole',
            'K': [500, 0, 320, 0, 500, 240, 0, 0, 1], 'D': [0, 0, 0, 0, 0],
            'vendor': {'frame_id': 'camera', 'clock_id': 'ros',
                       'registration': 'registered_rectified',
                       'timestamp_semantics': 'source_capture_mapped'}}


def rgb_arguments(camera=None):
    args = arguments()
    args['input_topics'].append('/rgb')
    args['input_bindings']['/rgb'] = 'image/jpeg'
    if camera is not None:
        args['camera_infos'] = {'/rgb': camera}
    return args


def assert_rgb_port(card, topic=None):
    ports = call(card, 'info')['topic_in']
    assert [port['format'] for port in ports] == [
        'state/odom', 'sensor/pointcloud2', 'image/jpeg', 'image/depth-zlib']
    assert ports[2] == {'format': 'image/jpeg', 'optional': True,
                        **({'topic': topic} if topic else {})}


def test_optional_rgb_port_remains_visible_through_lifecycle_and_config_refresh(card, monkeypatch):
    assert card.get_tools()[0]['topic_in'][2] == {'format': 'image/jpeg', 'optional': True}
    assert_rgb_port(card)
    ready(card)
    assert_rgb_port(card)
    assert call(card, 'config')['state'] == 'configured'
    assert_rgb_port(card)
    assert call(card, 'start_mapping', map_name='Visible')['state'] == 'running'
    assert_rgb_port(card)
    node = card._node
    entered, release = threading.Event(), threading.Event()
    node.before_close = lambda: (entered.set(), release.wait(5))
    try:
        assert call(card, 'stop')['capture_stopped'] is True
        assert entered.wait(1)
        assert_rgb_port(card)
    finally:
        release.set()
    card.stop()
    assert_rgb_port(card)
    saved = call(card, 'list_maps')['maps'][0]
    assert call(card, 'select_map', map_name=saved['name'])['state'] == 'map_selected'
    assert_rgb_port(card)


def test_connected_rgb_reaches_session_settings_without_changing_spatial_contract(card):
    from test_pointcloud_slam_input import declarations
    spatial = declarations()
    metadata = {'/pose': dict(spatial['/o'], topic='/pose'),
                '/cloud': dict(spatial['/c'], topic='/cloud'),
                '/rgb': {'topic': '/rgb', 'format': 'image/jpeg'}}
    for topic in ('/pose', '/cloud'):
        metadata[topic]['clock'] = {'mapping': 'shared_camera_mapper', 'verified': True,
                                   'uncertainty_ns': 10}
    metadata['/cloud']['extrinsic']['calibrated'] = True
    camera = rgb_camera()
    args = {**rgb_arguments(camera), 'input_metadata': metadata}
    assert card.dispatch('pointcloud_slam', args)['state'] == 'ready'
    assert_rgb_port(card, '/rgb')
    assert call(card, 'start_mapping', map_name='RGB')['state'] == 'running'
    assert card._node.inputs == ('/pose', '/cloud')
    assert card._session_settings['rgb_input'] == {'topic': '/rgb', 'camera_info': camera}
    assert set(card._resolved_inputs['inputs']) == {'/pose', '/cloud'}
    camera['vendor']['clock_id'] = 'mutated'
    assert card._session_settings['rgb_input']['camera_info']['vendor']['clock_id'] == 'ros'
    assert call(card, 'config')['state'] == 'configured'
    assert_rgb_port(card, '/rgb')


@pytest.mark.parametrize('rgb_defines_matrix', [False, True])
def test_depth_cloud_numeric_registration_reaches_optional_rgb(card, rgb_defines_matrix):
    camera = rgb_camera()
    supplied = deepcopy(settings()['child_from_cloud'])
    supplied[0][3] = .2
    rgb_value = deepcopy(supplied)
    rgb_value[0][3] = .1
    if rgb_defines_matrix:
        camera['vendor']['color_from_depth'] = rgb_value
    args = rgb_arguments(camera)
    args['camera_infos']['/cloud'] = {'topic': '/cloud', 'format': 'sensor/pointcloud2',
                                     'vendor': {'color_from_depth': supplied}}
    assert card.dispatch('pointcloud_slam', args)['state'] == 'ready'
    assert call(card, 'start_mapping', map_name='RGB')['state'] == 'running'
    selected = card._session_settings['rgb_input']['camera_info']
    actual = selected.get('color_from_depth', selected['vendor'].get('color_from_depth'))
    assert actual == (rgb_value if rgb_defines_matrix else supplied)


@pytest.mark.parametrize('broken', ['missing', 'intrinsics'])
def test_invalid_connected_rgb_falls_back_without_blocking_mapping(card, broken):
    camera = rgb_camera()
    if broken == 'missing':
        camera = None
    elif broken == 'intrinsics':
        camera['K'] = None
    else:
        camera['vendor'].pop('clock_id')
    assert card.dispatch('pointcloud_slam', rgb_arguments(camera))['state'] == 'ready'
    info = call(card, 'info')
    assert any(item['field'] == 'rgb_input' for item in info['input_diagnostics'])
    assert info['rgb_input_status'] == 'fallback'
    assert_rgb_port(card, '/rgb')
    assert call(card, 'start_mapping', map_name='Fallback')['state'] == 'running'
    assert card._node.inputs == ('/pose', '/cloud')


def test_unconnected_rgb_declaration_does_not_enable_image_mode_and_restart_clears_rgb(card):
    camera = rgb_camera()
    assert card.dispatch('pointcloud_slam', rgb_arguments(camera))['state'] == 'ready'
    args = arguments()
    args['camera_infos'] = {'/rgb': camera}
    assert card.dispatch('pointcloud_slam', args)['state'] == 'ready'
    assert call(card, 'start_mapping', map_name='Cloud')['state'] == 'running'
    assert 'rgb_input' not in card._session_settings
    assert call(card, 'info')['rgb_input_status'] == 'disconnected'
    assert_rgb_port(card)


@pytest.mark.parametrize('declaration_key', ['camera_info', 'camera_infos'])
def test_legacy_discovery_can_prepare_the_connected_optional_rgb(card, monkeypatch, declaration_key):
    monkeypatch.setattr(module, 'discover_input_bindings', lambda topics: {
        '/pose': 'state/odom', '/cloud': 'sensor/pointcloud2', '/rgb': 'image/jpeg'})
    camera = rgb_camera()
    args = rgb_arguments()
    args[declaration_key] = {'/rgb': camera}
    del args['input_bindings']
    assert card.dispatch('pointcloud_slam', args)['state'] == 'ready'
    info = call(card, 'info')
    assert info['input_compatibility']['mode'] == 'legacy_core'
    assert info['rgb_input_status'] == 'ready'
    assert_rgb_port(card, '/rgb')
    assert call(card, 'start_mapping', map_name='Legacy RGB')['state'] == 'running'
    assert card._session_settings['rgb_input'] == {'topic': '/rgb', 'camera_info': camera}


@pytest.mark.parametrize('extra', [
    {'/other': 'image/jpeg'}, {'/other': 'sensor/pointcloud2'},
    {'/other': 'image/depth-zlib'}])
def test_optional_rgb_does_not_weaken_required_input_topology(card, extra):
    args = rgb_arguments(rgb_camera())
    args['input_bindings'].update(extra)
    args['input_topics'].extend(extra)
    assert card.dispatch('pointcloud_slam', args)['state'] == 'error'
    assert card._node is None


def test_unresolved_optional_rgb_diagnostic_remains_visible_through_scan_mapping_lifecycle(card):
    diagnostic = {'field': 'rgb_input', 'port_index': 2, 'source_card_id': 'camera',
                  'topic': '', 'reason': 'connected RGB source has no live topic'}
    args = {**arguments(), 'optional_input_diagnostics': [diagnostic]}
    assert card.dispatch('pointcloud_slam', args)['state'] == 'ready'
    info = call(card, 'info')
    assert info['rgb_input_status'] == 'fallback'
    assert diagnostic in info['input_diagnostics']
    assert_rgb_port(card)
    assert call(card, 'start_mapping', map_name='Missing RGB')['state'] == 'running'
    assert 'rgb_input' not in card._session_settings
    assert_rgb_port(card)
    entered, release = threading.Event(), threading.Event()
    card._node.before_close = lambda: (entered.set(), release.wait(5))
    try:
        assert call(card, 'stop')['capture_stopped'] is True
        assert entered.wait(1)
        stopping = call(card, 'info')
        assert stopping['rgb_input_status'] == 'fallback'
        assert diagnostic in stopping['input_diagnostics']
        assert_rgb_port(card)
    finally:
        release.set()
    card.stop()
    assert diagnostic in call(card, 'info')['input_diagnostics']


def test_canvas_declares_separate_create_and_resume_actions(card):
    schema = card.get_tools()[0]['inputSchema']
    for action, field in [('start_mapping', 'map_name'), ('resume_mapping', 'map_name')]:
        assert action in schema['properties']['action']['enum']
        assert schema['x-action-params'][action]['params'] == [field]


def test_canvas_declares_delete_confirmation_for_all_map_versions(card):
    schema = card.get_tools()[0]['inputSchema']
    assert schema['x-action-lifecycle']['actions']['delete_map']['confirm'] == '删除地图及其全部版本？'


@pytest.mark.parametrize('delete_old', [False, True])
def test_start_mapping_creates_a_new_map_with_a_stale_form_id(card, delete_old):
    capture(card)
    first = call(card, 'stop_mapping')
    if delete_old:
        assert call(card, 'delete_map', map_name=first['map_name'])['state'] == 'deleted'
    assert call(card, 'start_mapping', map_name='Other room', map_id=first['map_id'])['state'] == 'running'
    saved = call(card, 'stop_mapping')
    assert saved['map_id'] != first['map_id']
    assert (saved['map_name'], saved['revision']) == ('Other room', 1)


def test_resume_mapping_requires_an_existing_map_name_and_rejects_map_id(card):
    capture(card)
    first = call(card, 'stop_mapping')
    assert call(card, 'delete_map', map_name=first['map_name'])['state'] == 'deleted'
    assert call(card, 'resume_mapping', map_name='Other room')['state'] == 'error'
    assert call(card, 'resume_mapping', map_id=first['map_id'], map_name='Other room') == {
        'state': 'error', 'message': 'resume_mapping requires map_name instead of map_id'}
    assert card._node is None


def test_saved_native_map_can_resume_and_save_as_the_next_revision(card, monkeypatch):
    node = capture(card)
    first = call(card, 'stop_mapping')
    from test_pointcloud_slam_rgb_gateway import rgb_camera
    card._rgb_input = {'topic': '/rgb', 'camera_info': rgb_camera()}
    original = module.RtabmapNode
    restored = []
    def resume(*args, restored_map=None, **kwargs):
        restored.append(restored_map)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'RtabmapNode', resume)
    result = call(card, 'resume_mapping', map_name=first['map_name'])
    assert result['state'] == 'running'
    assert result['map_name'] == first['map_name']
    assert restored[0]['segment_id'] == 'run'
    assert card._session_dir in Path(restored[0]['database']).parents
    assert call(card, 'rename_map', map_id=first['map_id'], map_name='Renamed Hall')['state']=='renamed'
    second = call(card, 'stop_mapping')
    assert second['map_id'] == first['map_id']
    assert second['revision'] == 2
    assert second['map_name'] == 'Renamed Hall'


def test_saved_fused_dynamic_mount_route_survives_resume(card, monkeypatch):
    from test_pointcloud_slam_rgb_gateway import rgb_camera

    ready(card)
    card._runtime_inputs = dict(extrinsic_mode='dynamic', child_from_cloud=None,
                                pose_capture_mount=True)
    assert call(card, 'start_mapping', map_name='Fused')['state'] == 'running'
    first = call(card, 'stop_mapping')
    card._config.pop('child_from_cloud')
    card._runtime_inputs = None
    card._rgb_input = {'topic': '/rgb', 'camera_info': rgb_camera()}
    original = module.RtabmapNode
    monkeypatch.setattr(module, 'RtabmapNode',
                        lambda *args, restored_map=None, **kwargs: original(*args, **kwargs))
    assert call(card, 'resume_mapping', map_name=first['map_name'])['state'] == 'running'
    assert card._session_settings['extrinsic_mode'] == 'dynamic'
    assert card._session_settings['pose_capture_mount'] is True


def test_saved_declared_capture_mount_survives_resume_and_legacy_fallback(card, monkeypatch):
    from test_pointcloud_slam_rgb_gateway import rgb_camera

    mount = {
        'schema': 'motus.camera_mount/1',
        'topic': '/camera/body_mount',
        'parent_frame': 'base_link',
        'child_frame': 'ob_camera_head_color_optical_frame',
        'source': 'tf',
        'version': 'capture_tf_v1',
        'mode': 'dynamic',
        'length_unit': 'm',
        'transform_direction': 'body_from_camera',
    }
    capture_mount_cfg = {
        'declaration': mount,
        'source_clock': 'host_realtime',
        'clock_reference': {'clock_id': 'host_realtime', 'domain_id': 'dom-1'},
        'paired_sensor_odom': False,
        'color_from_depth': None,
    }
    ready(card)
    card._runtime_inputs = dict(
        extrinsic_mode='dynamic',
        child_from_cloud=None,
        cloud_frame='ob_camera_head_color_optical_frame',
        child_frame='base_link',
        clock_id='host_realtime',
        capture_mount=capture_mount_cfg,
    )
    assert call(card, 'start_mapping', map_name='DynMount')['state'] == 'running'
    first = call(card, 'stop_mapping')
    card._config.pop('child_from_cloud', None)
    card._runtime_inputs = None
    card._rgb_input = {'topic': '/rgb', 'camera_info': rgb_camera()}
    original = module.RtabmapNode
    monkeypatch.setattr(module, 'RtabmapNode',
                        lambda *args, restored_map=None, **kwargs: original(*args, **kwargs))

    # 1) New saves persist capture_mount directly in 1.json and restore it on resume.
    assert call(card, 'resume_mapping', map_name=first['map_name'])['state'] == 'running'
    assert card._session_settings['extrinsic_mode'] == 'dynamic'
    assert card._session_settings['capture_mount'] == capture_mount_cfg
    call(card, 'stop_mapping')

    # 2) Legacy saves without capture_mount (like 5f) reconstruct it from input_provenance.
    import json
    from pathlib import Path
    meta_path = Path(module._ARCHIVE_DIR) / 'maps' / first['map_id'] / '1.json'
    meta = json.loads(meta_path.read_text())
    meta['resolved']['capture_mount'] = None
    meta['resolved']['pose_capture_mount'] = None
    meta['resolved']['input_provenance'] = {
        'resolution': 'declared_capture_mount',
        'extrinsic_source': mount,
        'clock_reference': {'clock_id': 'host_realtime', 'domain_id': 'dom-1'},
    }
    meta_path.write_text(json.dumps(meta))
    assert call(card, 'resume_mapping', map_name=first['map_name'])['state'] == 'running'
    assert card._session_settings['extrinsic_mode'] == 'dynamic'
    assert card._session_settings['capture_mount']['declaration'] == mount
    assert card._session_settings['capture_mount']['source_clock'] == 'host_realtime'


def test_resume_stop_skips_reprocess_and_save_when_never_relocalized(card, monkeypatch):
    from test_pointcloud_slam_rgb_gateway import rgb_camera
    from plugins import pointcloud_slam_rtabmap

    capture(card)
    first = call(card, 'stop_mapping')
    card._rgb_input = {'topic': '/rgb', 'camera_info': rgb_camera()}
    original = module.RtabmapNode
    monkeypatch.setattr(module, 'RtabmapNode',
                        lambda *args, restored_map=None, **kwargs: original(*args, **kwargs))
    assert call(card, 'resume_mapping', map_name=first['map_name'])['state'] == 'running'

    reprocess_calls = []
    monkeypatch.setattr(pointcloud_slam_rtabmap, 'reprocess_database',
                        lambda *a, **kw: reprocess_calls.append((a, kw)) or True)
    orig_artifacts = card._node.artifacts

    def unlocalized_artifacts():
        art = orig_artifacts()
        art['statistics']['native_recovery'] = {'state': 'searching', 'relocalizations': 0}
        art['statistics']['backend_progress'] = {'state': 'processing', 'new_connected_nodes': 0}
        return art

    monkeypatch.setattr(card._node, 'artifacts', unlocalized_artifacts)
    stopped = call(card, 'stop_mapping')
    assert stopped['state'] == 'ready'
    assert stopped['saved'] is False
    assert reprocess_calls == []
    maps = call(card, 'list_maps')['maps']
    assert next(m for m in maps if m['id'] == first['map_id'])['revision'] == first['revision']


def test_small_incremental_resume_skips_full_reprocess(card, monkeypatch):
    from test_pointcloud_slam_rgb_gateway import rgb_camera
    from plugins import pointcloud_slam_rtabmap

    capture(card)
    first = call(card, 'stop_mapping')
    card._rgb_input = {'topic': '/rgb', 'camera_info': rgb_camera()}
    original = module.RtabmapNode
    monkeypatch.setattr(module, 'RtabmapNode',
                        lambda *args, restored_map=None, **kwargs: original(*args, **kwargs))
    assert call(card, 'resume_mapping', map_name=first['map_name'])['state'] == 'running'

    reprocess_calls = []
    monkeypatch.setattr(pointcloud_slam_rtabmap, 'reprocess_database',
                        lambda *a, **kw: reprocess_calls.append((a, kw)) or True)
    orig_artifacts = card._node.artifacts

    def small_resume_artifacts():
        art = orig_artifacts()
        art['statistics']['native_recovery'] = {'state': 'localized', 'relocalizations': 1}
        art['statistics']['backend_progress'] = {
            'state': 'active', 'connected_nodes': 565, 'new_connected_nodes': 5,
        }
        return art

    monkeypatch.setattr(card._node, 'artifacts', small_resume_artifacts)
    stopped = call(card, 'stop_mapping')
    assert stopped['state'] == 'saved'
    assert reprocess_calls == []

@pytest.mark.parametrize('action', ['select_map', 'load_map', 'delete_map', 'resume_mapping'])
def test_select_and_delete_require_name_and_reject_ids(card, action):
    capture(card)
    saved = call(card, 'stop_mapping')
    params = card.get_tools()[0]['inputSchema']['x-action-params']
    assert params[action]['params'] == ['map_name']
    for args in ({'map_id': saved['map_id']}, {'map_name': 'Missing'},
                 {'map_id': saved['map_id'], 'map_name': saved['map_name']}):
        assert call(card, action, **args)['state'] == 'error'
    assert call(card, 'list_maps')['maps'][0]['id'] == saved['map_id']


def test_selected_map_drives_distinct_live_pose_and_republishes_edited_places(card, monkeypatch):
    import base64
    import zlib
    import numpy as np
    from std_msgs.msg import String
    from plugins import pointcloud_slam_navigation
    from test_pointcloud_slam_ros import cloud
    from test_pointcloud_slam_stream import chassis

    class Matcher:
        def __init__(self, database):
            assert database.is_file()
            self.grid = dict(width=3, height=1, resolution=.08, origin_x=-1., origin_y=2.,
                             data=np.array([[-1, 0, 100]], dtype=np.int8))

        def observe(self, stamp, points, odom, **kwargs):
            np.testing.assert_allclose(points, [[1., 2., 3.]])
            pose = np.eye(4)
            pose[:2, 3] = (2., 3.)
            return dict(status='localized', stamp_ns=stamp, last_match_stamp_ns=stamp, pose=pose)

    monkeypatch.setattr(pointcloud_slam_navigation, 'SavedMapNavigation', Matcher)
    node = capture(card)
    original_artifacts = node.artifacts

    def tagged_artifacts():
        artifacts = original_artifacts()
        segment = artifacts['segments'][0]
        packet = bytearray(segment['snapshot'])
        packet[12] |= 16  # Historical base-referenced map.
        segment.update(snapshot=bytes(packet), places=[dict(name='door', segment_id='run', x=1., y=2.)])
        return artifacts

    node.artifacts = tagged_artifacts
    saved = call(card, 'stop_mapping')
    assert call(card, 'select_map', map_name=saved['map_name'])['state'] == 'map_selected'
    assert card._navigation is None
    assert call(card, 'list_tags')['places'] == [dict(name='door', segment_id='run', x=1., y=2.)]
    loaded = call(card, 'load_map', map_name=saved['map_name'])
    assert loaded['state'] == 'loading' and loaded['action_id'].startswith('load_map-') and 'tracking' not in loaded
    nav = card._navigation
    outputs = {p.topic: p.messages for p in nav.publishers}
    stream = outputs[module.MAP_TOPIC]
    def _grids():
        return [json.loads(m) for m in stream if json.loads(m).get('schema') == 'motus.navigation_map/1']
    def _poses():
        return [json.loads(m) for m in stream if json.loads(m).get('schema') == 'motus.map_pose/1']
    assert _wait_until(_grids)
    grid = _grids()[-1]
    assert zlib.decompress(base64.b64decode(grid['cells'])) == bytes([255, 0, 100])
    assert grid['places'] == [dict(name='door', x=1., y=2.)]
    assert _poses()[-1]['status'] == 'searching'
    subs = {s.topic: s.callback for s in nav.subscriptions}
    def feed_pose(packet):
        msg = String()
        msg.data = json.dumps(packet)
        subs['/pose'](msg)
    feed_pose(chassis(1000))
    subs['/cloud'](cloud())
    assert _wait_until(lambda: _poses()[-1]['status'] == 'localized')
    feed_pose(chassis(1100, x=.1))
    current = _poses()[-1]
    assert (current['x'], current['y']) == pytest.approx((2.1, 3.))
    assert (current['stamp_ms'], current['last_match_stamp_ms']) == (1100, 1000)
    subs['/cloud'](cloud())  # A duplicate must not revoke or renew this fix.
    assert nav._pending is None and nav.status()['state'] == 'localized'
    assert all(current[k] == grid[k] for k in ('map_id', 'revision', 'segment_id', 'frame_id'))
    assert call(card, 'untag_place', tag_name='door')['state'] == 'ok'
    assert _grids()[-1]['places'] == []
    assert call(card, 'list_tags', map_name=saved['map_name'])['places'] == []
    feed_pose(dict(schema='motus.odom/1', pose=None))
    assert _poses()[-1]['status'] == 'lost'
    assert 'x' not in _poses()[-1]
    assert call(card, 'unload_map')['state'] == 'unloaded'
    assert card._view is None and card._navigation is None
    assert nav.destroyed
    assert _grids()[-1]['available'] is False
    assert call(card, 'start_mapping', map_name='Next')['state'] == 'running'


def test_saved_optical_segment_stays_viewable_and_withholds_navigation_pose(card):
    node = capture(card)
    original = node.artifacts

    def optical_artifacts():
        artifacts = original()
        segment = artifacts['segments'][0]
        packet = bytearray(segment['snapshot'])
        packet[12] |= 8  # Optical axes.
        segment['snapshot'] = bytes(packet)
        return artifacts

    node.artifacts = optical_artifacts
    saved = call(card, 'stop_mapping')
    loaded = call(card, 'load_map', map_name=saved['map_name'])
    assert loaded['state'] == 'loading' and card._view is not None
    assert _wait_until(lambda: card._navigation.status()['state'] == 'lost')
    assert 'horizontal' in card._navigation.status()['reason']
    assert not any(json.loads(m).get('schema') == 'motus.navigation_map/1'
                   for m in card._navigation._grid_pub.messages)


@pytest.fixture
def navigation_inputs(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from plugins import pointcloud_slam_navigation, pointcloud_slam_navigation_ros as ros
    from test_pointcloud_slam_ros import cloud, settings as stream_settings
    from test_pointcloud_slam_stream import chassis, external_fusion

    clock = SimpleNamespace(now=1.)
    monkeypatch.setattr(ros, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(ros, 'navigation_database', lambda *args: 'fixture')
    scans = []

    class Matcher:
        grid = dict(width=1, height=1, resolution=.08, origin_x=0., origin_y=0., data=np.array([[0]]))

        def __init__(self, database):
            pass

        def reset(self):
            pass

        def observe(self, stamp, points, odom, **kwargs):
            scans.append((stamp, kwargs))
            return dict(status='localized', pose=np.eye(4))

    monkeypatch.setattr(pointcloud_slam_navigation, 'SavedMapNavigation', Matcher)
    node = ros.SavedNavigationNode('', dict(map_id='m', revision=1, segment_id='s'), [], threading.Event())
    node.bind({'/odom': 'state/odom', '/cloud': 'sensor/pointcloud2'}, stream_settings(), None, {}, None)
    node.start()

    def feed_odom(stamp, x=0., segment='a', status='tracking', fused=False, legacy=False, legacy_status=False):
        packet = (external_fusion if fused else chassis)(stamp, x=x, segment=segment)
        if legacy:
            del packet['vendor']['motus_slam']['source_topic']
        packet['vendor']['motus_slam']['status'] = status
        if legacy_status:
            packet['vendor']['status'] = packet['vendor']['motus_slam'].pop('status')
        node._odom(SimpleNamespace(data=json.dumps(packet)))

    def feed_cloud(stamp):
        node._cloud(cloud(stamp * 1_000_000))

    def last_pose():
        poses = [json.loads(m) for m in node._grid_pub.messages
                 if json.loads(m).get('schema') == 'motus.map_pose/1']
        return poses[-1]

    try:
        yield SimpleNamespace(clock=clock, odom=feed_odom, cloud=feed_cloud, node=node, scans=scans, pose=last_pose)
    finally:
        node.close()


def test_fresh_odom_and_duplicate_scan_cannot_extend_map_match(navigation_inputs):
    f = navigation_inputs
    f.odom(1000)
    f.cloud(1000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.clock.now += 1.5
    f.odom(1100)
    assert f.pose()['last_match_stamp_ms'] == 1000
    # Exceed the 15 s odom-assisted bridge window while odom stays fresh: duplicate scan cannot extend match.
    f.clock.now += 14.0
    f.odom(1150)
    f.cloud(1000)
    f.node._expire_pose()
    assert (f.pose()['status'], f.pose()['stamp_ms']) == ('lost', 1000)
    f.cloud(1150)
    assert _wait_until(lambda: f.pose().get('last_match_stamp_ms') == 1150)


def test_new_gauge_keeps_its_first_aligned_scan_and_excludes_old_scans(navigation_inputs):
    f = navigation_inputs
    f.odom(1000)
    f.cloud(1000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.cloud(1100)  # The stream will align this scan inside the incoming odometry callback.
    f.odom(1100, segment='new')
    assert _wait_until(lambda: f.pose().get('last_match_stamp_ms') == 1100)
    f.cloud(1000)
    f.odom(1200, segment='new')
    assert f.pose()['last_match_stamp_ms'] == 1100
    assert [stamp for stamp, _ in f.scans] == [1_000_000_000, 1_100_000_000]


def test_stationary_witness_tracks_whole_measured_run(navigation_inputs):
    f = navigation_inputs
    for stamp in range(1000, 18_000, 250):
        f.odom(stamp)
        f.clock.now += .25
    f.cloud(17_750)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    assert f.scans[-1][1]['stationary_since_ns'] == 1_000_000_000
    for stamp, x in [(18_000, .25), (18_250, .5), (18_500, .25), (18_750, 0.)]:
        f.odom(stamp, x)
        f.clock.now += .25
    f.cloud(18_750)
    assert _wait_until(lambda: f.pose().get('last_match_stamp_ms') == 18_750)
    assert f.scans[-1][1]['stationary_since_ns'] > 17_750_000_000



@pytest.mark.parametrize('legacy_status', [False, True])
def test_explicit_lost_odometry_with_a_retained_pose_cannot_localize(navigation_inputs, legacy_status):
    f = navigation_inputs
    f.odom(1000, fused=True)
    f.cloud(1000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.odom(1100, status='lost', fused=True, legacy_status=legacy_status)
    assert f.pose()['status'] == 'lost'
    f.cloud(1100)
    f.odom(1200, status='lost', fused=True, legacy_status=legacy_status)
    f.cloud(1200)
    f.odom(1300, fused=True)
    f.cloud(1300)
    assert _wait_until(lambda: f.pose().get('last_match_stamp_ms') == 1300)
    assert [stamp for stamp, _ in f.scans] == [1_000_000_000, 1_300_000_000]


@pytest.mark.parametrize('pause_status', ['recovering', 'coasting'])
def test_transient_vo_pause_retains_localized_anchor_while_lost_resets(navigation_inputs, pause_status):
    import math
    f = navigation_inputs
    f.odom(1000, fused=True)
    f.cloud(1000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.clock.now += 0.2
    f.odom(1200, status=pause_status, fused=True)
    assert f.pose()['status'] == 'localized'
    f.clock.now += 0.2
    f.odom(1400, x=0.1, fused=True)
    assert f.pose()['status'] == 'localized'
    assert math.isclose(f.pose()['x'], 0.1, abs_tol=1e-6)
    f.odom(1500, status='lost', fused=True)
    assert f.pose()['status'] == 'lost'


def test_unwitnessed_pose_bracket_cannot_cross_declared_navigation_segments(navigation_inputs):
    f = navigation_inputs
    f.odom(1000, x=10., legacy=True)
    f.cloud(1000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.cloud(1050)
    f.odom(1100, segment='second', legacy=True)
    # The first valid scan in the new segment is still to arrive.
    assert f.node._pending is None and f.pose()['status'] == 'lost'
    f.cloud(1100)
    assert _wait_until(lambda: f.pose().get('last_match_stamp_ms') == 1100)
    assert [stamp for stamp, _ in f.scans] == [1_000_000_000, 1_100_000_000]


def test_hard_reset_after_geometry_expiry_revokes_the_old_gauge(navigation_inputs):
    f = navigation_inputs
    f.odom(1000)
    f.cloud(1000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.clock.now += 3
    f.node._expire_pose()
    assert f.pose()['stamp_ms'] == 1000
    f.odom(1100, status='lost')
    assert (f.pose()['status'], f.pose()['stamp_ms']) == ('lost', 0)


def test_restarted_odom_clock_revokes_before_old_stamp_is_reached(navigation_inputs):
    f = navigation_inputs
    f.odom(3000)
    f.cloud(3000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.odom(1000, segment='new')
    assert f.pose()['status'] == 'lost'
    f.cloud(1000)
    assert _wait_until(lambda: f.pose().get('last_match_stamp_ms') == 1000)


@pytest.mark.parametrize('timer_first', [False, True])
def test_resumed_odometry_reports_gap_even_before_expiry_timer(navigation_inputs, timer_first):
    f = navigation_inputs
    f.odom(1000, legacy=True)
    f.cloud(1000)
    assert _wait_until(lambda: f.pose()['status'] == 'localized')
    f.clock.now += 12.
    if timer_first:
        f.node._expire_pose()
    f.odom(13_000, legacy=True)
    assert f.pose()['status'] == 'lost'
    f.cloud(13_000)
    assert _wait_until(lambda: f.pose().get('last_match_stamp_ms') == 13_000)
    assert f.scans[-1][1]['odom_gap_stamp_ns'] == 13_000_000_000


def test_stop_disposes_navigation_outside_lifecycle_lock(card, monkeypatch):
    capture(card)
    call(card, 'stop_mapping', request_id='dispose-lock')
    assert call(card, 'select_map', map_name='Hall')['state'] == 'map_selected'
    entered, release = threading.Event(), threading.Event()
    original = card._dispose

    def slow_dispose(node):
        if node is not None and not entered.is_set():
            entered.set()
            assert release.wait(timeout=2.)
        return original(node)

    monkeypatch.setattr(card, '_dispose', slow_dispose)
    stopper = threading.Thread(target=card.stop)
    stopper.start()
    try:
        assert entered.wait(timeout=2.)
        assert card._lock.acquire(timeout=.5)
        card._lock.release()
    finally:
        release.set()
        stopper.join(timeout=2.)
    assert not stopper.is_alive()


def test_saved_navigation_ignores_invalid_odom_before_lazy_stream_init():
    from plugins import pointcloud_slam_navigation_ros as ros
    from types import SimpleNamespace

    node = ros.SavedNavigationNode('', dict(map_id='m', revision=1, segment_id='s'), [], threading.Event())
    node._first_pose = None
    try:
        node._odom(SimpleNamespace(data=json.dumps({'timestamp': 1.0, 'position': [0., 0., 0.]})))
        assert isinstance(node._first_pose[0], dict)
        node._odom(SimpleNamespace(data='not-json'))
        assert isinstance(node._first_pose[0], dict)
    finally:
        node.close()


def test_grid_export_cancels_promptly_on_stop_event(tmp_path, monkeypatch):
    import subprocess
    from plugins import pointcloud_slam_navigation as navigation

    terminated = []

    class HangingProcess:
        returncode = -15

        def poll(self):
            return None if not terminated else self.returncode

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired('motus-saved-grid', timeout)

        def terminate(self):
            terminated.append('terminate')

        def kill(self):
            terminated.append('kill')

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **kw: HangingProcess())
    stop = threading.Event()
    stop.set()
    with pytest.raises(ValueError, match='cancelled'):
        navigation._grid(tmp_path / 'map.db', stop_event=stop)
    assert terminated == ['terminate']


def test_grid_fills_only_small_isolated_unknown_speckles():
    import numpy as np
    from plugins import pointcloud_slam_navigation as navigation

    grid = np.zeros((20, 20), dtype=np.int8)
    # 1. Isolated 2x2 speckle (area=4 <= 25) enclosed by 0 -> should fill to 0.
    grid[3:5, 3:5] = -1
    # 2. Isolated 5x6 blob (area=30 > 25) enclosed by 0 -> must remain -1.
    grid[2:7, 10:16] = -1
    # 3. Border-touching 2x2 speckle -> must remain -1.
    grid[0:2, 6:8] = -1
    # 4. Obstacle-adjacent 2x2 speckle -> must remain -1.
    grid[12:14, 3:5] = -1
    grid[12, 5] = 100

    navigation._fill_unknown_speckles(grid)
    assert np.all(grid[3:5, 3:5] == 0)
    assert np.all(grid[2:7, 10:16] == -1)
    assert np.all(grid[0:2, 6:8] == -1)
    assert np.all(grid[12:14, 3:5] == -1)
    assert grid[12, 5] == 100


def test_decode_depth_to_cloud_and_card_accepts_depth_zlib_exclusively(card):
    import zlib
    import numpy as np
    from types import SimpleNamespace
    from plugins.pointcloud_normalization import decode_depth_to_cloud

    depth_mm = np.full((32, 40), 1500, dtype='<u2')
    depth_mm[0, 0] = 0
    msg = SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=200), frame_id='cam_depth_opt'),
        format='16UC1; depth-zlib',
        data=zlib.compress(depth_mm.tobytes()),
    )
    cam_info = {
        'schema': 'motus.camera/1', 'topic': '/cam/depth', 'format': 'image/depth-zlib',
        'width': 40, 'height': 32, 'K': [40.0, 0.0, 20.0, 0.0, 40.0, 16.0, 0.0, 0.0, 1.0],
        'depth_scale_m': 0.001,
    }
    stamp_ns, frame, points, cloud_msg, measured = decode_depth_to_cloud(msg, cam_info, max_depth_m=5.0)
    assert stamp_ns == 10_000_000_200
    assert frame == 'cam_depth_opt'
    assert len(points) > 100
    assert cloud_msg.width == len(points)
    assert cloud_msg.point_step == 12
    assert measured[0].shape == (32, 40)
    assert abs(float(measured[0][16, 20]) - 1.5) < 1e-4
    assert float(measured[0][0, 0]) == 0.0

    # Card _prepare accepts state/odom + image/depth-zlib (+ optional image/jpeg) without PointCloud2.
    rgb_info = {
        'schema': 'motus.camera/1', 'topic': '/cam/rgb', 'format': 'image/jpeg',
        'width': 40, 'height': 32, 'K': [40.0, 0.0, 20.0, 0.0, 40.0, 16.0, 0.0, 0.0, 1.0],
    }
    depth_args = {
        'input_topics': ['/pose', '/cam/depth', '/cam/rgb'],
        'input_bindings': {'/pose': 'state/odom', '/cam/depth': 'image/depth-zlib', '/cam/rgb': 'image/jpeg'},
        'camera_infos': {'/cam/depth': cam_info, '/cam/rgb': rgb_info},
    }
    assert call(card, 'start', **depth_args)['state'] == 'ready'
    assert {item['format'] for item in call(card, 'info')['topic_in'] if 'topic' in item} == {
        'state/odom', 'image/depth-zlib', 'image/jpeg'}

    # Connecting BOTH sensor/pointcloud2 and image/depth-zlib simultaneously is rejected.
    both_args = {
        'input_topics': ['/pose', '/cloud', '/cam/depth'],
        'input_bindings': {'/pose': 'state/odom', '/cloud': 'sensor/pointcloud2', '/cam/depth': 'image/depth-zlib'},
    }
    err = call(card, 'start', **both_args)
    assert err['state'] == 'error'


def test_saved_navigation_dead_reckoning_allows_30_deg_and_half_meter_but_bounds_beyond():
    import math
    import numpy as np
    from types import SimpleNamespace
    from plugins import pointcloud_slam_navigation_ros as ros

    node = ros.SavedNavigationNode('', dict(map_id='m', revision=1, segment_id='s'), [], threading.Event())
    node._stream = SimpleNamespace(max_age_s=2.)
    try:
        now = time.monotonic()
        eye = np.eye(4)

        def pose_with(x, yaw_deg):
            c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
            m = np.eye(4)
            m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
            m[0, 3] = x
            return m

        # 80 deg + 3.5 m stays localized (within 4.0 m odom-assisted bridge).
        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(3.5, 80.), 'body', now)
        node._publish_current()
        assert node.status()['state'] == 'localized'

        # Stale odom (>= 0.3 s) enforces the stricter 120 deg yaw bound.
        node._anchor = (1_000_000_000, eye, eye, now - 0.5)
        node._latest = (1_200_000_000, pose_with(.30, 125.), 'body', now - 0.5)
        node._publish_current()
        assert node.status()['state'] == 'lost'

        # Fresh odom stays localized through full 180 deg U-turns.
        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(.14, 165.), 'body', now)
        node._publish_current()
        assert node.status()['state'] == 'localized'

        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(0., 178.), 'body', now)
        node._publish_current()
        assert node.status()['state'] == 'localized'

        # Beyond 20.0 m translation drops to lost.
        node._anchor = (1_000_000_000, eye, eye, now)
        node._latest = (1_200_000_000, pose_with(20.1, 0.), 'body', now)
        node._publish_current()
        assert node.status()['state'] == 'lost'
    finally:
        node.close()


def _fake_cv2_module():
    import numpy as np
    from types import SimpleNamespace

    class _FlannIndex:
        def __init__(self, ref, _params):
            self._ref = np.asarray(ref, dtype=np.float32)

        def knnSearch(self, query, _k, params=None):
            q = np.asarray(query, dtype=np.float32)
            diff = q[:, None, :] - self._ref[None, :, :]
            sq = np.sum(diff * diff, axis=2)
            idx = np.argmin(sq, axis=1).astype(np.int32)
            best = sq[np.arange(len(q)), idx].astype(np.float32)
            return idx[:, None], best[:, None]

    def _distance_transform(raster, *_args):
        zeros = np.argwhere(raster == 0)
        h, w = raster.shape
        yy, xx = np.mgrid[0:h, 0:w]
        grid = np.stack((yy, xx), axis=-1).reshape(-1, 2).astype(np.float32)
        d2 = np.min(np.sum((grid[:, None, :] - zeros[None, :, :].astype(np.float32)) ** 2, axis=2), axis=1)
        return np.sqrt(d2).reshape(h, w).astype(np.float32)

    def _filter2d(layer, _ddepth, kernel, borderType=None):
        h, w = layer.shape
        kh, kw = kernel.shape
        ry, rx = kh // 2, kw // 2
        nz = np.argwhere(kernel != 0)
        out = np.zeros((h, w), dtype=np.float32)
        for ky, kx in nz:
            dy, dx = int(ky) - ry, int(kx) - rx
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            if y0 < y1 and x0 < x1:
                out[y0:y1, x0:x1] += kernel[ky, kx] * layer[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        return out

    return SimpleNamespace(
        DIST_L2=2,
        DIST_MASK_PRECISE=0,
        BORDER_CONSTANT=0,
        flann_Index=_FlannIndex,
        distanceTransform=_distance_transform,
        filter2D=_filter2d,
    )


def _make_nav_db(tmp_path, *, repeated=False):
    import math
    import sqlite3
    import struct
    import zlib
    import numpy as np
    from plugins import pointcloud_slam_navigation as navigation

    def _blob(data, cols, kind):
        return zlib.compress(data.tobytes()) + struct.pack('<iii', 1, cols, kind)

    rng = np.random.RandomState(741)
    points = []
    for x, y, height in [(-2.1, -1.3, .8), (.2, -2.2, 1.7), (2.7, 1.4, 2.5),
                         (-.9, 2.8, 1.3), (1.1, -.3, 2.8), (-2.8, .3, 2.1)]:
        width, z = rng.uniform(-.5, .5, 90), rng.uniform(.25, height, 90)
        points.append(np.column_stack((x + width, y + .15 * width, z)))
    body = np.vstack(points)
    saved = navigation._planar(2.4, -3.7, math.radians(40))
    saved[2, 3] = .35
    poses = [saved]
    if repeated:
        other = saved.copy()
        other[0, 3] += 12.
        poses.append(other)
    database = tmp_path / 'nav.db'
    with sqlite3.connect(database) as db:
        db.executescript('CREATE TABLE Admin(opt_ids BLOB, opt_poses BLOB);'
                         'CREATE TABLE Data(id INTEGER, scan BLOB, scan_info BLOB);')
        ids = np.arange(1, len(poses) + 1, dtype='<i4')
        matrices = np.asarray([p[:3] for p in poses], dtype='<f4')
        db.execute('INSERT INTO Admin VALUES(?,?)', (_blob(ids, len(ids), 4),
                                                      _blob(matrices, matrices.size, 5)))
        mount = np.eye(4)
        mount[:3, 3] = [.25, -.10, .30]
        raw = (body - mount[:3, 3]).astype('<f4')
        for node in ids.tolist():
            db.execute('INSERT INTO Data VALUES(?,?,?)',
                       (node, _blob(raw, len(raw), 21), bytes(28) + mount[:3].astype('<f4').tobytes()))
    return database, body, saved


def _attach_visual_matcher(engine, keyframes):
    import types
    import numpy as np

    class _FakeOrb:
        def detectAndCompute(self, img, _mask):
            val = int(img[0, 0])
            return [None] * 30, np.full((30, 32), val, dtype=np.uint8)

    class _FakeBF:
        def knnMatch(self, q, train, k=2):
            same = bool(np.array_equal(q, train))
            d0, d1 = (2.0, 40.0) if same else (50.0, 52.0)
            return [[types.SimpleNamespace(distance=d0), types.SimpleNamespace(distance=d1)] for _ in range(len(q))]

    engine._orb = _FakeOrb()
    engine._bf = _FakeBF()
    engine._visual_keyframes = [(pose, np.full((30, 32), tag, dtype=np.uint8)) for pose, tag in keyframes]


def test_saved_navigation_coarse_to_fine_localizes_on_first_frame_with_best_candidate(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from plugins import pointcloud_slam_navigation as navigation

    monkeypatch.setitem(sys.modules, 'cv2', _fake_cv2_module())
    monkeypatch.setattr(navigation, '_grid', lambda path, **kw: {})

    db, body, saved = _make_nav_db(tmp_path, repeated=False)
    engine = navigation.SavedMapNavigation(db)
    _attach_visual_matcher(engine, [(saved, 7)])
    odom = navigation._planar(10., -5., .7)
    res = engine.observe(1_000_000_000, body, odom, rgb_image=np.full((8, 8), 7, dtype=np.uint8))
    assert res['status'] == 'localized'
    np.testing.assert_allclose(res['pose'][:2, 3], saved[:2, 3], atol=.05)
    assert abs(navigation._yaw(res['pose']) - navigation._yaw(saved)) < .04

    # Without visual disambiguation, a repeated room stays unlocalized rather than guessing.
    rep_dir = tmp_path / 'rep'
    rep_dir.mkdir()
    db_rep, body_rep, _ = _make_nav_db(rep_dir, repeated=True)
    engine_rep = navigation.SavedMapNavigation(db_rep)
    res_rep = engine_rep.observe(1_000_000_000, body_rep, odom)
    assert res_rep['status'] == 'searching' and res_rep['pose'] is None


def test_saved_navigation_stationary_retry_and_parallel_init(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from plugins import pointcloud_slam_navigation as navigation

    monkeypatch.setitem(sys.modules, 'cv2', _fake_cv2_module())
    db, body, saved = _make_nav_db(tmp_path, repeated=False)

    # Verify _grid and _reference overlap concurrently during __init__.
    barrier = threading.Barrier(2, timeout=3.)
    orig_ref = navigation._reference

    def _parallel_grid(path, **kw):
        barrier.wait()
        return {}

    def _parallel_ref(path):
        barrier.wait()
        return orig_ref(path)

    monkeypatch.setattr(navigation, '_grid', _parallel_grid)
    monkeypatch.setattr(navigation, '_reference', _parallel_ref)
    engine = navigation.SavedMapNavigation(db)
    _attach_visual_matcher(engine, [(saved, 7)])

    # Frame 1 fails due to severe clutter/corruption; visual-aided stationary retry succeeds
    # after 2s + 3 new frames without waiting for 22 frames.
    odom = np.eye(4)
    rgb = np.full((8, 8), 7, dtype=np.uint8)
    occluded = body.copy()
    occluded[::2, 0] += 2.5
    occluded[1::2, 1] -= 2.5
    assert engine.observe(1_000_000_000, occluded, odom, rgb_image=rgb)['status'] == 'searching'
    assert engine.observe(1_700_000_000, body, odom, rgb_image=rgb)['status'] == 'searching'
    assert engine.observe(2_400_000_000, body, odom, rgb_image=rgb)['status'] == 'searching'
    res = engine.observe(3_100_000_000, body, odom, rgb_image=rgb)
    assert res['status'] == 'localized'
    np.testing.assert_allclose(res['pose'][:2, 3], saved[:2, 3], atol=.05)


def test_load_map_acp_action_times_out_and_clears_pending(monkeypatch):
    from plugins import pointcloud_slam_plugin as plugin_mod

    completed = []
    done = threading.Event()

    def _capture(action_id, status, result):
        completed.append((action_id, status, result))
        done.set()

    monkeypatch.setattr(plugin_mod, '_complete_acp_action', _capture)
    monkeypatch.setattr(plugin_mod, '_LOAD_MAP_TIMEOUT_S', 0.05)

    plugin = plugin_mod.PointCloudSlamPlugin({}, executor=None)
    plugin._start_load_action('load_map-test1', 'map-1', '3f', 1)
    assert done.wait(timeout=1.0)
    assert len(completed) == 1
    action_id, status, result = completed[0]
    assert action_id == 'load_map-test1'
    assert status == 'failed'
    assert result['state'] == 'timeout'
    assert result['map_name'] == '3f'
    assert 'timed out' in result['reason']
    assert plugin._load_action is None


def test_visual_orb_reranking_disambiguates_geometrically_identical_rooms(tmp_path, monkeypatch):
    import sys
    import types
    import numpy as np
    from plugins import pointcloud_slam_navigation as navigation

    fake_cv2 = _fake_cv2_module()
    monkeypatch.setitem(sys.modules, 'cv2', fake_cv2)
    monkeypatch.setattr(navigation, '_grid', lambda path, **kw: {})

    db, body, saved = _make_nav_db(tmp_path, repeated=True)
    second = saved.copy()
    second[0, 3] += 12.

    # Inject synthetic visual keyframes: room 1 has descriptor 0x00, room 2 has descriptor 0xFF.
    engine = navigation.SavedMapNavigation(db)
    des_room1 = np.zeros((30, 32), dtype=np.uint8)
    des_room2 = np.full((30, 32), 255, dtype=np.uint8)

    class _FakeOrb:
        def detectAndCompute(self, img, _mask):
            return [None] * 30, (des_room2 if int(img[0, 0]) == 2 else des_room1)

    class _FakeBF:
        def knnMatch(self, q, train, k=2):
            same = bool(np.array_equal(q, train))
            d0, d1 = (2.0, 40.0) if same else (50.0, 52.0)
            return [[types.SimpleNamespace(distance=d0), types.SimpleNamespace(distance=d1)] for _ in range(len(q))]

    engine._orb = _FakeOrb()
    engine._bf = _FakeBF()
    engine._visual_keyframes = [(saved, des_room1), (second, des_room2)]

    # Query with room 2's image -> must pick room 2 (+12m), not room 1.
    res = engine.observe(1_000_000_000, body, np.eye(4), rgb_image=np.full((8, 8), 2, dtype=np.uint8))
    assert res['status'] == 'localized'
    np.testing.assert_allclose(res['pose'][:2, 3], second[:2, 3], atol=.05)


@pytest.mark.parametrize('url,expect_verify', [
    ('https://localhost:15678', False),
    ('https://127.0.0.1:15678', False),
    ('https://[::1]:15678', False),
    ('https://agent-core.example.com:15678', True),
])
def test_complete_acp_action_only_skips_tls_verify_for_loopback(monkeypatch, url, expect_verify):
    import ssl
    import urllib.request
    from plugins import pointcloud_slam_plugin as plugin_mod

    captured = {}
    done = threading.Event()

    def _fake_urlopen(request, timeout=None, context=None):
        captured['url'] = request.full_url
        captured['check_hostname'] = context.check_hostname
        captured['verify_mode'] = context.verify_mode
        done.set()

    monkeypatch.setenv('AGENT_CORE_URL', url)
    monkeypatch.setattr(urllib.request, 'urlopen', _fake_urlopen)

    plugin_mod._complete_acp_action('act-tls', 'completed', {'ok': True})
    assert done.wait(timeout=1.0)
    assert captured['url'] == f'{url}/api/acp/complete'
    if expect_verify:
        assert captured['check_hostname'] is True
        assert captured['verify_mode'] == ssl.CERT_REQUIRED
    else:
        assert captured['check_hostname'] is False
        assert captured['verify_mode'] == ssl.CERT_NONE


def test_dynamic_point_filter_strips_walking_person_while_tolerating_legged_sway():
    import numpy as np
    from plugins.pointcloud_normalization import DynamicPointFilter
    from plugins import pointcloud_slam_plugin as plugin_mod

    # Default config enables dynamic object filtering.
    assert plugin_mod._DEFAULTS['filter_dynamic_objects'] is True
    assert plugin_mod._config_properties()['filter_dynamic_objects']['default'] is True

    flt = DynamicPointFilter()
    rng = np.random.default_rng(7)
    # 200 static wall points at x=2.0m (near field <= 3.5m) + 60 far wall points at x=4.5m (> 3.5m).
    static_near = np.column_stack([
        np.full(200, 2.0),
        np.linspace(-1.5, 1.5, 200),
        rng.uniform(0.2, 1.6, 200),
    ]).astype(np.float32)
    static_far = np.column_stack([
        np.full(60, 4.5),
        np.linspace(-1.5, 1.5, 60),
        rng.uniform(0.2, 1.6, 60),
    ]).astype(np.float32)

    def person_at(y_center):
        return np.column_stack([
            np.full(50, 1.5),
            rng.uniform(y_center - 0.12, y_center + 0.12, 50),
            rng.uniform(0.2, 1.6, 50),
        ]).astype(np.float32)

    # Frame 1 (warmup): passes all points through and seeds history.
    f1 = np.vstack([static_near, static_far, person_at(-1.0)])
    out1 = flt.filter_points(f1, np.eye(4), 1_000_000_000, origin_key='seg1')
    assert len(out1) == len(f1)

    # Frame 2 (0.5 s later): Bumi-like sway (+/-0.06 m XY, +/-0.09 m Z) on static near wall,
    # larger sway on far wall (> 3.5 m), and person walked +0.6 m laterally to y=-0.4.
    swayed_near = static_near + np.array([0.05, -0.05, 0.08], dtype=np.float32)
    swayed_far = static_far + np.array([0.25, -0.25, 0.20], dtype=np.float32)
    f2 = np.vstack([swayed_near, swayed_far, person_at(-0.4)])
    out2 = flt.filter_points(f2, np.eye(4), 1_500_000_000, origin_key='seg1')
    # All static near & far points survive; moving person (x=1.5) is stripped.
    assert np.count_nonzero(np.abs(out2[:, 0] - 1.5) < 0.05) == 0
    assert np.count_nonzero(np.abs(out2[:, 0] - 2.05) < 0.05) >= int(len(static_near) * 0.95)
    assert np.count_nonzero(np.abs(out2[:, 0] - 4.75) < 0.05) == len(static_far)

    # Frame 3: sudden large turn / unseen scene (< 30% overlap) -> safety bypass keeps all points.
    unseen = np.column_stack([
        np.full(200, -2.5),
        np.linspace(-1.5, 1.5, 200),
        rng.uniform(0.2, 1.6, 200),
    ]).astype(np.float32)
    out3 = flt.filter_points(unseen, np.eye(4), 2_000_000_000, origin_key='seg1')
    assert len(out3) == len(unseen)


def test_stationary_gating_defaults_and_validation_preserve_canvas_schema():
    from plugins import pointcloud_slam_plugin as plugin_mod

    assert plugin_mod._DEFAULTS['stationary_linear_m'] == pytest.approx(0.08)
    assert plugin_mod._DEFAULTS['stationary_angular_rad'] == pytest.approx(0.08)
    assert plugin_mod._DEFAULTS['stationary_refresh_interval_s'] == pytest.approx(2.5)
    assert list(plugin_mod._config_properties()) == ['child_from_cloud', 'force_3dof', 'filter_dynamic_objects']

    plugin = plugin_mod.PointCloudSlamPlugin({}, executor=None)
    plugin._validate(plugin._settings())
    for bad in (
        {'stationary_linear_m': -0.1},
        {'stationary_linear_m': True},
        {'stationary_angular_rad': float('nan')},
        {'stationary_refresh_interval_s': 0.0},
        {'stationary_refresh_interval_s': -1.0},
    ):
        with pytest.raises(ValueError):
            plugin._validate({**plugin._settings(), **bad})


def test_stop_mapping_zero_copy_move_and_single_snapshot_rebuild(tmp_path, monkeypatch):
    import sqlite3
    import struct
    from plugins import pointcloud_slam_library as lib_mod
    from plugins import pointcloud_slam_plugin as plugin_mod
    from plugins import pointcloud_slam_snapshot as snap_mod
    from plugins import pointcloud_slam_rtabmap as rtab_mod

    def _mk_db(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as conn:
            conn.execute('CREATE TABLE Node (id INTEGER PRIMARY KEY)')
            conn.execute('CREATE TABLE Data (id INTEGER PRIMARY KEY)')
            conn.execute('INSERT INTO Node VALUES (1)')
            conn.execute('INSERT INTO Data VALUES (1)')

    db = tmp_path / 'session' / '0.db'
    _mk_db(db)
    snap = struct.pack('<fffBI', 0.0, 0.0, 0.0, 19, 1) + struct.pack('<fff', 1.0, 0.0, 0.2)

    # 1) Same-filesystem move_databases=True commits atomically without leaving source behind.
    artifacts = {
        'segments': [{'segment_id': 'seg1', 'frame_id': 'map', 'database': str(db), 'snapshot': snap, 'places': []}],
        'statistics': {'backend_progress': {'connected_nodes': 560, 'new_connected_nodes': 60}},
    }
    map_id, rev, _ = lib_mod.save_rtabmap_revision(
        tmp_path, artifacts, {'max_disk_bytes': 10_000_000, 'reserve_bytes': 0},
        'm_move', None, 'req1', move_databases=True,
    )
    assert not db.exists()
    committed = tmp_path / 'maps' / map_id / 'revisions' / str(rev) / '0.db'
    assert committed.is_file()

    # 2) Incremental resume (< 80 new nodes, relocalizations >= 1) skips reprocess
    #    and runs rebuild_snapshot exactly once via artifacts(rebuild_snapshots=False).
    db2 = tmp_path / 'session2' / '0.db'
    _mk_db(db2)
    calls = {'artifacts_flags': [], 'reprocess': 0, 'rebuild': 0}

    class _Pending:
        def freeze_capture(self): pass
        def close(self): pass
        def artifacts(self, *, rebuild_snapshots=True):
            calls['artifacts_flags'].append(rebuild_snapshots)
            return {
                'segments': [{'segment_id': 'seg1', 'frame_id': 'map', 'database': str(db2), 'snapshot': snap, 'places': []}],
                'statistics': {
                    'native_recovery': {'state': 'external', 'relocalizations': 1},
                    'backend_progress': {'connected_nodes': 560, 'new_connected_nodes': 60},
                },
            }

    monkeypatch.setattr(plugin_mod, '_ARCHIVE_DIR', str(tmp_path))
    monkeypatch.setattr(rtab_mod, 'reprocess_database', lambda *a, **k: calls.__setitem__('reprocess', calls['reprocess'] + 1) or True)
    monkeypatch.setattr(snap_mod, 'rebuild', lambda *a, **k: calls.__setitem__('rebuild', calls['rebuild'] + 1) or snap)
    plugin = plugin_mod.PointCloudSlamPlugin({}, executor=None)
    plugin._dispose = lambda node: None
    plugin._node = _Pending()
    plugin._map_name = 'm_move'
    plugin._bound_map_id = map_id
    plugin._session_dir = db2.parent
    plugin._session_settings = {**plugin._settings(), 'max_disk_bytes': 10_000_000, 'reserve_bytes': 0}

    res = plugin._stop_mapping()
    assert res['state'] == 'saved' and res['revision'] == 2
    assert calls['artifacts_flags'] == [False]
    assert calls['reprocess'] == 0
    assert calls['rebuild'] == 1


def test_load_map_prewarm_adoption_and_ready_timer_reset(tmp_path, monkeypatch):
    from plugins import pointcloud_slam_plugin as plugin_mod

    db_a = tmp_path / 'a.db'
    db_b = tmp_path / 'b.db'
    db_a.write_bytes(b'a')
    db_b.write_bytes(b'b')

    class _FakeLocalizer:
        def __init__(self, has_rgb=True):
            self.closed = False
            self._has_rgb = has_rgb

        def is_alive(self):
            return not self.closed

        def close(self):
            self.closed = True

    plugin = plugin_mod.PointCloudSlamPlugin({}, executor=None)
    warm_a = _FakeLocalizer(has_rgb=True)
    with plugin._warm_lock:
        plugin._warm_db = db_a.resolve()
        plugin._warm_localizer = warm_a
        plugin._warm_has_rgb = True
        plugin._warm_done.set()

    # Matching DB adopts warm localizer without closing it.
    adopted = plugin._take_warm_localizer(db_a, has_rgb=True)
    assert adopted is warm_a
    assert not warm_a.closed

    # Scan-only warm localizer must NEVER be adopted by an RGB navigation session.
    warm_scan_only = _FakeLocalizer(has_rgb=False)
    with plugin._warm_lock:
        plugin._warm_db = db_a.resolve()
        plugin._warm_localizer = warm_scan_only
        plugin._warm_has_rgb = True
        plugin._warm_done.set()
    assert plugin._take_warm_localizer(db_a, has_rgb=True) is None
    assert warm_scan_only.closed

    # Mismatched DB closes old standby localizer and returns None.
    warm_a2 = _FakeLocalizer()
    with plugin._warm_lock:
        plugin._warm_db = db_a.resolve()
        plugin._warm_localizer = warm_a2
        plugin._warm_has_rgb = True
        plugin._warm_done.set()
    assert plugin._take_warm_localizer(db_b, has_rgb=True) is None
    assert warm_a2.closed

    # localizer_ready re-arms the load_map timeout cleanly.
    completed = []
    done = threading.Event()
    monkeypatch.setattr(plugin_mod, '_complete_acp_action', lambda aid, st, res: (completed.append((aid, st, res)), done.set()))
    monkeypatch.setattr(plugin_mod, '_LOAD_MAP_TIMEOUT_S', 0.08)
    plugin._start_load_action('load_map-rearm', 'm1', '5f', 4)
    plugin._on_navigation_status({'state': 'searching', 'localizer_ready': True})
    assert plugin._load_action is not None and plugin._load_action['ready_armed'] is True
    assert done.wait(timeout=1.0)
    assert completed and completed[0][1] == 'failed' and completed[0][2]['state'] == 'timeout'

    # RtabmapNativeLocalizer initializes all attributes before rebind().
    from plugins.pointcloud_slam_rtabmap_loc import RtabmapNativeLocalizer
    loc = RtabmapNativeLocalizer(None, db_a, has_rgb=False)
    assert loc._namespace.startswith('/pointcloud_slam_loc_')
    assert loc._process is None
    cb = lambda *a: None
    loc.rebind(on_localized=cb, on_info=cb)
    assert loc._on_localized is cb and loc._on_info is cb
    loc.close()


def test_cold_start_relocalization_rejects_single_low_inlier_and_confirms_consensus():
    import numpy as np
    from plugins.pointcloud_slam_navigation_ros import SavedNavigationNode

    node = SavedNavigationNode.__new__(SavedNavigationNode)
    node._condition = threading.Condition()
    node._closed = False
    node._project_stop = threading.Event()
    node._latest = (1, np.eye(4), np.eye(4), 1.0)
    node._status = {'state': 'searching'}
    node._anchor = None
    node._miss_streak = 0
    node._last_diag = {}
    node._has_rgb_sub = True
    node._candidate_anchor = None
    node._cold_candidate = None
    node._last_localized_pose = None
    node._last_localized_anchor = None
    published = []
    node._publish_current = lambda: (
        node._status.update({'state': 'localized'}),
        published.append(node._anchor[1].copy()),
    )

    pose_wrong = np.eye(4)
    pose_wrong[0, 3], pose_wrong[1, 3] = -0.16, -0.11
    # Proximity-only (loop=0) match must NEVER trigger RGB cold start lock even if repeated.
    node._on_native_localized(90, pose_wrong, np.eye(4), 9.0, {'loop_closure_id': 0, 'proximity_detection_id': 573, 'visual_inliers': 33})
    node._on_native_localized(95, pose_wrong, np.eye(4), 9.5, {'loop_closure_id': 0, 'proximity_detection_id': 573, 'visual_inliers': 35})
    assert node._anchor is None and not published

    # Single low-inlier global loop match (inliers=26) must be buffered, not locked.
    node._on_native_localized(100, pose_wrong, np.eye(4), 10.0, {'loop_closure_id': 2, 'visual_inliers': 26})
    assert node._anchor is None and not published

    # Inconsistent 2nd low-inlier match (3 m away) replaces buffer without locking.
    pose_real = np.eye(4)
    pose_real[0, 3], pose_real[1, 3] = 2.89, -1.15
    node._on_native_localized(200, pose_real, np.eye(4), 11.0, {'loop_closure_id': 568, 'visual_inliers': 28})
    assert node._anchor is None and not published

    # Consistent 2nd low-inlier match within 0.5 m & 20 deg confirms and locks.
    pose_real2 = pose_real.copy()
    pose_real2[0, 3] += 0.12
    node._on_native_localized(300, pose_real2, np.eye(4), 12.0, {'loop_closure_id': 569, 'visual_inliers': 25})
    assert node._anchor is not None and len(published) == 1

    # High-confidence match (inliers=54) locks immediately on first frame.
    node._status = {'state': 'searching'}
    node._anchor = None
    node._cold_candidate = None
    node._on_native_localized(400, pose_real, np.eye(4), 20.0, {'loop_closure_id': 570, 'visual_inliers': 54})
    assert node._anchor is not None and len(published) == 2
