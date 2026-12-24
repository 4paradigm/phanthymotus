"""Canvas SLAM metadata routing contract (ROS-free).

Run: cd agent-core && python3 -m pytest -q tests/test_start_project_slam_metadata.py
"""
import asyncio
import os
import pathlib
import sys
import tempfile
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

from api import config as config_api  # noqa: E402
from api.slam_metadata import collect_slam_inputs, SlamRoutingError  # noqa: E402
import config  # noqa: E402


def _card(cid, name):
    return {'id': cid, 'toolName': name, 'mcpId': 'test-mcp'}


def _wire(src, port, dst, topic, fmt):
    return {'fromCardId': src, 'fromPortIdx': str(port), 'toCardId': dst,
            'toPortIdx': '0', 'fromTopic': topic, 'format': fmt}


@pytest.fixture
def rig(monkeypatch):
    starts, infos = {}, []
    ports = {
        'odom': [{'topic': '/loco/state', 'format': 'data/json'},
                 {'topic': '/slam/odom', 'format': 'state/odom'}],
        'cloud': [{'topic': '/lidar/display', 'format': 'sensor/pointcloud'},
                  {'topic': '/lidar/native', 'format': 'sensor/pointcloud2'}],
        'other': [{'topic': '/other/cloud', 'format': 'sensor/pointcloud2'}],
        'depth': [{'topic': '/bumi/depth', 'format': 'image/depth-zlib'}],
    }
    extra = {
        'odom': {'odom_interface': {'schema': 'motus.odom/1',
                    'slam_pose': {'available': False, 'profile': 'motus_slam/1'}},
                 'input_metadata': [{'schema': 'motus.slam_input/1', 'topic': '/slam/odom',
                                     'format': 'state/odom', 'source_id': 'g1/odom'}]},
        'cloud': {'input_metadata': [
            {'schema': 'motus.slam_input/1', 'topic': '/lidar/native',
             'format': 'sensor/pointcloud2', 'source_id': 'g1/lidar'},
            {'schema': 'motus.slam_input/1', 'topic': '/lidar/display',
             'format': 'sensor/pointcloud', 'source_id': 'display-only'}]},
        'other': {'input_metadata': [{'schema': 'motus.slam_input/1',
                   'topic': '/other/cloud', 'format': 'sensor/pointcloud2'}]},
        'depth': {'input_metadata': [{'topic': '/bumi/depth',
                                     'format': 'image/depth-zlib',
                                     'source_id': 'measured-depth',
                                     'clock': {'verified': False}}]},
    }

    async def call(mcp_id, req, timeout_s=None):
        action, cid = req.arguments.get('action'), req.arguments.get('instance_id')
        if action == 'start':
            starts[cid] = dict(req.arguments)
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            infos.append(cid)
            return {'code': 200, 'data': {'state': 'running',
                    'topic_out': ports.get(cid, []), **extra.get(cid, {})}}
        return {'code': 200, 'data': {'state': 'idle'}}

    class Req:
        def __init__(self, tool, arguments):
            self.tool, self.arguments = tool, arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool, mcp.MCPCallRequest = call, Req
    stream = types.ModuleType('api.motus_stream')
    events = []
    async def push(event):
        events.append(event)
    stream.push_event = push
    inspection = types.ModuleType('api.inspection')
    async def register(*_args):
        return None
    inspection.register_topic_internal = register
    channel = types.ModuleType('channel.manager')
    channel.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    channel._get_channel_configs = lambda: []
    for name, module in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                         ('api.inspection', inspection), ('channel.manager', channel)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(config.main, 'services', {'mcp': [{'id': 'test-mcp', 'tools': [
        {'name': 'pointcloud_slam', 'inputSchema': {'x-slam-input-contract': 'motus.slam_input/1'}},
        {'name': 'pointcloud', 'inputSchema': {'x-input-metadata-consumer': True}},
        {'name': 'navi', 'inputSchema': {'x-input-bindings': True}},
    ]}]})
    return types.SimpleNamespace(starts=starts, infos=infos, events=events,
                                 ports=ports, extra=extra)


def run(layout):
    config.main['canvas_layout'] = layout
    return asyncio.run(config_api._do_start_project_impl())


def test_g1_second_ports_flow_to_slam_without_other_ports_or_cards(rig):
    layout = {'cards': [_card('slam', 'pointcloud_slam'),
                        _card('other', 'other'), _card('cloud', 'lidar_cloud'),
                        _card('odom', 'loco_state')],
              'connections': [
                  _wire('odom', 1, 'slam', '/slam/odom', 'state/odom'),
                  _wire('cloud', 1, 'slam', '/lidar/native', 'sensor/pointcloud2')]}
    assert run(layout) is not False
    args = rig.starts['slam']
    assert args['input_topics'] == ['/slam/odom', '/lidar/native']
    assert args['input_bindings'] == {'/slam/odom': 'state/odom',
                                      '/lidar/native': 'sensor/pointcloud2'}
    assert set(args['odom_interfaces']) == {'/slam/odom'}
    assert args['odom_interfaces']['/slam/odom']['slam_pose']['available'] is False
    assert set(args['input_metadata']) == {'/slam/odom', '/lidar/native'}
    assert args['input_metadata']['/lidar/native']['source_id'] == 'g1/lidar'
    assert rig.infos.count('odom') == rig.infos.count('cloud') == 1


def test_unverified_declarations_are_passed_without_upgrading_trust(rig):
    rig.extra['cloud']['input_metadata'][0]['clock'] = {
        'mapping': 'unknown', 'verified': False}
    layout = {'cards': [_card('odom', 'loco_state'), _card('cloud', 'lidar_cloud'),
                        _card('slam', 'pointcloud_slam')],
              'connections': [_wire('odom', 1, 'slam', '/slam/odom', 'state/odom'),
                              _wire('cloud', 1, 'slam', '/lidar/native', 'sensor/pointcloud2')]}
    run(layout)
    assert rig.starts['slam']['input_metadata']['/lidar/native']['clock']['verified'] is False
    assert rig.starts['slam']['odom_interfaces']['/slam/odom']['slam_pose']['available'] is False


def test_unconnected_legacy_card_receives_no_new_slam_arguments(rig):
    layout = {'cards': [_card('odom', 'loco_state'), _card('other', 'other')],
              'connections': [_wire('odom', 0, 'other', '/loco/state', 'data/json')]}
    run(layout)
    assert 'input_bindings' not in rig.starts['other']
    assert 'input_metadata' not in rig.starts['other']


def test_missing_live_source_info_never_creates_calibration_or_clock_proofs():
    conns = [_wire('odom', 1, 'slam', '/slam/odom', 'state/odom')]
    out = collect_slam_inputs(conns, {}, lambda c: c['fromTopic'])
    assert out == {'input_bindings': {'/slam/odom': 'state/odom'},
                   'input_metadata': {}, 'odom_interfaces': {}}


def test_duplicate_topic_and_wrong_port_format_fail_explicitly():
    c = _wire('src', 0, 'slam', '/same', 'state/odom')
    info = {'src': {'topic_out': [{'topic': '/same', 'format': 'state/odom'}]}}
    with pytest.raises(SlamRoutingError, match='duplicate inbound'):
        collect_slam_inputs([c, c], info, lambda x: x['fromTopic'])
    with pytest.raises(SlamRoutingError, match='saved wire format conflicts'):
        collect_slam_inputs([dict(c, format='sensor/pointcloud2')],
                            info, lambda x: x['fromTopic'])


def test_multiple_odometry_outputs_cannot_reuse_one_unkeyed_interface():
    conns = [_wire('src', 1, 'slam', '/b', 'state/odom')]
    info = {'src': {'topic_out': [{'topic': '/a', 'format': 'state/odom'},
                                  {'topic': '/b', 'format': 'state/odom'}],
                    'odom_interface': {'schema': 'motus.odom/1'}}}
    out = collect_slam_inputs(conns, info, lambda c: c['fromTopic'])
    assert out['odom_interfaces'] == {}


def test_malformed_explicit_odom_interface_values_are_not_dropped():
    conns = [_wire('src', 0, 'slam', '/odom', 'state/odom')]
    ports = [{'topic': '/odom', 'format': 'state/odom'}]

    keyed = collect_slam_inputs(conns, {
        'src': {'topic_out': ports, 'odom_interfaces': {'/odom': 'invalid'}}
    }, lambda c: c['fromTopic'])
    assert keyed['odom_interfaces']['/odom'] == 'invalid'

    legacy = collect_slam_inputs(conns, {
        'src': {'topic_out': ports, 'odom_interface': 'invalid'}
    }, lambda c: c['fromTopic'])
    assert legacy['odom_interfaces']['/odom'] == 'invalid'


def test_malformed_odom_interfaces_container_is_rejected():
    conns = [_wire('src', 0, 'slam', '/odom', 'state/odom')]
    info = {'src': {'topic_out': [{'topic': '/odom', 'format': 'state/odom'}],
                    'odom_interfaces': ['invalid']}}
    with pytest.raises(SlamRoutingError, match='odom_interfaces'):
        collect_slam_inputs(conns, info, lambda c: c['fromTopic'])


def test_missing_topic_keyed_odom_interface_remains_pending():
    conns = [_wire('src', 0, 'slam', '/odom', 'state/odom')]
    info = {'src': {'topic_out': [{'topic': '/odom', 'format': 'state/odom'}],
                    'odom_interfaces': {}}}
    result = collect_slam_inputs(conns, info, lambda c: c['fromTopic'])
    assert result['odom_interfaces'] == {}


@pytest.mark.parametrize('source_port,saved_topic', [(0, '/bumi/depth'), (1, '/old/depth')])
def test_pointcloud_receives_only_connected_depth_provenance(rig, source_port, saved_topic):
    layout = {'cards': [_card('other', 'other'), _card('depth', 'depth'),
                        _card('cloud', 'pointcloud')],
              'connections': [_wire('depth', source_port, 'cloud', saved_topic,
                                    'image/depth-zlib')]}
    assert run(layout) is not False
    assert rig.starts['cloud']['input_topic'] == '/bumi/depth'
    assert rig.starts['cloud']['input_metadata'] == {
        '/bumi/depth': {'topic': '/bumi/depth', 'format': 'image/depth-zlib',
                        'source_id': 'measured-depth',
                        'clock': {'verified': False}}}
    assert 'input_bindings' not in rig.starts['cloud']
    assert rig.infos.count('depth') == 1


def test_unconnected_or_stale_source_declarations_cannot_be_forwarded(rig):
    from api.slam_metadata import collect_connected_metadata
    conns = [_wire('depth', 0, 'cloud', '/bumi/depth', 'image/depth-zlib')]
    # A second declaration for another robot lives in the same info() but was
    # never connected to this consumer.
    info = {'depth': {'topic_out': rig.ports['depth'],
                      'input_metadata': [
                          rig.extra['depth']['input_metadata'][0],
                          {'topic': '/elsewhere/depth', 'format': 'image/depth-zlib'}]}}
    metadata = collect_connected_metadata(conns, info, lambda c: c['fromTopic'])
    assert list(metadata) == ['/bumi/depth']
    # A saved canvas topic is not evidence that the live producer still emits
    # it after a restart.
    info['depth']['topic_out'][0] = {'topic': '/new/topic', 'format': 'image/depth-zlib'}
    assert collect_connected_metadata(conns, info, lambda c: c['fromTopic']) == {}


@pytest.mark.parametrize('source,tool,port,topic,fmt', [
    ('cloud', 'pointcloud_slam', 1, '/lidar/native', 'sensor/pointcloud2'),
    ('depth', 'pointcloud', 0, '/bumi/depth', 'image/depth-zlib'),
])
def test_metadata_start_failure_identifies_the_card(rig, monkeypatch, source, tool, port, topic, fmt):
    rig.extra[source]['input_metadata'].append(dict(rig.extra[source]['input_metadata'][0]))
    rolled_back = []
    async def stop():
        rolled_back.append(True)
    monkeypatch.setattr(config_api, '_do_stop_project', stop)
    layout = {'cards': [_card(source, source), _card('failed-instance', tool)],
              'connections': [_wire(source, port, 'failed-instance', topic, fmt)]}
    assert run(layout) is False
    errors = [e['payload'] for e in rig.events
              if e['type'] == 'project_start_item' and e['payload']['status'] == 'error']
    assert len(errors) == 1
    assert errors[0]['card_id'] == 'failed-instance'
    done = next(e['payload'] for e in rig.events if e['type'] == 'project_start_done')
    assert done['errors'] == [f'{tool} (failed-instance)']
    assert 'failed-instance' not in rig.starts and rolled_back == [True]


def test_connected_cloud_capture_mount_is_forwarded_without_other_ports():
    cloud = {'schema': 'motus.camera/1', 'topic': '/metric', 'format': 'sensor/pointcloud2',
             'vendor': {'body_mount': {'topic': '/actual/mount'}}}
    other = {'schema': 'motus.camera/1', 'topic': '/unconnected', 'format': 'sensor/pointcloud2'}
    infos = {'c': {'topic_out': [{'topic': '/metric', 'format': 'sensor/pointcloud2'}],
                   'camera_info': [other, cloud]}}
    wire = _wire('c', 0, 'slam', '/metric', 'sensor/pointcloud2')
    got = collect_slam_inputs([wire], infos, lambda c: c['fromTopic'])
    assert got['camera_infos'] == {'/metric': cloud}
    got['camera_infos']['/metric']['vendor']['body_mount']['topic'] = '/changed'
    assert cloud['vendor']['body_mount']['topic'] == '/actual/mount'
    infos['c']['camera_info'].append(cloud)
    with pytest.raises(SlamRoutingError, match='duplicate'):
        collect_slam_inputs([wire], infos, lambda c: c['fromTopic'])


def test_slam_routing_error_log_escapes_and_caps_untrusted_topic(rig, monkeypatch, capsys, caplog):
    import logging
    topic = '/lidar/\nFORGED\r\x1b[31m\x00\u2028' + 'x' * 5000
    rig.ports['cloud'][1]['topic'] = topic
    rig.extra['cloud']['input_metadata'] = [
        {'topic': topic, 'format': 'sensor/pointcloud2'},
        {'topic': topic, 'format': 'sensor/pointcloud2'},
    ]
    async def stop():
        pass
    monkeypatch.setattr(config_api, '_do_stop_project', stop)
    layout = {'cards': [_card('cloud', 'lidar_cloud'), _card('slam', 'pointcloud_slam')],
              'connections': [_wire('cloud', 1, 'slam', topic, 'sensor/pointcloud2')]}
    with caplog.at_level(logging.WARNING, logger='main'):
        assert run(layout) is False
    lines = [record.getMessage() for record in caplog.records]
    stdout = capsys.readouterr().out
    if stdout:
        lines.extend(stdout.split('\n'))
    output = '\n'.join(lines)
    line = next(msg for msg in lines if 'SLAM' in msg)
    assert '\\nFORGED\\r\\x1b' in line
    assert not any(c in output for c in ('\r', '\x1b', '\x00', '\u2028'))
    assert len(line) <= 1100
    event = next(e['payload'] for e in rig.events if e['type'] == 'project_start_item'
                 and e['payload'].get('card_id') == 'slam')
    assert topic in event['message']  # UI diagnostics remain complete.


def test_connected_rgb_routes_only_its_live_camera_without_spatial_metadata(rig):
    camera = {'schema': 'motus.camera/1', 'topic': '/rgb/live', 'format': 'image/jpeg',
              'K': [500, 0, 320, 0, 500, 240, 0, 0, 1],
              'vendor': {'clock_id': 'capture-clock'}}
    rig.ports['rgb'] = [{'topic': '/rgb/other', 'format': 'image/jpeg'},
                        {'topic': '/rgb/live', 'format': 'image/jpeg'}]
    rig.extra['rgb'] = {'camera_info': [dict(camera, topic='/rgb/other'), camera],
                        'input_metadata': [{'topic': '/rgb/live', 'format': 'image/jpeg'}]}
    layout = {'cards': [_card('slam', 'pointcloud_slam'), _card('rgb', 'camera'),
                        _card('odom', 'loco_state'), _card('cloud', 'lidar_cloud')],
              'connections': [_wire('odom', 1, 'slam', '/slam/odom', 'state/odom'),
                              _wire('cloud', 1, 'slam', '/lidar/native', 'sensor/pointcloud2'),
                              _wire('rgb', 1, 'slam', '/rgb/live', 'image/jpeg')]}
    assert run(layout) is not False
    args = rig.starts['slam']
    assert args['input_bindings']['/rgb/live'] == 'image/jpeg'
    assert args['camera_infos'] == {'/rgb/live': camera}
    assert set(args['input_metadata']) == {'/slam/odom', '/lidar/native'}
    args['camera_infos']['/rgb/live']['vendor']['clock_id'] = 'changed'
    assert camera['vendor']['clock_id'] == 'capture-clock'


def test_rgb_camera_claim_without_live_output_is_not_forwarded():
    wire = _wire('rgb', 0, 'slam', '/rgb', 'image/jpeg')
    info = {'rgb': {'camera_info': [{'schema': 'motus.camera/1',
                                     'topic': '/rgb', 'format': 'image/jpeg'}]}}
    got = collect_slam_inputs([wire], info, lambda c: c['fromTopic'])
    assert got['input_bindings'] == {'/rgb': 'image/jpeg'}
    assert 'camera_infos' not in got


def test_invalid_rgb_calibration_is_forwarded_for_optional_fallback():
    wire = _wire('rgb', 0, 'slam', '/rgb', 'image/jpeg')
    malformed = {'schema': 'motus.camera/1', 'topic': '/rgb', 'format': 'wrong'}
    info = {'rgb': {'topic_out': [{'topic': '/rgb', 'format': 'image/jpeg'}],
                    'camera_info': [malformed]}}
    got = collect_slam_inputs([wire], info, lambda c: c['fromTopic'])
    assert got['camera_infos']['/rgb'] == malformed
    info['rgb']['camera_info'].append(dict(malformed))
    got = collect_slam_inputs([wire], info, lambda c: c['fromTopic'])
    assert got['camera_infos']['/rgb'] == [malformed, malformed]


def optional_rgb_layout(rig, monkeypatch, *, live_format='image/jpeg', live_topic=''):
    monkeypatch.setitem(config.main, 'services', {'mcp': [{
        'id': 'test-mcp', 'tools': [{'name': 'pointcloud_slam',
        'inputSchema': {'x-slam-input-contract': 'motus.slam_input/1'},
        'topic_in': [{'format': 'state/odom'}, {'format': 'sensor/pointcloud2'},
                     {'format': 'image/jpeg', 'optional': True}]}]}]})
    rig.ports['rgb'] = [{'topic': live_topic, 'format': live_format}]
    return {'cards': [_card('odom', 'loco_state'), _card('cloud', 'lidar_cloud'),
                      _card('rgb', 'camera'), _card('slam', 'pointcloud_slam')],
            'connections': [
                _wire('odom', 1, 'slam', '/slam/odom', 'state/odom'),
                dict(_wire('cloud', 1, 'slam', '/lidar/native', 'sensor/pointcloud2'), toPortIdx='1'),
                dict(_wire('rgb', 0, 'slam', '', 'image/jpeg'), toPortIdx='2')]}


@pytest.mark.parametrize('topic,fmt,saved_topic', [
    ('', 'image/jpeg', ''), ('', 'image/jpeg', '/cached/rgb'),
    ('/live/rgb', 'image/png', ''), ('/live/rgb', 'state/odom', '')])
def test_unavailable_declared_optional_rgb_starts_with_required_pair_and_diagnostic(
        rig, monkeypatch, topic, fmt, saved_topic):
    layout = optional_rgb_layout(rig, monkeypatch, live_topic=topic, live_format=fmt)
    layout['connections'][2]['fromTopic'] = saved_topic
    assert run(layout) is not False
    args = rig.starts['slam']
    assert args['input_topics'] == ['/slam/odom', '/lidar/native']
    assert args['input_bindings'] == {'/slam/odom': 'state/odom',
                                      '/lidar/native': 'sensor/pointcloud2'}
    diagnostic, = args['optional_input_diagnostics']
    assert diagnostic['field'] == 'rgb_input'
    assert diagnostic['port_index'] == 2
    assert diagnostic['source_card_id'] == 'rgb'
    assert diagnostic['reason']
    assert layout['connections'][2]['toPortIdx'] == '2'


@pytest.mark.parametrize('slot', ['0', '1', 'bad', '-1'])
def test_unresolved_required_or_invalid_slot_is_never_optional_rgb(rig, monkeypatch, slot):
    layout = optional_rgb_layout(rig, monkeypatch)
    layout['connections'][2]['toPortIdx'] = slot
    async def stop():
        pass
    monkeypatch.setattr(config_api, '_do_stop_project', stop)
    assert run(layout) is False
    assert 'slam' not in rig.starts


def test_saved_optional_claim_cannot_exempt_a_required_consumer_port(rig, monkeypatch):
    layout = optional_rgb_layout(rig, monkeypatch)
    services = config.main['services']
    services['mcp'][0]['tools'][0]['topic_in'][2]['optional'] = False
    monkeypatch.setitem(config.main, 'services', services)
    layout['cards'][-1]['topicIn'] = [
        {'format': 'state/odom'}, {'format': 'sensor/pointcloud2'},
        {'format': 'image/jpeg', 'optional': True}]
    async def stop():
        pass
    monkeypatch.setattr(config_api, '_do_stop_project', stop)
    assert run(layout) is False
    assert 'slam' not in rig.starts


def test_reconnected_optional_rgb_uses_the_live_single_output(rig, monkeypatch):
    layout = optional_rgb_layout(rig, monkeypatch, live_topic='/live/rgb')
    layout['connections'][2].update(fromPortIdx='1', fromTopic='/old/rgb')
    camera = {'schema': 'motus.camera/1', 'topic': '/live/rgb', 'format': 'image/jpeg'}
    rig.extra['rgb'] = {'camera_info': [camera]}
    assert run(layout) is not False
    args = rig.starts['slam']
    assert args['input_bindings'].get('/live/rgb') == 'image/jpeg'
    assert args['camera_infos'] == {'/live/rgb': camera}
    assert 'optional_input_diagnostics' not in args


def test_reconnected_source_cannot_reuse_a_saved_format_for_a_different_live_type(rig, monkeypatch):
    rig.ports['cloud'] = [{'topic': '/live/state', 'format': 'state/odom'}]
    layout = {'cards': [_card('odom', 'loco_state'), _card('cloud', 'lidar_cloud'),
                        _card('slam', 'pointcloud_slam')],
              'connections': [_wire('odom', 1, 'slam', '/slam/odom', 'state/odom'),
                              _wire('cloud', 1, 'slam', '/old/cloud', 'sensor/pointcloud2')]}
    async def stop():
        pass
    monkeypatch.setattr(config_api, '_do_stop_project', stop)
    assert run(layout) is False
    assert 'slam' not in rig.starts
    assert any('saved wire format conflicts' in e['payload'].get('message', '')
               for e in rig.events if e['type'] == 'project_start_item')


def test_out_of_range_consumer_slot_does_not_inherit_a_sole_optional_rgb_port():
    wire = dict(_wire('rgb', 0, 'slam', '', 'image/jpeg'), toPortIdx='1')
    with pytest.raises(SlamRoutingError, match='unresolved source topic'):
        collect_slam_inputs([wire], {}, lambda c: '',
                            input_ports=[{'format': 'image/jpeg', 'optional': True}])


@pytest.mark.parametrize('declarations', [None, 1, True, 'not-a-list',
    {'topic': '/lidar/native', 'format': 'sensor/pointcloud2', 'K': [1]}])
def test_nonlist_cloud_camera_info_remains_optional_during_start(rig, declarations):
    rig.extra['cloud']['camera_info'] = declarations
    layout = {'cards': [_card('odom', 'loco_state'), _card('cloud', 'lidar_cloud'),
                        _card('slam', 'pointcloud_slam')],
              'connections': [_wire('odom', 1, 'slam', '/slam/odom', 'state/odom'),
                              _wire('cloud', 1, 'slam', '/lidar/native', 'sensor/pointcloud2')]}
    assert run(layout) is not False
    args = rig.starts['slam']
    assert args['input_bindings']['/lidar/native'] == 'sensor/pointcloud2'
    assert 'camera_infos' not in args
    assert args['input_metadata']['/lidar/native'] == rig.extra['cloud']['input_metadata'][0]


@pytest.mark.parametrize('declarations,error', [
    ([{'topic': '/cloud', 'format': 'sensor/pointcloud2'}] * 2, 'duplicate camera_info'),
    ([{'topic': '/cloud', 'format': 'image/jpeg'}], 'camera_info format mismatch'),
])
def test_cloud_camera_info_lists_still_reject_duplicate_or_conflicting_formats(declarations, error):
    wire = _wire('cloud', 0, 'slam', '/cloud', 'sensor/pointcloud2')
    info = {'cloud': {'topic_out': [{'topic': '/cloud', 'format': 'sensor/pointcloud2'}],
                      'camera_info': declarations}}
    with pytest.raises(SlamRoutingError, match=error):
        collect_slam_inputs([wire], info, lambda c: c['fromTopic'])


def test_saved_map_pose_and_depth_reach_navigation_without_visual_objects(rig, monkeypatch):
    monkeypatch.setitem(config.main, 'services', {'mcp': [{'id': 'test-mcp', 'tools': [
        {'name': 'navi', 'inputSchema': {'x-input-bindings': True}},
    ]}]})
    rig.ports['slam'] = [
        {'topic': '/pointcloud_slam/map', 'format': 'sensor/mapping'},
        {'topic': '/pointcloud_slam/status', 'format': 'data/json'},
        {'topic': '/pointcloud_slam/navigation_map', 'format': 'data/navigation-map'},
        {'topic': '/pointcloud_slam/map_pose', 'format': 'state/map-pose'},
    ]
    connections = [
        dict(_wire('odom', 1, 'slam', '/slam/odom', 'state/odom'), toPortIdx='0'),
        dict(_wire('cloud', 1, 'slam', '/lidar/native', 'sensor/pointcloud2'), toPortIdx='1'),
        dict(_wire('depth', 0, 'nav', '/bumi/depth', 'image/depth-zlib'), toPortIdx='2'),
        dict(_wire('odom', 1, 'nav', '/slam/odom', 'state/odom'), toPortIdx='3'),
        dict(_wire('slam', 2, 'nav', '', 'data/navigation-map'), toPortIdx='6'),
        dict(_wire('slam', 3, 'nav', '', 'state/map-pose'), toPortIdx='5'),
    ]
    cards = [_card('nav', 'navi'), _card('slam', 'pointcloud_slam'), _card('depth', 'camera_depth'),
             _card('cloud', 'lidar_cloud'), _card('odom', 'loco_state')]
    assert run({'cards': cards, 'connections': connections}) is True
    assert set(rig.starts['nav']['input_topics']) == {
        '/bumi/depth', '/slam/odom', '/pointcloud_slam/navigation_map', '/pointcloud_slam/map_pose'}
    assert rig.starts['nav']['input_bindings'] == {
        '/bumi/depth': 'image/depth-zlib',
        '/slam/odom': 'state/odom',
        '/pointcloud_slam/navigation_map': 'data/navigation-map',
        '/pointcloud_slam/map_pose': 'state/map-pose',
    }


def test_non_default_namespaced_navigation_map_reaches_navi_without_global_fallback(rig, monkeypatch):
    monkeypatch.setitem(config.main, 'services', {'mcp': [{'id': 'test-mcp', 'tools': [
        {'name': 'navi', 'inputSchema': {'x-input-bindings': True}},
    ]}]})
    rig.ports['slam'] = [
        {'topic': '/floor2/map', 'format': 'sensor/mapping'},
        {'topic': '/floor2/status', 'format': 'data/json'},
        {'topic': '/floor2/nav_grid', 'format': 'data/navigation-map'},
        {'topic': '/floor2/pose', 'format': 'state/map-pose'},
    ]
    connections = [
        dict(_wire('odom', 1, 'slam', '/slam/odom', 'state/odom'), toPortIdx='0'),
        dict(_wire('cloud', 1, 'slam', '/lidar/native', 'sensor/pointcloud2'), toPortIdx='1'),
        dict(_wire('depth', 0, 'nav', '/bumi/depth', 'image/depth-zlib'), toPortIdx='2'),
        dict(_wire('slam', 2, 'nav', '', 'data/navigation-map'), toPortIdx='6'),
        dict(_wire('slam', 3, 'nav', '', 'state/map-pose'), toPortIdx='5'),
    ]
    cards = [_card('nav', 'navi'), _card('slam', 'pointcloud_slam'), _card('depth', 'camera_depth'),
             _card('cloud', 'lidar_cloud'), _card('odom', 'loco_state')]
    assert run({'cards': cards, 'connections': connections}) is True
    assert set(rig.starts['nav']['input_topics']) == {'/bumi/depth', '/floor2/nav_grid', '/floor2/pose'}
    assert '/pointcloud_slam/navigation_map' not in rig.starts['nav']['input_topics']
    assert rig.starts['nav']['input_bindings'] == {
        '/bumi/depth': 'image/depth-zlib',
        '/floor2/nav_grid': 'data/navigation-map',
        '/floor2/pose': 'state/map-pose',
    }

def test_input_bindings_follow_schema_flag_not_hardcoded_tool_name(rig, monkeypatch):
    monkeypatch.setitem(config.main, 'services', {'mcp': [{'id': 'test-mcp', 'tools': [
        {'name': 'custom_navigator', 'inputSchema': {'x-input-bindings': True}},
        {'name': 'navi', 'inputSchema': {}, 'topic_in': [{'format': 'image/depth-zlib'}]},
    ]}]})
    connections = [
        dict(_wire('depth', 0, 'custom', '/bumi/depth', 'image/depth-zlib'), toPortIdx='0'),
        dict(_wire('depth', 0, 'plain_navi', '/bumi/depth', 'image/depth-zlib'), toPortIdx='0'),
    ]
    cards = [_card('custom', 'custom_navigator'), _card('plain_navi', 'navi'), _card('depth', 'camera_depth')]
    assert run({'cards': cards, 'connections': connections}) is True
    assert rig.starts['custom']['input_bindings'] == {'/bumi/depth': 'image/depth-zlib'}
    assert 'input_bindings' not in rig.starts['plain_navi']


def test_slam_and_source_metadata_follow_schema_flag_not_hardcoded_tool_name(rig, monkeypatch):
    monkeypatch.setitem(config.main, 'services', {'mcp': [{'id': 'test-mcp', 'tools': [
        {'name': 'custom_slam', 'inputSchema': {'x-slam-input-contract': 'motus.slam_input/1'}},
        {'name': 'pointcloud_slam', 'inputSchema': {}},
        {'name': 'custom_cloud', 'inputSchema': {'x-input-metadata-consumer': True}},
        {'name': 'pointcloud', 'inputSchema': {}},
    ]}]})
    connections = [
        dict(_wire('odom', 1, 'custom_slam', '/slam/odom', 'state/odom'), toPortIdx='0'),
        dict(_wire('cloud', 1, 'custom_slam', '/lidar/native', 'sensor/pointcloud2'), toPortIdx='1'),
        dict(_wire('odom', 1, 'plain_slam', '/slam/odom', 'state/odom'), toPortIdx='0'),
        dict(_wire('cloud', 1, 'plain_slam', '/lidar/native', 'sensor/pointcloud2'), toPortIdx='1'),
        dict(_wire('depth', 0, 'custom_cloud', '/bumi/depth', 'image/depth-zlib'), toPortIdx='0'),
        dict(_wire('depth', 0, 'plain_cloud', '/bumi/depth', 'image/depth-zlib'), toPortIdx='0'),
    ]
    cards = [
        _card('custom_slam', 'custom_slam'),
        _card('plain_slam', 'pointcloud_slam'),
        _card('custom_cloud', 'custom_cloud'),
        _card('plain_cloud', 'pointcloud'),
        _card('odom', 'loco_state'),
        _card('cloud', 'lidar_cloud'),
        _card('depth', 'camera_depth'),
    ]
    assert run({'cards': cards, 'connections': connections}) is True
    assert 'input_metadata' in rig.starts['custom_slam']
    assert 'input_metadata' not in rig.starts['plain_slam']
    assert 'input_metadata' in rig.starts['custom_cloud']
    assert 'input_metadata' not in rig.starts['plain_cloud']


def test_optional_rgb_diagnostic_uses_camel_case_to_port_index():
    input_ports = [
        {'format': 'state/odom'},
        {'format': 'sensor/pointcloud2'},
        {'format': 'image/jpeg', 'optional': True},
    ]
    wire = {
        'fromCardId': 'cam',
        'fromPortIdx': '0',
        'toCardId': 'slam',
        'toPortIndex': '2',
        'fromTopic': '/cam/rgb',
        'format': 'image/jpeg',
    }
    info = {'cam': {'topic_out': [{'topic': '/cam/rgb', 'format': 'data/json'}]}}
    result = collect_slam_inputs([wire], info, lambda c: c['fromTopic'], input_ports=input_ports)
    assert len(result['optional_input_diagnostics']) == 1
    assert result['optional_input_diagnostics'][0]['port_index'] == 2


def test_collect_slam_inputs_routes_direct_depth_zlib_with_camera_info():
    input_ports = [
        {'format': 'state/odom'},
        {'format': 'sensor/pointcloud2', 'optional': True},
        {'format': 'image/jpeg', 'optional': True},
        {'format': 'image/depth-zlib', 'optional': True},
    ]
    conns = [
        {'fromCardId': 'vo', 'fromPortIdx': '0', 'toCardId': 'slam', 'toPortIdx': '0',
         'fromTopic': '/rgbd/odom', 'format': 'state/odom'},
        {'fromCardId': 'cam', 'fromPortIdx': '0', 'toCardId': 'slam', 'toPortIdx': '2',
         'fromTopic': '/cam/rgb', 'format': 'image/jpeg'},
        {'fromCardId': 'cam', 'fromPortIdx': '1', 'toCardId': 'slam', 'toPortIdx': '3',
         'fromTopic': '/cam/depth', 'format': 'image/depth-zlib'},
    ]
    depth_info = {'schema': 'motus.camera/1', 'topic': '/cam/depth', 'format': 'image/depth-zlib',
                  'width': 640, 'height': 480, 'K': [500, 0, 320, 0, 500, 240, 0, 0, 1]}
    rgb_info = {'schema': 'motus.camera/1', 'topic': '/cam/rgb', 'format': 'image/jpeg',
                'width': 640, 'height': 480, 'K': [500, 0, 320, 0, 500, 240, 0, 0, 1]}
    info = {
        'vo': {'topic_out': [{'topic': '/rgbd/odom', 'format': 'state/odom'}]},
        'cam': {
            'topic_out': [
                {'topic': '/cam/rgb', 'format': 'image/jpeg'},
                {'topic': '/cam/depth', 'format': 'image/depth-zlib'},
            ],
            'camera_info': [rgb_info, depth_info],
        },
    }
    result = collect_slam_inputs(conns, info, lambda c: c['fromTopic'], input_ports=input_ports)
    assert result['input_bindings'] == {
        '/rgbd/odom': 'state/odom',
        '/cam/rgb': 'image/jpeg',
        '/cam/depth': 'image/depth-zlib',
    }
    assert result['camera_infos']['/cam/depth']['format'] == 'image/depth-zlib'
    assert result['camera_infos']['/cam/rgb']['format'] == 'image/jpeg'
