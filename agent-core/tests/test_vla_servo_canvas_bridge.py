"""Canvas SQLite -> Core project lifecycle -> loopback MCP -> real ActuCore VLA.

Seven arm axes, one gripper axis, two cameras; Driver, DDS and model are fixtures.
"""
import asyncio
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from threading import Thread
from types import ModuleType, SimpleNamespace

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest


@contextmanager
def _mcp_server(actucore):
    with actucore.ThreadingHTTPServer(('127.0.0.1', 0), actucore.make_handler()) as server:
        thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/mcp'
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(('save_order', 'case'), [
    (('vla', 'servo'), 'confirmed'),
    (('servo', 'vla'), 'confirmed'),
    (('vla', 'servo'), 'registered-topic'),
    (('vla', 'servo'), 'blank-topic'),
    (('vla', 'servo'), 'mixed-depth'),
    (('vla', 'recorder', 'servo'), 'recorder-tap'),
    (('vla', 'recorder', 'servo'), 'recorder-offline'),
    (('vla', 'servo'), 'no-confirmation'),
    (('vla', 'servo'), 'shared-confirmation'),
    (('vla', 'servo'), 'wrong-live-input'),
    (('vla', 'servo'), 'servo-ready'),
    (('vla', 'servo'), 'servo-paused'),
    (('vla', 'servo'), 'missing-sink'),
    (('vla', 'servo'), 'second-source'),
])
def test_vla_servo_canvas_replays_live_config_into_actucore(monkeypatch, tmp_path, save_order, case):
    _run_canvas(monkeypatch, tmp_path, save_order, case, 'sync_chunk')


@pytest.mark.parametrize('mode', [None, 'continuous', 'sync_chunk'])
@pytest.mark.parametrize('case', ['extra-target', 'second-source', 'unregistered-tap'])
def test_nonexclusive_feedback(monkeypatch, tmp_path, mode, case):
    # Ordinary cycles keep layout order. The unregistered tap still forms a direct feedback pair.
    order = ('vla', 'recorder', 'servo') if case == 'unregistered-tap' else ('servo', 'vla')
    _run_canvas(monkeypatch, tmp_path, order, case, mode)


def _run_canvas(monkeypatch, tmp_path, save_order, case, mode):
    root = Path(__file__).resolve().parents[2]
    for path in ('agent-core/src', 'actucore', 'perception/utils'):
        monkeypatch.syspath_prepend(str(root / path))
    # These imports must not start a real ROS participant or modify process stdout.
    ros = ModuleType('rclpy')
    ros.executors = ModuleType('rclpy.executors')
    for name, mod in {
        'rclpy': ros, 'rclpy.executors': ros.executors,
        'logsafe': SimpleNamespace(install=lambda: None),
        'std_msgs.msg': SimpleNamespace(String=object),
        'sensor_msgs.msg': SimpleNamespace(CompressedImage=object, Image=object),
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = spec_from_file_location('actucore_canvas_test', root / 'actucore/main.py')
    actucore = module_from_spec(spec)
    spec.loader.exec_module(actucore)
    from plugins.vla import plugin as vla
    import config
    from api import canvas, config as config_api, mcp_manage

    monkeypatch.setattr(config, 'DB_PATH', str(tmp_path / 'canvas.db'))
    # An earlier test may leave config.main as a plain dict. Restore SQLite backing
    # here so PUT /tool-config and GET /tool-configs use the same test database.
    monkeypatch.setattr(config, 'main', config.ConfigDB())
    monkeypatch.setattr(canvas, '_editor_session', None)
    monkeypatch.setattr(canvas, '_layout_rev', 0)
    monkeypatch.setattr(config_api, '_start_project_task', None)

    async def noop(*args, **kwargs):
        pass

    for name, mod in {
        'api.motus_stream': SimpleNamespace(push_event=noop),
        'api.inspection': SimpleNamespace(register_topic_internal=noop),
        'channel.manager': SimpleNamespace(manager=SimpleNamespace(sync_from_canvas=lambda: None),
                                           _get_channel_configs=lambda: []),
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(mcp_manage, '_notify_inspector', noop)

    names = [f'joint{i}' for i in range(1, 8)] + ['gripper']
    groups = [dict(name='arm', offset=0, count=7, mode='joint_position', unit='rad', resource='arm'),
              dict(name='gripper', offset=7, count=1, mode='joint_position', unit='normalized', resource='gripper')]
    caps = dict(control_mode='joint_position', state_dim=8, action_dim=8, control_groups=groups,
                state_names=names, action_names=names, control_hz=14, chunk_size=50, supports_rtc=False,
                needs_state=True, needs_eef_state=False, n_cameras=2, image_size=224,
                camera_keys=['top_rgb', 'wrist_rgb'])
    budget = dict(max_infer_wait_ms=5000, max_state_drift=[0.03] * 7 + [0.05],
                  max_exec_steps=20, chunk_deadline_ms=15000)
    continuous = mode != 'sync_chunk'
    positive = continuous or case in {'confirmed', 'registered-topic', 'blank-topic', 'mixed-depth',
                                      'recorder-tap', 'servo-ready'}
    servo_state = {'servo-ready': 'ready', 'servo-paused': 'paused'}.get(case, 'running')
    missing_instance_confirm = case in {'no-confirmation', 'shared-confirmation'}
    initial_topic = '/fixture/registered'
    command = {'registered-topic': initial_topic, 'blank-topic': '/actucore/vla/cmd'}.get(case, '/fixture/command')
    state, ready, receipt = '/fixture/state', '/fixture/ready', '/fixture/receipt'
    descriptor = dict(control_interface='motus.control/1', mode='joint_position', dof=8,
                      joint_names=names, groups=groups, rate=dict(max_hz=14, watchdog_ms=500),
                      sync_chunk=dict(schema='motus.sync_chunk/1', ready_topic=ready,
                                      receipt_topic=receipt, **budget))
    views = {'top_rgb': '/fixture/top', 'wrist_rgb': '/fixture/wrist'}
    formats = {key: 'image/jpeg' for key in views}
    if case == 'mixed-depth':
        views = {'top_rgb': '/fixture/top', 'top_depth': '/fixture/top_depth'}
        formats = {'top_rgb': 'image/jpeg', 'top_depth': 'image/depth-zlib'}
        caps.update(camera_keys=list(views), camera_formats=formats)
    camera_map = {topic: dict(camera_id=f'fixture/{key}', role=key, cam_key=key)
                  for key, topic in views.items()}
    shared = dict(provider='vla_cloud', endpoint='http://inference.invalid', cloud_model_name='eight-axis-fixture',
                  timeout_ms=5000, action_space='joint_position')
    instance = dict(rate_hz=14, camera_map=camera_map)
    if mode is not None:
        instance['execution_mode'] = mode
    if not continuous:
        instance['sync_chunk'] = {**budget, 'exec_steps': 10}
    if case != 'registered-topic':
        instance['topic'] = '' if case == 'blank-topic' else command

    feedback = {topic: ['std_msgs/msg/String'] for topic in (state, ready, receipt)}
    provider_args, infer_timeouts, subscriptions, starts = [], [], [], []
    servo_configs, servo_starts, lifecycle, publisher_topics = [], [], [], []
    servo_input = None
    recorder_inputs = []

    def make_provider(desc, cfg, **kwargs):
        provider_args.append((desc, dict(cfg)))
        return SimpleNamespace(capabilities=lambda: caps, configure_infer_timeout=infer_timeouts.append)

    def discover():
        return {'vla_cloud': make_provider}

    discover.errors = {}
    monkeypatch.setattr(vla, 'discover', discover)
    monkeypatch.setattr(vla, '_sensor_qos', object)
    monkeypatch.setattr(vla, '_receipt_qos', lambda node, topic: object())
    graph = {topic: ['sensor_msgs/msg/CompressedImage'] for topic in views.values()}
    monkeypatch.setattr(vla.VLAPlugin, 'GRAPH_DISCOVERY_S', 0)

    def open_publisher(card, mode):
        publisher_topics.append(card._topic)
        card._node = SimpleNamespace(get_topic_names_and_types=lambda: list(graph.items()),
                                     create_subscription=lambda kind, topic, cb, qos: subscriptions.append(topic),
                                     destroy_node=lambda: None)

    monkeypatch.setattr(vla.VLAPlugin, '_open_publisher', open_publisher)
    bundle = actucore.ActuCoreBundle({'plugins': {
        'vla': {'enabled': True, 'topic': initial_topic},
    }})
    card, = bundle._plugins
    real_dispatch = bundle.dispatch

    def dispatch(tool, args):
        nonlocal servo_input
        action = args['action']
        if tool == 'vla':
            if action == 'start':
                starts.append(args)
                lifecycle.append('vla-start')
            return real_dispatch(tool, args)
        if tool == 'servo':
            if action == 'config':
                servo_configs.append(dict(args))
                return {'state': 'idle'}
            if action == 'start':
                servo_starts.append(dict(args))
                lifecycle.append('servo-start')
                if not any(cfg.get('instance_id') == args['instance_id'] and cfg.get('confirm_motion') is True
                           for cfg in servo_configs):
                    return {'state': 'error', 'message': 'confirm_motion not configured for this instance'}
                if args.get('input_topic') != command:
                    return {'state': 'error', 'message': f'wrong input: {args.get("input_topic")}'}
                servo_input = args['input_topic']
                graph.update(feedback)
                lifecycle.append('servo-live')
                return {'state': servo_state}
            if action == 'stop':
                servo_input = None
                for topic in feedback:
                    graph.pop(topic, None)
                return {'state': 'idle'}
            info = {'control_interface': descriptor, 'state': 'idle'}
            if servo_input:
                live_input = '/fixture/wrong_live_route' if case == 'wrong-live-input' else servo_input
                info.update(state=servo_state, input=live_input,
                            topic_in=[dict(topic=live_input, format='control/joint')],
                            topic_out=[dict(topic=state, format='state/joint')])
            return info
        if tool == 'recorder':
            if case == 'recorder-offline':
                return None  # Loopback MCP returns a JSON-RPC error for this unavailable tool.
            if action == 'start':
                lifecycle.append('recorder-start')
                recorder_inputs.extend(args['input_topics'])
            elif action == 'stop':
                recorder_inputs.clear()
            return {'state': 'running' if recorder_inputs else 'idle',
                    'topic_in': [dict(topic=topic) for topic in recorder_inputs], 'topic_out': []}
        if action != 'info':
            return {'state': 'idle' if action == 'stop' else 'running'}
        if tool == 'teleop':
            return {'topic_out': [dict(topic=command, format='control/joint')]}
        if tool == 'mirror':
            return {'control_interface': descriptor}
        topic = views[tool]
        return {'topic_out': [dict(topic=topic, format=formats[tool])],
                'camera_info': [dict(schema='motus.camera/1', topic=topic, id=camera_map[topic]['camera_id'])]}

    monkeypatch.setattr(bundle, 'dispatch', dispatch)
    monkeypatch.setattr(actucore, '_bundle', bundle)
    app = FastAPI()
    app.include_router(canvas.router, prefix='/api')
    app.include_router(config_api.router, prefix='/api')
    app.include_router(mcp_manage.router, prefix='/api')
    cards = [dict(id=f'fixture-{tool}', mcpId='fixture', toolName=tool)
             for tool in (*save_order, *views)]

    def wire(src, dst, topic, fmt, idx='0'):
        return dict(id=f'{src}-{dst}', fromCardId=f'fixture-{src}', toCardId=f'fixture-{dst}',
                    fromPortIdx='0', toPortIdx=idx, format=fmt, fromTopic=topic)

    connections = [wire(key, 'vla', topic, formats[key], '3' if formats[key] == 'image/depth-zlib' else '0')
                   for key, topic in views.items()]
    # Ordinary cycles need resolvable snapshots to exercise negotiation rather than missing topics.
    extra_control = case in {'missing-sink', 'second-source', 'extra-target'}
    connections += [wire('servo', 'vla', state if extra_control else '', 'state/joint', '1'),
                    wire('vla', 'servo', command if extra_control else '/stale/canvas/command',
                         'control/joint')]
    if case == 'missing-sink':
        connections.append(wire('vla', 'missing', command, 'control/joint'))
    elif case == 'extra-target':
        cards.append(dict(id='fixture-mirror', mcpId='fixture', toolName='mirror',
                          topicIn=[{'format': 'control/joint'}]))
        connections.append(wire('vla', 'mirror', command, 'control/joint'))
    elif case == 'second-source':
        cards.append(dict(id='fixture-teleop', mcpId='fixture', toolName='teleop'))
        connections.append(wire('teleop', 'servo', command, 'control/joint'))
    if 'recorder' in save_order:
        next(c for c in cards if c['toolName'] == 'recorder')['topicIn'] = [{'format': '*'}]
        connections.extend([wire('vla', 'recorder', '', 'control/joint'),
                            wire('servo', 'recorder', '', 'state/joint', '1')])
    layout = dict(cards=cards, connections=connections, execConnections=[], transform={})

    servo_tool = dict(name='servo', multiInstance=True,
                      topic_out=[dict(format='state/joint')], topic_in=[dict(format='control/joint')],
                      inputSchema={'properties': {'action': {'enum': ['info', 'config', 'start', 'stop']}}},
                      configSchema={'properties': {'confirm_motion': {'type': 'boolean', 'scope': 'instance'}}})
    recorder_tool = dict(name='recorder', type='processor', topic_in=[dict(format='*')], topic_out=[],
                         inputSchema={'properties': {'action': {'enum': ['info', 'start', 'stop']}}})

    async def save_and_start():
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://core.test') as client:
            base = '/api/canvas'
            assert (await client.post(base + '/claim-edit', json={'session_id': 'test'})).json()['code'] == 200
            assert (await client.post(base + '/layout', json={**layout, 'session_id': 'test'})).json()['code'] == 200
            assert (await client.get(base + '/layout')).json()['data'] == layout
            # Bypass only the background live push: a fresh ActuCore must receive
            # both rows through the start call, not rely on earlier in-memory state.
            monkeypatch.setattr(canvas, 'apply_tool_config', lambda *args: None)
            path = base + '/tool-config/fixture/vla'
            assert (await client.put(path, json=shared)).json()['code'] == 200
            assert (await client.put(path + '/fixture-vla', json=instance)).json()['code'] == 200
            expected = {'fixture:vla': shared, 'fixture:vla:fixture-vla': instance}
            if case == 'shared-confirmation' or not missing_instance_confirm:
                servo_cfg = {'confirm_motion': True}
                suffix = '' if missing_instance_confirm else '/fixture-servo'
                assert (await client.put(base + '/tool-config/fixture/servo' + suffix,
                                         json=servo_cfg)).json()['code'] == 200
                key = 'fixture:servo' if missing_instance_confirm else 'fixture:servo:fixture-servo'
                expected[key] = servo_cfg
            assert (await client.get(base + '/tool-configs')).json()['data'] == expected
            assert card._cfg.get('execution_mode') != 'sync_chunk' and card._topic == initial_topic
            assert not servo_configs and not graph.keys() & feedback.keys()
            response = await client.post('/api/config/start-project')
            assert response.status_code == (200 if positive else 500), response.text
            assert response.json()['ok'] is positive
            if positive:
                response = await client.post('/api/mcp/fixture/call', json={
                    'tool': 'vla', 'arguments': {'action': 'info', 'instance_id': 'fixture-vla'},
                })
                assert response.status_code == 200, response.text
                return config_api.payload_of(response.json())

    try:
        with _mcp_server(actucore) as url:
            tools = [*bundle.get_all_tools(), servo_tool]
            if case != 'unregistered-tap':
                tools.append(recorder_tool)
            config.main['services'] = {'mcp': [dict(id='fixture', url=url, tools=tools)]}
            info = asyncio.run(save_and_start())
        assert all('confirm_motion' not in args for args in servo_starts)
        plain = {k: v for k, v in descriptor.items() if k != 'sync_chunk'}
        if not positive:
            assert not config.main['core']['project_running']
            assert not subscriptions and not infer_timeouts and not publisher_topics
            assert card.dispatch('info', {})['published'] == 0
            assert all('sync_chunk' not in args.get('control_interface', {}) for args in starts)
            if missing_instance_confirm:
                assert 'servo-live' not in lifecycle
                assert all('confirm_motion' not in cfg for cfg in servo_configs)
                assert not starts and not provider_args
                if case == 'shared-confirmation':
                    assert not servo_configs and not servo_starts
            elif case == 'unregistered-tap':
                assert not servo_starts and not starts and not provider_args
            elif case in {'wrong-live-input', 'servo-paused'}:
                assert lifecycle == ['servo-start', 'servo-live']
                assert not starts and not provider_args
                if case == 'servo-paused':
                    assert servo_input is None and not graph.keys() & feedback.keys()
            else:
                invalid_start, = starts
                assert invalid_start['control_interface'] == plain
                assert 'motus.sync_chunk/1' in card.dispatch('info', {})['error']
            return
        expected_lifecycle = ['servo-start', 'servo-live', 'vla-start']
        if case in {'recorder-tap', 'unregistered-tap'}:
            expected_lifecycle.append('recorder-start')
            assert recorder_inputs == [command, state]
        assert lifecycle == expected_lifecycle
        assert servo_configs == [dict(action='config', instance_id='fixture-servo', confirm_motion=True)]
        assert servo_input == command
        start, = starts
        assert start['control_interface'] == (plain if continuous else descriptor)
        assert start['instance_id'] == 'fixture-vla'
        assert start['input_topics'] == [*views.values(), state]
        assert start['input_bindings'] == [
            dict(topic=topic, format=formats[key], camera_info=start['camera_info'][topic])
            for key, topic in views.items()
        ] + [dict(topic=state, format='state/joint')]
        assert {topic: info['id'] for topic, info in start['camera_info'].items()} == {
            topic: item['camera_id'] for topic, item in camera_map.items()}
        received_desc, received_cfg = provider_args[0]
        assert received_desc == start['control_interface']
        expected_config = {**shared, **instance}
        assert {key: received_cfg[key] for key in expected_config} == expected_config
        assert info['execution_mode'] == (mode or 'continuous')
        if continuous:
            assert card._sync is None and not infer_timeouts
            assert set(subscriptions) == {*views.values(), state}
        else:
            assert infer_timeouts == [5000]
            assert set(subscriptions) == {*views.values(), state, ready, receipt}
            assert card._sync.options == dict(**budget, exec_steps=10, dof=8, chunk_size=50,
                                              ready_topic=ready, receipt_topic=receipt, watchdog_ms=500)
        assert info['state'] == 'paused'
        assert info['rate_hz'] == 14
        assert info['topic'] == command and publisher_topics == [command]
        assert info['published'] == 0
        assert set(info['cameras']) == set(views)
    finally:
        card.dispatch('stop', {})
