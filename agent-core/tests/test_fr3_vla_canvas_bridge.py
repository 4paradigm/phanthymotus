"""Canvas SQLite -> Core project lifecycle -> loopback MCP -> real ActuCore VLA.

Driver descriptors, DDS graph and provider are local fixtures; no ROS or robot.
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


@pytest.mark.parametrize('extra_control', [None, 'missing-sink', 'second-source'])
def test_fr3_sync_canvas_replays_live_config_into_actucore(monkeypatch, tmp_path, extra_control):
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

    names = [f'fr3_joint{i}' for i in range(1, 8)] + ['fr3_gripper']
    groups = [dict(name='arm', offset=0, count=7, mode='joint_position', unit='rad', resource='arm'),
              dict(name='gripper', offset=7, count=1, mode='joint_position', unit='normalized', resource='gripper')]
    caps = dict(control_mode='joint_position', state_dim=8, action_dim=8, control_groups=groups,
                state_names=names, action_names=names, control_hz=14, chunk_size=50, supports_rtc=False,
                needs_state=True, needs_eef_state=False, n_cameras=2, image_size=224,
                camera_keys=['top_rgb', 'wrist_rgb'])
    budget = dict(max_infer_wait_ms=5000, max_state_drift=[0.03] * 7 + [0.05],
                  max_exec_steps=20, chunk_deadline_ms=15000)
    state, command, ready, receipt = ('/fr3/state', '/fr3/command', '/fr3/ready', '/fr3/receipt')
    descriptor = dict(control_interface='motus.control/1', mode='joint_position', dof=8,
                      joint_names=names, groups=groups, rate=dict(max_hz=14, watchdog_ms=500),
                      sync_chunk=dict(schema='motus.sync_chunk/1', ready_topic=ready,
                                      receipt_topic=receipt, **budget))
    views = {'top_rgb': '/fr3/top', 'wrist_rgb': '/fr3/wrist'}
    camera_map = {topic: dict(camera_id=f'fixture/{key}', role=key, cam_key=key)
                  for key, topic in views.items()}
    shared = dict(provider='vla_cloud', endpoint='http://inference.invalid', cloud_model_name='fr3-fixture',
                  timeout_ms=5000, action_space='joint_position')
    instance = dict(execution_mode='sync_chunk', sync_chunk={**budget, 'exec_steps': 10},
                    topic=command, rate_hz=14, camera_map=camera_map)

    provider_args, infer_timeouts, subscriptions, starts = [], [], [], []

    def make_provider(desc, cfg, **kwargs):
        provider_args.append((desc, dict(cfg)))
        return SimpleNamespace(capabilities=lambda: caps, configure_infer_timeout=infer_timeouts.append)

    def discover():
        return {'vla_cloud': make_provider}

    discover.errors = {}
    monkeypatch.setattr(vla, 'discover', discover)
    monkeypatch.setattr(vla, '_sensor_qos', object)
    graph = {topic: ['sensor_msgs/msg/CompressedImage'] for topic in views.values()}
    graph.update({topic: ['std_msgs/msg/String'] for topic in (state, ready, receipt)})

    def open_publisher(card, mode):
        card._node = SimpleNamespace(get_topic_names_and_types=lambda: list(graph.items()),
                                     create_subscription=lambda kind, topic, cb, qos: subscriptions.append(topic),
                                     destroy_node=lambda: None)

    monkeypatch.setattr(vla.VLAPlugin, '_open_publisher', open_publisher)
    bundle = actucore.ActuCoreBundle({'plugins': {'vla': {'enabled': True}, 'vla_trainer': {'enabled': False}}})
    card, = bundle._plugins
    real_dispatch = bundle.dispatch

    def dispatch(tool, args):
        if tool == 'vla':
            if args['action'] == 'start':
                starts.append(args)
            return real_dispatch(tool, args)
        if args['action'] != 'info':
            return {'state': 'idle' if args['action'] == 'stop' else 'running'}
        if tool == 'servo':
            return {'control_interface': descriptor, 'state': 'idle'}
        if tool == 'state':
            return {'topic_out': [dict(topic=state, format='state/joint')]}
        if tool == 'teleop':
            return {'topic_out': [dict(topic=command, format='control/joint')]}
        topic = views[tool]
        return {'topic_out': [dict(topic=topic, format='image/jpeg')],
                'camera_info': [dict(schema='motus.camera/1', topic=topic, id=camera_map[topic]['camera_id'])]}

    monkeypatch.setattr(bundle, 'dispatch', dispatch)
    monkeypatch.setattr(actucore, '_bundle', bundle)
    app = FastAPI()
    app.include_router(canvas.router, prefix='/api')
    app.include_router(config_api.router, prefix='/api')
    cards = [dict(id=f'fr3-{tool}', mcpId='fixture', toolName=tool)
             for tool in ('vla', 'servo', 'state', *views)]

    def wire(src, dst, topic, fmt, idx='0'):
        return dict(id=f'{src}-{dst}', fromCardId=f'fr3-{src}', toCardId=f'fr3-{dst}',
                    fromPortIdx='0', toPortIdx=idx, format=fmt, fromTopic=topic)

    connections = [wire(key, 'vla', topic, 'image/jpeg') for key, topic in views.items()]
    connections += [wire('state', 'vla', state, 'state/joint', '1'),
                    wire('vla', 'servo', command, 'control/joint')]
    if extra_control == 'missing-sink':
        connections.append(wire('vla', 'missing', command, 'control/joint'))
    elif extra_control == 'second-source':
        cards.append(dict(id='fr3-teleop', mcpId='fixture', toolName='teleop'))
        connections.append(wire('teleop', 'servo', command, 'control/joint'))
    layout = dict(cards=cards, connections=connections, execConnections=[], transform={})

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
            assert (await client.put(path + '/fr3-vla', json=instance)).json()['code'] == 200
            assert (await client.get(base + '/tool-configs')).json()['data'] == {
                'fixture:vla': shared, 'fixture:vla:fr3-vla': instance,
            }
            assert card._cfg.get('execution_mode') != 'sync_chunk'
            response = await client.post('/api/config/start-project')
            assert response.status_code == (500 if extra_control else 200), response.text
            assert response.json()['ok'] is (not extra_control)

    try:
        with _mcp_server(actucore) as url:
            config.main['services'] = {'mcp': [dict(id='fixture', url=url, tools=bundle.get_all_tools())]}
            asyncio.run(save_and_start())
        start, = starts
        runtime_descriptor = {k: v for k, v in descriptor.items() if not (extra_control and k == 'sync_chunk')}
        assert start['control_interface'] == runtime_descriptor
        assert start['instance_id'] == 'fr3-vla'
        assert start['input_topics'] == [*views.values(), state]
        assert start['input_bindings'] == [
            dict(topic=topic, format='image/jpeg', camera_info=start['camera_info'][topic])
            for topic in views.values()
        ] + [dict(topic=state, format='state/joint')]
        assert {topic: info['id'] for topic, info in start['camera_info'].items()} == {
            topic: item['camera_id'] for topic, item in camera_map.items()}
        received_desc, received_cfg = provider_args[0]
        assert received_desc == runtime_descriptor
        assert {key: received_cfg[key] for key in shared | instance} == shared | instance
        if extra_control:
            assert subscriptions == infer_timeouts == []
            assert not config.main['core']['project_running']
        else:
            assert infer_timeouts == [5000]
            assert set(subscriptions) == {*views.values(), state, ready, receipt}
            assert card._sync.options == dict(**budget, exec_steps=10, dof=8, chunk_size=50,
                                              ready_topic=ready, receipt_topic=receipt, watchdog_ms=500)
            info = card.dispatch('info', {})
            assert info['state'] == 'running' and info['rate_hz'] == 14
            assert info['published'] == 0
            assert set(info['cameras']) == set(views)
    finally:
        card.dispatch('stop', {})
