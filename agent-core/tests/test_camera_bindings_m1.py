"""Core attaches VLA camera metadata to the resolved wire, not a guessed topic."""
import asyncio
import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

os.environ.setdefault('DB_PATH', ':memory:')
from api import config as api  # noqa: E402


def port(topic, fmt='image/jpeg'):
    return {'topic': topic, 'format': fmt}


def optics(topic, camera):
    return {'schema': 'motus.camera/1', 'topic': topic, 'id': camera}


@pytest.fixture
def canvas(monkeypatch):
    starts, infos, sources = {}, [], {}

    async def call(mid, req, timeout_s=None):
        args = req.arguments
        if args['action'] == 'start':
            starts[args['instance_id']] = args
        if args['action'] == 'info':
            assert timeout_s
            infos.append(args)
            return {'code': 200, 'data': sources.get(args['instance_id'], {})}
        return {'code': 200, 'data': {'state': 'idle'}}

    for name, module in {
        'api.mcp_manage': NS(mcp_call_tool=call, MCPCallRequest=NS),
        'api.inspection': NS(register_topic_internal=AsyncMock()),
        'api.motus_stream': NS(push_event=AsyncMock()),
        'channel.manager': NS(manager=NS(sync_from_canvas=lambda: None), _get_channel_configs=lambda: []),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    def start(wires, tool='vla', declared=True):
        cards = [{'id': cid, 'mcpId': 'lab', 'toolName': 'camera'} for cid in sources]
        cards.append({'id': 'sink', 'mcpId': 'lab', 'toolName': tool})
        edges = [{'fromCardId': src, 'fromPortIdx': idx, 'toCardId': 'sink',
                  'fromTopic': '/old', 'format': 'data/json'} for src, idx in wires]
        props = {'input_bindings': {'type': 'array'}} if declared else {}
        registry = [{'id': 'lab', 'tools': [{'name': tool, 'inputSchema': {'properties': props}}]}]
        monkeypatch.setattr(api.config, 'main', {'services': {'mcp': registry},
                            'canvas_layout': {'cards': cards, 'connections': edges}})
        return asyncio.run(api._do_start_project_impl())

    return NS(sources=sources, start=start, starts=starts, infos=infos)


@pytest.mark.parametrize('reversed_wires', [False, True])
def test_wire_order_does_not_assign_camera_identity_or_format(canvas, reversed_wires):
    canvas.sources.update(a={'topic_out': [port('/x')], 'camera_info': [optics('/x', 'wrist')]},
                          b={'topic_out': [port('/y', 'image/png')], 'camera_info': [optics('/y', 'front')]})
    wires = [('a', 0), ('b', 0)]
    if reversed_wires:
        wires.reverse()
    assert canvas.start(wires)
    got = canvas.starts['sink']
    assert {p['topic']: p['format'] for p in got['input_bindings']} == {'/x': 'image/jpeg', '/y': 'image/png'}
    assert {p['topic']: p['camera_info']['id'] for p in got['input_bindings']} == {'/x': 'wrist', '/y': 'front'}
    assert got['input_topics'] == (['/y', '/x'] if reversed_wires else ['/x', '/y'])
    assert got['input_topic'] == got['input_topics'][0]
    assert got['camera_info'] == {'/x': optics('/x', 'wrist'), '/y': optics('/y', 'front')}
    assert all('input_bindings' not in args and 'camera_info' not in args for args in canvas.infos)


def test_only_the_wired_port_of_a_multi_output_source_contributes(canvas):
    canvas.sources['stereo'] = {'topic_out': [dict(port('/x'), camera_info=optics('/y', 'unwired')),
                                              port('/y', 'image/png')],
                                'camera_info': [optics('/y', 'front'), optics('/x', 'wrist')]}
    assert canvas.start([('stereo', '1')])
    assert canvas.starts['sink']['input_bindings'] == [{**port('/y', 'image/png'), 'camera_info': optics('/y', 'front')}]
    assert canvas.starts['sink']['camera_info'] == {'/y': optics('/y', 'front')}


@pytest.mark.parametrize('calibrated', [False, True], ids=['driver', 'sim'])
def test_three_port_ids_bind_the_model_without_replacing_calibration(canvas, calibrated):
    bindings, calibration = [], {}
    for key, role in [('camera_right', 'right_wrist'), ('camera', 'head'), ('camera_left', 'left_wrist')]:
        topic = '/limx_tron2/' + key
        view = dict(port(topic), camera_info=optics(topic, key))
        bindings.append(view)
        source = canvas.sources[role] = {'topic_out': [view]}
        if calibrated:
            calibration[topic] = dict(optics(topic, 'limx/tron2/' + role), format='image/jpeg',
                                      width=640 if role == 'head' else 848, height=480)
            source['camera_info'] = [calibration[topic]]
    assert canvas.start([(role, 0) for role in canvas.sources])
    got = canvas.starts['sink']
    assert got['input_bindings'] == bindings
    assert got['camera_info'] == (calibration or {b['topic']: b['camera_info'] for b in bindings})


@pytest.mark.parametrize('override', [None, {'schema': 'wrong'}, {'topic': '/other'}, {'format': 'image/png'},
                                      {'id': ''}, {'id': 1}, {'id': ' front'}, {'id': 'a\nb'}, {'id': 'a' * 257}])
def test_bad_port_identity_never_falls_back_to_top_level_calibration(canvas, override):
    declaration = None if override is None else {**optics('/x', 'front'), **override}
    canvas.sources['stereo'] = {'topic_out': [port('/other'), dict(port('/x'), camera_info=declaration)],
                                'camera_info': [optics('/x', 'calibration')]}
    assert canvas.start([('stereo', 1)]) is False
    assert 'sink' not in canvas.starts


def test_another_source_cannot_declare_a_wired_camera(canvas):
    canvas.sources.update(a={'topic_out': [port('/x')]},
                          b={'topic_out': [port('/y')], 'camera_info': [optics('/x', 'wrong-source')]})
    assert canvas.start([('b', 0), ('a', 0)])
    assert 'camera_info' not in canvas.starts['sink']
    assert canvas.starts['sink']['input_bindings'] == [port('/y'), port('/x')]


def test_a_non_image_wire_does_not_carry_camera_info(canvas):
    canvas.sources['state'] = {'topic_out': [port('/state', 'state/joint')],
                               'camera_info': [optics('/state', 'not-an-image')]}
    assert canvas.start([('state', 0)])
    assert canvas.starts['sink']['input_bindings'] == [port('/state', 'state/joint')]
    assert 'camera_info' not in canvas.starts['sink']


@pytest.mark.parametrize('with_port_id', [False, True])
def test_an_incompatible_declaration_for_the_wired_port_is_rejected(canvas, with_port_id):
    view = port('/x')
    if with_port_id:
        view['camera_info'] = optics('/x', 'model-key')
    canvas.sources['a'] = {'topic_out': [view], 'camera_info': [{**optics('/x', 'bad'), 'schema': 'other'}]}
    assert canvas.start([('a', 0)]) is False
    assert 'sink' not in canvas.starts


def test_a_persisted_topic_is_not_evidence_for_camera_identity(canvas):
    canvas.sources['stereo'] = {'topic_out': [port('/elsewhere'), port('')], 'camera_info': [optics('/old', 'unverified')]}
    assert canvas.start([('stereo', 1)])
    assert canvas.starts['sink']['input_bindings'] == [port('/old')]
    assert 'camera_info' not in canvas.starts['sink']


@pytest.mark.parametrize('kind', ['declarations', 'ports', 'wires', 'stale-port', 'bad-index',
                                  'fractional-index', 'out-of-range'])
def test_ambiguous_sources_fail_before_sink_start(canvas, kind):
    canvas.sources['a'] = {'topic_out': [port('/x')], 'camera_info': [optics('/x', 'front')]}
    wires = [('a', 0)]
    if kind == 'declarations':
        canvas.sources['a']['camera_info'].append(optics('/x', 'wrist'))
    elif kind == 'ports':
        canvas.sources['a']['topic_out'].append(port('/x', 'image/png'))
    elif kind == 'wires':
        wires *= 2
    elif kind == 'stale-port':
        canvas.sources['a']['topic_out'] = [port('/old'), port('')]
        wires = [('a', 1)]
    else:
        wires = [('a', {'bad-index': 'unknown', 'fractional-index': 0.5, 'out-of-range': 1}[kind])]
    assert canvas.start(wires) is False
    assert 'sink' not in canvas.starts


@pytest.mark.parametrize('tool,declared', [('vla', False), ('navi', False), ('navi', True)])
def test_typed_bindings_follow_input_schema_not_tool_name(canvas, tool, declared):
    canvas.sources['a'] = {'topic_out': [dict(port('/x'), camera_info=optics('/x', 'model-key'))],
                           'camera_info': [optics('/x', 'front')]}
    assert canvas.start([('a', 0)], tool, declared)
    expected = {'action': 'start', 'instance_id': 'sink', 'input_topic': '/x',
                'camera_info': {'/x': optics('/x', 'front')}}
    if declared:
        expected['input_bindings'] = [dict(port('/x'), camera_info=optics('/x', 'model-key'))]
    assert canvas.starts['sink'] == expected
