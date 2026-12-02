"""Core attaches typed camera metadata to the resolved wire, not a guessed topic."""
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
    starts, infos, sources, saved, advertised = {}, [], {}, {}, {}
    events = AsyncMock()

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
        'api.motus_stream': NS(push_event=events),
        'channel.manager': NS(manager=NS(sync_from_canvas=lambda: None), _get_channel_configs=lambda: []),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    def start(wires, tool='vla', declared=True):
        cards = [{'id': cid, 'mcpId': 'lab', 'toolName': cid, 'topicOut': saved.get(cid, [])} for cid in sources]
        cards.append({'id': 'sink', 'mcpId': 'lab', 'toolName': tool})
        edges = [dict(wire, toCardId='sink') if isinstance(wire, dict) else
                 {'fromCardId': wire[0], 'fromPortIdx': wire[1], 'toCardId': 'sink',
                  'fromTopic': '/old', 'format': 'data/json'} for wire in wires]
        props = {'input_bindings': {'type': 'array'}} if declared else {}
        registry = [{'id': 'lab', 'tools': [{'name': tool, 'inputSchema': {'properties': props}},
                                          *({'name': name, 'topic_out': ports} for name, ports in advertised.items())]}]
        monkeypatch.setattr(api.config, 'main', {'services': {'mcp': registry},
                            'canvas_layout': {'cards': cards, 'connections': edges}})
        return asyncio.run(api._do_start_project_impl())

    return NS(sources=sources, start=start, starts=starts, infos=infos, saved=saved, advertised=advertised, events=events)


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
    canvas.sources['stereo'] = {'topic_out': [port('/x'), port('/y', 'image/png')],
                                'camera_info': [optics('/y', 'front'), optics('/x', 'wrist')]}
    assert canvas.start([('stereo', '1')])
    assert canvas.starts['sink']['input_bindings'] == [{**port('/y', 'image/png'), 'camera_info': optics('/y', 'front')}]
    assert canvas.starts['sink']['camera_info'] == {'/y': optics('/y', 'front')}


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


def test_an_incompatible_declaration_for_the_wired_port_is_rejected(canvas):
    canvas.sources['a'] = {'topic_out': [port('/x')], 'camera_info': [{**optics('/x', 'bad'), 'schema': 'other'}]}
    assert canvas.start([('a', 0)]) is False
    assert 'sink' not in canvas.starts


def test_a_persisted_topic_is_not_evidence_for_camera_identity(canvas):
    canvas.sources['stereo'] = {'topic_out': [port('/elsewhere'), port('')], 'camera_info': [optics('/old', 'unverified')]}
    assert canvas.start([('stereo', 1)])
    assert canvas.starts['sink']['input_bindings'] == [port('/old')]
    assert 'camera_info' not in canvas.starts['sink']


@pytest.mark.parametrize('kind', ['declarations', 'ports', 'wires', 'stale-port', 'bad-index',
                                  'fractional-index', 'boolean-index', 'empty-index', 'negative-index',
                                  'out-of-range', 'offline-out-of-range'])
@pytest.mark.parametrize('tool', ['vla', 'recorder'])
def test_ambiguous_sources_fail_before_sink_start(canvas, kind, tool):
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
        if kind == 'offline-out-of-range':
            canvas.sources['a'] = {}
            canvas.saved['a'] = [port('/x')]
        wires = [('a', {'bad-index': 'unknown', 'fractional-index': 0.5, 'boolean-index': False,
                        'empty-index': '', 'negative-index': -1, 'out-of-range': 1,
                        'offline-out-of-range': 1}[kind])]
    assert canvas.start(wires, tool=tool) is False
    assert 'sink' not in canvas.starts


@pytest.mark.parametrize('tool', ['vla', 'unrelated'])
@pytest.mark.parametrize('idx', [0, None, 3])
def test_old_cards_keep_topic_and_camera_passthrough_without_typed_bindings(canvas, tool, idx):
    canvas.sources['a'] = {'topic_out': [port('/x')], 'camera_info': [optics('/x', 'front')]}
    assert canvas.start([('a', idx)], tool, declared=False)
    assert canvas.starts['sink'] == {'action': 'start', 'instance_id': 'sink', 'input_topic': '/x',
                                    'camera_info': {'/x': optics('/x', 'front')}}


def test_bindings_are_advertised_by_capability_not_tool_name(canvas):
    canvas.sources['a'] = {'topic_out': [port('/x')]}
    assert canvas.start([('a', 0)], tool='unrelated')
    assert canvas.starts['sink']['input_bindings'] == [port('/x')]
    assert canvas.start([], tool='unrelated')
    assert canvas.starts['sink']['input_bindings'] == []


@pytest.mark.parametrize('joint_evidence', ['wire', 'saved', 'registry'])
def test_recorder_gets_two_live_jpegs_and_a_silent_skeleton(canvas, joint_evidence):
    left, right = optics('/camera/left', 'left'), optics('/camera/right', 'right')
    canvas.sources.update(stereo={'topic_out': [port(left['topic']), port(right['topic'])],
                                  'camera_info': [right, left]},
                          joints={'camera_info': [optics('/arm/joints', 'not-a-camera')]})
    skeleton = port('/arm/joints', 'sensor/skeleton')
    wire = {'fromCardId': 'joints', 'fromPortIdx': None}
    if joint_evidence == 'wire':
        wire.update(fromTopic=skeleton['topic'], format=skeleton['format'])
    else:
        (canvas.saved if joint_evidence == 'saved' else canvas.advertised)['joints'] = [skeleton]
    assert canvas.start([('stereo', '1'), wire, ('stereo', 0)], tool='recorder')
    assert canvas.starts['sink'] == {
        'action': 'start', 'instance_id': 'sink', 'input_topic': right['topic'],
        'input_topics': [right['topic'], skeleton['topic'], left['topic']],
        'input_bindings': [{**port(right['topic']), 'camera_info': right}, skeleton,
                           {**port(left['topic']), 'camera_info': left}],
        'camera_info': {right['topic']: right, left['topic']: left},
    }


def test_null_is_allowed_for_a_confirmed_single_live_port(canvas):
    live = optics('/x', 'front')
    canvas.sources['a'] = {'topic_out': [port('/x')], 'camera_info': [live]}
    assert canvas.start([('a', None)])  # live wins over this fixture's old topic and format
    assert canvas.starts['sink']['input_bindings'] == [{**port('/x'), 'camera_info': live}]


@pytest.mark.parametrize(('fault', 'error'), [
    ('missing-source', '找不到来源卡片'), ('live-multiple', '必须指定端口'),
    ('saved-multiple', '必须指定端口'), ('registry-multiple', '必须指定端口'),
    ('no-format', '需要明确的 topic 和 format'), ('partial-evidence', '需要明确的 topic 和 format'),
    ('topic-conflict', '不一致'), ('format-conflict', '不一致'),
])
def test_null_does_not_choose_an_ambiguous_source_port(canvas, fault, error):
    canvas.sources['a'] = {}
    wire = {'fromCardId': 'a', 'fromPortIdx': None, 'fromTopic': '/joint', 'format': 'sensor/skeleton'}
    if fault == 'missing-source':
        canvas.sources.clear()
    elif fault == 'live-multiple':
        canvas.sources['a']['topic_out'] = [port('/joint', 'sensor/skeleton'), port('/image')]
    elif fault in ('saved-multiple', 'registry-multiple'):
        (canvas.saved if fault == 'saved-multiple' else canvas.advertised)['a'] = [
            port('/joint', 'sensor/skeleton'), port('/image')]
    elif fault in ('no-format', 'partial-evidence'):
        del wire['format']
        if fault == 'partial-evidence':
            canvas.saved['a'] = [{'format': 'sensor/skeleton'}]
    else:
        canvas.saved['a'] = [port('/other', 'sensor/skeleton') if fault == 'topic-conflict' else port('/joint')]
    assert canvas.start([wire], tool='recorder') is False
    assert 'sink' not in canvas.starts
    errors = [call.args[0]['payload'].get('message') for call in canvas.events.await_args_list
              if call.args[0]['type'] == 'project_start_item' and call.args[0]['payload'].get('status') == 'error']
    assert any(error in message for message in errors)
