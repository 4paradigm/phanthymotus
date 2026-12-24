"""Verify start-project forwards `eef_profile` from a hand/gripper card to `control/eef` cards
(`armnavi` and `ik`) without leaking it into unrelated cards (camera, vop, mic)."""

from __future__ import annotations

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
import config  # noqa: E402


HAND, CAM, VOP, DEPTH, ARMNAVI, IK, SERVO = (
    'card-hand', 'card-cam', 'card-vop', 'card-depth', 'card-armnavi', 'card-ik', 'card-servo'
)

EEF_PROFILE = {
    'schema': 'motus.eef_profile/1',
    'name': 'linkerhand_l20',
    'tcp_offset': [0.03, 0.0, 0.14, 0.0, 0.70710678, 0.0, 0.70710678],
    'approach_mode': 'side',
    'standoff_m': 0.12,
    'insert_depth_m': 0.09,
    'envelope_radius_m': 0.10,
}


def _card(cid, tool):
    return {'id': cid, 'toolName': tool, 'mcpId': f'mcp-{tool}'}


@pytest.fixture(autouse=True)
def _default_registered_mcp_metadata(monkeypatch):
    """Populate `config.main['services']['mcp']` with declared tool metadata matching
    production Agent Core (hand/gripper cards explicitly declare `control/grasp` /
    `x-declares-eef-profile`)."""
    old_services = config.main.get('services')
    grasp_tools = ('eef_grasp', 'hand_l', 'hand_r', 'hand', 'gripper_l', 'gripper_r', 'eef_grasp_2')
    config.main['services'] = {
        'mcp': [
            {
                'id': f'mcp-{name}',
                'tools': [{
                    'name': name,
                    'type': 'actuator',
                    'x-declares-eef-profile': True,
                    'topic_in': [{'format': 'control/grasp'}],
                    'topic_out': [{'format': 'state/grasp'}],
                }],
            }
            for name in grasp_tools
        ]
    }
    try:
        yield
    finally:
        if old_services is None:
            config.main.pop('services', None)
        else:
            config.main['services'] = old_services


def _conn(src, dst, fmt, topic):
    return {'fromCardId': src, 'toCardId': dst, 'fromPortIdx': '0',
            'toPortIdx': '0', 'format': fmt, 'fromTopic': topic}


def test_start_project_forwards_standalone_hand_eef_profile_only_to_control_eef_cards(monkeypatch):
    starts = {}
    topic_outs = {
        CAM: [{'topic': '/cam/rgb', 'format': 'image/jpeg'}],
        VOP: [{'topic': '/cam/objects', 'format': 'data/json'}],
        DEPTH: [{'topic': '/cam/depth', 'format': 'image/depth-zlib'}],
        ARMNAVI: [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}],
        IK: [{'topic': '/actucore/ik/cmd', 'format': 'control/joint'}],
        SERVO: [],
        HAND: [],
    }
    descriptors = {
        IK: {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7},
        SERVO: {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 7},
    }

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'idle', 'topic_out': topic_outs.get(cid, [])}
            if cid == HAND:
                data['eef_profile'] = EEF_PROFILE
            if cid in descriptors:
                data['control_interface'] = descriptors[cid]
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(HAND, 'eef_grasp'),
            _card(CAM, 'camera'),
            _card(VOP, 'vop'),
            _card(DEPTH, 'visual_depth'),
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(SERVO, 'servo'),
        ],
        'connections': [
            _conn(CAM, VOP, 'image/jpeg', '/cam/rgb'),
            _conn(CAM, DEPTH, 'image/jpeg', '/cam/rgb'),
            _conn(VOP, ARMNAVI, 'data/json', '/cam/objects'),
            _conn(DEPTH, ARMNAVI, 'image/depth-zlib', '/cam/depth'),
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    # Both `armnavi` and `ik` participate in the `control/eef` link -> both get `eef_profile`
    assert starts[ARMNAVI]['eef_profile'] == EEF_PROFILE
    assert starts[IK]['eef_profile'] == EEF_PROFILE
    # `armnavi` also receives `ik`'s upstream `eef_pose` control_interface!
    assert starts[ARMNAVI]['control_interface']['mode'] == 'eef_pose'
    # Unrelated cards (camera, vop, depth, servo, hand) are NOT polluted with `eef_profile`
    for other in (CAM, VOP, DEPTH, SERVO, HAND):
        assert 'eef_profile' not in starts[other]


def test_start_project_closed_loop_armnavi_ik_receives_live_frame_and_eef_profile(monkeypatch):
    """Even when `armnavi` appears before `ik` in canvas layout, the feedback cycle
    `armnavi --control/eef--> ik` + `ik --state/eef--> armnavi` starts `ik` first
    so `armnavi` sees `ik`'s live post-start `torso_link` control_interface."""
    starts = {}
    start_order = []
    ik_started = {'running': False}
    JOINTS = 'card-joints'

    topic_outs = {
        CAM: [{'topic': '/cam/rgb', 'format': 'image/jpeg'}],
        VOP: [{'topic': '/cam/objects', 'format': 'data/json'}],
        DEPTH: [{'topic': '/cam/depth', 'format': 'image/depth-zlib'}],
        JOINTS: [{'topic': '/robot/joints', 'format': 'sensor/skeleton'}],
        ARMNAVI: [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}],
        IK: [
            {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
            {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
        ],
        SERVO: [],
        HAND: [],
    }

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            start_order.append(cid)
            if cid == IK:
                ik_started['running'] = True
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'running' if cid in starts else 'idle', 'topic_out': topic_outs.get(cid, [])}
            if cid == HAND:
                data['eef_profile'] = EEF_PROFILE
            if cid == SERVO:
                data['control_interface'] = {
                    'control_interface': 'motus.control/1',
                    'mode': 'joint_position',
                    'dof': 14,
                    'frame': 'torso_link',
                }
            if cid == IK:
                # Before `ik` starts it only knows default `base_link`; after starting it
                # knows `torso_link` adopted from `arm_servo`.
                data['control_interface'] = {
                    'control_interface': 'motus.control/1',
                    'mode': 'eef_pose',
                    'dof': 7,
                    'frame': 'torso_link' if ik_started['running'] else 'base_link',
                }
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        # Worst-case layout order: arm_servo & armnavi placed BEFORE ik!
        'cards': [
            _card(SERVO, 'arm_servo'),
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(HAND, 'eef_grasp'),
            _card(JOINTS, 'joints'),
            _card(CAM, 'camera_head'),
            _card(VOP, 'vop'),
            _card(DEPTH, 'camera_depth'),
        ],
        'connections': [
            _conn(CAM, VOP, 'image/jpeg', '/cam/rgb'),
            _conn(VOP, ARMNAVI, 'data/json', '/cam/objects'),
            _conn(DEPTH, ARMNAVI, 'image/depth-zlib', '/cam/depth'),
            _conn(JOINTS, IK, 'sensor/skeleton', '/robot/joints'),
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    assert start_order.index(HAND) < start_order.index(IK) < start_order.index(ARMNAVI)
    assert start_order.index(IK) < start_order.index(SERVO)
    assert starts[ARMNAVI]['control_interface']['frame'] == 'torso_link'
    assert starts[ARMNAVI]['eef_profile'] == EEF_PROFILE
    assert starts[IK]['eef_profile'] == EEF_PROFILE
    assert '/actucore/ik/eef_pose' in starts[ARMNAVI]['input_topics']
    assert '/actucore/armnavi/cmd' in starts[IK]['input_topics']


def test_start_project_fails_closed_on_ambiguous_multiple_eef_profiles(monkeypatch):
    """Two standalone hand cards declaring different `eef_profile`s must fail closed
    instead of silently falling back to a default preset."""
    HAND2 = 'card-hand-2'
    OTHER_PROFILE = {**EEF_PROFILE, 'name': 'other_gripper', 'approach_mode': 'top_down'}

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'running', 'topic_out': []}
            if cid == HAND:
                data['eef_profile'] = EEF_PROFILE
            elif cid == HAND2:
                data['eef_profile'] = OTHER_PROFILE
            elif cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}]
            elif cid == VOP:
                data['topic_out'] = [{'topic': '/cam/objects', 'format': 'data/json'}]
            elif cid == DEPTH:
                data['topic_out'] = [{'topic': '/cam/depth', 'format': 'image/depth-zlib'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    # Put BOTH standalone hand cards at the END of canvas_layout to also verify order-independence
    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(SERVO, 'arm_servo'),
            _card(VOP, 'vop'),
            _card(DEPTH, 'camera_depth'),
            _card(HAND, 'eef_grasp'),
            _card(HAND2, 'hand_b'),
        ],
        'connections': [
            _conn(VOP, ARMNAVI, 'data/json', '/cam/objects'),
            _conn(DEPTH, ARMNAVI, 'image/depth-zlib', '/cam/depth'),
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is False


def test_start_project_without_control_eef_preserves_original_standalone_order(monkeypatch):
    """Canvases without any `control/eef` wire must NOT hoist standalone cards ahead of wired cards."""
    start_order = []

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            start_order.append(cid)
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            if cid == CAM:
                return {'code': 200, 'data': {'state': 'running', 'topic_out': [{'topic': '/cam/rgb', 'format': 'image/jpeg'}]}}
            return {'code': 200, 'data': {'state': 'running', 'topic_out': []}}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    TTS = 'card-tts'
    config.main['canvas_layout'] = {
        'cards': [
            _card(CAM, 'camera'),
            _card(VOP, 'vop'),
            _card(TTS, 'tts'),
        ],
        'connections': [
            _conn(CAM, VOP, 'image/jpeg', '/cam/rgb'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    # Wired source CAM appears before standalone TTS (not hoisted globally)
    assert start_order.index(CAM) < start_order.index(TTS)


def test_start_project_merges_bimanual_standalone_hand_eef_profiles(monkeypatch):
    """Two standalone single-arm hand cards (e.g. `hand_l` and `hand_r`) declaring
    different per-arm profiles merge cleanly into one unified `motus.eef_profile/1`
    with an `arms` map instead of rolling back the entire canvas."""
    starts = {}
    HAND_L, HAND_R = 'card-hand-l', 'card-hand-r'
    LEFT_PROFILE = {
        **EEF_PROFILE,
        'name': 'left_dexterous',
        'tcp_offset': [0.03, 0.0, -0.095, 0.0, 1.0, 0.0, 0.0],
        'arm': 'arm_l',
    }
    RIGHT_PROFILE = {
        **EEF_PROFILE,
        'name': 'right_gripper',
        'tcp_offset': [0.0, 0.0, 0.14, 0.0, 0.0, 0.0, 1.0],
        'approach_mode': 'top_down',
        'arm': 'arm_r',
    }

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'running', 'topic_out': []}
            if cid == HAND_L:
                data['eef_profile'] = LEFT_PROFILE
            elif cid == HAND_R:
                data['eef_profile'] = RIGHT_PROFILE
            elif cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}]
            elif cid == VOP:
                data['topic_out'] = [{'topic': '/cam/objects', 'format': 'data/json'}]
            elif cid == DEPTH:
                data['topic_out'] = [{'topic': '/cam/depth', 'format': 'image/depth-zlib'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(SERVO, 'arm_servo'),
            _card(VOP, 'vop'),
            _card(DEPTH, 'camera_depth'),
            _card(HAND_L, 'hand_l'),
            _card(HAND_R, 'hand_r'),
        ],
        'connections': [
            _conn(VOP, ARMNAVI, 'data/json', '/cam/objects'),
            _conn(DEPTH, ARMNAVI, 'image/depth-zlib', '/cam/depth'),
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    merged = starts[ARMNAVI]['eef_profile']
    assert merged['schema'] == 'motus.eef_profile/1'
    assert set(merged['arms'].keys()) == {'arm_l', 'arm_r'}
    assert merged['arms']['arm_l']['tcp_offset'] == LEFT_PROFILE['tcp_offset']
    assert merged['arms']['arm_r']['approach_mode'] == 'top_down'
    assert starts[IK]['eef_profile'] == merged


def test_start_project_wired_armnavi_eef_grasp_feedback_loop(monkeypatch):
    """When `armnavi --control/grasp--> eef_grasp` and `eef_grasp --state/grasp--> armnavi`
    are wired as a feedback loop, `eef_grasp` starts BEFORE `armnavi` without a false cycle
    warning, `eef_grasp` receives `/actucore/armnavi/grasp_cmd`, and `armnavi` receives
    `eef_grasp`'s `state/grasp` topic and `eef_profile` directly over the wire."""
    starts = {}
    start_order = []

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            start_order.append(cid)
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'running' if cid in starts else 'idle', 'topic_out': []}
            if cid == HAND:
                data['eef_profile'] = EEF_PROFILE
                data['topic_out'] = [{'topic': '/tianyi/eef_grasp/state', 'format': 'state/grasp'}]
            elif cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7, 'frame': 'torso_link'}
            elif cid == ARMNAVI:
                data['topic_out'] = [
                    {'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'},
                    {'topic': '/actucore/armnavi/view', 'format': 'image/jpeg'},
                    {'topic': '/actucore/armnavi/grasp_cmd', 'format': 'control/grasp'},
                ]
            elif cid == VOP:
                data['topic_out'] = [{'topic': '/cam/objects', 'format': 'data/json'}]
            elif cid == DEPTH:
                data['topic_out'] = [{'topic': '/cam/depth', 'format': 'image/depth-zlib'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'),
            _card(HAND, 'eef_grasp'),
            _card(IK, 'ik'),
            _card(SERVO, 'arm_servo'),
            _card(VOP, 'vop'),
            _card(DEPTH, 'camera_depth'),
        ],
        'connections': [
            _conn(VOP, ARMNAVI, 'data/json', '/cam/objects'),
            _conn(DEPTH, ARMNAVI, 'image/depth-zlib', '/cam/depth'),
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
            {'fromCardId': ARMNAVI, 'toCardId': HAND, 'fromPortIdx': '2',
             'toPortIdx': '0', 'format': 'control/grasp', 'fromTopic': '/actucore/armnavi/grasp_cmd'},
            {'fromCardId': HAND, 'toCardId': ARMNAVI, 'fromPortIdx': '0',
             'toPortIdx': '4', 'format': 'state/grasp', 'fromTopic': '/tianyi/eef_grasp/state'},
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    assert start_order.index(HAND) < start_order.index(ARMNAVI)
    assert start_order.index(IK) < start_order.index(ARMNAVI)
    assert starts[HAND]['input_topic'] == '/actucore/armnavi/grasp_cmd'
    assert '/tianyi/eef_grasp/state' in starts[ARMNAVI]['input_topics']
    assert starts[ARMNAVI]['eef_profile'] == EEF_PROFILE
    assert starts[IK]['eef_profile'] == EEF_PROFILE


def test_start_project_vla_control_eef_canvas_does_not_hoist_standalone_cards(monkeypatch):
    """Existing `vla --control/eef--> servo_eef` canvases keep their exact dependency
    start order without hoisting unrelated standalone cards like `tts` ahead of cameras."""
    start_order = []
    VLA, TTS = 'card-vla', 'card-tts'

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            start_order.append(cid)
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            if cid == CAM:
                return {'code': 200, 'data': {'state': 'running', 'topic_out': [{'topic': '/cam/rgb', 'format': 'image/jpeg'}]}}
            if cid == VLA:
                return {'code': 200, 'data': {'state': 'running', 'topic_out': [{'topic': '/actucore/vla/cmd', 'format': 'control/eef'}]}}
            if cid == SERVO:
                return {'code': 200, 'data': {'state': 'idle', 'control_interface': {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}}}
            return {'code': 200, 'data': {'state': 'idle', 'topic_out': []}}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(CAM, 'camera'),
            _card(VLA, 'vla'),
            _card(SERVO, 'servo_eef'),
            _card(TTS, 'tts'),
        ],
        'connections': [
            _conn(CAM, VLA, 'image/jpeg', '/cam/rgb'),
            _conn(VLA, SERVO, 'control/eef', '/actucore/vla/cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    assert start_order.index(CAM) < start_order.index(TTS)


def test_start_project_does_not_guess_bimanual_arms_from_tool_names(monkeypatch):
    """Two standalone hand cards named `hand_l` / `hand_r` that omit explicit `arm`/`arms`
    inside `eef_profile` must fail closed instead of guessing from tool names."""
    HAND_L, HAND_R = 'card-hand-l', 'card-hand-r'
    OTHER_PROFILE = {**EEF_PROFILE, 'name': 'other_gripper', 'approach_mode': 'top_down'}

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'idle', 'topic_out': []}
            if cid == HAND_L:
                data['eef_profile'] = EEF_PROFILE
            elif cid == HAND_R:
                data['eef_profile'] = OTHER_PROFILE
            elif cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(SERVO, 'arm_servo'),
            _card(HAND_L, 'hand_l'),
            _card(HAND_R, 'hand_r'),
        ],
        'connections': [
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is False


def test_start_project_skips_probing_registered_non_actuator_standalone_cards(monkeypatch):
    """Registered non-actuator standalone cards (e.g. `tts` processor) must NOT be probed
    for `eef_profile` when starting a `control/eef` canvas."""
    probed = []
    TTS = 'card-tts'

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            probed.append(cid)
            data = {'state': 'idle', 'topic_out': []}
            if cid == HAND:
                data['eef_profile'] = EEF_PROFILE
            elif cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    old_services = config.main.get('services')
    HEAD = 'card-head'
    FAKE_HAND = 'card-fake-hand'
    config.main['services'] = {
        'mcp': [
            {'id': 'mcp-tts', 'tools': [{'name': 'tts', 'type': 'processor', 'topic_in': [], 'topic_out': []}]},
            {'id': 'mcp-vop', 'tools': [{'name': 'vop', 'type': 'processor', 'topic_in': [], 'topic_out': [{'format': 'data/json'}]}]},
            {'id': 'mcp-camera_depth', 'tools': [{'name': 'camera_depth', 'type': 'sensor', 'topic_in': [], 'topic_out': [{'format': 'image/depth-zlib'}]}]},
            {'id': 'mcp-head', 'tools': [{'name': 'head', 'type': 'actuator', 'topic_in': [], 'topic_out': []}]},
            # Named like a hand, but declares no grasp ports or `x-declares-eef-profile` -> must NOT be guessed by name
            {'id': 'mcp-hand_gesture', 'tools': [{'name': 'hand_gesture', 'type': 'actuator', 'topic_in': [], 'topic_out': []}]},
            {'id': 'mcp-eef_grasp', 'tools': [{
                'name': 'eef_grasp',
                'type': 'actuator',
                'topic_in': [{'format': 'control/grasp'}],
                'topic_out': [{'format': 'state/grasp'}],
            }]},
        ]
    }
    pre_start_probed = []
    started_cids = set()
    orig_call = _call

    async def _tracking_call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            started_cids.add(cid)
        elif action == 'info' and cid not in started_cids:
            pre_start_probed.append(cid)
        return await orig_call(mcp_id, req, timeout_s=timeout_s)

    mcp.mcp_call_tool = _tracking_call
    try:
        # Wire `HAND`, `HEAD`, `FAKE_HAND`, `TTS` downstream of `ARMNAVI` / `IK` (and
        # `VOP` on a non-grasp edge into `IK`) so none of them have started yet when
        # `IK` resolves `_canvas_eef_profile`! Only the declared grasp card (`HAND`)
        # may be probed pre-start; `TTS`, `HEAD`, `FAKE_HAND`, and `VOP` must NOT be.
        config.main['canvas_layout'] = {
            'cards': [
                _card(IK, 'ik'),
                _card(ARMNAVI, 'armnavi'),
                _card(VOP, 'vop'),
                _card(SERVO, 'arm_servo'),
                _card(HAND, 'eef_grasp'),
                _card(HEAD, 'head'),
                _card(FAKE_HAND, 'hand_gesture'),
                _card(TTS, 'tts'),
            ],
            'connections': [
                _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
                {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
                 'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
                # Non-grasp inbound edge to `IK` whose source hasn't started yet:
                # previously dragged `VOP` into `chain_grasp_cards` via `or toCardId == card_id`.
                _conn(ARMNAVI, VOP, 'image/jpeg', '/actucore/armnavi/view'),
                _conn(VOP, IK, 'data/json', '/cam/objects'),
                _conn(ARMNAVI, HAND, 'control/grasp', '/actucore/armnavi/grasp'),
                _conn(ARMNAVI, HEAD, 'data/json', '/actucore/armnavi/meta1'),
                _conn(ARMNAVI, FAKE_HAND, 'data/json', '/actucore/armnavi/meta2'),
                _conn(ARMNAVI, TTS, 'data/json', '/actucore/armnavi/meta3'),
                _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
            ],
        }
        ok = asyncio.run(config_api._do_start_project())
        assert ok is True
        # Declared grasp card is probed before start; unrelated cards AND non-grasp
        # inbound cards (`vop`) are NEVER probed before start.
        assert HAND in pre_start_probed
        assert TTS not in pre_start_probed
        assert HEAD not in pre_start_probed
        assert FAKE_HAND not in pre_start_probed
        assert VOP not in pre_start_probed
    finally:
        if old_services is None:
            config.main.pop('services', None)
        else:
            config.main['services'] = old_services


def test_start_project_passes_declared_input_bindings_for_custom_grasp_topic(monkeypatch):
    """Agent Core must forward `input_bindings` with declared port formats so `armnavi`
    recognizes any hand driver's `state/grasp` topic without relying on topic-name suffixes."""
    starts = {}
    CUSTOM_GRASP_TOPIC = '/vendor_gripper/custom_feedback_stream'

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'running' if cid in starts else 'idle', 'topic_out': []}
            if cid == HAND:
                data['eef_profile'] = EEF_PROFILE
                data['topic_out'] = [{'topic': CUSTOM_GRASP_TOPIC, 'format': 'state/grasp'}]
            elif cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [
                    {'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'},
                    {'topic': '/actucore/armnavi/grasp', 'format': 'control/grasp'},
                ]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(SERVO, 'arm_servo'),
            _card(HAND, 'eef_grasp'),
        ],
        'connections': [
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            {'fromCardId': ARMNAVI, 'toCardId': HAND, 'fromPortIdx': '1',
             'toPortIdx': '0', 'format': 'control/grasp', 'fromTopic': '/actucore/armnavi/grasp'},
            {'fromCardId': HAND, 'toCardId': ARMNAVI, 'fromPortIdx': '0',
             'toPortIdx': '4', 'format': 'state/grasp', 'fromTopic': CUSTOM_GRASP_TOPIC},
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }
    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    bindings = {b['topic']: b['format'] for b in starts[ARMNAVI].get('input_bindings', [])}
    assert bindings.get(CUSTOM_GRASP_TOPIC) == 'state/grasp'
    assert bindings.get('/actucore/ik/eef_pose') == 'state/eef'


def test_start_project_merges_two_wired_hand_cards_for_armnavi(monkeypatch):
    """When two distinct single-arm hand cards are BOTH wired to `armnavi` via `state/grasp`,
    `_canvas_eef_profile` must merge both arms instead of stopping at the first wired hand."""
    starts = {}
    HAND_L, HAND_R = 'card-wired-hand-l', 'card-wired-hand-r'
    LEFT_PROFILE = {
        **EEF_PROFILE,
        'name': 'left_wired_hand',
        'tcp_offset': [0.03, 0.0, -0.095, 0.0, 1.0, 0.0, 0.0],
        'arm': 'arm_l',
    }
    RIGHT_PROFILE = {
        **EEF_PROFILE,
        'name': 'right_wired_hand',
        'tcp_offset': [0.0, 0.0, 0.14, 0.0, 0.0, 0.0, 1.0],
        'approach_mode': 'top_down',
        'arm': 'arm_r',
    }

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'running' if cid in starts else 'idle', 'topic_out': []}
            if cid == HAND_L:
                data['eef_profile'] = LEFT_PROFILE
                data['topic_out'] = [{'topic': '/hand_l/state', 'format': 'state/grasp'}]
            elif cid == HAND_R:
                data['eef_profile'] = RIGHT_PROFILE
                data['topic_out'] = [{'topic': '/hand_r/state', 'format': 'state/grasp'}]
            elif cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(SERVO, 'arm_servo'),
            _card(HAND_L, 'hand_l'),
            _card(HAND_R, 'hand_r'),
        ],
        'connections': [
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            {'fromCardId': HAND_L, 'toCardId': ARMNAVI, 'fromPortIdx': '0',
             'toPortIdx': '4', 'format': 'state/grasp', 'fromTopic': '/hand_l/state'},
            {'fromCardId': HAND_R, 'toCardId': ARMNAVI, 'fromPortIdx': '0',
             'toPortIdx': '4', 'format': 'state/grasp', 'fromTopic': '/hand_r/state'},
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is True
    merged = starts[ARMNAVI]['eef_profile']
    assert set(merged['arms'].keys()) == {'arm_l', 'arm_r'}
    assert merged['arms']['arm_l']['tcp_offset'] == LEFT_PROFILE['tcp_offset']
    assert merged['arms']['arm_r']['approach_mode'] == 'top_down'


def test_start_project_does_not_cache_transient_eef_probe_failure_and_fails_closed(monkeypatch):
    """A transient probe error on a hand card must NOT be cached as `{}` and silently
    downgraded to a preset — subsequent probes retry, and persistent failure fails closed."""
    attempts = {'hand': 0}
    starts = {}

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            if cid == HAND:
                attempts['hand'] += 1
                if attempts['hand'] == 1:
                    raise TimeoutError('hand mcp busy')
                return {'code': 200, 'data': {'state': 'running', 'eef_profile': EEF_PROFILE, 'topic_out': []}}
            data = {'state': 'running', 'topic_out': []}
            if cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(IK, 'ik'),
            _card(ARMNAVI, 'armnavi'),
            _card(SERVO, 'arm_servo'),
            _card(HAND, 'eef_grasp'),
        ],
        'connections': [
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            {'fromCardId': IK, 'toCardId': ARMNAVI, 'fromPortIdx': '1',
             'toPortIdx': '3', 'format': 'state/eef', 'fromTopic': '/actucore/ik/eef_pose'},
            _conn(ARMNAVI, HAND, 'control/grasp', '/actucore/armnavi/grasp'),
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
        ],
    }

    # First card (`ik`) hits the transient timeout on HAND and fails closed; second card
    # (`armnavi`) retries HAND (proving the failure was NOT cached as `{}`) and succeeds!
    ok = asyncio.run(config_api._do_start_project())
    assert ok is False
    assert attempts['hand'] >= 2
    assert starts[ARMNAVI]['eef_profile'] == EEF_PROFILE


def test_start_project_fails_closed_on_stray_hand_with_two_control_eef_chains(monkeypatch):
    """When two independent `control/eef` chains share a canvas and one chain has no
    explicit `control/grasp`/`state/grasp` wire, it must NOT silently steal a stray
    unwired hand card's `eef_profile`."""
    ARMNAVI2 = 'card-armnavi-2'
    IK2 = 'card-ik-2'
    SERVO2 = 'card-servo-2'
    starts = {}

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            data = {'state': 'running', 'topic_out': []}
            if cid == HAND:
                data['eef_profile'] = EEF_PROFILE
            elif cid in (IK, IK2):
                data['topic_out'] = [
                    {'topic': f'/{cid}/cmd', 'format': 'control/joint'},
                    {'topic': f'/{cid}/eef', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid in (ARMNAVI, ARMNAVI2):
                data['topic_out'] = [{'topic': f'/{cid}/cmd', 'format': 'control/eef'}]
            elif cid in (SERVO, SERVO2):
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 7}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'), _card(IK, 'ik'), _card(SERVO, 'arm_servo'),
            _card(ARMNAVI2, 'armnavi'), _card(IK2, 'ik'), _card(SERVO2, 'arm_servo'),
            _card(HAND, 'eef_grasp'),  # unwired stray hand card!
        ],
        'connections': [
            _conn(ARMNAVI, IK, 'control/eef', '/c1/eef'),
            _conn(IK, SERVO, 'control/joint', '/c1/joint'),
            _conn(ARMNAVI2, IK2, 'control/eef', '/c2/eef'),
            _conn(IK2, SERVO2, 'control/joint', '/c2/joint'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is False
    # Neither unwired chain silently received the stray hand's profile
    assert ARMNAVI not in starts and ARMNAVI2 not in starts


def test_start_project_fails_closed_when_eef_probe_returns_code_200_error_payload(monkeypatch):
    """`mcp_call_tool` returns ordinary tool-level errors with `code: 200` and `{"error": ...}`.
    `_probe_card_info` must treat those as probe failures (fail-closed) rather than caching
    them as empty profiles and letting `armnavi` silently run on an assumed preset TCP."""
    starts = {}

    async def _call(mcp_id, req, timeout_s=None):
        args = dict(req.arguments)
        action, cid = args.get('action'), args.get('instance_id')
        if action == 'start':
            starts[cid] = args
            return {'code': 200, 'data': {'state': 'running'}}
        if action == 'info':
            if cid == HAND:
                return {'code': 200, 'data': {'state': 'error', 'error': 'hand driver busy'}}
            data = {'state': 'running', 'topic_out': []}
            if cid == IK:
                data['topic_out'] = [
                    {'topic': '/actucore/ik/cmd', 'format': 'control/joint'},
                    {'topic': '/actucore/ik/eef_pose', 'format': 'state/eef'},
                ]
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'eef_pose', 'dof': 7}
            elif cid == ARMNAVI:
                data['topic_out'] = [{'topic': '/actucore/armnavi/cmd', 'format': 'control/eef'}]
            elif cid == SERVO:
                data['control_interface'] = {'control_interface': 'motus.control/1', 'mode': 'joint_position', 'dof': 14}
            return {'code': 200, 'data': data}
        return {'code': 200, 'data': {'state': 'idle'}}

    class _Req:
        def __init__(self, tool, arguments):
            self.tool = tool
            self.arguments = arguments

    mcp = types.ModuleType('api.mcp_manage')
    mcp.mcp_call_tool = _call
    mcp.MCPCallRequest = _Req
    stream = types.ModuleType('api.motus_stream')
    stream.push_event = lambda ev: asyncio.sleep(0)
    inspection = types.ModuleType('api.inspection')
    inspection.register_topic_internal = lambda *a, **k: asyncio.sleep(0)
    chan = types.ModuleType('channel.manager')
    chan.manager = types.SimpleNamespace(sync_from_canvas=lambda: None, _adapters={})
    chan._get_channel_configs = lambda: []

    for name, mod in (('api.mcp_manage', mcp), ('api.motus_stream', stream),
                      ('api.inspection', inspection), ('channel.manager', chan)):
        monkeypatch.setitem(sys.modules, name, mod)

    config.main['canvas_layout'] = {
        'cards': [
            _card(ARMNAVI, 'armnavi'),
            _card(IK, 'ik'),
            _card(SERVO, 'arm_servo'),
            _card(HAND, 'eef_grasp'),
        ],
        'connections': [
            _conn(ARMNAVI, IK, 'control/eef', '/actucore/armnavi/cmd'),
            _conn(IK, SERVO, 'control/joint', '/actucore/ik/cmd'),
            _conn(ARMNAVI, HAND, 'control/grasp', '/actucore/armnavi/grasp_cmd'),
        ],
    }

    ok = asyncio.run(config_api._do_start_project())
    assert ok is False
    assert ARMNAVI not in starts



