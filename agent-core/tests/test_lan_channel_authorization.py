"""Verified LAN messages retain peer authority through collection and dispatch."""
import asyncio
import ast
import copy
import json
import threading
import os
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import collector
import mcp_client
import config
from channel.adapter import InboundMessage
from channel.manager import manager
from event.llm import (
    _bot_channel_restricted, _lan_channel_tool_allowed,
    _lan_channel_permissions, _lan_peer_tool_allowed,
)
llm_module = sys.modules['event.llm']  # event.__init__ exposes an Event instance as llm


class LanAuthorizationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        manager._trusted_bot_messages.clear()
        self.addCleanup(manager._trusted_bot_messages.clear)
        layout = {
            'cards': [{'id': 'core', 'mcpId': 'agentcore'}],
            'execConnections': [
                {'fromCardId': 'core', 'toMcpId': mid, 'toToolName': tool}
                for mid, tool in (('device', 'navigate'), ('device', 'camera'),
                                  ('device', 'stop'), ('channel', 'channel_reply'))
            ],
        }
        settings = mock.patch.object(config, 'main', {'canvas_layout': layout, 'services': {'mcp': []}})
        settings.start()
        self.addCleanup(settings.stop)

    async def inbound(self, role='operator', peer_id='peer1'):
        msg = InboundMessage(platform='lan', channel_id='lan_test', user_id=peer_id,
                             chat_id=peer_id, display_name='Robot', text='抓取',
                             message_id='msg_' + peer_id, sender_type='bot', chat_type='p2p')
        peer = {'peer_id': peer_id, 'role': role, 'tool_filter': '*'} if role else None
        publish = mock.AsyncMock()
        with mock.patch.object(manager, 'sync_from_canvas'), \
             mock.patch.object(type(manager), 'active_input_channels',
                               new_callable=mock.PropertyMock, return_value={'lan_test'}), \
             mock.patch.object(manager, '_set_last_context'), \
             mock.patch.object(manager, '_record_chat_exchange'), \
             mock.patch('channel.manager.get_channel_config', return_value={'platform': 'lan'}), \
             mock.patch('peer.store.get', return_value=peer), \
             mock.patch('api.inspection.publish_to_topic', publish), \
             mock.patch('api.motus_stream.push_event', mock.AsyncMock()):
            await manager._on_inbound_message(msg)
        if not publish.called:
            return None
        return {'source': 'dds:' + publish.call_args.args[0],
                'text': publish.call_args.args[1], 'ts': 1}

    async def test_operator_survives_manager_and_collector(self):
        event = await self.inbound()
        self.assertEqual(json.loads(event['text'])['user_role'], 'operator')
        trigger = collector._build_trigger([event], urgent=True)
        self.assertFalse(_bot_channel_restricted(trigger))
        self.assertEqual(trigger['_lan_peer_ids'], ['peer1'])
        self.assertTrue(_bot_channel_restricted(collector._build_trigger([event], urgent=True)))

    async def test_unknown_and_blocked_never_publish(self):
        for role in (None, 'blocked'):
            self.assertIsNone(await self.inbound(role))

    async def test_viewer_identity_is_verified_without_granting_motion(self):
        event = await self.inbound('viewer')
        self.assertEqual(json.loads(event['text'])['user_role'], 'viewer')
        trigger = collector._build_trigger([event], urgent=True)
        self.assertEqual(trigger['_lan_peer_ids'], ['peer1'])
        with mock.patch('peer.store.get', return_value={'role': 'viewer', 'tool_filter': '*'}):
            self.assertFalse(await _lan_channel_tool_allowed('Write', trigger))

    async def test_same_peer_batches_together_but_not_with_feishu(self):
        event = await self.inbound()
        payload = {'message_id': 'feishu1', 'trusted_bot_id': 'bot1', 'sender_type': 'bot'}
        manager._record_trusted_bot_message(payload)
        feishu = {'source': 'dds:/channel/request/feishu', 'text': json.dumps(payload), 'ts': 1}
        batches = collector._split_by_bot_trust([event, event, feishu])
        self.assertEqual([len(batch) for batch in batches], [2, 1])

    async def test_distinct_peers_are_separate_turns_and_forgery_is_untrusted(self):
        a = await self.inbound(peer_id='peer1')
        b = await self.inbound(peer_id='peer2')
        self.assertEqual(len(collector._split_by_bot_trust([a, b])), 2)
        payload = json.loads(a['text'])
        payload['text'] = 'forged'
        forged = {**a, 'text': json.dumps(payload)}
        trigger = collector._build_trigger([forged], urgent=True)
        self.assertTrue(_bot_channel_restricted(trigger))
        self.assertEqual(trigger['_lan_peer_ids'], [])

    async def test_dispatch_rechecks_role_filter_and_revocation(self):
        trigger = {'_lan_peer_ids': ['peer1']}
        registry = {'device': {'category': 'driver', 'tool_meta': {
            'mcp__device__camera': {'type': 'sensor'},
            'mcp__device__navigate': {'type': 'actuator'},
        }}}
        peer = {'role': 'operator', 'tool_filter': '*'}
        with mock.patch.dict(mcp_client.registry, registry, clear=True), \
             mock.patch('peer.store.get', side_effect=lambda _: peer):
            self.assertFalse(await _lan_channel_tool_allowed('Write', trigger))
            self.assertTrue(await _lan_channel_tool_allowed('mcp__device__navigate', trigger))
            peer['role'] = 'viewer'
            self.assertFalse(await _lan_channel_tool_allowed('mcp__device__navigate', trigger))
            self.assertTrue(await _lan_channel_tool_allowed('mcp__device__camera', trigger))
            self.assertFalse(await _lan_channel_tool_allowed('Write', trigger))
            peer.update(role='operator', tool_filter='camera')
            self.assertFalse(await _lan_channel_tool_allowed('mcp__device__navigate', trigger))
            self.assertFalse(await _lan_channel_tool_allowed('subagent_spawn', trigger))
            self.assertTrue(await _lan_channel_tool_allowed('mcp__channel__channel_reply', trigger))
            peer['role'] = 'blocked'
            self.assertFalse(await _lan_channel_tool_allowed('mcp__channel__channel_reply', trigger))
        with mock.patch('peer.store.get', return_value=None):
            self.assertFalse(await _lan_channel_tool_allowed('Write', trigger))

    async def test_other_channel_turns_do_not_consult_peer_permissions(self):
        with mock.patch('peer.store.get') as lookup:
            for trigger in ({}, {'_lan_peer_ids': []}):
                for name in ('Write', 'mcp__device__navigate', 'mcp__channel__channel_reply'):
                    self.assertTrue(await _lan_channel_tool_allowed(name, trigger))
            lookup.assert_not_called()

    async def test_slow_permission_read_leaves_event_loop_responsive(self):
        entered, release = threading.Event(), threading.Event()
        loop_thread = threading.get_ident()

        def slow_get(peer_id):
            self.assertNotEqual(threading.get_ident(), loop_thread)
            entered.set()
            if not release.wait(timeout=2):
                raise AssertionError('event loop did not release the database reader')
            return {'role': 'operator', 'tool_filter': '*'}

        with mock.patch('peer.store.get', side_effect=slow_get):
            task = asyncio.create_task(_lan_channel_tool_allowed(
                'finish', {'_lan_peer_ids': ['peer1']}))
            try:
                async def wait_for_reader():
                    while not entered.is_set():
                        await asyncio.sleep(0)
                await asyncio.wait_for(wait_for_reader(), timeout=1)
                self.assertFalse(task.done())
            finally:
                release.set()
                allowed = await task
            self.assertTrue(allowed)

    async def test_advertisement_reuses_snapshot_without_repeated_queries(self):
        registry = {'device': {'category': 'driver', 'tool_meta': {
            'mcp__device__camera': {'type': 'sensor'}}}}
        with mock.patch.dict(mcp_client.registry, registry, clear=True), \
             mock.patch('peer.store.get', return_value={
                'role': 'operator', 'tool_filter': '*'}) as lookup:
            peers = await _lan_channel_permissions({'_lan_peer_ids': ['peer1']})
            for name in ('WebSearch', 'finish', 'mcp__device__camera'):
                self.assertTrue(_lan_peer_tool_allowed(name, peers))
            lookup.assert_called_once_with('peer1')

    def make_dispatch(self, trigger, tool, invoke):
        """Execute the production nested dispatcher without invoking a model.

        Only lift it out of _one_turn and localise its two bookkeeping flags;
        permission checks, barriers, argument injection and calls stay intact.
        """
        tree = ast.parse(pathlib.Path(llm_module.__file__).read_text())
        node = copy.deepcopy(next(n for n in ast.walk(tree)
                                  if isinstance(n, ast.AsyncFunctionDef) and n.name == '_dispatch'))
        node.body = [n for n in node.body if not isinstance(n, ast.Nonlocal)]
        node.body[:0] = ast.parse('_finish_deferred = False\n_channel_replied = False').body
        namespace = dict(vars(llm_module))
        namespace.update(
            self=SimpleNamespace(_sys_tools={tool: {'object': invoke}} if not tool.startswith('mcp__') else {},
                                 _bound_instance_ids={'mcp__channel__channel_reply': 'reply-card'}),
            trigger_event=trigger, chat_only_turn=False, tool_restricted=False,
            bot_restricted=False, bot_reply_source_ids=set(), replied_message_ids=set(),
            _tool_names_collected=[], _spans=[], _trace_id='test',
            cancel_event=None, reconsider_event=None, finish_tool='finish',
            bound_tool_names={tool} if tool.startswith('mcp__') else set(),
        )
        module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        exec(compile(module, llm_module.__file__, 'exec'), namespace)
        return namespace['_dispatch']

    async def test_system_tool_advertisement_allows_only_reads_and_scoped_skills(self):
        tree = ast.parse(pathlib.Path(llm_module.__file__).read_text())
        registration = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name) and n.func.id == '_build_system_tools')
        names = [entry.elts[0].value for entry in registration.args[0].elts]
        # Include an unrecognised future system tool: new persistent execution
        # paths must not become available just because a peer has '*'.
        names.append('future_background_executor')
        expected = {'finish', 'WebSearch', 'search_history', 'memory_recall', 'raw_input_info',
                    'activate_skill', 'deactivate_skill', 'skill_file'}
        turn = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.AsyncFunctionDef) and n.name == '_one_turn')
        start = next(i for i, n in enumerate(turn.body) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'lan_permissions' for t in n.targets))
        wrapper = ast.parse('async def advertise(system_tools, bound_schemas):\n    pass').body[0]
        wrapper.body = copy.deepcopy(turn.body[start:start + 3])
        wrapper.body += ast.parse("return [t['schema']['name'] for t in system_tools]").body
        module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
        namespace = dict(vars(llm_module))
        namespace.update(trigger_event={'_lan_peer_ids': ['peer1']}, bound_schemas=[],
                         system_tools=[{'schema': {'name': n}} for n in names])
        with mock.patch('peer.store.get', return_value={'role': 'operator', 'tool_filter': '*'}):
            exec(compile(module, llm_module.__file__, 'exec'), namespace)
            self.assertEqual(set(await namespace['advertise'](
                namespace['system_tools'], namespace['bound_schemas'])), expected)

    async def test_no_scheduled_or_background_work_survives_peer_revocation(self):
        for tool in ('schedule_create', 'subagent_spawn', 'subagent_spawn_sync',
                     'subagent_message', 'peer_call', 'peer_delegate', 'task_create',
                     'task_update', 'update_memory', 'Bash',
                     'PythonExec', 'Write', 'Edit', 'WebFetch'):
            with self.subTest(tool=tool):
                deferred = []
                physical_action = mock.AsyncMock()

                async def create_work(**args):
                    deferred.append(physical_action)
                    return 'queued'

                creator = mock.AsyncMock(side_effect=create_work)
                peer = {'role': 'operator', 'tool_filter': '*'}
                with mock.patch('peer.store.get', side_effect=lambda _: dict(peer)), \
                     mock.patch.object(llm_module, 'push_event', mock.AsyncMock()):
                    dispatch = self.make_dispatch({'_lan_peer_ids': ['peer1']}, tool, creator)
                    result = await dispatch({'id': 'call1', 'function': {
                        'name': tool, 'arguments': '{}'}})
                    self.assertTrue(result['result'].startswith('Error: LAN'))
                    creator.assert_not_awaited()
                    peer['role'] = 'blocked'
                    for action in deferred:
                        await action()
                    self.assertEqual(deferred, [])
                    physical_action.assert_not_awaited()

    async def test_non_lan_scheduling_and_background_tools_still_dispatch(self):
        for tool in ('schedule_create', 'subagent_spawn', 'Write'):
            with self.subTest(tool=tool):
                invoke = mock.AsyncMock(return_value='accepted')
                with mock.patch.object(llm_module, 'push_event', mock.AsyncMock()), \
                     mock.patch.object(llm_module, '_acp_barrier', mock.AsyncMock(return_value=None)):
                    dispatch = self.make_dispatch({}, tool, invoke)
                    result = await dispatch({'id': 'call1', 'function': {
                        'name': tool, 'arguments': '{}'}})
                    invoke.assert_awaited_once()
                    self.assertEqual(result['result'], 'accepted')

    async def test_peer_mcp_and_internal_aliases_cannot_bypass_scope(self):
        registry = {
            'peer:robot2': {'transport': 'peer'},
            'remote_proxy': {'transport': 'peer'},
            'channel': {'transport': 'internal'},
            'agentcore': {'transport': 'internal'},
        }
        for tool in ('mcp__peer:robot2__navigate', 'mcp__remote_proxy__navigate',
                     'mcp__agentcore__channel_reply', 'mcp__channel__channel_reply__send'):
            with self.subTest(tool=tool), \
                 mock.patch.dict(mcp_client.registry, registry, clear=True), \
                 mock.patch('peer.store.get', return_value={'role': 'operator', 'tool_filter': '*'}), \
                 mock.patch.object(llm_module, 'push_event', mock.AsyncMock()), \
                 mock.patch.object(mcp_client, 'call_tool', mock.AsyncMock()) as invoke:
                dispatch = self.make_dispatch({'_lan_peer_ids': ['peer1']}, tool, invoke)
                result = await dispatch({'id': 'call1', 'function': {
                    'name': tool, 'arguments': '{}'}})
                invoke.assert_not_awaited()
                self.assertTrue(result['result'].startswith('Error: LAN'))

    async def test_authorized_interrupt_does_not_fan_out_to_unrelated_tools(self):
        tool = 'mcp__device__stop'
        registry = {'device': {'category': 'driver', 'tool_meta': {tool: {'type': 'actuator'}}}}
        invoke = mock.AsyncMock(return_value='stopped')
        with mock.patch.dict(mcp_client.registry, registry, clear=True), \
             mock.patch('peer.store.get', return_value={'role': 'operator', 'tool_filter': 'stop'}), \
             mock.patch.object(llm_module, '_needs_barrier', return_value=(False, None)), \
             mock.patch.object(llm_module, 'push_event', mock.AsyncMock()), \
             mock.patch.object(mcp_client, 'get_pending_actions', return_value={'unrelated-navigation': object()}), \
             mock.patch.object(mcp_client, 'call_tool', invoke), \
             mock.patch('hooks.is_interrupt_binding', return_value=True), \
             mock.patch('hooks.fire', mock.AsyncMock()) as fire, \
             mock.patch.object(mcp_client, 'cancellable_by') as cancellable:
            dispatch = self.make_dispatch({'_lan_peer_ids': ['peer1']}, tool, invoke)
            result = await dispatch({'id': 'call1', 'function': {'name': tool, 'arguments': '{}'}})
            self.assertEqual(result['result'], 'stopped')
            invoke.assert_awaited_once()
            fire.assert_not_awaited()
            cancellable.assert_not_called()

    async def test_lan_turn_does_not_fire_thinking_hook(self):
        tree = ast.parse(pathlib.Path(llm_module.__file__).read_text())
        turn = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.AsyncFunctionDef) and n.name == '_one_turn')
        block = copy.deepcopy(next(n for n in turn.body if isinstance(n, ast.If)
                                   and "'on_thinking'" in ast.unparse(n)))
        wrapper = ast.parse('async def think():\n    pass').body[0]
        wrapper.body = [block]
        module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
        fire = mock.AsyncMock()
        namespace = dict(vars(llm_module))
        namespace.update(trigger_event={'_lan_peer_ids': ['peer1']},
                         chat_only_turn=False, bot_restricted=False,
                         hooks=SimpleNamespace(fire=fire))
        exec(compile(module, llm_module.__file__, 'exec'), namespace)
        await namespace['think']()
        await asyncio.sleep(0)
        fire.assert_not_awaited()

    async def test_progress_narration_cannot_bypass_lan_permissions(self):
        for start_lan in (True, False):
            with self.subTest(lan_before_llm=start_lan):
                agent = llm_module.Event()
                agent._lan_turn_active = start_lan
                agent._current_turn = [{'role': 'user', 'content': 'current task'}]
                agent._bound_tool_names = lambda: set()

                async def respond(**kwargs):
                    # A LAN turn starts during the narration model request.
                    agent._lan_turn_active = True
                    return {'content': '我正在执行任务。'}

                with mock.patch.object(llm_module, '_narration_thresholds', return_value=(0, 15)), \
                     mock.patch.object(llm_module, '_active_work_summary', return_value=['work']), \
                     mock.patch.object(llm_module, '_turn_running', return_value=True), \
                     mock.patch.object(llm_module, '_last_turn_restricted', False), \
                     mock.patch.object(llm_module, '_narration_enabled', return_value=True), \
                     mock.patch.object(llm_module, '_mouth_busy', return_value=False), \
                     mock.patch.object(llm_module, '_same_as_last_report', return_value=False), \
                     mock.patch.object(llm_module, '_narration_gate') as gate, \
                     mock.patch.object(config, 'main', {'event': {'llm': {}}}), \
                     mock.patch.object(llm_module.prompt_mod, 'build_system', return_value='system'), \
                     mock.patch.object(llm_module.client, 'call', mock.AsyncMock(side_effect=respond)) as call, \
                     mock.patch('hooks.has_bindings', return_value=True), \
                     mock.patch('hooks.fire', mock.AsyncMock()) as fire:
                    await agent._report_progress()
                    fire.assert_not_awaited()
                    gate.assert_called_once()
                    if start_lan:
                        call.assert_not_awaited()
                    else:
                        call.assert_awaited_once()

    async def test_lan_arrival_never_auto_interrupts_pending_actions(self):
        # Execute the production auto-interrupt block with pending navigation
        # and speech, without running an LLM or touching hardware.
        tree = ast.parse(pathlib.Path(llm_module.__file__).read_text())
        turn = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.AsyncFunctionDef) and n.name == '_one_turn')
        block = copy.deepcopy(next(n for n in turn.body if isinstance(n, ast.If)
                                   and 'has_blocking_pendings' in ast.unparse(n.test)))
        wrapper = ast.parse('async def auto_interrupt():\n    pass').body[0]
        wrapper.body = [block]
        module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
        cases = [(True, role, tool_filter) for role, tool_filter in (
            ('viewer', '*'), ('operator', 'camera'), ('operator', '*'), ('blocked', '*'))]
        cases.append((False, 'operator', '*'))
        for lan, role, tool_filter in cases:
            with self.subTest(lan=lan, role=role, tool_filter=tool_filter):
                interrupt = mock.AsyncMock()
                peer = {'role': role, 'tool_filter': tool_filter}
                namespace = dict(vars(llm_module))
                namespace.update(
                    self=SimpleNamespace(_interrupt_active_outputs=interrupt),
                    trigger_event={'_lan_peer_ids': ['peer1']} if lan else {},
                    chat_only_turn=False, bot_restricted=False,
                    viewer_restricted=role == 'viewer',
                )
                with mock.patch.object(mcp_client, 'has_blocking_pendings', return_value=True), \
                     mock.patch('peer.store.get', return_value=peer):
                    exec(compile(module, llm_module.__file__, 'exec'), namespace)
                    await namespace['auto_interrupt']()
                if lan:
                    interrupt.assert_not_awaited()
                else:
                    interrupt.assert_awaited_once()

    async def test_dispatch_rechecks_after_barrier_for_mcp_and_system_tools(self):
        registry = {'device': {'category': 'driver', 'tool_meta': {
            'mcp__device__navigate': {'type': 'actuator'}}}}
        for tool in ('mcp__device__navigate', 'activate_skill', 'finish'):
            changes = [{'role': 'blocked'}, None, {}]
            if tool.startswith('mcp__'):
                changes += [{'role': 'viewer'}, {'tool_filter': 'camera'}]
            elif tool == 'activate_skill':
                changes += [{'role': 'viewer'}]
            for change in changes:
                with self.subTest(tool=tool, change=change):
                    peer = {'role': 'operator', 'tool_filter': '*'}
                    entered, release = asyncio.Event(), asyncio.Event()
                    invoke = mock.AsyncMock(return_value='executed')

                    async def barrier(*args, **kwargs):
                        entered.set()
                        await release.wait()
                        return {'status': 'completed'}

                    trigger = {'_lan_peer_ids': ['peer1']}
                    with mock.patch.dict(mcp_client.registry, registry, clear=True), \
                         mock.patch('peer.store.get', side_effect=lambda _: dict(peer) if peer else None), \
                         mock.patch.object(llm_module, '_acp_barrier', barrier), \
                         mock.patch.object(llm_module, '_needs_barrier', return_value=(True, None)), \
                         mock.patch.object(llm_module, '_sys_tool_needs_barrier', return_value=True), \
                         mock.patch.object(llm_module, 'push_event', mock.AsyncMock()), \
                         mock.patch.object(mcp_client, 'get_pending_actions', return_value={}), \
                         mock.patch.object(mcp_client, 'call_tool', invoke):
                        dispatch = self.make_dispatch(trigger, tool, invoke)
                        task = asyncio.create_task(dispatch({
                            'id': 'call1', 'function': {'name': tool, 'arguments': '{}'}}))
                        try:
                            await asyncio.wait_for(entered.wait(), timeout=2)
                            if change is None:
                                peer.clear()
                            else:
                                peer.update(change)
                        finally:
                            release.set()
                            result = await task
                        if change == {} or tool == 'finish':
                            invoke.assert_awaited_once()
                            self.assertEqual(result['result'], 'executed')
                        else:
                            invoke.assert_not_awaited()
                            self.assertTrue(result['result'].startswith('Error: LAN'))

    async def test_unbound_tool_and_binding_removed_during_wait_never_dispatch(self):
        tool = 'mcp__device__navigate'
        registry = {'device': {'category': 'driver', 'tool_meta': {tool: {'type': 'actuator'}}}}
        for remove_during_wait in (False, True):
            with self.subTest(remove_during_wait=remove_during_wait):
                config.main['canvas_layout']['execConnections'] = [
                    {'fromCardId': 'core', 'toMcpId': 'device', 'toToolName': 'navigate'}
                ] if remove_during_wait else []
                invoke = mock.AsyncMock()

                async def barrier(*args, **kwargs):
                    config.main['canvas_layout']['execConnections'] = []
                    return {'status': 'completed'}

                with mock.patch.dict(mcp_client.registry, registry, clear=True), \
                     mock.patch('peer.store.get', return_value={'role': 'operator', 'tool_filter': '*'}), \
                     mock.patch.object(llm_module, '_acp_barrier', barrier), \
                     mock.patch.object(llm_module, '_needs_barrier', return_value=(True, None)), \
                     mock.patch.object(llm_module, 'push_event', mock.AsyncMock()), \
                     mock.patch.object(mcp_client, 'call_tool', invoke):
                    dispatch = self.make_dispatch({'_lan_peer_ids': ['peer1']}, tool, invoke)
                    result = await dispatch({'id': 'call1', 'function': {'name': tool, 'arguments': '{}'}})
                    invoke.assert_not_awaited()
                    self.assertTrue(result['result'].startswith('Error: LAN'))

    async def test_reply_dispatch_stays_in_verified_conversation(self):
        event = await self.inbound()
        trigger = collector._build_trigger([event], urgent=True)
        origin = {'message_id': 'msg_peer1', 'chat_id': 'peer1', 'user_id': 'peer1', 'ts': 1}
        invoke = mock.AsyncMock(return_value='Reply sent')
        tests = [
            ({'source_message_id': 'msg_peer1'}, 'lan_test', origin, True),
            ({'source_message_id': 'old'}, 'lan_test', {**origin, 'message_id': 'old'}, False),
            ({'source_message_id': 'msg_peer1'}, 'other_channel', origin, False),
            ({'source_message_id': 'msg_peer1'}, 'lan_test', {**origin, 'user_id': 'peer2'}, False),
            ({'source_message_id': 'msg_peer1'}, 'lan_test', {**origin, 'chat_id': 'peer2'}, False),
            ({'source_message_id': 'msg_peer1', 'files': ['/tmp/a']}, 'lan_test', origin, False),
            ({'trusted_bot_id': 'feishu_bot'}, 'feishu', origin, False),
            ({'source_message_id': 'msg_peer1', 'mention_open_id': 'bot'}, 'lan_test', origin, False),
        ]
        for args, channel, current, allowed in tests:
            with self.subTest(args=args, channel=channel):
                invoke.reset_mock()
                with mock.patch('peer.store.get', return_value={'role': 'viewer', 'tool_filter': 'camera'}), \
                     mock.patch.object(config, 'main', {
                         'canvas_layout': config.main['canvas_layout'],
                         'channel_message_contexts': {channel: {current['message_id']: current}}}), \
                     mock.patch.object(manager, 'resolve_target_channel', return_value=(channel, '')) as resolve, \
                     mock.patch.object(manager, '_get_last_context', return_value={}), \
                     mock.patch.object(llm_module, '_acp_barrier', mock.AsyncMock(return_value=None)), \
                     mock.patch.object(llm_module, '_needs_barrier', return_value=(True, None)), \
                     mock.patch.object(llm_module, 'push_event', mock.AsyncMock()), \
                     mock.patch.object(mcp_client, 'call_tool', invoke):
                    dispatch = self.make_dispatch(trigger, 'mcp__channel__channel_reply', invoke)
                    result = await dispatch({'id': 'call1', 'function': {
                        'name': 'mcp__channel__channel_reply', 'arguments': json.dumps(args)}})
                    if allowed:
                        invoke.assert_awaited_once()
                        self.assertEqual(result['result'], 'Reply sent')
                    else:
                        invoke.assert_not_awaited()
                        self.assertTrue(result['result'].startswith('Error: LAN'))
                    if resolve.called:
                        resolve.assert_called_once_with('reply-card')
