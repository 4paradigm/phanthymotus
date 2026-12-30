"""Two robot LAN conversations, without hardware or a model."""
import asyncio
import contextlib
import importlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import config
import mcp_client
import prompt
from channel.adapter import OutboundMessage
from channel.adapters import lan
from channel.manager import ChannelManager
from event.llm import _lan_channel_tool_allowed

event_llm = importlib.import_module('event.llm')
skills = importlib.import_module('event.skills')


class LanConversationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.peer = {'peer_id': 'robot-a', 'display_name': 'Commander',
                     'role': 'operator', 'tool_filter': '*'}
        self.inbound = mock.AsyncMock()
        self.a = lan.LanAdapter('a-channel', 'lan', {}, self.inbound)
        self.b = lan.LanAdapter('b-channel', 'lan', {}, self.inbound)
        self.patches = [
            mock.patch('peer.store.get', side_effect=lambda _: dict(self.peer)),
            mock.patch('peer.store.touch'),
            mock.patch('peer.registry.registry.endpoints_for', return_value=['https://robot']),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)
        await self.a.start()
        await self.b.start()

    async def asyncTearDown(self):
        await self.a.stop()
        await self.b.stop()

    async def test_request_round_trip_uses_remote_channel_and_exact_source(self):
        remote = ChannelManager()
        remote._adapters['b-channel'] = self.b
        request_payloads = []

        async def transport(endpoints, path, payload, **kwargs):
            if payload['reply_to_message_id']:
                self.assertEqual(payload['channel_id'], 'a-channel')
                accepted, reason = await self.a.accept('robot-b', payload)
            else:
                request_payloads.append(payload)
                self.assertEqual(payload['channel_id'], 'b-channel')
                accepted, reason = await self.b.accept('robot-a', payload)
                msg = self.inbound.call_args.args[0]
                self.assertEqual(msg.lan_reply_channel_id, 'a-channel')
                self.assertEqual(msg.message_id, 'robot-a:' + payload['message_id'])
                context = {'message_id': msg.message_id, 'chat_id': 'robot-a',
                           'user_id': 'robot-a', 'expect_reply': True,
                           'sender_type': 'bot', 'chat_type': 'p2p', 'ts': 1,
                           'lan_message_id': msg.lan_message_id,
                           'lan_reply_channel_id': msg.lan_reply_channel_id}
                with mock.patch.object(config, 'main', {
                    'channel_message_contexts': {'b-channel': {msg.message_id: context}}}):
                    result = await remote.send_to_channel(
                        'b-channel', text='target found; ACP completed',
                        source_message_id=msg.message_id)
                self.assertIn('Reply sent', result)
            return {'accepted': accepted, 'reason': reason}, ''

        with mock.patch.object(lan.transport, 'post_json', side_effect=transport):
            result = await self.a.request('robot-b', 'recon', expect_reply=True,
                                          target_channel_id='b-channel', wait_timeout_s=1)
        self.assertEqual(result['status'], 'replied')
        self.assertEqual(result['text'], 'target found; ACP completed')
        self.assertEqual(result['message_id'], request_payloads[0]['message_id'])
        self.inbound.assert_awaited_once()  # response did not queue behind the waiting turn
        self.assertFalse(self.a._requests)
        self.assertFalse(self.a._waiters)

    async def test_duplicate_requests_and_cross_peer_message_ids(self):
        payload = {'message_id': 'same', 'text': 'navigate', 'expect_reply': True}
        self.assertTrue((await self.a.accept('robot-b', payload))[0])
        self.assertTrue((await self.a.accept('robot-b', payload))[0])
        self.assertEqual(self.inbound.await_count, 1)
        self.assertTrue((await self.a.accept('robot-c', payload))[0])
        self.assertEqual(self.inbound.await_count, 2)
        ids = [call.args[0].message_id for call in self.inbound.await_args_list]
        self.assertNotEqual(*ids)

    async def test_wait_timeout_cancel_and_disconnect_do_not_claim_completion(self):
        for mode in ('timeout', 'cancelled', 'disconnected'):
            with self.subTest(mode=mode):
                sent = asyncio.Event()
                cancel = asyncio.Event()

                async def transport(*args, **kwargs):
                    sent.set()
                    return {'accepted': True}, ''

                with mock.patch.object(lan.transport, 'post_json', side_effect=transport):
                    task = asyncio.create_task(self.a.request(
                        'robot-b', 'navigate', expect_reply=True,
                        wait_timeout_s=.01 if mode == 'timeout' else 1, cancel_event=cancel))
                    await asyncio.wait_for(sent.wait(), 1)
                    if mode == 'cancelled':
                        cancel.set()
                    elif mode == 'disconnected':
                        await self.a.stop()
                    result = await task
                self.assertEqual(result['status'], mode)
                self.assertFalse(self.a._waiters)
                self.assertFalse(self.a._requests)
                await self.a.start()

    async def test_cancelled_before_send_is_side_effect_free(self):
        cancel = asyncio.Event()
        cancel.set()
        with mock.patch.object(lan.transport, 'post_json') as send:
            result = await self.a.request('robot-b', 'navigate', expect_reply=True,
                                          wait_timeout_s=5, cancel_event=cancel)
        self.assertEqual(result['status'], 'cancelled')
        self.assertIn('not sent', result['warning'])
        send.assert_not_awaited()

    async def test_long_stage_wait_accepts_maximum_and_correlates_reply(self):
        async def deliver(message):
            now = asyncio.get_running_loop().time()
            self.a._requests[message.message_id] = ('robot-b', now + lan.REQUEST_TTL_S)
            accepted, reason = await self.a.accept('robot-b', {
                'message_id': 'final', 'reply_to_message_id': message.message_id,
                'text': 'TASK_ID=long-recon outcome=completed', 'expect_reply': False,
            })
            self.assertTrue(accepted, reason)

        with mock.patch.object(self.a, 'send_message', side_effect=deliver):
            result = await self.a.request(
                'robot-b', 'long recon', expect_reply=True,
                wait_timeout_s=lan.MAX_REPLY_WAIT_S)
        self.assertEqual(result['status'], 'replied')
        self.assertIn('outcome=completed', result['text'])

    async def test_unrelated_or_revoked_peer_cannot_complete_waiter(self):
        sent = asyncio.Event()
        payloads = []

        async def transport(endpoints, path, payload, **kwargs):
            payloads.append(payload)
            sent.set()
            return {'accepted': True}, ''

        with mock.patch.object(lan.transport, 'post_json', side_effect=transport):
            task = asyncio.create_task(self.a.request(
                'robot-b', 'recon', expect_reply=True, wait_timeout_s=1))
            await asyncio.wait_for(sent.wait(), 1)
            reply = {'message_id': 'result', 'reply_to_message_id': payloads[0]['message_id'],
                     'text': 'done', 'expect_reply': False}
            self.assertFalse((await self.a.accept('robot-c', reply))[0])
            self.peer['role'] = 'blocked'
            self.assertFalse((await self.a.accept('robot-b', reply))[0])
            self.assertFalse(task.done())
            self.peer['role'] = 'operator'
            self.assertTrue((await self.a.accept('robot-b', reply))[0])
            self.assertEqual((await task)['status'], 'replied')

    async def test_async_results_are_correlated_and_final_results_cannot_ping_pong(self):
        with mock.patch.object(lan.transport, 'post_json',
                               return_value=({'accepted': True}, '')):
            result = await self.a.request('robot-b', 'recon', expect_reply=True)
        reply = {'message_id': 'reply', 'reply_to_message_id': result['message_id'],
                 'text': 'found', 'expect_reply': False}
        self.assertFalse((await self.a.accept('robot-c', reply))[0])
        self.assertTrue((await self.a.accept('robot-b', reply))[0])
        msg = self.inbound.call_args.args[0]
        self.assertEqual(msg.text, 'found')
        self.assertFalse(msg.expect_reply)
        remote = ChannelManager()
        remote._adapters['a-channel'] = self.a
        context = {'message_id': msg.message_id, 'chat_id': 'robot-b', 'user_id': 'robot-b',
                   'expect_reply': False, 'sender_type': 'bot', 'chat_type': 'p2p', 'ts': 1,
                   'lan_message_id': msg.lan_message_id,
                   'lan_reply_channel_id': msg.lan_reply_channel_id}
        with mock.patch.object(config, 'main', {
            'channel_message_contexts': {'a-channel': {msg.message_id: context}}}):
            answer = await remote.send_to_channel('a-channel', text='thanks',
                                                  source_message_id=msg.message_id)
        self.assertIn('final', answer)
        self.assertFalse((await self.a.accept('robot-b', {**reply, 'expect_reply': True}))[0])
        self.assertFalse((await self.a.accept('robot-b', {**reply, 'message_id': 'late'}))[0])

    async def test_inactive_input_and_malformed_messages_are_rejected(self):
        for payload in ([], {'text': []}, {'text': 'x', 'message_id': []},
                        {'text': 'x', 'expect_reply': 'true'}):
            self.assertFalse((await lan.deliver('robot-a', payload))[0])
        self.assertFalse((await lan.deliver('robot-a', {'channel_id': 'wrong', 'text': 'x'}))[0])
        self.inbound.return_value = False
        payload = {'message_id': 'retry', 'text': 'x'}
        self.assertFalse((await self.a.accept('robot-a', payload))[0])
        self.inbound.return_value = True
        self.assertTrue((await self.a.accept('robot-a', payload))[0])

    async def test_manager_proactive_destination_wait_validation_and_dispatch(self):
        manager = ChannelManager()
        manager._adapters['a-channel'] = self.a
        with mock.patch('peer.store.list_peers', return_value=[self.peer]), \
             mock.patch.object(self.a, 'request', return_value={'status': 'replied', 'text': 'done'}) as send:
            with mock.patch.object(manager, 'resolve_target_channel', return_value=('a-channel', '')):
                result = await manager.send_reply(peer='Commander', text='recon',
                                                   expect_reply=True, wait_timeout_s=30)
            self.assertEqual(json.loads(result)['status'], 'replied')
            self.assertEqual(send.call_args.args[:2], ('robot-a', 'recon'))
            for kwargs in ({'source_message_id': 'old'}, {'trusted_bot_id': 'bot'},
                           {'files': ['/tmp/photo']}, {'wait_timeout_s': float('nan')},
                           {'wait_timeout_s': 1801}, {'wait_timeout_s': 1}):
                send.reset_mock()
                error = await manager.send_to_channel('a-channel', peer='Commander', text='x', **kwargs)
                self.assertTrue(error.startswith('Error'))
                send.assert_not_awaited()

    async def test_control_characters_preserved_in_payload_and_escaped_in_logs(self):
        raw = 'ping\x00\nline2\r\x1b[31mred\x1b[0m' + ('A' * 300)
        accepted, reason = await self.a.accept('robot-a', {'message_id': 'ctrl', 'text': raw})
        self.assertTrue(accepted, reason)
        msg = self.inbound.call_args.args[0]
        # Raw text stays intact in the payload handed to the model.
        self.assertEqual(msg.text, raw)

        class _StopAfterLog(Exception):
            pass

        agent = event_llm.Event.__new__(event_llm.Event)
        agent._desktop_tools = mock.MagicMock()
        agent._subagent_mgr = None
        buf = io.StringIO()
        trigger = {'source': 'a-channel', 'text': msg.text, '_lan_peer_ids': ['robot-a']}
        with contextlib.redirect_stdout(buf), \
             mock.patch.object(event_llm, 'push_event', side_effect=_StopAfterLog):
            with self.assertRaises(_StopAfterLog):
                await agent._one_turn(trigger)
        logged = buf.getvalue()
        self.assertIn('[decision] received event:', logged)
        self.assertIn(r'ping\x00\nline2\r\x1b[31mred\x1b[0m', logged)
        self.assertNotIn('\x00', logged)
        self.assertNotIn('\x1b', logged)
        self.assertNotIn('\r', logged)
        self.assertEqual(len(logged.splitlines()), 1)
        # Bounded even when input is all control characters.
        bounded = event_llm._safe_log_text('\x00' * 300, 200)
        self.assertLessEqual(len(bounded), 200)
        self.assertNotIn('\x00', bounded)

    async def test_manager_proactive_lan_rate_limit(self):
        manager = ChannelManager()
        manager._adapters['a-channel'] = self.a
        clock = [1000.0]
        with mock.patch('peer.store.list_peers', return_value=[self.peer]), \
             mock.patch('channel.manager.time.time', side_effect=lambda: clock[0]), \
             mock.patch.object(self.a, 'request', return_value={'status': 'accepted'}) as send:
            for _ in range(60):
                res = await manager.send_to_channel('a-channel', peer='Commander', text='ping')
                self.assertEqual(json.loads(res)['status'], 'accepted')
            self.assertEqual(send.await_count, 60)
            throttled = await manager.send_to_channel('a-channel', peer='Commander', text='ping')
            self.assertTrue(throttled.startswith('Error'))
            self.assertEqual(send.await_count, 60)
            clock[0] += 61.0
            res = await manager.send_to_channel('a-channel', peer='Commander', text='ping')
            self.assertEqual(json.loads(res)['status'], 'accepted')
            self.assertEqual(send.await_count, 61)

    async def test_revoked_peer_can_still_finish_but_cannot_reply_or_call_tools(self):
        for revoked in (None, {'role': 'blocked', 'tool_filter': '*'}):
            with self.subTest(revoked=revoked):
                self.assertTrue(event_llm._lan_peer_tool_allowed('finish', [revoked]))
                self.assertFalse(event_llm._lan_peer_tool_allowed(
                    'mcp__channel__channel_reply', [revoked]))
                self.assertFalse(event_llm._lan_peer_tool_allowed('activate_skill', [revoked]))
                self.assertFalse(event_llm._lan_peer_tool_allowed('mcp__driver__move', [revoked]))

    async def test_legacy_foreign_channel_id_falls_back_only_for_single_adapter(self):
        # Multiple adapters running: unknown channel_id is always rejected.
        self.assertFalse((await lan.deliver('robot-a', {
            'channel_id': 'legacy-sender-ch', 'text': 'hi'}))[0])
        await self.b.stop()
        # Single adapter running: legacy sender (no reply_channel_id) falls back.
        ok, reason = await lan.deliver('robot-a', {
            'channel_id': 'legacy-sender-ch', 'text': 'hi'})
        self.assertTrue(ok, reason)
        # Single adapter running: new-protocol explicit unknown target still rejected.
        ok, reason = await lan.deliver('robot-a', {
            'channel_id': 'wrong-target', 'reply_channel_id': 'sender-ch', 'text': 'hi'})
        self.assertFalse(ok)
        self.assertIn('unknown LAN channel_id', reason)

    async def test_mcp_manage_forwards_lan_wait_args_without_peer(self):
        from api import mcp_manage
        manager = ChannelManager()
        manager._adapters['a-channel'] = self.a
        with mock.patch('channel.manager.manager', manager), \
             mock.patch.object(manager, 'resolve_target_channel', return_value=('a-channel', '')):
            for extra in ({'wait_timeout_s': 120}, {'target_channel_id': 'remote-ch'}):
                with self.subTest(extra=extra):
                    req = mcp_manage.MCPCallRequest(
                        tool='channel_reply',
                        arguments={'action': 'send', 'text': 'hi', **extra},
                    )
                    res = await mcp_manage.mcp_call_tool('channel', req)
                    self.assertIn('require a LAN peer target', res['data']['result'])

    async def test_legacy_request_allows_text_reply_and_done_waiter_rejected(self):
        # Legacy pre-correlation request (no reply_channel_id, even with old default
        # expect_reply=False) allows one text reply.
        for payload in (
            {'message_id': 'leg1', 'text': 'status?'},
            {'channel_id': 'old-ch', 'message_id': 'leg2', 'text': 'status?', 'expect_reply': False},
        ):
            ok, reason = await self.a.accept('robot-a', payload)
            self.assertTrue(ok, reason)
            self.assertTrue(self.inbound.call_args.args[0].expect_reply)

        # New-protocol request with explicit expect_reply=False stays final.
        ok, reason = await self.a.accept('robot-a', {
            'message_id': 'new1', 'reply_channel_id': 'sender-ch',
            'text': 'fyi', 'expect_reply': False})
        self.assertTrue(ok, reason)
        self.assertFalse(self.inbound.call_args.args[0].expect_reply)

        # If a sync waiter future is already done, accept() rejects explicitly
        # without silently accepting, triggering a turn, or flipping a retry to duplicate.
        self.inbound.reset_mock()
        with mock.patch.object(lan.transport, 'post_json',
                               return_value=({'accepted': True}, '')):
            req = await self.a.request('robot-b', 'recon', expect_reply=True)
        done_future = asyncio.get_running_loop().create_future()
        done_future.set_result({'status': 'disconnected'})
        self.a._waiters[req['message_id']] = done_future
        reply = {'message_id': 'rep1', 'reply_to_message_id': req['message_id'],
                 'text': 'late result', 'expect_reply': False}
        ok, reason = await self.a.accept('robot-b', reply)
        self.assertFalse(ok)
        self.assertIn('waiter', reason)
        self.assertNotIn(req['message_id'], self.a._requests)
        self.inbound.assert_not_awaited()
        # Retrying the same wire message_id must remain rejected, not turn into duplicate/accepted.
        ok_retry, reason_retry = await self.a.accept('robot-b', reply)
        self.assertFalse(ok_retry)
        self.assertNotEqual(reason_retry, 'duplicate')
        self.inbound.assert_not_awaited()

    async def test_sqlite_lock_in_permission_lookup_fails_closed(self):
        import sqlite3
        trigger = {'_lan_peer_ids': ['robot-a']}
        with mock.patch('peer.store.get', side_effect=sqlite3.OperationalError('database is locked')):
            self.assertFalse(await _lan_channel_tool_allowed('mcp__device__navigate', trigger))
            self.assertFalse(await _lan_channel_tool_allowed('activate_skill', trigger))
            self.assertTrue(await _lan_channel_tool_allowed('finish', trigger))
            sys_tools, bound = await event_llm._filter_tools_for_lan(
                trigger,
                [{'schema': {'name': 'finish'}}, {'schema': {'name': 'activate_skill'}}],
                [{'name': 'mcp__device__navigate'}],
            )
            self.assertEqual([t['schema']['name'] for t in sys_tools], ['finish'])
            self.assertEqual(bound, [])

    async def test_async_request_cap_evicts_oldest_and_validates_cancel_event(self):
        with self.assertRaises(ValueError):
            await self.a.request('robot-b', 'hi', cancel_event='not-an-event')
        now = lan.time.monotonic()
        for i in range(256):
            self.a._requests[f'old-{i}'] = ('robot-slow', now + 3600)
        with mock.patch.object(lan.transport, 'post_json',
                               return_value=({'accepted': True}, '')):
            res = await self.a.request('robot-b', 'fresh', expect_reply=True)
        self.assertEqual(res['status'], 'accepted')
        self.assertNotIn('old-0', self.a._requests)
        self.assertIn(res['message_id'], self.a._requests)
        self.assertEqual(len(self.a._requests), 256)

    async def test_resolve_reply_instance_routes_proactive_lan_peer(self):
        manager = ChannelManager()
        channels = [
            {'id': 'feishu_1', 'platform': 'feishu', 'enabled': True},
            {'id': 'lan_1', 'platform': 'lan', 'enabled': True},
        ]
        cfg = {
            'channel_configs': channels,
            'tool_config:channel:channel_reply:card-feishu': {'channel_id': 'feishu_1'},
            'tool_config:channel:channel_reply:card-lan': {'channel_id': 'lan_1'},
        }
        with mock.patch.object(config, 'main', cfg):
            card, err = manager.resolve_reply_instance(['card-feishu', 'card-lan'], peer='Commander')
            self.assertEqual((card, err), ('card-lan', ''))
            card, err = manager.resolve_reply_instance(['card-feishu'], peer='Commander')
            self.assertIn('no LAN channel_reply card', err)
            card, err = manager.resolve_reply_instance(
                ['card-feishu', 'card-lan'], source_message_id='m1', peer='Commander')
            self.assertIn('cannot combine', err)


class LanSkillScopeTest(unittest.IsolatedAsyncioTestCase):
    async def test_skill_context_isolated_on_success_failure_and_cancel(self):
        installed = [{'slug': slug, 'name': slug, 'oneLiner': slug, 'active': True,
                      'instruction': slug + ' instruction'}
                     for slug in ('human', 'recon')]
        tools = skills.Tools()

        class Agent:
            @skills.isolate_lan_skills
            async def turn(self, trigger, error=None):
                self.test.assertEqual(skills.get_active_skills(), [])
                await tools.activate_skill('recon')
                self.test.assertEqual([s['slug'] for s in skills.get_active_skills()], ['recon'])
                self.test.assertIn('recon instruction', prompt._env_static({}))
                self.test.assertNotIn('human instruction', prompt._env_static({}))
                if error:
                    raise error

        agent = Agent()
        agent.test = self
        with mock.patch.object(config, 'main', {'skills': {'installed': installed}}), \
             mock.patch.object(skills, '_runtime_activated', {'human'}):
            for error in (None, RuntimeError('failed'), asyncio.CancelledError()):
                if error:
                    with self.assertRaises(type(error)):
                        await agent.turn({'_lan_peer_ids': ['robot-a']}, error)
                else:
                    await agent.turn({'_lan_peer_ids': ['robot-a']})
                self.assertEqual(skills.runtime_activated(), {'human'})
                self.assertNotIn(skills._RUNTIME_KEY, config.main)
                self.assertIn('human instruction', prompt._env_static({}))
                self.assertNotIn('recon instruction', prompt._env_static({}))

    async def test_skill_loading_never_grants_tools_or_survives_revocation(self):
        trigger = {'_lan_peer_ids': ['robot-a']}
        peer = {'role': 'operator', 'tool_filter': 'camera'}
        registry = {'driver': {'category': 'driver', 'tool_meta': {
            'mcp__driver__navigate': {'type': 'actuator'}}}}
        with mock.patch('peer.store.get', side_effect=lambda _: dict(peer)), \
             mock.patch.dict(mcp_client.registry, registry, clear=True):
            for name in ('activate_skill', 'deactivate_skill', 'skill_file'):
                self.assertTrue(await _lan_channel_tool_allowed(name, trigger))
            self.assertFalse(await _lan_channel_tool_allowed('mcp__driver__navigate', trigger))
            peer['role'] = 'viewer'
            self.assertFalse(await _lan_channel_tool_allowed('activate_skill', trigger))
            peer['role'] = 'blocked'
            self.assertFalse(await _lan_channel_tool_allowed('skill_file', trigger))
