"""Verified LAN messages retain peer authority through collection and dispatch."""
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import collector
import mcp_client
from channel.adapter import InboundMessage
from channel.manager import manager
from event.llm import _bot_channel_restricted, _lan_channel_tool_allowed


class LanAuthorizationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        manager._trusted_bot_messages.clear()
        self.addCleanup(manager._trusted_bot_messages.clear)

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
            self.assertFalse(_lan_channel_tool_allowed('Write', trigger))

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

    def test_dispatch_rechecks_role_filter_and_revocation(self):
        trigger = {'_lan_peer_ids': ['peer1']}
        registry = {'device': {'category': 'driver', 'tool_meta': {
            'mcp__device__camera': {'type': 'sensor'},
            'mcp__device__navigate': {'type': 'actuator'},
        }}}
        peer = {'role': 'operator', 'tool_filter': '*'}
        with mock.patch.dict(mcp_client.registry, registry, clear=True), \
             mock.patch('peer.store.get', side_effect=lambda _: peer):
            self.assertTrue(_lan_channel_tool_allowed('Write', trigger))
            self.assertTrue(_lan_channel_tool_allowed('mcp__device__navigate', trigger))
            peer['role'] = 'viewer'
            self.assertFalse(_lan_channel_tool_allowed('mcp__device__navigate', trigger))
            self.assertTrue(_lan_channel_tool_allowed('mcp__device__camera', trigger))
            self.assertFalse(_lan_channel_tool_allowed('Write', trigger))
            peer.update(role='operator', tool_filter='camera')
            self.assertFalse(_lan_channel_tool_allowed('mcp__device__navigate', trigger))
            self.assertFalse(_lan_channel_tool_allowed('subagent_spawn', trigger))
            self.assertTrue(_lan_channel_tool_allowed('mcp__channel__channel_reply', trigger))
            peer['role'] = 'blocked'
            self.assertFalse(_lan_channel_tool_allowed('mcp__channel__channel_reply', trigger))
        with mock.patch('peer.store.get', return_value=None):
            self.assertFalse(_lan_channel_tool_allowed('Write', trigger))

    def test_other_channel_turns_do_not_consult_peer_permissions(self):
        with mock.patch('peer.store.get') as lookup:
            for trigger in ({}, {'_lan_peer_ids': []}):
                for name in ('Write', 'mcp__device__navigate', 'mcp__channel__channel_reply'):
                    self.assertTrue(_lan_channel_tool_allowed(name, trigger))
            lookup.assert_not_called()
