"""Channel turns get one retry when the model writes text without a tool call."""

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import collector  # noqa: E402
import config  # noqa: E402
import hooks  # noqa: E402
import mcp_client  # noqa: E402
from event.llm import _channel_tool_retry_message, _missed_channel_reply_warning  # noqa: E402

_llm_mod = sys.modules['event.llm']


class ChannelReplyRetryTest(unittest.TestCase):
    def setUp(self):
        self.trigger = {
            'payload': {
                'sources': ['dds:/channel/request/wlcb_23'],
                'channel_ids': ['wlcb_23'],
            },
        }

    def test_retries_only_first_channel_round_with_text(self):
        retry = _channel_tool_retry_message(self.trigger, 0, '在的')

        self.assertIn('channel_reply', retry)
        self.assertIn('wlcb_23', retry)
        self.assertEqual(
            _channel_tool_retry_message(self.trigger, 0, '在的', retry_consumed=True),
            '',
        )
        self.assertEqual(_channel_tool_retry_message(self.trigger, 1, '在的'), '')
        self.assertEqual(_channel_tool_retry_message(self.trigger, 0, '  '), '')
        self.assertEqual(_channel_tool_retry_message({'payload': {'sources': []}}, 0, '在的'), '')

    def test_retry_consumption_survives_round_counter_reset(self):
        consumed = False
        retries = 0

        for round_idx in (0, 0, 0):  # max_rounds=1 resets the local counter each loop
            correction = _channel_tool_retry_message(
                self.trigger, round_idx, '在的', retry_consumed=consumed,
            )
            if correction:
                retries += 1
                consumed = True

        self.assertEqual(retries, 1)

    def test_retry_uses_original_non_ascii_channel_id(self):
        trigger = collector._build_trigger([{
            'source': 'dds:/channel/request/G1_0123456789',
            'text': json.dumps({
                'channel_id': '上海 G1',
                'sender_type': 'user',
            }, ensure_ascii=False),
            'ts': 1,
        }], urgent=True)

        retry = _channel_tool_retry_message(trigger, 0, '在的')

        self.assertEqual(trigger['payload']['channel_ids'], ['上海 G1'])
        self.assertIn('上海 G1', retry)
        self.assertNotIn('G1_0123456789', retry)


class MissedChannelReplyWarningTest(unittest.TestCase):
    def test_warns_when_one_of_two_messages_in_a_batch_is_unanswered(self):
        trigger = {'_channel_message_ids': ['om_a', 'om_b']}

        warning = _missed_channel_reply_warning(trigger, {'om_a'})

        self.assertIn('om_b', warning)
        self.assertNotIn('om_a', warning)

    def test_no_warning_when_every_message_got_a_reply(self):
        trigger = {'_channel_message_ids': ['om_a', 'om_b']}
        self.assertEqual(_missed_channel_reply_warning(trigger, {'om_a', 'om_b'}), '')

    def test_no_warning_without_channel_message_ids(self):
        self.assertEqual(_missed_channel_reply_warning({}, set()), '')
        self.assertEqual(
            _missed_channel_reply_warning({'_channel_message_ids': []}, set()), '')

    def test_build_trigger_exposes_all_channel_message_ids_human_and_bot(self):
        trigger = collector._build_trigger([
            {
                'source': 'dds:/channel/request/feishu_test',
                'text': json.dumps({'sender_type': 'user', 'message_id': 'om_human'}),
                'ts': 1,
            },
        ], urgent=True)

        self.assertEqual(trigger['_channel_message_ids'], ['om_human'])


class ChannelReplyBindingTest(unittest.TestCase):
    def test_all_reply_cards_share_one_model_tool_schema(self):
        name = 'mcp__channel__channel_reply'
        cards = ['fanshi-reply', 'feishu-reply']
        layout = {
            'cards': [{'id': 'core', 'mcpId': 'agentcore'}],
            'execConnections': [
                {'fromCardId': 'core', 'toMcpId': 'channel',
                 'toToolName': 'channel_reply', 'toCardId': card}
                for card in cards
            ],
        }
        schema = {'name': name}
        registry = {'channel': {'online': True, 'schemas': {name: schema}}}
        event = _llm_mod.Event()
        with mock.patch.object(config, 'main', {'canvas_layout': layout}), \
             mock.patch.dict(mcp_client.registry, registry, clear=True), \
             mock.patch.object(mcp_client, 'present_to_llm', return_value=schema):
            self.assertEqual(event._get_bound_tool_schemas(), [schema])
        self.assertEqual(event._bound_reply_instances, cards)
        self.assertNotIn(name, event._bound_instance_ids)


class ChannelReplyToolCallErrorAccountingTest(unittest.TestCase):
    """Non-'Error'-prefixed `ToolCallError` (e.g. schema validation `参数校验失败: ...`)
    must not count as a delivered `channel_reply`."""

    def test_schema_validation_failure_does_not_mark_channel_replied(self):
        orig_registry = dict(mcp_client.registry)
        orig_pending = mcp_client._pending_actions
        orig_layout = config.main.get('canvas_layout')

        schema = {
            'type': 'object',
            'properties': {
                'action': {'type': 'string', 'enum': ['send']},
                'text': {'type': 'string'},
                'source_message_id': {'type': 'string'},
            },
            'required': ['action', 'text'],
        }
        mcp_client.registry.clear()
        mcp_client.registry['channel'] = {
            'online': True,
            'transport': 'internal',
            'tools': ['channel_reply'],
            'split_map': {},
            'tool_meta': {},
            'schemas': {
                'mcp__channel__channel_reply': {
                    'name': 'mcp__channel__channel_reply',
                    'description': 'Send reply',
                    'parameters': schema,
                },
            },
            'input_schemas': {'mcp__channel__channel_reply': schema},
            'tool_groups': {},
        }
        config.main['canvas_layout'] = {
            'cards': [
                {'id': 'core-1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
                {'id': 'card-reply-1', 'mcpId': 'channel', 'toolName': 'channel_reply'},
            ],
            'execConnections': [{
                'fromCardId': 'core-1',
                'toCardId': 'card-reply-1',
                'toMcpId': 'channel',
                'toToolName': 'channel_reply',
            }],
        }
        mcp_client._pending_actions = {}

        try:
            pushed = []
            llm_calls = []
            seen_replied_ids = []

            async def fake_push(ev):
                pushed.append(ev)

            async def fake_llm_call(**kw):
                llm_calls.append(kw)
                if len(llm_calls) == 1:
                    # Missing required `text` -> triggers in-process ToolCallError("参数校验失败: ...")
                    return {
                        'role': 'assistant',
                        'content': '我先回一下用户。',
                        'tool_calls': [
                            {
                                'id': 'call_bad_reply',
                                'type': 'function',
                                'function': {
                                    'name': 'mcp__channel__channel_reply',
                                    'arguments': json.dumps({
                                        'action': 'send',
                                        'source_message_id': 'om_u1_999',
                                    }),
                                },
                            },
                            {
                                'id': 'call_finish',
                                'type': 'function',
                                'function': {'name': 'finish', 'arguments': '{}'},
                            },
                        ],
                    }
                # Second round triggered by _no_output_guard because round 1 did NOT deliver!
                return {'role': 'assistant', 'content': '已记录失败', 'tool_calls': []}

            orig_missed_warn = _llm_mod._missed_channel_reply_warning

            def spy_missed_warn(trigger_event, replied_ids):
                seen_replied_ids.append(set(replied_ids))
                return orig_missed_warn(trigger_event, replied_ids)

            async def fake_finish():
                return 'Done'

            ev = _llm_mod.Event()
            ev._desktop_tools = types.SimpleNamespace(reset_python_namespace=lambda: None)
            ev._sys_tools = _llm_mod._build_system_tools([('finish', fake_finish)])

            trigger = {
                'source': 'collector',
                'text': '<event channel="channel:feishu" message_id="om_u1_999">你好</event>',
                'ts': 1000.0,
                '_channel_message_ids': ['om_u1_999'],
                'payload': {
                    'sources': ['dds:/channel/request/feishu_1'],
                    'channel_ids': ['feishu_1'],
                },
            }

            # 1) Non-'Error'-prefixed ToolCallError (the exact gap flagged in review:
            #    previously `not result.startswith('Error')` falsely set _channel_replied=True)
            with mock.patch.object(_llm_mod, 'push_event', side_effect=fake_push), \
                 mock.patch.object(_llm_mod.client, 'llm', side_effect=fake_llm_call), \
                 mock.patch.object(_llm_mod.prompt_mod, 'build_system',
                                   return_value={'role': 'system', 'content': 'sys'}), \
                 mock.patch.object(
                     _llm_mod.prompt_mod, 'build',
                     side_effect=lambda system_msg, message_list, trigger_event: [
                         system_msg, *message_list, {'role': 'user', 'content': trigger_event['text']},
                     ],
                 ), \
                 mock.patch.object(_llm_mod.perf_log, 'commit_spans', return_value=None), \
                 mock.patch.object(_llm_mod, '_missed_channel_reply_warning', side_effect=spy_missed_warn), \
                 mock.patch.object(_llm_mod, '_narration_enabled', return_value=True), \
                 mock.patch.object(hooks, 'has_bindings', side_effect=lambda hid: hid == 'on_notify'), \
                 mock.patch.object(hooks, 'fire', new=mock.AsyncMock(return_value=[])), \
                 mock.patch.object(_llm_mod, '_on_task_started', return_value=None), \
                 mock.patch.object(_llm_mod, '_on_speaking_started', return_value=None), \
                 mock.patch.object(_llm_mod, '_start_countdown', return_value=None), \
                 mock.patch.object(ev, '_flush_current_turn', return_value=None), \
                 mock.patch.object(ev, '_maybe_compress', new=mock.AsyncMock()), \
                 mock.patch.object(
                     mcp_client, '_dispatch_internal',
                     new=mock.AsyncMock(return_value=mcp_client.ToolCallError(
                         "参数校验失败: 'text' is a required property")),
                 ), \
                 mock.patch.dict(sys.modules, {'ros2_bridge': types.SimpleNamespace(publish=lambda *a, **k: None)}):
                asyncio.run(ev._one_turn(trigger))

            # Round 1 failed validation -> _channel_replied must remain False, so
            # _no_output_guard forced a retry round instead of ending silently.
            self.assertEqual(len(llm_calls), 2)
            # source_message_id must NOT be marked replied; missed-reply warning fires.
            self.assertEqual(seen_replied_ids, [set()])
            self.assertTrue(any(
                e.get('type') == 'error' and 'om_u1_999' in (e.get('payload') or {}).get('message', '')
                for e in pushed
            ))
            # Activity state matches delivery accounting: no agent_reply, failed mcp_result flagged.
            self.assertFalse(any(e.get('type') == 'agent_reply' for e in pushed))
            mcp_results = [e for e in pushed if e.get('type') == 'mcp_result']
            self.assertEqual(len(mcp_results), 2)
            self.assertTrue(mcp_results[0]['payload'].get('is_error'))
            self.assertIn('参数校验失败', mcp_results[0]['payload'].get('result', ''))

            # 2) Unmocked real `_dispatch_internal` empty-reply failure also suppresses accounting & REPLY
            pushed_real, calls_real, replied_real = [], [], []

            async def fake_push_real(ev_item):
                pushed_real.append(ev_item)

            async def fake_llm_real(**kw):
                calls_real.append(kw)
                if len(calls_real) == 1:
                    return {
                        'role': 'assistant',
                        'content': '尝试回复',
                        'tool_calls': [{
                            'id': 'call_empty_reply',
                            'type': 'function',
                            'function': {
                                'name': 'mcp__channel__channel_reply',
                                'arguments': json.dumps({
                                    'action': 'send',
                                    'source_message_id': 'om_u1_999',
                                }),
                            },
                        }],
                    }
                return {'role': 'assistant', 'content': '仍然失败', 'tool_calls': []}

            def spy_warn_real(trigger_event, replied_ids):
                replied_real.append(set(replied_ids))
                return orig_missed_warn(trigger_event, replied_ids)

            with mock.patch.object(_llm_mod, 'push_event', side_effect=fake_push_real), \
                 mock.patch.object(_llm_mod.client, 'llm', side_effect=fake_llm_real), \
                 mock.patch.object(_llm_mod.prompt_mod, 'build_system',
                                   return_value={'role': 'system', 'content': 'sys'}), \
                 mock.patch.object(
                     _llm_mod.prompt_mod, 'build',
                     side_effect=lambda system_msg, message_list, trigger_event: [
                         system_msg, *message_list, {'role': 'user', 'content': trigger_event['text']},
                     ],
                 ), \
                 mock.patch.object(_llm_mod.perf_log, 'commit_spans', return_value=None), \
                 mock.patch.object(_llm_mod, '_missed_channel_reply_warning', side_effect=spy_warn_real), \
                 mock.patch.object(_llm_mod, '_narration_enabled', return_value=True), \
                 mock.patch.object(hooks, 'has_bindings', side_effect=lambda hid: hid == 'on_notify'), \
                 mock.patch.object(hooks, 'fire', new=mock.AsyncMock(return_value=[])), \
                 mock.patch.object(_llm_mod, '_on_task_started', return_value=None), \
                 mock.patch.object(_llm_mod, '_on_speaking_started', return_value=None), \
                 mock.patch.object(_llm_mod, '_start_countdown', return_value=None), \
                 mock.patch.object(ev, '_flush_current_turn', return_value=None), \
                 mock.patch.object(ev, '_maybe_compress', new=mock.AsyncMock()), \
                 mock.patch.dict(sys.modules, {'ros2_bridge': types.SimpleNamespace(publish=lambda *a, **k: None)}):
                asyncio.run(ev._one_turn(trigger))

            self.assertEqual(replied_real, [set()])
            self.assertFalse(any(e.get('type') == 'agent_reply' for e in pushed_real))
            real_results = [e for e in pushed_real if e.get('type') == 'mcp_result']
            self.assertEqual(len(real_results), 1)
            self.assertTrue(real_results[0]['payload'].get('is_error'))
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(orig_registry)
            mcp_client._pending_actions = orig_pending
            config.main['canvas_layout'] = orig_layout if orig_layout is not None else {}


if __name__ == '__main__':
    unittest.main()
