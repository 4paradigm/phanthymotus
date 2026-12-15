"""test_channel_reply_barrier.py — 内部 MCP channel_reply 的资源声明与并发默认。

`mcp__channel__channel_reply` 原本没有 tool_meta（`_register_internal_mcps` 不建），
`_needs_barrier` 因此把它当全局独占（`want=None`），发飞书时会被播报(tts, mouth)和
打印(visitor_badge, frontdesk_pc)卡住；而且 `concurrent` 默认 False，同一 agent 此前
发起的 pending 也会把它挡住。等待期间来了新消息（reconsider_event）会把整轮作废，
飞书消息永远发不出去。

修法分三步：
1. `_register_internal_mcps()` 仅对声明了 `x-resource` 的内部工具构建 `tool_meta`
   （没声明的内部工具如 agentcore sensor 仍不建 meta，受限轮权限不变）；
2. `start.py` 给 `channel_reply` 声明 `x-resource: "channel"` 与
   `properties.concurrent.default = True`；
3. `take_parallel_flag(args, default=...)` + `declared_parallel_default(full_name)`，
   由主循环和 subagent 在派发 mcp__ 工具时传入该默认值。
"""
import ast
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

import config  # noqa: E402
import mcp_client  # noqa: E402
import importlib  # noqa: E402
llm_mod = importlib.import_module('event.llm')  # noqa: E402

MOUTH = frozenset({'mouth'})
FRONTDESK_PC = frozenset({'frontdesk_pc'})
CHANNEL = frozenset({'channel'})
MAIN = mcp_client.CONTEXT_MAIN


def _load_start_register_core_mcp():
    """Extract `_register_core_mcp` from src/start.py without importing the FastAPI app."""
    src_path = pathlib.Path(__file__).resolve().parents[1] / 'src' / 'start.py'
    source = src_path.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(src_path))
    fn_node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == '_register_core_mcp'
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns = {}
    exec(compile(mod, str(src_path), 'exec'), ns)
    return ns['_register_core_mcp']


def _run_register_core_mcp(initial_mcps=None) -> list[dict]:
    """Run start.py's `_register_core_mcp` against an in-memory MCP list."""
    store = list(initial_mcps or [])
    fake_mgr = types.SimpleNamespace(
        _get_mcp_list=lambda: list(store),
        _save_mcp_list=lambda items: (store.clear(), store.extend(items)),
    )
    register_fn = _load_start_register_core_mcp()
    with mock.patch.dict(sys.modules, {'api.mcp_manage': fake_mgr}):
        # Also patch attribute on already-imported `api` package if present.
        api_pkg = sys.modules.get('api')
        if api_pkg is not None:
            with mock.patch.object(api_pkg, 'mcp_manage', fake_mgr, create=True):
                register_fn(silent=True)
        else:
            register_fn(silent=True)
    return store


class _ChannelFixture(unittest.TestCase):
    def setUp(self):
        self._saved_registry = dict(mcp_client.registry)
        self._tables = (
            mcp_client._pending_actions,
            mcp_client._pending_results,
            mcp_client._pending_timeouts,
            mcp_client._pending_tools,
            mcp_client._pending_resources,
            mcp_client._pending_owner,
            mcp_client._pending_background,
        )
        self._saved_tables = [dict(d) for d in self._tables]
        for d in self._tables:
            d.clear()

        self._saved_services = config.main.get('services')
        # Seed a stale legacy channel entry (no x-resource / concurrent) to confirm
        # `_register_core_mcp` refreshes it with the new schema.
        stale_channel = {
            'id': 'channel',
            'name': 'Channel',
            'transport': 'internal',
            'tools': [
                {
                    'name': 'channel_reply',
                    'type': 'actuator',
                    'inputSchema': {'type': 'object', 'properties': {'action': {'type': 'string'}}},
                }
            ],
        }
        self._mcp_list = _run_register_core_mcp(initial_mcps=[stale_channel])
        mcp_client.registry.clear()
        with mock.patch.object(config, 'main', {'services': {'mcp': self._mcp_list}}):
            mcp_client._register_internal_mcps()

    def tearDown(self):
        mcp_client.registry.clear()
        mcp_client.registry.update(self._saved_registry)
        for d, saved in zip(self._tables, self._saved_tables):
            d.clear()
            d.update(saved)

    def _add_pending(self, aid, resource, owner=MAIN, *, tool='tts', timeout=30.0):
        ev = asyncio.Event()
        mcp_client._pending_actions[aid] = ev
        mcp_client._pending_tools[aid] = tool
        mcp_client._pending_timeouts[aid] = timeout
        mcp_client._pending_resources[aid] = resource
        mcp_client._pending_owner[aid] = owner
        return ev


class TestInternalRegistrationAndMeta(_ChannelFixture):
    def test_channel_reply_needs_barrier_returns_channel_resource(self):
        needs, want = llm_mod._needs_barrier(
            'mcp__channel__channel_reply', {'action': 'send', 'text': 'hi'}
        )
        self.assertTrue(needs)
        self.assertEqual(want, CHANNEL)

    def test_channel_reply_meta_fields(self):
        meta = mcp_client.registry['channel']['tool_meta']['mcp__channel__channel_reply']
        self.assertEqual(meta['type'], 'actuator')
        self.assertEqual(meta['action_enum'], ['send'])
        self.assertTrue(meta['has_config_schema'])
        self.assertIsNone(meta['completion'])
        self.assertEqual(meta['resource'], CHANNEL)
        self.assertIsNone(meta['read_only'])

    def test_channel_reply_concurrent_schema_preserved_by_present_to_llm(self):
        info = mcp_client.registry['channel']
        schema = info['schemas']['mcp__channel__channel_reply']
        meta = info['tool_meta']['mcp__channel__channel_reply']
        presented = mcp_client.present_to_llm(schema, meta)
        self.assertIsNotNone(presented)
        concurrent_prop = presented['parameters']['properties']['concurrent']
        self.assertIs(concurrent_prop.get('default'), True)
        self.assertIn('默认 true', concurrent_prop.get('description', ''))

    def test_internal_tools_without_x_resource_get_no_tool_meta(self):
        """agentcore 工具和 channel_request 未声明 x-resource，绝不建 tool_meta。"""
        self.assertEqual(mcp_client.registry['agentcore']['tool_meta'], {})
        self.assertNotIn(
            'mcp__channel__channel_request',
            mcp_client.registry['channel']['tool_meta'],
        )
        # 受限轮权限不受影响：agentcore 的 sensor 工具不会被误放行
        self.assertFalse(
            llm_mod._restricted_channel_tool_allowed('mcp__agentcore__remote_control')
        )
        self.assertFalse(
            llm_mod._restricted_channel_tool_allowed('mcp__agentcore__remote_camera')
        )
        # channel_reply 依然放行
        self.assertTrue(
            llm_mod._restricted_channel_tool_allowed('mcp__channel__channel_reply')
        )


class TestChannelReplyOrderingAndParallelDefault(_ChannelFixture):
    def test_declared_parallel_default_for_channel_reply(self):
        self.assertTrue(
            mcp_client.declared_parallel_default('mcp__channel__channel_reply')
        )
        self.assertFalse(
            mcp_client.declared_parallel_default('mcp__channel__channel_request')
        )
        self.assertFalse(
            mcp_client.declared_parallel_default('mcp__unknown__tool')
        )

    def test_declared_parallel_default_split_tool_and_non_true_values(self):
        mcp_client.registry['dev'] = {
            'online': True,
            'input_schemas': {
                'mcp__dev__a': {'type': 'object', 'properties': {'concurrent': {'type': 'boolean', 'default': False}}},
                'mcp__dev__b': {'type': 'object', 'properties': {'concurrent': {'type': 'boolean', 'default': 1}}},
                'mcp__dev__c': {'type': 'object', 'properties': {'concurrent': {'type': 'string', 'default': 'true'}}},
            },
            'schemas': {
                'mcp__dev__split__go': {
                    'name': 'mcp__dev__split__go',
                    'parameters': {
                        'type': 'object',
                        'properties': {'concurrent': {'type': 'boolean', 'default': True}},
                    },
                },
            },
            'tool_meta': {},
            'split_map': {'mcp__dev__split__go': {'tool': 'split', 'action': 'go'}},
        }
        self.assertFalse(mcp_client.declared_parallel_default('mcp__dev__a'))
        self.assertFalse(mcp_client.declared_parallel_default('mcp__dev__b'))
        self.assertFalse(mcp_client.declared_parallel_default('mcp__dev__c'))
        self.assertTrue(mcp_client.declared_parallel_default('mcp__dev__split__go'))

    def test_take_parallel_flag_respects_default_and_explicit_override(self):
        args1 = {'action': 'send', 'text': 'hello'}
        self.assertTrue(mcp_client.take_parallel_flag(args1, default=True))
        self.assertEqual(args1, {'action': 'send', 'text': 'hello'})

        args2 = {'action': 'send', 'text': 'hello', 'concurrent': False}
        self.assertFalse(mcp_client.take_parallel_flag(args2, default=True))
        self.assertNotIn('concurrent', args2)

        args3 = {'action': 'send'}
        self.assertFalse(mcp_client.take_parallel_flag(args3))

    def test_main_pending_tts_and_print_do_not_block_channel_reply_by_default(self):
        self._add_pending('speak-1', MOUTH, owner=MAIN, tool='tts')
        self._add_pending('print-1', FRONTDESK_PC, owner=MAIN, tool='visitor_badge')

        _, want = llm_mod._needs_barrier(
            'mcp__channel__channel_reply', {'action': 'send', 'text': 'hi'}
        )
        default_concurrent = mcp_client.declared_parallel_default(
            'mcp__channel__channel_reply'
        )
        self.assertTrue(default_concurrent)

        # 默认 concurrent=True：不等待 mouth / frontdesk_pc
        self.assertEqual(
            mcp_client.pendings_to_wait_for(
                want, owner=MAIN, concurrent=default_concurrent
            ),
            [],
        )
        # 显式 concurrent=False：保持同一 agent 顺序契约
        self.assertEqual(
            mcp_client.pendings_to_wait_for(want, owner=MAIN, concurrent=False),
            ['speak-1', 'print-1'],
        )


class TestMainLoopDispatchWithReconsider(_ChannelFixture):
    """经由 Event._one_turn / _dispatch 的主循环集成测试。"""

    def _run_turn(self, call_args: dict):
        async def scenario():
            ev = llm_mod.Event()
            ev._desktop_tools = types.SimpleNamespace(reset_python_namespace=lambda: None)
            channel_info = mcp_client.registry['channel']
            bound = [
                mcp_client.present_to_llm(
                    channel_info['schemas']['mcp__channel__channel_reply'],
                    channel_info['tool_meta']['mcp__channel__channel_reply'],
                )
            ]
            ev._get_bound_tool_schemas = lambda: list(bound)
            ev._flush_current_turn = lambda _trigger: None

            async def _noop_compress(*_a, **_kw):
                return None

            ev._maybe_compress = _noop_compress

            reconsider_event = asyncio.Event()

            llm_calls = []

            async def fake_llm_call(**kwargs):
                idx = len(llm_calls)
                llm_calls.append(kwargs)
                if idx == 0:
                    # 模拟本 turn 内已有在播的 pending tts，且进入 _dispatch 前
                    # 已有新消息把 reconsider_event 置位
                    self._add_pending('speak-1', MOUTH, owner=MAIN, tool='tts')
                    reconsider_event.set()
                    return {
                        'role': 'assistant',
                        'content': '',
                        'tool_calls': [
                            {
                                'id': 'call_ch_1',
                                'type': 'function',
                                'function': {
                                    'name': 'mcp__channel__channel_reply',
                                    'arguments': json.dumps(call_args, ensure_ascii=False),
                                },
                            }
                        ],
                    }
                return {'role': 'assistant', 'content': '', 'tool_calls': []}

            dispatched = []

            async def fake_dispatch_internal(mcp_id, tool_name, args):
                dispatched.append((mcp_id, tool_name, dict(args)))
                return 'ok: sent'

            async def fake_push_event(_evt):
                return None

            async def fake_drain_steering():
                return []

            async def fake_hooks_fire(*_a, **_kw):
                return None

            fake_ros2 = types.SimpleNamespace(publish=lambda *_a, **_kw: None)
            # self-originated trigger 避免 _one_turn 开头 auto-interrupt 清掉 pending tts
            trigger = {
                'source': 'subagent',
                'text': 'task finished, notify user on feishu',
                'ts': 1.0,
            }

            with (
                mock.patch.object(llm_mod.client, 'call', side_effect=fake_llm_call),
                mock.patch.object(mcp_client, '_dispatch_internal', side_effect=fake_dispatch_internal),
                mock.patch.object(llm_mod, 'push_event', side_effect=fake_push_event),
                mock.patch.object(llm_mod.collector, 'drain_steering', side_effect=fake_drain_steering),
                mock.patch.object(llm_mod.collector, 'note_tool_call', lambda *_a, **_kw: None),
                mock.patch.object(llm_mod.perf_log, 'commit_spans', lambda **_kw: None),
                mock.patch.object(llm_mod, '_on_task_started', lambda: None),
                mock.patch.object(llm_mod, '_on_speaking_started', lambda: None),
                mock.patch.object(llm_mod, '_start_countdown', lambda: None),
                mock.patch.object(llm_mod, '_stop_countdown', lambda: None),
                mock.patch('hooks.fire', side_effect=fake_hooks_fire),
                mock.patch.dict(sys.modules, {'ros2_bridge': fake_ros2}),
            ):
                await asyncio.wait_for(
                    ev._one_turn(trigger, reconsider_event=reconsider_event),
                    timeout=5.0,
                )

            return ev, dispatched, llm_calls, reconsider_event

        return asyncio.run(scenario())

    def test_channel_reply_dispatches_and_round_not_voided_with_pending_tts_and_reconsider(self):
        ev, dispatched, llm_calls, _ = self._run_turn(
            {'action': 'send', 'text': '您好，访客证正在打印'}
        )
        # channel_reply 成功派发到 _dispatch_internal，且 concurrent 不会透传
        self.assertEqual(len(dispatched), 1)
        mcp_id, tool_name, sent_args = dispatched[0]
        self.assertEqual((mcp_id, tool_name), ('channel', 'channel_reply'))
        self.assertEqual(sent_args.get('text'), '您好，访客证正在打印')
        self.assertNotIn('concurrent', sent_args)

        # 本轮没有被作废：turn_messages 里保留了 call_ch_1 的工具结果
        tool_msgs = [
            m for m in ev._current_turn
            if m.get('role') == 'tool' and m.get('tool_call_id') == 'call_ch_1'
        ]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn('ok: sent', tool_msgs[0]['content'])
        # pending tts 未被意外清除
        self.assertIn('speak-1', mcp_client._pending_actions)
        self.assertFalse(mcp_client._pending_actions['speak-1'].is_set())
        self.assertEqual(len(llm_calls), 2)

    def test_channel_reply_with_explicit_concurrent_false_waits_and_voids_on_reconsider(self):
        """对照：显式 concurrent=False 时仍等待 pending tts，reconsider 置位则作废本轮不派发。"""
        ev, dispatched, _, reconsider_event = self._run_turn(
            {'action': 'send', 'text': '播完再发', 'concurrent': False}
        )
        self.assertEqual(dispatched, [])
        tool_msgs = [
            m for m in ev._current_turn
            if m.get('role') == 'tool' and m.get('tool_call_id') == 'call_ch_1'
        ]
        self.assertEqual(tool_msgs, [])
        self.assertFalse(reconsider_event.is_set())
        self.assertIn('speak-1', mcp_client._pending_actions)
        self.assertFalse(mcp_client._pending_actions['speak-1'].is_set())


if __name__ == '__main__':
    unittest.main()
