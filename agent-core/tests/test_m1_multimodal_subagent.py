"""
test_m1_multimodal_subagent.py — Milestone 1 回归与能力验证测试。

覆盖范围：
1. 多模态 `image_url` 标准对象格式（mcp_client / desktop._read_image）
2. Chat Completions 发送前工具图像提升适配（_normalize_messages_for_chat），
   包括并发工具块、裸字符串兼容、后续 user 消息合并、不破坏原消息
3. Subagent 5 大缺陷修复：
   - context_seed 第 2 轮起仍保留
   - subagent_message (inbox) 持久化跨轮保留
   - 原生支持 MCP / Read 多模态图片 + base64 不误触发文本压缩 + max_images 首图+近图预算
   - MCP 发现走 present_to_llm() 与画布 canvas_binding + instance_id 注入
   - ACP barrier 取消/超时阻断下发（MCP 与系统工具两条分支）
   - 独立 DesktopTools 实例隔离 _python_namespace
4. Harness 调用期参数：allow_mcp / instructions / max_images + 放行 MCP 时的安全提示切换
5. 主循环与日志修复：_shrink_turn_for_overflow、_estimate_chars、LLMLogger 按 request_id 并发隔离
"""
import asyncio
import base64
import importlib
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test_m1.db'))

import config  # noqa: E402
import mcp_client  # noqa: E402
from client.llm import _normalize_messages_for_chat  # noqa: E402
from event.desktop import DesktopTools, _read_image  # noqa: E402
from llm_logger import LLMLogger  # noqa: E402
from subagent.agent import Subagent  # noqa: E402
from subagent.context import (  # noqa: E402
    SubagentContext,
    _extract_text,
    apply_image_budget,
)
from subagent.protocol import SubagentSpec  # noqa: E402
from subagent.tools import SubagentTools  # noqa: E402

_ev_llm = importlib.import_module('event.llm')


def _img_part(tag: str = 'AAAA') -> dict:
    return {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{tag}'}}


class TestMultimodalProtocol(unittest.TestCase):
    def test_read_image_returns_standard_image_url_object(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'sample.jpg'
            # Minimal valid-enough bytes (< 1.5MB so no ffmpeg invoked)
            p.write_bytes(b'\xff\xd8\xff\xe0TESTJPEG\xff\xd9')
            parts = asyncio.run(_read_image(p))
            self.assertIsInstance(parts, list)
            img = next(x for x in parts if x.get('type') == 'image_url')
            self.assertIsInstance(img['image_url'], dict)
            self.assertTrue(img['image_url']['url'].startswith('data:image/jpeg;base64,'))

    def test_mcp_call_tool_returns_standard_image_url_object(self):
        saved_reg = dict(mcp_client.registry)
        saved_ev = dict(config.main.get('event', {}))
        try:
            ev = dict(saved_ev)
            ev['llm'] = {**ev.get('llm', {}), 'vision_input': True}
            config.main['event'] = ev

            mcp_client.registry['cam'] = {
                'online': True,
                'url': 'http://127.0.0.1:19999/mcp',
                'tools': ['snap'],
                'tool_meta': {'mcp__cam__snap': {'type': 'sensor'}},
                'schemas': {'mcp__cam__snap': {'name': 'mcp__cam__snap'}},
                'split_map': {},
            }

            async def _fake_jrpc(session, url, method, params):
                return {
                    'content': [
                        {'type': 'text', 'text': '{"camera": "head"}'},
                        {'type': 'image', 'mimeType': 'image/jpeg', 'data': 'QUFB'},
                    ]
                }

            with mock.patch.object(mcp_client, '_jrpc', side_effect=_fake_jrpc):
                res = asyncio.run(mcp_client.call_tool('mcp__cam__snap', {}))

            self.assertIsInstance(res, list)
            self.assertEqual(res[0], {'type': 'text', 'text': '{"camera": "head"}'})
            self.assertEqual(res[1], {
                'type': 'image_url',
                'image_url': {'url': 'data:image/jpeg;base64,QUFB', 'detail': 'high'},
                '_label': 'head RGB',
            })
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)
            config.main['event'] = saved_ev

    def test_normalize_messages_hoists_parallel_tool_images_after_block(self):
        original = [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': 'look'},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [
                    {'id': 'c1', 'type': 'function', 'function': {'name': 'cam1', 'arguments': '{}'}},
                    {'id': 'c2', 'type': 'function', 'function': {'name': 'cam2', 'arguments': '{}'}},
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'c1',
                'content': [
                    {'type': 'text', 'text': 'head ok'},
                    {'type': 'image_url', 'image_url': 'data:image/jpeg;base64,LEGACY1'},
                ],
            },
            {
                'role': 'tool',
                'tool_call_id': 'c2',
                'content': [
                    {'type': 'text', 'text': 'wrist ok'},
                    _img_part('NEW2'),
                ],
            },
        ]
        wire = _normalize_messages_for_chat(original)
        # 绝不修改调用方入参
        self.assertIsInstance(original[3]['content'], list)
        # 两条 tool 消息紧跟 assistant，且均为纯字符串
        self.assertEqual([m['role'] for m in wire], ['system', 'user', 'assistant', 'tool', 'tool', 'user'])
        self.assertIsInstance(wire[3]['content'], str)
        self.assertIn('head ok', wire[3]['content'])
        self.assertIsInstance(wire[4]['content'], str)
        self.assertIn('wrist ok', wire[4]['content'])
        # 提升后的 user 消息包含两张标准 dict 形状的 image_url
        hoisted = wire[5]['content']
        imgs = [p for p in hoisted if p.get('type') == 'image_url']
        self.assertEqual(len(imgs), 2)
        self.assertEqual(imgs[0]['image_url'], {'url': 'data:image/jpeg;base64,LEGACY1', 'detail': 'high'})
        self.assertEqual(imgs[1]['image_url'], {'url': 'data:image/jpeg;base64,NEW2', 'detail': 'high'})

    def test_normalize_messages_merges_with_following_user_message(self):
        msgs = [
            {'role': 'assistant', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'snap', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': [_img_part('IMG1')]},
            {'role': 'user', 'content': '[来自主代理] 改抓右边那个'},
        ]
        wire = _normalize_messages_for_chat(msgs)
        # 不产生连续两条 user 消息
        self.assertEqual([m['role'] for m in wire], ['assistant', 'tool', 'user'])
        user_parts = wire[2]['content']
        self.assertTrue(any(p.get('type') == 'image_url' for p in user_parts))
        self.assertTrue(any('改抓右边那个' in p.get('text', '') for p in user_parts if p.get('type') == 'text'))

    def test_normalize_messages_labels_historical_vs_current_multiview_images(self):
        msgs = [
            {'role': 'assistant', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'eef', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': [
                {'type': 'text', 'text': '{"status":"completed"}'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,H1', 'detail': 'high'}, '_label': 'head RGB'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,W1', 'detail': 'high'}, '_label': 'left_wrist RGB'},
            ]},
            {'role': 'assistant', 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'eef', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'c2', 'content': [
                {'type': 'text', 'text': '{"status":"completed"}'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,H2', 'detail': 'high'}, '_label': 'head RGB'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,W2', 'detail': 'high'}, '_label': 'left_wrist RGB'},
            ]},
        ]
        wire = _normalize_messages_for_chat(msgs)
        # 所有历史与当前图像按顺序相邻汇聚到末尾单条 user 视觉时间线，
        # 既不打断 assistant→tool 链，又支持模型紧邻对比相邻帧；_label 绝不泄漏到 wire
        self.assertEqual([m['role'] for m in wire], ['assistant', 'tool', 'assistant', 'tool', 'user'])
        timeline = wire[4]['content']
        self.assertEqual(timeline[0], {'type': 'text', 'text': 'HISTORICAL observation 1: head RGB'})
        self.assertEqual(timeline[2], {'type': 'text', 'text': 'HISTORICAL observation 1: left_wrist RGB'})
        self.assertEqual(timeline[4], {'type': 'text', 'text': 'CURRENT observation 2: head RGB'})
        self.assertEqual(timeline[6], {'type': 'text', 'text': 'CURRENT observation 2: left_wrist RGB'})
        for part in timeline:
            if part.get('type') == 'image_url':
                self.assertNotIn('_label', part)
                self.assertEqual(part['image_url']['detail'], 'high')

    def test_mcp_call_tool_attaches_multiview_labels_from_images_metadata(self):
        saved_reg = dict(mcp_client.registry)
        saved_ev = dict(config.main.get('event', {}))
        try:
            ev = dict(saved_ev)
            ev['llm'] = {**ev.get('llm', {}), 'vision_input': True}
            config.main['event'] = ev
            mcp_client.registry['tron2'] = {
                'online': True,
                'url': 'http://127.0.0.1:19999/mcp',
                'tools': ['eef'],
                'tool_meta': {'mcp__tron2__eef__move_by': {'type': 'actuator'}},
                'schemas': {'mcp__tron2__eef__move_by': {'name': 'mcp__tron2__eef__move_by'}},
                'split_map': {},
            }

            async def _fake_jrpc(session, url, method, params):
                return {
                    'content': [
                        {'type': 'text', 'text': json.dumps({
                            'status': 'completed',
                            'images': [
                                {'camera': 'head', 'bbox': None},
                                {'camera': 'left_wrist', 'bbox': [0.1, 0.2, 0.5, 0.6]},
                            ],
                        })},
                        {'type': 'image', 'mimeType': 'image/jpeg', 'data': 'AAA'},
                        {'type': 'image', 'mimeType': 'image/jpeg', 'data': 'BBB'},
                    ]
                }

            with mock.patch.object(mcp_client, '_jrpc', side_effect=_fake_jrpc):
                res = asyncio.run(mcp_client.call_tool('mcp__tron2__eef__move_by', {}))
            self.assertEqual(res[1]['_label'], 'head RGB')
            self.assertEqual(res[2]['_label'], 'left_wrist RGB crop=[0.1, 0.2, 0.5, 0.6]')
            self.assertEqual(res[1]['image_url']['detail'], 'high')
            self.assertEqual(res[2]['image_url']['detail'], 'high')
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)
            config.main['event'] = saved_ev


class TestSubagentContextAndBudget(unittest.TestCase):
    def test_context_seed_persists_after_first_turn(self):
        spec = SubagentSpec(goal='移动积木', context_seed='重要背景：目标在左侧')
        ctx = SubagentContext(spec)
        ctx.add_turn([{'role': 'assistant', 'content': '第 1 轮'}])
        ctx.add_turn([{'role': 'assistant', 'content': '第 2 轮'}])
        msgs = ctx.build_messages()
        user_texts = [m['content'] for m in msgs if m['role'] == 'user']
        self.assertTrue(any('目标在左侧' in t for t in user_texts))

    def test_base64_images_do_not_trigger_text_compression(self):
        spec = SubagentSpec(goal='看图操作', max_images=8)
        ctx = SubagentContext(spec, compress_threshold=1000)
        huge_b64 = 'A' * 200_000
        ctx.add_turn([
            {'role': 'assistant', 'content': '观察'},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': [
                {'type': 'text', 'text': '{"pos": [0.4, 0.1, 0.2]}'},
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{huge_b64}'}},
            ]},
        ])
        self.assertFalse(ctx.needs_compression())
        extracted = _extract_text(ctx.turns[0][1]['content'])
        self.assertIn('0.4', extracted)
        self.assertNotIn('AAAA', extracted)

    def test_image_budget_keeps_initial_and_recent_and_preserves_text(self):
        msgs = [{'role': 'system', 'content': 'sys'}]
        for step in range(6):
            msgs.append({
                'role': 'tool',
                'tool_call_id': f'c{step}',
                'content': [
                    {'type': 'text', 'text': f'step={step} tcp=[0.{step}, 0, 0]'},
                    _img_part(f'HEAD_{step}'),
                    _img_part(f'WRIST_{step}'),
                ],
            })
        # 6 步共 12 张图，预算设为 6 → 应保留 step 0 (2张) + step 4 (2张) + step 5 (2张)
        budgeted = apply_image_budget(msgs, max_images=6)
        kept_steps = []
        for step in range(6):
            m = budgeted[step + 1]
            c = m['content']
            has_img = isinstance(c, list) and any(p.get('type') == 'image_url' for p in c)
            if has_img:
                kept_steps.append(step)
            # 无论图片是否折叠，数值文本必须 100% 保留
            self.assertIn(f'step={step} tcp=[0.{step}, 0, 0]', _extract_text(c))
        self.assertEqual(kept_steps, [0, 4, 5])

    def test_safety_prompt_switches_when_allow_mcp_enabled(self):
        restricted = SubagentContext(SubagentSpec(goal='调研', allow_mcp=False)).system_prompt
        authorized = SubagentContext(SubagentSpec(goal='抓取', allow_mcp=True, system_prompt_extra='保持轻柔')).system_prompt
        self.assertIn('请求主代理确认', restricted)
        self.assertNotIn('请求主代理确认', authorized)
        self.assertIn('主代理已授权你直接调用分配给你的 MCP 工具', authorized)
        self.assertIn('保持轻柔', authorized)


class TestSubagentHarnessAndFixes(unittest.TestCase):
    def test_subagent_spawn_exposes_allow_mcp_instructions_max_images(self):
        captured = {}

        class _FakeMgr:
            async def spawn(self, spec):
                captured['spec'] = spec
                return 'sa01'

        tools = SubagentTools(_FakeMgr())
        out = asyncio.run(tools.subagent_spawn(
            goal='执行桌面抓取',
            allow_mcp=True,
            instructions='每步不超过 3cm',
            max_images=6,
        ))
        self.assertIn('sa01', out)
        spec = captured['spec']
        self.assertTrue(spec.allow_mcp)
        self.assertIsNone(spec.tool_deny)
        self.assertEqual(spec.system_prompt_extra, '每步不超过 3cm')
        self.assertEqual(spec.max_images, 6)

    def test_subagent_spawn_defaults_still_deny_mcp(self):
        captured = {}

        class _FakeMgr:
            async def spawn(self, spec):
                captured['spec'] = spec
                return 'sa02'

        tools = SubagentTools(_FakeMgr())
        asyncio.run(tools.subagent_spawn(goal='查资料'))
        spec = captured['spec']
        self.assertFalse(spec.allow_mcp)
        self.assertEqual(spec.tool_deny, ['mcp__*'])

    def test_inbox_messages_persist_across_rounds(self):
        agent = Subagent(SubagentSpec(goal='长程任务', max_rounds=4), agent_id='inbx01')
        seen_messages = []

        async def _fake_call(message_list, tool_list, **kwargs):
            seen_messages.append(list(message_list))
            r = len(seen_messages)
            if r == 1:
                agent.send_message('改成抓蓝色胶带')
                return {
                    'role': 'assistant',
                    'content': '',
                    'tool_calls': [{'id': 't1', 'type': 'function',
                                    'function': {'name': 'subagent_report', 'arguments': '{"progress": "step1"}'}}],
                }
            if r == 2:
                return {
                    'role': 'assistant',
                    'content': '',
                    'tool_calls': [{'id': 't2', 'type': 'function',
                                    'function': {'name': 'subagent_report', 'arguments': '{"progress": "step2"}'}}],
                }
            return {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 't3', 'type': 'function',
                                'function': {'name': 'subagent_finish', 'arguments': '{"output": "done"}'}}],
            }

        import types
        fake_client = types.ModuleType('client')
        fake_client.call = _fake_call
        with mock.patch.dict(sys.modules, {'client': fake_client}):
            result = asyncio.run(agent.run())

        self.assertEqual(result.status, 'completed')
        self.assertEqual(len(seen_messages), 3)
        # 第 2 轮收到 steering，第 3 轮历史里仍然保留它（修复前第 3 轮会忘光）
        self.assertTrue(any('改成抓蓝色胶带' in str(m.get('content', '')) for m in seen_messages[1]))
        self.assertTrue(any('改成抓蓝色胶带' in str(m.get('content', '')) for m in seen_messages[2]))

    def test_subagent_mcp_uses_canvas_binding_and_present_to_llm(self):
        saved_reg = dict(mcp_client.registry)
        saved_layout = config.main.get('canvas_layout')
        try:
            mcp_client.registry.clear()
            mcp_client.registry['actucore'] = {
                'online': True,
                'tool_meta': {
                    'mcp__actucore__eef__move_by': {'type': 'processor'},
                    'mcp__actucore__eef__start': {'type': 'processor'},
                    'mcp__actucore__unbound__run': {'type': 'actuator'},
                },
                'split_map': {
                    'mcp__actucore__eef__move_by': {'tool': 'eef', 'action': 'move_by'},
                    'mcp__actucore__eef__start': {'tool': 'eef', 'action': 'start'},
                },
                'schemas': {
                    'mcp__actucore__eef__move_by': {
                        'name': 'mcp__actucore__eef__move_by',
                        'parameters': {'type': 'object', 'properties': {'dx': {'type': 'number'}}},
                    },
                    'mcp__actucore__eef__start': {
                        'name': 'mcp__actucore__eef__start',
                        'parameters': {'type': 'object', 'properties': {}},
                    },
                    'mcp__actucore__unbound__run': {
                        'name': 'mcp__actucore__unbound__run',
                        'parameters': {'type': 'object', 'properties': {}},
                    },
                },
            }
            config.main['canvas_layout'] = {
                'cards': [
                    {'id': 'core-1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
                    {'id': 'card-eef-1', 'mcpId': 'actucore', 'toolName': 'eef'},
                ],
                'execConnections': [
                    {'fromCardId': 'core-1', 'toCardId': 'card-eef-1', 'toMcpId': 'actucore', 'toToolName': 'eef'},
                ],
            }
            agent = Subagent(SubagentSpec(goal='移动末端', allow_mcp=True), agent_id='bind01')
            schemas = agent._get_all_mcp_schemas()
            names = {s['name'] for s in schemas}
            self.assertEqual(names, {'mcp__actucore__eef__move_by'})
            # present_to_llm 注入了 concurrent 参数且记录了 instance_id
            self.assertIn('concurrent', schemas[0]['parameters']['properties'])
            self.assertEqual(agent._bound_instance_ids.get('mcp__actucore__eef__move_by'), 'card-eef-1')
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)
            config.main['canvas_layout'] = saved_layout if saved_layout is not None else {}

    def test_subagent_blocks_mcp_dispatch_when_barrier_cancelled(self):
        agent = Subagent(SubagentSpec(goal='动臂', allow_mcp=True), agent_id='bar01')
        call_mock = mock.AsyncMock(return_value='should-not-run')
        with (
            mock.patch.object(_ev_llm, '_needs_barrier', return_value=(True, frozenset({'arm_l'}))),
            mock.patch.object(_ev_llm, '_acp_barrier', new=mock.AsyncMock(
                return_value={'status': 'cancelled', 'actions': ['a1']}
            )),
            mock.patch.object(mcp_client, 'call_tool', new=call_mock),
        ):
            res = asyncio.run(agent._dispatch_tool('mcp__actucore__eef__move_by', {'dx': 0.02}))
        call_mock.assert_not_awaited()
        parsed = json.loads(res)
        self.assertEqual(parsed['status'], 'not_dispatched')
        self.assertFalse(parsed['dispatched'])

    def test_subagent_preserves_multimodal_mcp_and_isolates_python_namespace(self):
        agent = Subagent(SubagentSpec(goal='看图计算', allow_mcp=True), agent_id='mm01')
        img_payload = [{'type': 'text', 'text': 'head'}, _img_part('CAM0')]
        with (
            mock.patch.object(_ev_llm, '_needs_barrier', return_value=(False, None)),
            mock.patch.object(mcp_client, 'call_tool', new=mock.AsyncMock(return_value=img_payload)),
        ):
            out = asyncio.run(agent._dispatch_tool('mcp__cam__snap', {}))
        self.assertEqual(out, img_payload)

        # 验证 DesktopTools 独立实例不与主代理共享 _python_namespace
        main_dt = DesktopTools()
        main_dt._python_namespace['secret'] = 'from-main'
        fake_ev = type('E', (), {
            '_desktop_tools': main_dt,
            '_sys_tools': {'PythonExec': {'object': main_dt.PythonExec}},
        })()
        with mock.patch.object(_ev_llm, '_event_instance', fake_ev):
            asyncio.run(agent._dispatch_tool('PythonExec', {'code': 'x = 42'}))
            main_dt.reset_python_namespace()
            res = asyncio.run(agent._dispatch_tool('PythonExec', {'code': 'print(x)'}))
        self.assertIn('42', res)
        self.assertNotIn('x', main_dt._python_namespace)

    def test_subagent_dispatch_enforces_allow_mcp_and_tool_filter(self):
        denied_agent = Subagent(SubagentSpec(goal='调研', allow_mcp=False, tool_deny=['mcp__*']), agent_id='deny01')
        call_mock = mock.AsyncMock(return_value='should-not-run')
        with mock.patch.object(mcp_client, 'call_tool', new=call_mock):
            res = asyncio.run(denied_agent._dispatch_tool('mcp__tron2__eef__move_by', {'arm': 'left'}))
        call_mock.assert_not_awaited()
        self.assertIn('tool denied', res)

        scoped = Subagent(
            SubagentSpec(goal='左臂抓放', allow_mcp=True, tool_filter=['mcp__*__eef__move_by']),
            agent_id='scope01',
        )
        with mock.patch.object(mcp_client, 'call_tool', new=call_mock):
            res2 = asyncio.run(scoped._dispatch_tool('mcp__tron2__eef__move_to', {'arm': 'left'}))
        call_mock.assert_not_awaited()
        self.assertIn('tool denied', res2)


class TestMainLoopAndLoggerFixes(unittest.TestCase):
    def test_shrink_turn_for_overflow_folds_old_images_and_keeps_recent(self):
        turn = [
            {'role': 'user', 'content': 'start'},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': [{'type': 'text', 'text': 's1'}, _img_part('1')]},
            {'role': 'tool', 'tool_call_id': 'c2', 'content': [{'type': 'text', 'text': 's2'}, _img_part('2')]},
            {'role': 'tool', 'tool_call_id': 'c3', 'content': [{'type': 'text', 'text': 's3'}, _img_part('3')]},
        ]
        changed = _ev_llm._shrink_turn_for_overflow(turn, keep_recent=6, keep_images=2)
        self.assertTrue(changed)
        self.assertIsInstance(turn[1]['content'], str)
        self.assertIn('s1', turn[1]['content'])
        self.assertIsInstance(turn[2]['content'], list)
        self.assertIsInstance(turn[3]['content'], list)

    def test_compaction_preserves_multimodal_tool_telemetry_text(self):
        telemetry = '{"status":"completed","actual":{"eef":{"position_m":[0.47,0.24,-0.39]}},"opening_mm":25.4}'
        turn = [
            {'role': 'tool', 'tool_call_id': 'c1', 'content': [
                {'type': 'text', 'text': telemetry},
                _img_part('HEAD1'),
                _img_part('WRIST1'),
            ]},
        ] + [{'role': 'user', 'content': f'u{i}'} for i in range(12)]
        _ev_llm._compact_turn_messages(turn, keep_recent=12)
        self.assertIsInstance(turn[0]['content'], str)
        self.assertIn('0.47', turn[0]['content'])
        self.assertIn('25.4', turn[0]['content'])
        self.assertIn('2 张历史图片已折叠', turn[0]['content'])

        saved = _ev_llm._compact_turn([
            {'role': 'tool', 'tool_call_id': 'c2', 'content': [
                {'type': 'text', 'text': telemetry},
                _img_part('HEAD2'),
            ]}
        ])
        self.assertIn('0.47', saved[0]['content'])
        self.assertIn('1 张历史图片已折叠', saved[0]['content'])

        degraded = _ev_llm._degrade_turn([
            {'role': 'tool', 'tool_call_id': 'c3', 'content': [
                {'type': 'text', 'text': telemetry},
                _img_part('HEAD3'),
            ]}
        ])
        self.assertIn('completed', degraded[0]['content'])
        self.assertIn('1 张历史图片已折叠', degraded[0]['content'])

    def test_estimate_chars_counts_images_realistically(self):
        turn = [{'role': 'tool', 'tool_call_id': 'c1', 'content': [{'type': 'text', 'text': 'ok'}, _img_part('X' * 50000)]}]
        est = _ev_llm._estimate_chars([turn])
        # 2 chars text + 3000 chars per image, NOT 200 and NOT 50000
        self.assertEqual(est, 3002)

    def test_llm_logger_correlates_concurrent_requests_by_request_id(self):
        with tempfile.TemporaryDirectory() as td:
            saved_cfg = config.main.get('llm_logger')
            try:
                config.main['llm_logger'] = {
                    'enabled': True,
                    'data_dir': os.path.join(td, 'data'),
                    'recent_dir': os.path.join(td, 'recent'),
                    'batch_size': 500,
                    'max_records': 5000,
                    'recent_max_per_dir': 20,
                }
                logger = LLMLogger()

                async def _run():
                    # 并发交错：reqA 先发，reqB 后发，reqA 先回，reqB 后回
                    await logger.log_request('req-aaaa-1111', 't1', {'agent_type': 'main_agent'},
                                             [{'role': 'user', 'content': 'MAIN_REQ'}], [], 'm1')
                    await logger.log_request('req-bbbb-2222', 't2', {'agent_type': 'subagent'},
                                             [{'role': 'user', 'content': 'SUB_REQ'}], [], 'm2')
                    await logger.log_response('req-aaaa-1111', 't1', {'agent_type': 'main_agent'},
                                              {'role': 'assistant', 'content': 'MAIN_RESP'})
                    await logger.log_response('req-bbbb-2222', 't2', {'agent_type': 'subagent'},
                                              {'role': 'assistant', 'content': 'SUB_RESP'})

                asyncio.run(_run())
                main_files = list((pathlib.Path(td) / 'recent' / 'main_agent').glob('*.txt'))
                sub_files = list((pathlib.Path(td) / 'recent' / 'subagent').glob('*.txt'))
                self.assertEqual(len(main_files), 1)
                self.assertEqual(len(sub_files), 1)
                self.assertIn('MAIN_REQ', main_files[0].read_text())
                self.assertIn('MAIN_RESP', main_files[0].read_text())
                self.assertNotIn('SUB_REQ', main_files[0].read_text())
                self.assertIn('SUB_REQ', sub_files[0].read_text())
                self.assertIn('SUB_RESP', sub_files[0].read_text())
            finally:
                if saved_cfg is not None:
                    config.main['llm_logger'] = saved_cfg


class TestPeerDelegationHarnessFields(unittest.TestCase):
    def test_prepare_delegated_spec_preserves_harness_fields_and_respects_role(self):
        from peer import delegation, identity, store
        identity.reset_cache()
        identity.ensure_identity()
        store.upsert('op_peer_m1', identity.public_key_b64(), 'Op', role='operator')
        store.upsert('vw_peer_m1', identity.public_key_b64(), 'Vw', role='viewer')

        spec = SubagentSpec(
            goal='抓取桌面物体',
            hop_count=0,
            allow_mcp=True,
            max_images=6,
            system_prompt_extra='每步不超过 3cm',
            context_seed='目标在右侧桌面',
        )
        op_spec = delegation.prepare_delegated_spec('op_peer_m1', spec)
        self.assertEqual(op_spec.hop_count, 1)
        self.assertTrue(op_spec.allow_mcp)
        self.assertEqual(op_spec.max_images, 6)
        self.assertEqual(op_spec.system_prompt_extra, '每步不超过 3cm')
        self.assertEqual(op_spec.context_seed, '目标在右侧桌面')

        vw_spec = delegation.prepare_delegated_spec('vw_peer_m1', spec)
        self.assertFalse(vw_spec.allow_mcp)
        self.assertIn('mcp__*', vw_spec.tool_deny or [])
        self.assertEqual(vw_spec.max_images, 6)
        self.assertEqual(vw_spec.system_prompt_extra, '每步不超过 3cm')
        self.assertEqual(vw_spec.context_seed, '目标在右侧桌面')

        # 确认 viewer 委派构造出的子代理在 _get_allowed_tools() 中完全拿不到本地 MCP 工具
        saved_reg = dict(mcp_client.registry)
        saved_layout = config.main.get('canvas_layout')
        try:
            config.main['canvas_layout'] = {}
            mcp_client.registry.clear()
            mcp_client.registry['mcp-local'] = {
                'online': True,
                'schemas': {
                    'mcp__mcp-local__eef__move_by': {
                        'name': 'mcp__mcp-local__eef__move_by',
                        'description': 'EEF',
                        'parameters': {'type': 'object', 'properties': {}},
                    }
                },
                'tool_meta': {
                    'mcp__mcp-local__eef__move_by': {'type': 'actuator'}
                },
            }
            vw_agent = Subagent(vw_spec, agent_id='vw01')
            vw_tool_names = [t['function']['name'] for t in vw_agent._get_allowed_tools()]
            self.assertFalse(any(n.startswith('mcp__') for n in vw_tool_names), vw_tool_names)
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)
            config.main['canvas_layout'] = saved_layout

    def test_delegate_endpoint_forwards_and_validates_harness_fields(self):
        import fastapi
        import subagent
        from api import peer as peer_api
        from peer import identity, store, transport
        from subagent.protocol import SubagentResult

        identity.reset_cache()
        identity.ensure_identity()
        store.upsert('op_http_m1', identity.public_key_b64(), 'OpHTTP', role='operator')

        class _FakeReq:
            def __init__(self, data: dict):
                self.method = 'POST'
                self.url = type('U', (), {'path': '/api/peer/delegate'})()
                self.headers = {}
                self.client = None
                self._raw = json.dumps(data).encode()
                self._data = data

            async def body(self):
                return self._raw

            async def json(self):
                return self._data

        captured: list[SubagentSpec] = []

        class _FakeMgr:
            async def spawn_and_wait(self, spec, timeout=None):
                captured.append(spec)
                return SubagentResult(agent_id='deleg01', status='completed', output='done')

        async def _call(payload):
            with mock.patch.object(transport, 'verify_signed_request',
                                   return_value=('op_http_m1', 'ok')), \
                 mock.patch.object(subagent, '_manager_instance', _FakeMgr()):
                return await peer_api.delegate_task(_FakeReq(payload))

        res = asyncio.run(_call({
            'goal': '视觉伺服抓取',
            'hop_count': 1,
            'allow_mcp': True,
            'max_images': 5,
            'system_prompt_extra': '先看腕部相机再闭合夹爪',
            'context_seed': '蓝色积木在桌子中央',
        }))
        self.assertEqual(res['status'], 'completed')
        self.assertEqual(len(captured), 1)
        got = captured[0]
        self.assertEqual(got.hop_count, 2)
        self.assertTrue(got.allow_mcp)
        self.assertEqual(got.max_images, 5)
        self.assertEqual(got.system_prompt_extra, '先看腕部相机再闭合夹爪')
        self.assertEqual(got.context_seed, '蓝色积木在桌子中央')

        # 合法空值兼容旧对端，不合法类型返回 HTTP 400
        for bad_payload in (
            {'goal': 'x', 'allow_mcp': 'yes'},
            {'goal': 'x', 'max_images': -1},
            {'goal': 'x', 'max_images': True},
            {'goal': 'x', 'max_images': '8'},
            {'goal': 'x', 'system_prompt_extra': 123},
            {'goal': 'x', 'context_seed': ['a']},
        ):
            with self.subTest(payload=bad_payload):
                with self.assertRaises(fastapi.HTTPException) as ctx:
                    asyncio.run(_call(bad_payload))
                self.assertEqual(ctx.exception.status_code, 400)

    def test_subagent_spec_to_dict_preserves_hop_count_and_mcp_context_budget(self):
        spec = SubagentSpec(goal='视觉伺服', hop_count=2, allow_mcp=True, max_images=12)
        d = spec.to_dict()
        self.assertEqual(d['hop_count'], 2)
        restored = SubagentSpec.from_dict(d)
        self.assertEqual(restored.hop_count, 2)
        # allow_mcp=True subagent gets higher compress_threshold so 45-round telemetry isn't wiped
        ctx = SubagentContext(spec)
        self.assertGreaterEqual(ctx._compress_threshold, 160000)

    def test_mcp_subagent_disables_parallel_tool_calls(self):
        spec = SubagentSpec(goal='移动机械臂', allow_mcp=True, max_rounds=2)
        agent = Subagent(spec, agent_id='ptc01')
        seen_kwargs = []

        async def _fake_call(**kwargs):
            seen_kwargs.append(kwargs)
            return {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'c1', 'type': 'function',
                                'function': {'name': 'subagent_finish', 'arguments': '{"output": "ok"}'}}],
            }

        import types
        fake_client = types.ModuleType('client')
        fake_client.call = _fake_call
        with mock.patch.dict(sys.modules, {'client': fake_client}):
            res = asyncio.run(agent.run())
        self.assertEqual(res.status, 'completed')
        self.assertEqual(seen_kwargs[0].get('parallel_tool_calls'), False)

    def test_mcp_subagent_compacts_old_bulky_tool_results_but_keeps_recent_verbatim(self):
        spec = SubagentSpec(goal='视觉伺服', allow_mcp=True, max_images=6)
        ctx = SubagentContext(spec)
        big_payload = json.dumps({
            'status': 'completed',
            'action': 'move_by',
            'arm': 'left',
            'target_reached': True,
            'actual': {
                'eef': {
                    'frame': 'base_Link',
                    'position_m': [0.512345, 0.041234, -0.301234],
                    'axes_in_reference': {'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]},
                },
                'gripper': {'opening_mm': 12.34},
            },
            'arms': {
                'left': {
                    'eef': {'frame': 'base_Link', 'position_m': [0.512345, 0.041234, -0.301234]},
                    'gripper': {'opening_mm': 12.34},
                },
                'right': {
                    'eef': {'frame': 'base_Link', 'position_m': [0.47, -0.37, -0.28]},
                    'gripper': {'opening_mm': 30.0},
                },
            },
            'capture': {'ok': True, 'images': [{'camera': c, 'bytes': 80000} for c in ('head', 'left_wrist', 'right_wrist')]},
            'measured_translation_m': [0.01, -0.02, -0.03],
        })
        for step in range(7):
            ctx.add_turn([
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'c{step}', 'type': 'function', 'function': {'name': 'eef__move_by', 'arguments': '{}'}}]},
                {'role': 'tool', 'tool_call_id': f'c{step}', 'content': big_payload},
            ])
        built = ctx.build_messages()
        tool_msgs = [m for m in built if m.get('role') == 'tool']
        self.assertEqual(len(tool_msgs), 7)
        # 最早 6 条被视图级精简（合法 JSON 且保留核心状态），最新 1 条完全原文保留（对齐 03-RUA 单态当前帧）
        for old_msg in tool_msgs[:-1]:
            self.assertLessEqual(len(old_msg['content']), 680)
            parsed = json.loads(old_msg['content'])
            self.assertEqual(parsed['status'], 'completed')
            self.assertEqual(parsed['target_reached'], True)
            self.assertEqual(parsed['measured_translation_m'], [0.01, -0.02, -0.03])
            # 必须保留 actual 实测位姿而不是被 target/arms 挤掉
            self.assertIn('actual', parsed)
            self.assertEqual(parsed['actual']['eef']['position_m'], [0.5123, 0.0412, -0.3012])
            self.assertEqual(parsed['actual']['gripper']['opening_mm'], 12.34)
        self.assertEqual(tool_msgs[-1]['content'], big_payload)
        # 原始历史未被破坏
        self.assertEqual(ctx.turns[0][1]['content'], big_payload)

    def test_apply_image_budget_never_skips_recent_multiview_to_backfill_stale_crops(self):
        # 基线(3图) + 陈旧单图裁切(1图) + 近期三视角(3图) + 近期单图裁切(1图) + 当前三视角(3图)
        # 预算 max_images=10：保留最新(3) + 基线(3) + 近期单图(1) + 近期三视角(3) = 10；
        # 预算 max_images=9：保留最新(3) + 基线(3) + 近期单图(1) = 7，剩余 2 装不下近期三视角(3)，
        # 必须停止，绝不能跳过近期三视角去把陈旧单图裁切(1图)塞回来。
        msgs = [
            {'role': 'tool', 'content': [_img_part('B1'), _img_part('B2'), _img_part('B3')]},
            {'role': 'tool', 'content': [_img_part('STALE_CROP')]},
            {'role': 'tool', 'content': [_img_part('R1'), _img_part('R2'), _img_part('R3')]},
            {'role': 'tool', 'content': [_img_part('RECENT_CROP')]},
            {'role': 'tool', 'content': [_img_part('CUR1'), _img_part('CUR2'), _img_part('CUR3')]},
        ]
        out = apply_image_budget(msgs, max_images=9)
        counts = [sum(1 for p in m['content'] if isinstance(p, dict) and p.get('type') == 'image_url')
                  if isinstance(m['content'], list) else 0 for m in out]
        self.assertEqual(counts, [3, 0, 0, 1, 3])

    def test_mcp_validation_ignores_core_injected_trace_and_instance_id_under_strict_schema(self):
        saved_reg = dict(mcp_client.registry)
        try:
            mcp_client.registry['bot'] = {
                'online': True,
                'url': 'http://127.0.0.1:19999/mcp',
                'tools': ['move_head'],
                'tool_meta': {'mcp__bot__move_head': {'type': 'actuator'}},
                'schemas': {'mcp__bot__move_head': {'name': 'mcp__bot__move_head'}},
                'input_schemas': {
                    'mcp__bot__move_head': {
                        'type': 'object',
                        'additionalProperties': False,
                        'properties': {
                            'pitch_deg': {'type': 'number'},
                            'yaw_deg': {'type': 'number'},
                        },
                        'required': ['pitch_deg', 'yaw_deg'],
                    },
                },
                'split_map': {},
            }
            captured_args = {}

            async def _fake_jrpc(session, url, method, params):
                captured_args.update(params.get('arguments') or {})
                return {'content': [{'type': 'text', 'text': '{"status": "accepted"}'}]}

            with mock.patch.object(mcp_client, '_jrpc', side_effect=_fake_jrpc):
                res = asyncio.run(mcp_client.call_tool(
                    'mcp__bot__move_head',
                    {'pitch_deg': -50, 'yaw_deg': 0, 'instance_id': 'card_1', '_trace_id': 'subagent:test'},
                ))
            self.assertNotIn('参数校验失败', str(res))
            self.assertEqual(captured_args.get('pitch_deg'), -50)
            self.assertEqual(captured_args.get('_trace_id'), 'subagent:test')
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)

    def test_compact_old_tool_results_keeps_actual_when_reason_and_metadata_present(self):
        # 复现 Run 10 [55]/[57]：含 reason、image_order_note、target、arms 与 opening_error 时，
        # 精简必须先剔除静态冗余字段，绝不可把 actual 实测位姿挤掉。
        spec = SubagentSpec(goal='视觉伺服', allow_mcp=True, max_images=12)
        ctx = SubagentContext(spec)
        payload = json.dumps({
            'status': 'completed',
            'action': 'move_by',
            'arm': 'left',
            'frame': 'base_Link',
            'motion_sent': True,
            'target_reached': False,
            'displacement_observed': True,
            'clipped': False,
            'segments_sent': 4,
            'elapsed_s': 2.404,
            'actual': {
                'eef': {
                    'frame': 'base_Link',
                    'eef_frame': 'MoveP_left_TCP',
                    'reference_label': 'TCP MoveP_left_TCP in base_Link',
                    'position_m': [0.470012, 0.222411, -0.373215],
                    'quaternion_xyzw': [0.01, -0.02, -0.58, 0.81],
                    'axes_in_reference': {'x': [0.3, -0.9, 0.0], 'y': [0.9, 0.3, 0.1], 'z': [0.0, -0.02, 1.0]},
                },
                'gripper': {'opening_m': 0.058777, 'opening_mm': 58.78},
            },
            'arms': {
                'left': {
                    'eef': {'frame': 'base_Link', 'eef_frame': 'MoveP_left_TCP', 'reference_label': 'TCP MoveP_left_TCP in base_Link', 'position_m': [0.47, 0.2224, -0.3732]},
                    'gripper': {'opening_m': 0.058777, 'opening_mm': 58.78},
                },
                'right': {
                    'eef': {'frame': 'base_Link', 'eef_frame': 'MoveP_right_TCP', 'reference_label': 'TCP MoveP_right_TCP in base_Link', 'position_m': [0.47, -0.37, -0.28]},
                    'gripper': {'opening_m': 0.0, 'opening_mm': 0.0},
                },
            },
            'target': {'eef': {'frame': 'base_Link', 'eef_frame': 'MoveP_left_TCP', 'reference_label': 'TCP MoveP_left_TCP in base_Link', 'position_m': [0.4495, 0.2195, -0.3911]}},
            'measured_translation_m': [0.0205, 0.0029, -0.0221],
            'position_error_m': 0.0274,
            'angle_error_rad': 0.0519,
            'reason': 'Command executed with residual offset from target; proceed from measured state',
            'image_order_note': 'Attached images follow this exact order: [0] head, [1] left_wrist, [2] right_wrist.',
            'images': [{'camera': c, 'width': 848, 'height': 480} for c in ('head', 'left_wrist', 'right_wrist')],
        })
        for step in range(6):
            ctx.add_turn([
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'r{step}', 'type': 'function', 'function': {'name': 'eef__move_by', 'arguments': '{}'}}]},
                {'role': 'tool', 'tool_call_id': f'r{step}', 'content': payload + '\n（此处原含 3 张历史图片，已折叠以节省上下文）'},
            ])
        built = ctx.build_messages()
        old_tool = [m for m in built if m.get('role') == 'tool'][0]['content']
        body = old_tool.split('\n（此处原含 ', 1)[0]
        self.assertLessEqual(len(body), 680)
        parsed = json.loads(body)
        self.assertIn('actual', parsed)
        self.assertEqual(parsed['actual']['eef']['position_m'], [0.47, 0.2224, -0.3732])
        self.assertEqual(parsed['actual']['gripper']['opening_mm'], 58.78)
        self.assertEqual(parsed['target_reached'], False)
        self.assertIn('residual offset', parsed['reason'])
        self.assertNotIn('image_order_note', parsed)

    def test_apply_image_budget_pins_grasp_close_wrist_keyframes_and_stable_obs_numbers(self):
        def _mv(step: int, *, action: str = 'move_by', req_mm: float | None = None):
            meta = {'status': 'completed', 'action': action, 'arm': 'left', 'motion_sent': True, 'step': step}
            if req_mm is not None:
                meta['requested_opening_mm'] = req_mm
            return {
                'role': 'tool',
                'tool_call_id': f't{step}',
                'content': [
                    {'type': 'text', 'text': json.dumps(meta)},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,H{step}'}, '_label': 'head RGB'},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,L{step}'}, '_label': 'left_wrist RGB'},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,R{step}'}, '_label': 'right_wrist RGB'},
                ],
            }

        msgs = [{'role': 'system', 'content': 'sys'}]
        for s in range(8):
            msgs.append({'role': 'assistant', 'content': '', 'tool_calls': [{'id': f't{s}', 'type': 'function', 'function': {'name': 'eef', 'arguments': '{}'}}]})
            if s == 3:
                msgs.append(_mv(s, action='set_gripper', req_mm=20.0))
            else:
                msgs.append(_mv(s))

        # 8 步×3 图 = 24 图；max_images=15 应保留：
        # step 0 (3图) + step 2 闭爪前 left_wrist (1图) + step 3 闭爪后 left_wrist (1图) + step 5/6/7 (9图) = 14 图
        budgeted = apply_image_budget(msgs, max_images=15)
        tool_msgs = [m for m in budgeted if m.get('role') == 'tool']
        counts = [
            sum(1 for p in m['content'] if isinstance(p, dict) and p.get('type') == 'image_url')
            if isinstance(m['content'], list) else 0
            for m in tool_msgs
        ]
        self.assertEqual(counts, [3, 0, 1, 1, 0, 3, 3, 3])
        # 验证保留下来的关键帧确实是作业臂的 left_wrist
        for idx in (2, 3):
            kept_imgs = [p for p in tool_msgs[idx]['content'] if isinstance(p, dict) and p.get('type') == 'image_url']
            self.assertEqual(kept_imgs[0]['_label'], 'left_wrist RGB')

        # 经过 _normalize_messages_for_chat 后，observation 编号应保持真实历史序号（1, 3, 4, 6, 7, 8）
        wire = _normalize_messages_for_chat(budgeted)
        obs_tags = [
            p['text']
            for m in wire if m.get('role') == 'user' and isinstance(m.get('content'), list)
            for p in m['content'] if isinstance(p, dict) and p.get('type') == 'text'
        ]
        self.assertIn('HISTORICAL observation 1: head RGB', obs_tags)
        self.assertIn('HISTORICAL observation 3: left_wrist RGB', obs_tags)
        self.assertIn('HISTORICAL observation 4: left_wrist RGB', obs_tags)
        self.assertIn('HISTORICAL observation 6: head RGB', obs_tags)
        self.assertIn('HISTORICAL observation 7: head RGB', obs_tags)
        self.assertIn('CURRENT observation 8: head RGB', obs_tags)

    def test_subagent_spawn_validates_max_images(self):
        class _FakeMgr:
            async def spawn(self, spec):
                return 'never'
            async def spawn_and_wait(self, spec, timeout=120.0):
                raise AssertionError('should not spawn on invalid max_images')

        tools = SubagentTools(_FakeMgr())
        for bad in (-1, True, 'abc'):
            res1 = asyncio.run(tools.subagent_spawn(goal='x', max_images=bad))  # type: ignore[arg-type]
            res2 = asyncio.run(tools.subagent_spawn_sync(goal='x', max_images=bad))  # type: ignore[arg-type]
            self.assertIn('参数错误', res1)
            self.assertIn('参数错误', res2)

    def test_subagent_spawn_injects_skill_instruction_verbatim(self):
        saved_skills = config.main.get('skills')
        captured = {}

        class _FakeMgr:
            async def spawn(self, spec):
                captured['spec'] = spec
                return 'sk01'

            async def spawn_and_wait(self, spec, timeout=120.0):
                captured['sync_spec'] = spec
                from subagent.protocol import SubagentResult
                return SubagentResult(agent_id='sk02', status='completed', output='ok')

        try:
            config.main['skills'] = {
                'installed': [
                    {
                        'slug': 'tron2-rua-manipulation',
                        'name': 'TRON2 RUA',
                        'version': '3.2.0',
                        'active': True,
                        'instruction': 'VERBATIM_PARALLAX_RULE_XYZ',
                    },
                    {
                        'slug': 'disabled-skill',
                        'name': 'Disabled',
                        'version': '1.0.0',
                        'active': False,
                        'instruction': 'SHOULD_NOT_LOAD',
                    },
                ]
            }
            tools = SubagentTools(_FakeMgr())
            out = asyncio.run(tools.subagent_spawn(
                goal='左臂抓充电头',
                allow_mcp=True,
                skill='tron2-rua-manipulation',
                instructions='阶段1：只动左臂',
                max_images=15,
            ))
            self.assertIn('sk01', out)
            self.assertIn('VERBATIM_PARALLAX_RULE_XYZ', captured['spec'].system_prompt_extra)
            self.assertIn('阶段1：只动左臂', captured['spec'].system_prompt_extra)
            self.assertEqual(captured['spec'].max_images, 15)

            out_sync = asyncio.run(tools.subagent_spawn_sync(
                goal='右臂取充电头',
                allow_mcp=True,
                skill='tron2-rua-manipulation',
                max_images=15,
            ))
            self.assertIn('[子代理完成]', out_sync)
            self.assertIn('VERBATIM_PARALLAX_RULE_XYZ', captured['sync_spec'].system_prompt_extra)

            # 未知或未启用的技能应报错拒绝
            err1 = asyncio.run(tools.subagent_spawn(goal='x', skill='nonexistent'))
            err2 = asyncio.run(tools.subagent_spawn_sync(goal='x', skill='disabled-skill'))
            self.assertIn('参数错误', err1)
            self.assertIn('参数错误', err2)
        finally:
            if saved_skills is None:
                config.main.pop('skills', None)
            else:
                config.main['skills'] = saved_skills

    def test_folded_image_markers_both_increment_obs_counter(self):
        """回归：event/llm.py `_compact_multimodal_tool_content`（无逗号）与
        subagent/context.py（带逗号）折叠的历史图片占位符，都必须让 obs_counter 递增。"""
        compacted_no_comma = _ev_llm._compact_multimodal_tool_content(
            [{'type': 'text', 'text': '{"step": 1}'}, _img_part('OLD1')],
            text_limit=500,
        )
        self.assertIn('1 张历史图片已折叠', compacted_no_comma)

        msgs = [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': 'go'},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'cam', 'arguments': '{}'}}],
            },
            # 第 1 轮：来自主循环 _compact_multimodal_tool_content（无逗号）
            {'role': 'tool', 'tool_call_id': 'c1', 'content': compacted_no_comma},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'cam', 'arguments': '{}'}}],
            },
            # 第 2 轮：来自 subagent/context.py（带逗号）
            {
                'role': 'tool',
                'tool_call_id': 'c2',
                'content': '{"step": 2}\n（此处原含 2 张历史图片，已折叠以节省上下文）',
            },
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'c3', 'type': 'function', 'function': {'name': 'cam', 'arguments': '{}'}}],
            },
            # 第 3 轮：当前保留图像，序号应为 observation 3
            {
                'role': 'tool',
                'tool_call_id': 'c3',
                'content': [
                    {'type': 'text', 'text': '{"step": 3}'},
                    {**_img_part('CUR3'), '_label': 'head RGB'},
                ],
            },
        ]
        wire = _normalize_messages_for_chat(msgs)
        self.assertIn('observation 3', wire[-2]['content'])
        hoisted_texts = [p['text'] for p in wire[-1]['content'] if p.get('type') == 'text']
        self.assertTrue(any('CURRENT observation 3: head RGB' in t for t in hoisted_texts), hoisted_texts)

    def test_subagent_is_tool_permitted_uses_offered_name_for_split_and_short_mcp(self):
        """回归：_is_tool_permitted 使用 mcp_client.offered_name，兼容拆分/短写名且不绕过画布绑定。"""
        spec = SubagentSpec(goal='grasp', allow_mcp=True)
        sa = Subagent(spec, agent_id='sa_offered')
        sa._enforced_mcp_names = {
            'mcp__tron2__eef__move',
            'mcp__tron2__vision_capture',
        }
        # 精确匹配
        self.assertTrue(sa._is_tool_permitted('mcp__tron2__eef__move'))
        # 漏写工具段但唯一匹配 offered 里的拆分名
        self.assertTrue(sa._is_tool_permitted('mcp__tron2__move'))
        # 未拆分工具带动作后缀
        self.assertTrue(sa._is_tool_permitted('mcp__tron2__vision_capture__snap'))
        # 未绑定工具仍被拒绝
        self.assertFalse(sa._is_tool_permitted('mcp__tron2__eef__grasp'))
        self.assertFalse(sa._is_tool_permitted('mcp__other__eef__move'))

    def test_subagent_mcp_canonical_resolution_binding_and_denied_alias(self):
        """回归 B2：短写 MCP 工具名必须解析为最终已授权规范名，命中 instance_id 绑定，并拒绝被 deny 或歧义的别称。"""
        saved_reg = dict(mcp_client.registry)
        saved_layout = config.main.get('canvas_layout')
        dispatched = []

        async def _fake_call_tool(name, args):
            dispatched.append((name, dict(args)))
            return {'ok': True}

        try:
            mcp_client.registry.clear()
            mcp_client.registry['actucore'] = {
                'online': True,
                'tool_meta': {
                    'mcp__actucore__eef__move': {'type': 'processor'},
                    'mcp__actucore__eef__grasp': {'type': 'processor'},
                    'mcp__actucore__left__wave': {'type': 'processor'},
                    'mcp__actucore__right__wave': {'type': 'processor'},
                },
                'split_map': {
                    'mcp__actucore__eef__move': {'tool': 'eef', 'action': 'move'},
                    'mcp__actucore__eef__grasp': {'tool': 'eef', 'action': 'grasp'},
                    'mcp__actucore__left__wave': {'tool': 'left', 'action': 'wave'},
                    'mcp__actucore__right__wave': {'tool': 'right', 'action': 'wave'},
                },
                'schemas': {
                    'mcp__actucore__eef__move': {
                        'name': 'mcp__actucore__eef__move',
                        'parameters': {'type': 'object', 'properties': {'dx': {'type': 'number'}}},
                    },
                    'mcp__actucore__eef__grasp': {
                        'name': 'mcp__actucore__eef__grasp',
                        'parameters': {'type': 'object', 'properties': {}},
                    },
                    'mcp__actucore__left__wave': {
                        'name': 'mcp__actucore__left__wave',
                        'parameters': {'type': 'object', 'properties': {}},
                    },
                    'mcp__actucore__right__wave': {
                        'name': 'mcp__actucore__right__wave',
                        'parameters': {'type': 'object', 'properties': {}},
                    },
                },
            }
            config.main['canvas_layout'] = {
                'cards': [
                    {'id': 'core-1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
                    {'id': 'card-eef-1', 'mcpId': 'actucore', 'toolName': 'eef'},
                    {'id': 'card-left-1', 'mcpId': 'actucore', 'toolName': 'left'},
                    {'id': 'card-right-1', 'mcpId': 'actucore', 'toolName': 'right'},
                ],
                'execConnections': [
                    {'fromCardId': 'core-1', 'toCardId': 'card-eef-1', 'toMcpId': 'actucore', 'toToolName': 'eef'},
                    {'fromCardId': 'core-1', 'toCardId': 'card-left-1', 'toMcpId': 'actucore', 'toToolName': 'left'},
                    {'fromCardId': 'core-1', 'toCardId': 'card-right-1', 'toMcpId': 'actucore', 'toToolName': 'right'},
                ],
            }

            spec = SubagentSpec(
                goal='move only',
                allow_mcp=True,
                tool_deny=['mcp__actucore__eef__grasp'],
            )
            sa = Subagent(spec, agent_id='sa_b2')
            sa._get_allowed_tools()

            with mock.patch.object(mcp_client, 'call_tool', side_effect=_fake_call_tool), \
                 mock.patch.object(_ev_llm, '_needs_barrier', return_value=(False, None)):
                # 1) 短写 mcp__actucore__move 解析为规范名 mcp__actucore__eef__move，且注入 instance_id
                out_ok = asyncio.run(sa._dispatch_tool('mcp__actucore__move', {'dx': 0.05}))
                self.assertIn('ok', out_ok)
                self.assertEqual(len(dispatched), 1)
                call_name, call_args = dispatched[0]
                self.assertEqual(call_name, 'mcp__actucore__eef__move')
                self.assertEqual(call_args.get('instance_id'), 'card-eef-1')

                # 2) 被 tool_deny 禁用的工具，即使改用短写别称也必须拒绝
                out_denied = asyncio.run(sa._dispatch_tool('mcp__actucore__grasp', {}))
                self.assertIn('[tool denied]', out_denied)
                self.assertEqual(len(dispatched), 1)

                # 3) 歧义短写 mcp__actucore__wave（同时匹配 left__wave 和 right__wave）必须拒绝
                out_ambig = asyncio.run(sa._dispatch_tool('mcp__actucore__wave', {}))
                self.assertIn('[tool denied]', out_ambig)
                self.assertEqual(len(dispatched), 1)
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)
            if saved_layout is None:
                config.main.pop('canvas_layout', None)
            else:
                config.main['canvas_layout'] = saved_layout

    def test_delegated_subagent_cannot_execute_hallucinated_peer_call(self):
        """回归 B3：委派子代理（hop_count > 0）即使幻觉调用 peer_call，执行期也必须拒绝。"""
        import types

        called = []

        async def _peer_call_handler(**args):
            called.append(('peer_call', args))
            return 'SHOULD_NOT_RUN'

        async def _peer_list_handler(**args):
            called.append(('peer_list', args))
            return '["Orin5"]'

        fake_ev = types.SimpleNamespace(
            _sys_tools={
                'peer_call': {
                    'schema': {'name': 'peer_call', 'parameters': {'type': 'object', 'properties': {}}},
                    'object': _peer_call_handler,
                },
                'peer_list': {
                    'schema': {'name': 'peer_list', 'parameters': {'type': 'object', 'properties': {}}},
                    'object': _peer_list_handler,
                },
            },
        )
        saved_ev = _ev_llm._event_instance
        _ev_llm._event_instance = fake_ev
        try:
            sa = Subagent(SubagentSpec(goal='delegated task', hop_count=1), agent_id='sa_b3')
            # 未调用 _get_allowed_tools() 时的兜底路径也必须拒绝 peer_call
            denied_early = asyncio.run(sa._dispatch_tool('peer_call', {'peer': 'Orin5', 'tool': 'tts'}))
            self.assertIn('[tool denied]', denied_early)
            self.assertEqual(called, [])

            # 调用 _get_allowed_tools() 后，暴露表不含 peer_call 且执行期依然拒绝
            tools = sa._get_allowed_tools()
            names = {t['function']['name'] for t in tools}
            self.assertNotIn('peer_call', names)
            self.assertIn('peer_list', names)

            denied_after = asyncio.run(sa._dispatch_tool('peer_call', {'peer': 'Orin5', 'tool': 'tts'}))
            self.assertIn('[tool denied]', denied_after)
            self.assertEqual(called, [])

            # 暴露表内的 peer_list 可正常执行
            ok_list = asyncio.run(sa._dispatch_tool('peer_list', {}))
            self.assertEqual(ok_list, '["Orin5"]')
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0][0], 'peer_list')
        finally:
            _ev_llm._event_instance = saved_ev

    def test_repeated_compaction_preserves_folded_image_marker_and_obs_counter(self):
        """回归 I3：长多模态遥测结果经两次压缩（list→str 320字，再 str→150字）后，折叠图片标记不得被截断，obs_counter 保持准确。"""
        long_telemetry = '{"tcp": [0.412, -0.103, 0.255], "detail": "' + ('X' * 500) + '"}'
        turn_msgs = [
            {'role': 'user', 'content': 'start'},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'eef', 'arguments': '{}'}}],
            },
            {
                'role': 'tool',
                'tool_call_id': 'c1',
                'content': [
                    {'type': 'text', 'text': long_telemetry},
                    _img_part('OLD_FRAME_1'),
                ],
            },
        ]
        # 第一次压缩：list -> 320 字符文本 + 折叠标记
        _ev_llm._compact_turn_messages(turn_msgs, keep_recent=0)
        first_str = turn_msgs[2]['content']
        self.assertIsInstance(first_str, str)
        self.assertIn('（1 张历史图片已折叠）', first_str)
        self.assertGreater(len(first_str), 150)

        # 第二次压缩：str (>150) -> 截断正文但完整保留折叠标记
        _ev_llm._compact_turn_messages(turn_msgs, keep_recent=0)
        second_str = turn_msgs[2]['content']
        self.assertIn('（1 张历史图片已折叠）', second_str)
        self.assertIn('...(compacted)', second_str)

        # 第三次经 _degrade_turn (80字上限) 仍保留折叠标记
        degraded = _ev_llm._degrade_turn(turn_msgs)
        self.assertIn('（1 张历史图片已折叠）', degraded[2]['content'])

        # 送入 _normalize_messages_for_chat 验证 obs_counter 未漂移（下一张实时图应为 observation 2）
        wire = _normalize_messages_for_chat([
            {'role': 'system', 'content': 'sys'},
            *turn_msgs,
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'eef', 'arguments': '{}'}}],
            },
            {
                'role': 'tool',
                'tool_call_id': 'c2',
                'content': [
                    {'type': 'text', 'text': '{"step": 2}'},
                    {**_img_part('CUR_FRAME_2'), '_label': 'wrist RGB'},
                ],
            },
        ])
        self.assertIn('observation 2', wire[-2]['content'])
        hoisted_texts = [p['text'] for p in wire[-1]['content'] if p.get('type') == 'text']
        self.assertTrue(any('CURRENT observation 2: wrist RGB' in t for t in hoisted_texts), hoisted_texts)

    def test_context_overflow_retry_handles_round_reconsider(self):
        """回归 I4：上下文溢出恢复后的重试 client.call() 若抛出 RoundReconsider，必须进入同一层 reconsider 处理而不是令整轮失败。"""
        import types

        ev = _ev_llm.Event.__new__(_ev_llm.Event)
        ev._turns = [
            [{'role': 'user', 'content': 't0'}],
            [{'role': 'user', 'content': 't1'}],
            [{'role': 'user', 'content': 't2'}],
        ]
        ev._current_turn = []
        ev._history_gen = 1
        ev._subagent_mgr = None
        ev._desktop_tools = types.SimpleNamespace(reset_python_namespace=lambda: None)
        async def _finish_ok(**args):
            return 'ok'

        ev._sys_tools = {
            'finish': {
                'schema': {'name': 'finish', 'parameters': {'type': 'object', 'properties': {}}},
                'object': _finish_ok,
            },
        }
        ev._get_bound_tool_schemas = lambda: []
        ev._build_history = lambda: []
        ev._flush_current_turn = lambda *a, **k: None
        ev._cancel_compression = lambda: None
        ev._save_turn = lambda *a, **k: None

        async def _fake_compress(*a, **k):
            return True

        async def _fake_interrupt(*a, **k):
            return None

        ev._compress_old_turns = _fake_compress
        ev._interrupt_active_outputs = _fake_interrupt

        calls = []

        async def _fake_call(message_list, tool_list, **kwargs):
            calls.append(list(message_list))
            n = len(calls)
            if n == 1:
                raise RuntimeError('maximum context length exceeded')
            if n == 2:
                # 溢出重试时被高优先级 steering 中断
                raise _ev_llm.RoundReconsider()
            return {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{
                    'id': 'tc_fin',
                    'type': 'function',
                    'function': {'name': 'finish', 'arguments': '{}'},
                }],
            }

        drained_once = False

        async def _fake_drain_steering():
            nonlocal drained_once
            if len(calls) == 2 and not drained_once:
                drained_once = True
                return [{'source': 'user', 'text': '改为抓蓝色方块'}]
            return []

        async def _noop_async(*a, **k):
            return None

        reconsider_ev = asyncio.Event()
        reconsider_ev.set()  # 将在 RoundReconsider 处理中被 clear

        # 只在第二次调用之后由 RoundReconsider 清理，第一次前保持未触发状态
        reconsider_ev.clear()

        fake_client = types.SimpleNamespace(call=_fake_call)
        fake_collector = types.SimpleNamespace(
            drain_steering=_fake_drain_steering,
            note_tool_call=lambda *a, **k: None,
        )

        with mock.patch.object(_ev_llm, 'client', fake_client), \
             mock.patch.object(_ev_llm, 'collector', fake_collector), \
             mock.patch.object(_ev_llm, 'push_event', side_effect=_noop_async), \
             mock.patch.object(_ev_llm.prompt_mod, 'build_system', return_value={'role': 'system', 'content': 'sys'}), \
             mock.patch.object(_ev_llm.prompt_mod, 'build_continuation', side_effect=lambda system_msg, message_list: [system_msg, *message_list]), \
             mock.patch('hooks.fire', side_effect=_noop_async):
            asyncio.run(ev._one_turn(
                {'source': 'user', 'text': '抓桌面物体', 'ts': 1700000000.0},
                cancel_event=asyncio.Event(),
                reconsider_event=reconsider_ev,
            ))

        self.assertEqual(len(calls), 3)
        self.assertTrue(
            any('改为抓蓝色方块' in str(m.get('content', '')) for m in calls[2]),
            f'reconsider 后第 3 次请求应包含被 drain 的 steering 消息: {calls[2]}',
        )

    def test_unsplit_mcp_action_suffix_unifies_canonical_name_action_and_enforces_instance_id(self):
        """回归 B2 补充：未拆分工具带 __<action> 后缀时，应在 barrier 前统一提取 action 并以规范名派发；冲突 action 拒绝；画布绑定 instance_id 无条件覆盖模型传入值。"""
        saved_reg = dict(mcp_client.registry)
        saved_layout = config.main.get('canvas_layout')
        barrier_seen = []
        dispatched = []

        def _fake_needs_barrier(tool_name, tool_args):
            barrier_seen.append((tool_name, dict(tool_args)))
            return (False, None)

        async def _fake_call_tool(tool_name, tool_args):
            dispatched.append((tool_name, dict(tool_args)))
            return {'ok': True}

        try:
            mcp_client.registry.clear()
            mcp_client.registry['actucore'] = {
                'online': True,
                'tool_meta': {
                    'mcp__actucore__arm': {'type': 'actuator'},
                },
                'split_map': {},
                'schemas': {
                    'mcp__actucore__arm': {
                        'name': 'mcp__actucore__arm',
                        'parameters': {'type': 'object', 'properties': {'action': {'type': 'string'}}},
                    },
                },
            }
            config.main['canvas_layout'] = {
                'cards': [
                    {'id': 'core-1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
                    {'id': 'card-arm-bound', 'mcpId': 'actucore', 'toolName': 'arm'},
                ],
                'execConnections': [
                    {'fromCardId': 'core-1', 'toCardId': 'card-arm-bound', 'toMcpId': 'actucore', 'toToolName': 'arm'},
                ],
            }

            sa = Subagent(SubagentSpec(goal='control arm', allow_mcp=True), agent_id='sa_b2_unsplit')
            sa._get_allowed_tools()

            with mock.patch.object(mcp_client, 'call_tool', side_effect=_fake_call_tool), \
                 mock.patch.object(_ev_llm, '_needs_barrier', side_effect=_fake_needs_barrier):
                # (a) 未拆分工具以 mcp__actucore__arm__wave 调用，barrier 与 call_tool 均收到规范名与注入的 action='wave'
                # (c) 同时模型伪造 instance_id='evil-card'，必须被画布绑定的 'card-arm-bound' 强制覆盖
                out_ok = asyncio.run(sa._dispatch_tool(
                    'mcp__actucore__arm__wave',
                    {'speed': 0.5, 'instance_id': 'evil-card'},
                ))
                self.assertIn('ok', out_ok)
                self.assertEqual(len(barrier_seen), 1)
                self.assertEqual(barrier_seen[0][0], 'mcp__actucore__arm')
                self.assertEqual(barrier_seen[0][1].get('action'), 'wave')

                self.assertEqual(len(dispatched), 1)
                self.assertEqual(dispatched[0][0], 'mcp__actucore__arm')
                self.assertEqual(dispatched[0][1].get('action'), 'wave')
                self.assertEqual(dispatched[0][1].get('instance_id'), 'card-arm-bound')

                # 传入与后缀一致的 action 仍应放行
                out_same = asyncio.run(sa._dispatch_tool(
                    'mcp__actucore__arm__wave',
                    {'action': 'wave'},
                ))
                self.assertIn('ok', out_same)
                self.assertEqual(len(dispatched), 2)

                # (b) 后缀 action 与显式 args['action'] 冲突时直接拒绝，不进 barrier 也不调 call_tool
                out_conflict = asyncio.run(sa._dispatch_tool(
                    'mcp__actucore__arm__wave',
                    {'action': 'punch'},
                ))
                self.assertIn('[tool denied]', out_conflict)
                self.assertEqual(len(barrier_seen), 2)
                self.assertEqual(len(dispatched), 2)
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)
            if saved_layout is None:
                config.main.pop('canvas_layout', None)
            else:
                config.main['canvas_layout'] = saved_layout

    def test_unsplit_processor_hidden_system_actions_denied_by_arg_and_suffix(self):
        """回归 B2 补充：present_to_llm 滤掉的 processor 系统动作（stop/config 等）在执行期无论经 args['action'] 还是 __<action> 后缀均须拒绝。"""
        saved_reg = dict(mcp_client.registry)
        saved_layout = config.main.get('canvas_layout')
        barrier_seen = []
        dispatched = []

        def _fake_needs_barrier(tool_name, tool_args):
            barrier_seen.append((tool_name, dict(tool_args)))
            return (False, None)

        async def _fake_call_tool(tool_name, tool_args):
            dispatched.append((tool_name, dict(tool_args)))
            return {'ok': True}

        try:
            mcp_client.registry.clear()
            mcp_client.registry['actucore'] = {
                'online': True,
                'tool_meta': {
                    'mcp__actucore__arm': {
                        'type': 'processor',
                        'action_enum': ['start', 'stop', 'config', 'info', 'wave'],
                    },
                },
                'split_map': {},
                'schemas': {
                    'mcp__actucore__arm': {
                        'name': 'mcp__actucore__arm',
                        'parameters': {
                            'type': 'object',
                            'properties': {
                                'action': {
                                    'type': 'string',
                                    'enum': ['start', 'stop', 'config', 'info', 'wave'],
                                },
                            },
                        },
                    },
                },
            }
            config.main['canvas_layout'] = {
                'cards': [
                    {'id': 'core-1', 'mcpId': 'agentcore', 'toolName': 'decision_core'},
                    {'id': 'card-arm-1', 'mcpId': 'actucore', 'toolName': 'arm'},
                ],
                'execConnections': [
                    {'fromCardId': 'core-1', 'toCardId': 'card-arm-1', 'toMcpId': 'actucore', 'toToolName': 'arm'},
                ],
            }

            sa = Subagent(SubagentSpec(goal='wave arm', allow_mcp=True), agent_id='sa_b2_enum')
            sa._get_allowed_tools()
            self.assertEqual(sa._authorized_mcp_actions.get('mcp__actucore__arm'), {'wave'})

            with mock.patch.object(mcp_client, 'call_tool', side_effect=_fake_call_tool), \
                 mock.patch.object(_ev_llm, '_needs_barrier', side_effect=_fake_needs_barrier):
                # 1) 被 present_to_llm 隐藏的系统动作经 args['action'] 调用 → 拒绝，不进 barrier 也不调 call_tool
                out_arg_stop = asyncio.run(sa._dispatch_tool('mcp__actucore__arm', {'action': 'stop'}))
                self.assertIn('[tool denied]', out_arg_stop)
                out_arg_cfg = asyncio.run(sa._dispatch_tool('mcp__actucore__arm', {'action': 'config'}))
                self.assertIn('[tool denied]', out_arg_cfg)

                # 2) 被隐藏的系统动作经后缀 mcp__actucore__arm__stop / __config 调用 → 拒绝
                out_suf_stop = asyncio.run(sa._dispatch_tool('mcp__actucore__arm__stop', {}))
                self.assertIn('[tool denied]', out_suf_stop)
                out_suf_cfg = asyncio.run(sa._dispatch_tool('mcp__actucore__arm__config', {}))
                self.assertIn('[tool denied]', out_suf_cfg)
                self.assertEqual(barrier_seen, [])
                self.assertEqual(dispatched, [])

                # 3) 允许的用户动作 wave（无论经 args 还是后缀）均放行
                out_ok_arg = asyncio.run(sa._dispatch_tool('mcp__actucore__arm', {'action': 'wave'}))
                out_ok_suf = asyncio.run(sa._dispatch_tool('mcp__actucore__arm__wave', {}))
                self.assertIn('ok', out_ok_arg)
                self.assertIn('ok', out_ok_suf)
                self.assertEqual(len(dispatched), 2)
                self.assertEqual(dispatched[0][0], 'mcp__actucore__arm')
                self.assertEqual(dispatched[1][0], 'mcp__actucore__arm')
        finally:
            mcp_client.registry.clear()
            mcp_client.registry.update(saved_reg)
            if saved_layout is None:
                config.main.pop('canvas_layout', None)
            else:
                config.main['canvas_layout'] = saved_layout


if __name__ == '__main__':
    unittest.main()
