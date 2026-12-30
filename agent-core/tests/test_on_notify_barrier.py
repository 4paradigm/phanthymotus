"""
test_on_notify_barrier.py — on_notify must narrate, not interrupt.

Regression found on Tianyi: `_round_already_notified` recognised a "the LLM
already spoke this round" tool_call only by string-parsing its name
(`name.split('__')[-1] == 'tts'`) and its args (`action == 'speak'`). That
convention only holds for devices whose `tts` tool takes a bare `action`
argument. A device using `x-action-params` (Tianyi's `tts` splits into
`tts__speak` / `tts__interrupt` / ...) exposes the LLM-facing name
`mcp__<id>__tts__speak` with no `action` arg at all — the check never
matched, so on_notify treated every content-bearing round as "not yet
notified" and fired a second, redundant speak call on top of the LLM's own.

That second call went through `hooks.fire`, which — correctly for true
interrupt hooks (on_interrupt_*, e-stop) but not for narration — bypasses the
barrier entirely (`call_tool_direct`): no check that the mouth is already
busy, and no pending registration for the call it makes. So even with the
dedup fixed, on_notify could still talk over whatever's currently playing,
and the very next barrier-respecting tool call could talk over on_notify's
own narration right back.

Fixed by:
- `mcp_client.resolve_tool_binding` — resolve an LLM tool_call name back to
  (mcp_id, tool, action) through the registry's split_map/schemas, the same
  lookup on_notify's own dispatch needs, instead of guessing from the name.
- `_round_already_notified` — use that resolver plus
  `hooks.get_hook_for_binding` to check "did this round already exercise
  whatever on_notify would also fire", which works for both tool-naming
  conventions.
- `mcp_client.call_tool_hook(..., barrier_aware=True)` — skip the call if the
  tool's resource is already held by a pending action, and register any
  action_id it gets back as pending, same as a normal LLM-issued dispatch.
- `hooks.fire(..., barrier_aware=True)` — on_notify's call site opts into the
  above; on_interrupt_* call sites are unchanged (default False → bypass).

Run: cd agent-core && python3 -m pytest tests/test_on_notify_barrier.py
"""
import asyncio
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import mcp_client  # noqa: E402
import hooks  # noqa: E402
from event.llm import _round_already_notified  # noqa: E402


SPLIT_TOOL_META = {
    'type': 'actuator',
    'action_enum': None,
    'has_config_schema': False,
    'completion': {'actions': ['speak'], 'timeout': 180},
    'resource': frozenset({'mouth'}),
}


def _split_tts_registry():
    """A device whose `tts` tool is exposed pre-split, like Tianyi's."""
    return {
        'dev1': {
            'name': 'dev1', 'url': 'http://dev1', 'online': True,
            'tools': ['tts'],
            'schemas': {
                'mcp__dev1__tts__speak': {'name': 'mcp__dev1__tts__speak'},
                'mcp__dev1__tts__interrupt': {'name': 'mcp__dev1__tts__interrupt'},
            },
            'tool_meta': {
                'mcp__dev1__tts__speak': dict(SPLIT_TOOL_META),
                'mcp__dev1__tts__interrupt': {**SPLIT_TOOL_META, 'completion': None},
            },
            'split_map': {
                'mcp__dev1__tts__speak': {'tool': 'tts', 'action': 'speak'},
                'mcp__dev1__tts__interrupt': {'tool': 'tts', 'action': 'interrupt'},
            },
            'tool_groups': {'tts': ['mcp__dev1__tts__speak', 'mcp__dev1__tts__interrupt']},
            'input_schemas': {},
        },
    }


def _unsplit_tts_registry():
    """A device whose `tts` tool takes a bare `action` argument."""
    return {
        'dev2': {
            'name': 'dev2', 'url': 'http://dev2', 'online': True,
            'tools': ['tts'],
            'schemas': {'mcp__dev2__tts': {'name': 'mcp__dev2__tts'}},
            'tool_meta': {'mcp__dev2__tts': dict(SPLIT_TOOL_META)},
            'split_map': {},
            'tool_groups': {},
            'input_schemas': {},
        },
    }


class _RegistryFixture(unittest.TestCase):
    """Swap mcp_client.registry for a fixture, restore it after."""

    def setUp(self):
        self._saved_registry = dict(mcp_client.registry)
        self._saved_hooks = dict(hooks._registry)
        mcp_client.registry.clear()
        hooks._registry.clear()
        self._saved_pending = (
            dict(mcp_client._pending_actions), dict(mcp_client._pending_tools),
            dict(mcp_client._pending_resources), dict(mcp_client._pending_timeouts),
        )
        for d in (mcp_client._pending_actions, mcp_client._pending_tools,
                  mcp_client._pending_resources, mcp_client._pending_timeouts):
            d.clear()

    def tearDown(self):
        mcp_client.registry.clear()
        mcp_client.registry.update(self._saved_registry)
        hooks._registry.clear()
        hooks._registry.update(self._saved_hooks)
        targets = (mcp_client._pending_actions, mcp_client._pending_tools,
                   mcp_client._pending_resources, mcp_client._pending_timeouts)
        for d, saved in zip(targets, self._saved_pending):
            d.clear()
            d.update(saved)


class TestResolveToolBinding(_RegistryFixture):
    def test_split_tool_resolves_via_split_map(self):
        mcp_client.registry.update(_split_tts_registry())
        self.assertEqual(
            mcp_client.resolve_tool_binding('mcp__dev1__tts__speak', {'text': 'hi'}),
            ('dev1', 'tts', 'speak'))

    def test_unsplit_tool_resolves_via_args_action(self):
        mcp_client.registry.update(_unsplit_tts_registry())
        self.assertEqual(
            mcp_client.resolve_tool_binding('mcp__dev2__tts', {'action': 'speak', 'text': 'hi'}),
            ('dev2', 'tts', 'speak'))

    def test_unknown_name_is_none(self):
        mcp_client.registry.update(_unsplit_tts_registry())
        self.assertIsNone(mcp_client.resolve_tool_binding('mcp__dev2__nope', {}))


class TestRoundAlreadyNotified(_RegistryFixture):
    """The bug: split tool_calls never matched, so on_notify double-fired."""

    def test_split_speak_call_counts_as_notified(self):
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})
        tool_calls = [{'function': {
            'name': 'mcp__dev1__tts__speak',
            'arguments': json.dumps({'text': '马上就到'}),
        }}]
        self.assertTrue(_round_already_notified(tool_calls))

    def test_split_interrupt_call_does_not_count(self):
        """Calling a *different* action under the same base tool must not suppress notify."""
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})
        tool_calls = [{'function': {
            'name': 'mcp__dev1__tts__interrupt',
            'arguments': '{}',
        }}]
        self.assertFalse(_round_already_notified(tool_calls))

    def test_unsplit_speak_call_still_counts_as_notified(self):
        """The pre-fix convention must keep working, not just the fixed one."""
        mcp_client.registry.update(_unsplit_tts_registry())
        hooks.register('dev2', 'tts', {'on_notify': {'action': 'speak'}})
        tool_calls = [{'function': {
            'name': 'mcp__dev2__tts',
            'arguments': json.dumps({'action': 'speak', 'text': 'hi'}),
        }}]
        self.assertTrue(_round_already_notified(tool_calls))

    def test_no_tool_calls_is_not_notified(self):
        self.assertFalse(_round_already_notified([]))

    def test_unrelated_tool_call_is_not_notified(self):
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})
        tool_calls = [{'function': {'name': 'mcp__dev1__loco__navigate', 'arguments': '{}'}}]
        self.assertFalse(_round_already_notified(tool_calls))


class TestCallToolHookBarrierAware(_RegistryFixture):
    def test_skips_when_resource_busy(self):
        mcp_client.registry.update(_split_tts_registry())
        mcp_client._pending_actions['speak-1'] = asyncio.Event()
        mcp_client._pending_tools['speak-1'] = 'tts'
        mcp_client._pending_resources['speak-1'] = frozenset({'mouth'})

        called = []
        async def _direct(mcp_id, tool_name, args):
            called.append((mcp_id, tool_name, args))
            return {"state": "speaking", "action_id": "should-not-happen"}

        orig = mcp_client.call_tool_direct
        mcp_client.call_tool_direct = _direct
        try:
            out = asyncio.run(mcp_client.call_tool_hook(
                'dev1', 'tts', {'action': 'speak', 'text': 'hi'}, barrier_aware=True))
        finally:
            mcp_client.call_tool_direct = orig

        self.assertEqual(out, {"skipped": "resource busy"})
        self.assertEqual(called, [], 'must not have dispatched — mouth was busy')

    def test_registers_pending_when_it_dispatches(self):
        mcp_client.registry.update(_split_tts_registry())

        async def _direct(mcp_id, tool_name, args):
            return {"state": "speaking", "action_id": "notify-1"}

        orig = mcp_client.call_tool_direct
        mcp_client.call_tool_direct = _direct
        try:
            out = asyncio.run(mcp_client.call_tool_hook(
                'dev1', 'tts', {'action': 'speak', 'text': 'hi there'}, barrier_aware=True))
        finally:
            mcp_client.call_tool_direct = orig

        self.assertEqual(out['action_id'], 'notify-1')
        self.assertIn('notify-1', mcp_client._pending_actions)
        self.assertEqual(mcp_client._pending_tools['notify-1'], 'tts')
        self.assertEqual(mcp_client._pending_resources['notify-1'], frozenset({'mouth'}))
        # A subsequent barrier-respecting call for the same resource must now see it.
        self.assertEqual(mcp_client.conflicting_pending(frozenset({'mouth'})), ['notify-1'])

    def test_non_barrier_aware_bypasses_everything_unchanged(self):
        """Existing on_interrupt_* call sites must keep their old behaviour."""
        mcp_client.registry.update(_split_tts_registry())
        mcp_client._pending_actions['speak-1'] = asyncio.Event()
        mcp_client._pending_tools['speak-1'] = 'tts'
        mcp_client._pending_resources['speak-1'] = frozenset({'mouth'})

        called = []
        async def _direct(mcp_id, tool_name, args):
            called.append((mcp_id, tool_name, args))
            return {"state": "interrupted"}

        orig = mcp_client.call_tool_direct
        mcp_client.call_tool_direct = _direct
        try:
            out = asyncio.run(mcp_client.call_tool_hook(
                'dev1', 'tts', {'action': 'interrupt'}, barrier_aware=False))
        finally:
            mcp_client.call_tool_direct = orig

        self.assertEqual(out, {"state": "interrupted"})
        self.assertEqual(len(called), 1, 'must still dispatch immediately, busy or not')


class TestHooksFireBarrierAware(_RegistryFixture):
    def test_fire_barrier_aware_routes_through_call_tool_hook(self):
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})

        seen = {}
        async def _hook(mcp_id, tool_name, args, barrier_aware=False):
            seen['args'] = (mcp_id, tool_name, args, barrier_aware)
            return {"action_id": "notify-2"}

        orig = mcp_client.call_tool_hook
        mcp_client.call_tool_hook = _hook
        try:
            asyncio.run(hooks.fire('on_notify', {'text': '还在路上'}, barrier_aware=True))
        finally:
            mcp_client.call_tool_hook = orig

        self.assertEqual(seen['args'][0], 'dev1')
        self.assertEqual(seen['args'][1], 'tts')
        self.assertEqual(seen['args'][2]['action'], 'speak')
        self.assertEqual(seen['args'][2]['text'], '还在路上')
        self.assertTrue(seen['args'][3])

    def test_fire_default_still_bypasses(self):
        """on_interrupt_* callers that don't pass barrier_aware must be unaffected."""
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_interrupt_speak': {'action': 'interrupt'}})

        called = []
        async def _direct(mcp_id, tool_name, args):
            called.append((mcp_id, tool_name, args))
            return {"state": "interrupted"}

        orig = mcp_client.call_tool_direct
        mcp_client.call_tool_direct = _direct
        try:
            asyncio.run(hooks.fire('on_interrupt_speak'))
        finally:
            mcp_client.call_tool_direct = orig

        self.assertEqual(len(called), 1)


class TestContentIsNoLongerAutoBroadcast(_RegistryFixture):
    """content 自动播报已废除 —— 这几条是防止它被加回去的护栏。

    那条路径（llm.py 里的 `if text: ... hooks.fire('on_notify', {'text': text})`）在两个
    方面站不住：prompt 约束不住模型去写 content，而它真写了的时候那是内部推理，不是说给
    等着的人听的进度汇报。取而代之的是框架在连续沉默后生成的专门汇报
    （见 test_progress_narration.py）。

    _round_already_notified 保留，但职责从「去重」变成「本轮有没有面向用户的输出」。
    """

    def _round_loop_source(self):
        src = pathlib.Path(__file__).resolve().parents[1] / 'src' / 'event' / 'llm.py'
        return src.read_text()

    def test_content_is_not_wired_to_on_notify(self):
        """整个 llm.py 里唯一 fire on_notify 的地方必须是汇报器，不是 content。"""
        src = self._round_loop_source()
        self.assertNotIn("hooks.fire('on_notify', {'text': text}", src)
        # 汇报器那一处仍在：notify 从生成出来的 report 组装（error 只是附加位），
        # 播的从来不是模型的 content。
        self.assertIn("notify = {'text': report", src)
        self.assertIn("hooks.fire('on_notify', notify, barrier_aware=True)", src)
        # 真正发调用（await）的地方必须只有汇报器一处 —— 别处再加调用点这里先红。
        self.assertEqual(src.count("await hooks.fire('on_notify'"), 1)

    def test_agent_thought_still_pushed(self):
        """仪表盘仍要看到模型在想什么 —— 只是不再念出来。"""
        self.assertIn("'type': 'agent_thought'", self._round_loop_source())

    def test_dedup_helper_still_resolves_both_naming_conventions(self):
        """_round_already_notified 换了用途，解析行为不能跟着退化。

        split（x-action-params）和 unsplit 两种命名都要认 —— 认不出来就会把「模型刚
        自己说完话」这一轮误判成沉默，计数器不清零，框架跟着再播一遍。
        """
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})
        self.assertTrue(_round_already_notified([{
            'function': {'name': 'mcp__dev1__tts__speak',
                         'arguments': json.dumps({'text': 'hi'})}}]))

        mcp_client.registry.update(_unsplit_tts_registry())
        hooks.register('dev2', 'tts', {'on_notify': {'action': 'speak'}})
        self.assertTrue(_round_already_notified([{
            'function': {'name': 'mcp__dev2__tts',
                         'arguments': json.dumps({'action': 'speak', 'text': 'hi'})}}]))

    def test_non_notify_tool_is_not_an_interaction(self):
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})
        self.assertFalse(_round_already_notified([{
            'function': {'name': 'mcp__dev1__tts__interrupt', 'arguments': '{}'}}]))
        self.assertFalse(_round_already_notified([]))


class TestNoOutputGuard(_RegistryFixture):
    """哑火护栏：整个 turn 一次都没出声就别让它这么结束。

    废除 content 自动播报的直接后果 —— 以前「只写 content 就 finish」还能被自动播报救
    回来，现在这种 turn 会彻底没声，而它恰恰是最常见的短问答形态。
    """

    def test_retry_message_names_the_actual_problem(self):
        from event.llm import _NO_OUTPUT_RETRY_MESSAGE as m
        self.assertIn('source=no_output', m)
        # 要说清"用户什么也没听到"，而不是含糊的"请调用工具"。
        self.assertIn('用户什么也没听到', m)
        # 也要给"这句话本来就不用说出口"留出路，否则模型会被逼着念内部推理。
        self.assertIn('finish', m)

    def test_interaction_is_recorded_before_the_finish_check(self):
        """`speak(...) + finish()` 同轮是常见形状。

        交互状态的更新如果只在循环体末尾（计数器那段），finish 分支看到的
        _turn_interacted 还是本轮开始时的 False，护栏就会在一个明明说过话的 turn 上
        凭空多插一轮 —— 机器人说完"好了"之后又被追问一句"你还没说出口"。
        """
        src = (pathlib.Path(__file__).resolve().parents[1]
               / 'src' / 'event' / 'llm.py').read_text()
        early = src.index('if _notified_by_tool or _channel_replied:\n                _turn_interacted = True')
        finish_check = src.index('if _turn_ends_on_finish(')
        self.assertLess(early, finish_check)

    def test_guard_is_one_shot_by_construction(self):
        """只触发一次 —— 模型顽固不调工具时不能变成死循环。"""
        src = (pathlib.Path(__file__).resolve().parents[1]
               / 'src' / 'event' / 'llm.py').read_text()
        guard = src[src.index('async def _no_output_guard'):]
        guard = guard[:guard.index('\n        while True:')]
        self.assertIn('nonlocal _no_output_retried', guard)
        self.assertIn('if _no_output_retried or _turn_interacted or not text:', guard)
        self.assertIn('_no_output_retried = True', guard)


class TestUserFacingToolCall(_RegistryFixture):
    """确认 `agent_reply` 只在面向用户的调用真正派发成功后才发出，拒绝/失败绝不误报 REPLY。"""

    def test_channel_reply_and_on_notify_are_user_facing(self):
        from event.llm import _is_user_facing_tool_call
        self.assertTrue(_is_user_facing_tool_call(
            'mcp__channel__channel_reply', {'text': '收到'}))

        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})
        self.assertTrue(_is_user_facing_tool_call(
            'mcp__dev1__tts__speak', {'text': '前面有一张桌子'}))
        self.assertFalse(_is_user_facing_tool_call(
            'mcp__dev1__tts__interrupt', {}))

        mcp_client.registry.update(_unsplit_tts_registry())
        hooks.register('dev2', 'tts', {'on_notify': {'action': 'speak'}})
        self.assertTrue(_is_user_facing_tool_call(
            'mcp__dev2__tts', {'action': 'speak', 'text': '你好'}))
        self.assertFalse(_is_user_facing_tool_call(
            'mcp__dev2__tts', {'action': 'status'}))

    def test_successful_user_facing_dispatch_emits_agent_reply_post_dispatch(self):
        llm_mod = sys.modules['event.llm']
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})

        emitted = []

        async def _capture(ev):
            # Must be JSON-serializable even if internal `_`-prefixed keys were present.
            json.dumps(ev, ensure_ascii=False)
            emitted.append(ev)

        async def _scenario():
            args = {'text': '前面有一张桌子', '_trace_id': 't1', '_cancel_event': asyncio.Event()}
            is_uf = llm_mod._is_user_facing_tool_call('mcp__dev1__tts__speak', args)
            self.assertTrue(is_uf)
            with mock.patch.object(llm_mod, 'push_event', side_effect=_capture):
                await llm_mod._push_tool_call_activity(
                    'mcp__dev1__tts__speak', args, is_user_facing=is_uf)
                await llm_mod._push_tool_result_activity(
                    'mcp__dev1__tts__speak', args, '{"ok": true}', is_user_facing=is_uf)

        asyncio.run(_scenario())

        self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'agent_reply', 'mcp_result'])
        # Pre-dispatch mcp_call must NOT claim delivered user_facing reply
        self.assertTrue(emitted[0]['payload'].get('reply_attempt'))
        self.assertNotIn('user_facing', emitted[0]['payload'])
        # Delivered agent_reply carries clean public args and extracted reply text
        self.assertEqual(emitted[1]['mcp_id'], 'dev1')
        self.assertEqual(emitted[1]['payload']['text'], '前面有一张桌子')
        self.assertEqual(emitted[1]['payload']['args'], {'text': '前面有一张桌子'})

    def test_rejected_restricted_or_failed_user_facing_calls_never_emit_agent_reply(self):
        llm_mod = sys.modules['event.llm']
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})

        failure_cases = [
            # Rejected bot-triggered channel_reply (llm.py source_message_id guard)
            ('mcp__channel__channel_reply', {'text': '试图跨会话回复'},
             'Error: bot-triggered replies must use the current source_message_id and cannot send files.'),
            # Tool-restricted turn rejection
            ('mcp__dev1__tts__speak', {'text': '受限回复'},
             'Error: this turn is tool-restricted (a viewer-role source) and cannot call mutating tools.'),
            # Failed on_notify TTS device call (JSON error string)
            ('mcp__dev1__tts__speak', {'text': '设备离线'},
             '{"ok": false, "error": "speaker offline"}'),
            # Barrier cancelled / not_dispatched dict
            ('mcp__dev1__tts__speak', {'text': '被打断'},
             {'status': 'not_dispatched', 'reason': 'cancelled'}),
            # Resource busy skip
            ('mcp__dev1__tts__speak', {'text': '忙跳过'},
             '{"skipped": "resource busy"}'),
            # Plain-string regressions for ordinary mcp_client failure strings
            ('mcp__dev1__tts__speak', {'text': '参数错'},
             "参数校验失败: 'text' is a required property"),
            ('mcp__dev1__tts__speak', {'text': '未配置'},
             '[tts] 尚未配置：缺少 api_key，请先在设备面板中填写后再启动。'),
            ('mcp__dev1__tts__speak', {'text': '超时'},
             '[tts] MCP 调用超时（30s），设备可能正在执行耗时操作。请稍后重试。'),
            ('mcp__dev1__tts__speak', {'text': '调用失败'},
             '[tts] 调用失败（-32000）：device busy。此次调用未执行任何动作。'),
            # None result
            ('mcp__dev1__tts__speak', {'text': '空返回'}, None),
        ]

        async def _scenario():
            for tool_name, args, result in failure_cases:
                emitted = []

                async def _capture(ev):
                    emitted.append(ev)

                is_uf = llm_mod._is_user_facing_tool_call(tool_name, args)
                self.assertTrue(is_uf, f'expected {tool_name} to be user-facing')
                with mock.patch.object(llm_mod, 'push_event', side_effect=_capture):
                    await llm_mod._push_tool_call_activity(tool_name, args, is_user_facing=is_uf)
                    await llm_mod._push_tool_result_activity(tool_name, args, result, is_user_facing=is_uf)

                types = [e['type'] for e in emitted]
                self.assertEqual(
                    types, ['mcp_call', 'mcp_result'],
                    f'failed/rejected call {tool_name} with result={result!r} must not emit agent_reply')
                self.assertTrue(
                    emitted[1]['payload'].get('is_error'),
                    f'failed call {tool_name} should mark mcp_result.is_error=True')

        asyncio.run(_scenario())

    def test_real_mcp_client_call_tool_failures_suppress_agent_reply(self):
        """Exercise real `mcp_client.call_tool()` failure branches (schema
        validation, missing config, timeout, JSON-RPC error, MCP isError) and
        verify each returns `ToolCallError`, suppresses `agent_reply`, and marks
        `mcp_result` as `is_error=True`."""
        llm_mod = sys.modules['event.llm']
        entry = _split_tts_registry()['dev1']
        entry['input_schemas'] = {
            'mcp__dev1__tts__speak': {
                'type': 'object',
                'properties': {
                    'action': {'type': 'string'},
                    'text': {'type': 'string'},
                },
                'required': ['text'],
            },
        }
        entry['tool_meta']['mcp__dev1__tts__speak']['has_config_schema'] = True
        mcp_client.registry['dev1'] = entry
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})

        async def _run_and_collect(full_name, args):
            emitted = []

            async def _capture(ev):
                emitted.append(ev)

            is_uf = llm_mod._is_user_facing_tool_call(full_name, args)
            with mock.patch.object(llm_mod, 'push_event', side_effect=_capture):
                await llm_mod._push_tool_call_activity(full_name, args, is_user_facing=is_uf)
                result = await mcp_client.call_tool(full_name, dict(args))
                await llm_mod._push_tool_result_activity(full_name, args, result, is_user_facing=is_uf)
            return result, emitted

        async def _scenario():
            # 1) Schema validation failure (`参数校验失败: ...`)
            res, emitted = await _run_and_collect('mcp__dev1__tts__speak', {})
            self.assertIsInstance(res, mcp_client.ToolCallError)
            self.assertIn('参数校验失败', res)
            self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'mcp_result'])
            self.assertTrue(emitted[-1]['payload'].get('is_error'))

            # 2) Unconfigured start failure (`[tts] 尚未配置...`)
            mcp_client.registry['dev1']['split_map']['mcp__dev1__tts__start'] = {
                'tool': 'tts', 'action': 'start',
            }
            mcp_client.registry['dev1']['tool_meta']['mcp__dev1__tts__start'] = {
                'has_config_schema': True,
            }
            hooks.register('dev1', 'tts', {'on_notify': {'action': 'start'}})
            with mock.patch.object(mcp_client, '_get_tool_config', return_value=None), \
                 mock.patch('tool_config.find_tool', return_value={}), \
                 mock.patch('tool_config.missing_required_config', return_value=['api_key']):
                res, emitted = await _run_and_collect('mcp__dev1__tts__start', {'text': 'hi'})
            self.assertIsInstance(res, mcp_client.ToolCallError)
            self.assertIn('尚未配置', res)
            self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'mcp_result'])
            self.assertTrue(emitted[-1]['payload'].get('is_error'))

            # Restore on_notify -> speak for runtime transport tests
            hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})

            # 3) Timeout (`[tts] MCP 调用超时...`)
            with mock.patch.object(mcp_client, '_jrpc', side_effect=asyncio.TimeoutError()):
                res, emitted = await _run_and_collect('mcp__dev1__tts__speak', {'text': '你好'})
            self.assertIsInstance(res, mcp_client.ToolCallError)
            self.assertIn('MCP 调用超时', res)
            self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'mcp_result'])
            self.assertTrue(emitted[-1]['payload'].get('is_error'))

            # 4) JSON-RPC error (`[tts] 调用失败...`)
            jrpc_err = {mcp_client.JRPC_ERROR_KEY: {'code': -32000, 'message': 'speaker busy'}}
            with mock.patch.object(mcp_client, '_jrpc', new=mock.AsyncMock(return_value=jrpc_err)):
                res, emitted = await _run_and_collect('mcp__dev1__tts__speak', {'text': '你好'})
            self.assertIsInstance(res, mcp_client.ToolCallError)
            self.assertIn('调用失败', res)
            self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'mcp_result'])
            self.assertTrue(emitted[-1]['payload'].get('is_error'))

            # 5) MCP tools/call result with isError=True
            is_err = {'content': [{'type': 'text', 'text': 'audio device disconnected'}], 'isError': True}
            with mock.patch.object(mcp_client, '_jrpc', new=mock.AsyncMock(return_value=is_err)):
                res, emitted = await _run_and_collect('mcp__dev1__tts__speak', {'text': '你好'})
            self.assertIsInstance(res, mcp_client.ToolCallError)
            self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'mcp_result'])
            self.assertTrue(emitted[-1]['payload'].get('is_error'))

            # 6) Successful call emits agent_reply and keeps mcp_result non-error
            ok_resp = {'content': [{'type': 'text', 'text': '{"ok": true}'}]}
            with mock.patch.object(mcp_client, '_jrpc', new=mock.AsyncMock(return_value=ok_resp)):
                res, emitted = await _run_and_collect('mcp__dev1__tts__speak', {'text': '你好'})
            self.assertNotIsInstance(res, mcp_client.ToolCallError)
            self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'agent_reply', 'mcp_result'])
            self.assertEqual(emitted[1]['payload']['text'], '你好')
            self.assertNotIn('is_error', emitted[2]['payload'])

        asyncio.run(_scenario())

    def test_non_user_facing_tool_never_emits_agent_reply_or_reply_attempt(self):
        llm_mod = sys.modules['event.llm']
        mcp_client.registry.update(_split_tts_registry())
        hooks.register('dev1', 'tts', {'on_notify': {'action': 'speak'}})

        emitted = []

        async def _capture(ev):
            emitted.append(ev)

        async def _scenario():
            args = {'resolution': '720p'}
            is_uf = llm_mod._is_user_facing_tool_call('mcp__cam__capture', args)
            self.assertFalse(is_uf)
            with mock.patch.object(llm_mod, 'push_event', side_effect=_capture):
                await llm_mod._push_tool_call_activity('mcp__cam__capture', args, is_user_facing=is_uf)
                await llm_mod._push_tool_result_activity('mcp__cam__capture', args, '{"ok": true}', is_user_facing=is_uf)

        asyncio.run(_scenario())

        self.assertEqual([e['type'] for e in emitted], ['mcp_call', 'mcp_result'])
        self.assertNotIn('reply_attempt', emitted[0]['payload'])

    def test_dispatch_emits_reply_only_after_guards_and_execution(self):
        """Pin dispatch ordering: `_push_tool_result_activity` must run after all
        restriction guards and `mcp_client.call_tool`, never pre-dispatch."""
        src = (pathlib.Path(__file__).resolve().parents[1]
               / 'src' / 'event' / 'llm.py').read_text(encoding='utf-8')
        body = src[src.index('async def _dispatch(call: dict) -> dict:'):]
        pre = body.index('_push_tool_call_activity(')
        bot_guard = body.index('_bot_channel_reply_allowed(')
        exec_call = body.index('await mcp_client.call_tool(')
        post = body.index('_push_tool_result_activity(')
        self.assertLess(pre, bot_guard)
        self.assertLess(bot_guard, exec_call)
        self.assertLess(exec_call, post)


if __name__ == '__main__':
    unittest.main()
