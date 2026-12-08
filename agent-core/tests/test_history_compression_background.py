"""turn 结束时的历史压缩放到后台跑，不挡下一个事件。

U1 前台现场：压缩是两次串行 LLM 调用（摘要 + 合并旧摘要），每次 16–46 s；原来在
`_one_turn` 末尾同步 `await`，这段时间主循环停着，访客说话只能排队（实测 8–17 s，
最长 57 s）。而且压回 max_kept 轮之后再来 3 轮就又触发，3 分钟压了 3 次。

这个文件钉住：
1. background=True 时 `_maybe_compress` 立刻返回，压缩在后台完成；
2. 压缩期间新增的轮次不会被写回时丢掉；
3. 压到 compress_keep_turns 轮，给下一次压缩留出间隔；
4. 新旧摘要拼起来放得下就不再调 LLM 重写；
5. 同一时间只跑一个后台压缩，清空历史会停掉它且不写回；
6. 服务关闭（退出 Event 上下文）时取消并等待在跑的后台压缩；
7. 压缩进行中，还没进摘要的轮次不会从下一轮的 prompt 里消失。

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_history_compression_background.py
"""
import asyncio
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import event  # noqa: E402,F401

llm_mod = sys.modules['event.llm']


def _turn(i: int) -> list[dict]:
    return [{'role': 'user', 'content': f'访客第 {i} 句'},
            {'role': 'assistant', 'content': f'回答 {i}'}]


class _Patched:
    """临时替换模块里的 _compress_turns / _rewrite_summary。"""

    def __init__(self, compress, rewrite=None):
        self._compress, self._rewrite = compress, rewrite

    def __enter__(self):
        self._saved = llm_mod._compress_turns, llm_mod._rewrite_summary
        llm_mod._compress_turns = self._compress
        if self._rewrite is not None:
            llm_mod._rewrite_summary = self._rewrite
        return self

    def __exit__(self, *exc):
        llm_mod._compress_turns, llm_mod._rewrite_summary = self._saved


class BackgroundCompressionTest(unittest.IsolatedAsyncioTestCase):
    async def test_returns_before_compression_finishes(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]
        release = asyncio.Event()
        started = asyncio.Event()

        async def compress(turns):
            started.set()
            await release.wait()
            return '[历史摘要] 前几位访客'

        with _Patched(compress):
            await asyncio.wait_for(ev._maybe_compress(background=True), timeout=1)
            await asyncio.wait_for(started.wait(), timeout=1)
            # 压缩还卡着，turn 已经可以结束；历史此时原样不动
            self.assertEqual(len(ev._turns), 17)
            self.assertIsNone(ev._summary)
            release.set()
            await asyncio.wait_for(ev._compress_task, timeout=1)

        self.assertEqual(ev._summary, '[历史摘要] 前几位访客')
        self.assertEqual(len(ev._turns), 10)

    async def test_turns_added_during_compression_survive(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]
        release = asyncio.Event()

        async def compress(turns):
            await release.wait()
            return '摘要'

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await asyncio.sleep(0)
            # 压缩进行中又结束了两轮；其中一次还触发了 _save_current_turn 式的头部裁剪
            new_a, new_b = _turn(100), _turn(101)
            ev._turns.append(new_a)
            ev._turns = ev._turns[1:]
            ev._turns.append(new_b)
            release.set()
            await ev._compress_task

        self.assertIs(ev._turns[-1], new_b)
        self.assertIs(ev._turns[-2], new_a)
        self.assertEqual(len(ev._turns), 12, '保留的 10 轮 + 压缩期间新增的 2 轮')
        self.assertEqual(ev._turns[0][0]['content'], '访客第 7 句')

    async def test_only_one_compression_in_flight(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]
        release = asyncio.Event()
        calls = []

        async def compress(turns):
            calls.append(len(turns))
            await release.wait()
            return '摘要'

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            first = ev._compress_task
            await asyncio.sleep(0)
            ev._turns.append(_turn(17))
            await ev._maybe_compress(background=True)
            self.assertIs(ev._compress_task, first)
            release.set()
            await first

        self.assertEqual(calls, [7])

    async def test_clear_during_background_compression_writes_nothing_back(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]
        ev._summary = '旧摘要'
        started = asyncio.Event()

        async def compress(turns):
            started.set()
            await asyncio.Event().wait()   # 一直挂着，直到被取消
            return '不该出现'

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            task = ev._compress_task
            await started.wait()
            ev.forget_conversation()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(ev._turns, [])
        self.assertIsNone(ev._summary)
        self.assertIsNone(ev._compress_task)

    async def test_failure_in_background_keeps_history(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]

        async def compress(turns):
            raise RuntimeError('router down')

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await ev._compress_task     # 异常在任务里被记下，不往外抛

        self.assertEqual(len(ev._turns), 17)
        self.assertIsNone(ev._summary)


class ShutdownTest(unittest.IsolatedAsyncioTestCase):
    async def test_exiting_the_event_context_cancels_and_awaits_compression(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]
        started = asyncio.Event()
        cancelled = []

        async def compress(turns):
            started.set()
            try:
                await asyncio.Event().wait()   # 一直挂着，模拟还在等 LLM
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            return '不该出现'

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            task = ev._compress_task
            await started.wait()
            await asyncio.wait_for(ev.__aexit__(None, None, None), timeout=1)

        self.assertTrue(task.done(), '退出时后台压缩还挂着')
        self.assertEqual(cancelled, [True])
        self.assertIsNone(ev._compress_task)
        self.assertEqual(len(ev._turns), 17)
        self.assertIsNone(ev._summary)

    async def test_exit_without_compression_is_fine(self):
        ev = llm_mod.Event()
        await asyncio.wait_for(ev.__aexit__(None, None, None), timeout=1)
        self.assertIsNone(ev._compress_task)


def _history_text(ev) -> str:
    return '\n'.join(m['content'] for m in ev._build_history()
                     if isinstance(m.get('content'), str))


class HistoryVisibleDuringCompressionTest(unittest.IsolatedAsyncioTestCase):
    async def test_no_turn_drops_out_of_the_prompt_while_compression_runs(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]
        release = asyncio.Event()

        async def compress(turns):
            await release.wait()
            return '[历史摘要] 前七位访客'

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await asyncio.sleep(0)
            # 压缩还没回来：17 轮里最早的 3 轮原本会被 14 轮窗口切掉
            text = _history_text(ev)
            for i in range(17):
                self.assertIn(f'访客第 {i} 句', text)
            # 压缩期间又来了两轮，窗口继续覆盖全部未压缩的轮次
            ev._turns += [_turn(100), _turn(101)]
            text = _history_text(ev)
            for i in list(range(17)) + [100, 101]:
                self.assertIn(f'访客第 {i} 句', text)

            release.set()
            await ev._compress_task

        # 摘要写回后：被压缩的 7 轮由摘要代表，其余轮次仍在
        text = _history_text(ev)
        self.assertIn('[历史摘要] 前七位访客', text)
        for i in range(7):
            self.assertNotIn(f'访客第 {i} 句', text)
        for i in list(range(7, 17)) + [100, 101]:
            self.assertIn(f'访客第 {i} 句', text)

    def test_window_is_unchanged_when_no_compression_is_running(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(16)]
        text = _history_text(ev)
        # 没有压缩在跑时保持原来的 tier1 + tier2 窗口
        self.assertNotIn('访客第 0 句', text)
        self.assertNotIn('访客第 1 句', text)
        self.assertIn('访客第 2 句', text)


class CompressionSpacingTest(unittest.IsolatedAsyncioTestCase):
    async def test_compresses_down_to_keep_turns_not_max_kept(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(17)]

        async def compress(turns):
            return '摘要'

        with _Patched(compress):
            await ev._maybe_compress()
            self.assertEqual(len(ev._turns), 10)
            # 再来 6 轮仍不到触发线（> tier1 + tier2 + 2），不该再压
            ev._turns += [_turn(100 + i) for i in range(6)]
            summary_before = ev._summary
            await ev._maybe_compress()
            self.assertEqual(len(ev._turns), 16)
            self.assertEqual(ev._summary, summary_before)

    async def test_no_compression_below_threshold(self):
        ev = llm_mod.Event()
        ev._turns = [_turn(i) for i in range(16)]

        async def compress(turns):
            raise AssertionError('不该压缩')

        with _Patched(compress):
            await ev._maybe_compress(background=True)
        self.assertIsNone(ev._compress_task)


class MergeSummaryTest(unittest.IsolatedAsyncioTestCase):
    async def test_short_summaries_are_concatenated_without_llm(self):
        async def rewrite(old, new, budget):
            raise AssertionError('放得下时不该调 LLM 重写')

        with _Patched(llm_mod._compress_turns, rewrite):
            merged = await llm_mod._merge_summary('[历史摘要] 旧', '[历史摘要] 新', 5000)
        self.assertEqual(merged, '[历史摘要] 旧\n[历史摘要] 新')

    async def test_over_budget_falls_back_to_rewrite(self):
        seen = []

        async def rewrite(old, new, budget):
            seen.append(budget)
            return '[历史摘要] 重写后'

        with _Patched(llm_mod._compress_turns, rewrite):
            merged = await llm_mod._merge_summary('旧' * 4000, '新' * 2000, 5000)
        self.assertEqual(merged, '[历史摘要] 重写后')
        self.assertEqual(seen, [5000])


if __name__ == '__main__':
    unittest.main()
