"""主对话历史：后台压缩、不丢轮次、落库不覆盖、重启接得上。

U1 前台现场：
- 压缩原来在 `_one_turn` 末尾同步 `await`，两次串行 LLM 调用 16–46 s，这段时间主循环
  停着，访客说话排队 8–17 s，最长 57 s。
- 落库的 turn_index 取 len(_turns)，压缩 / 裁剪 / 重启后回退，save_turn 又按序号覆盖
  写：一个 23 小时的会话库里只剩 21 行，前一天的访客对话被覆盖掉，search_history 搜不到。
- rolling summary 不落盘：重启前摘要 1976 字，重启后从 552 字重新攒。

这个文件钉住：
1. background=True 时 `_maybe_compress` 立刻返回，压缩在后台完成，同一时间只跑一个；
2. 压缩期间新增的轮次不会被写回时丢掉；清空历史会停掉压缩且不写回；退出时取消并等待；
3. 只压可见窗口（tier1 + tier2）之外的轮次，模型看到的未压缩轮次从不少于这个窗口，
   而且窗口和摘要之间没有缺口；
4. 压缩失败什么都不删，退避后再试；旧摘要不会因为重写失败被丢掉；
5. turn_index 单调递增，库里行数等于轮数；摘要和覆盖到的序号落库，续跑能接上；
   摘要在线程里落库，SQLite 慢的时候不卡主循环；落库失败就不从内存删轮次，退避后再压；
   摘要没落进库（写失败、或这批轮次没有会话/序号）就不删；被取消的压缩晚到的写库
   盖不掉更新的摘要；摘要覆盖过的序号重启后不会再发出去；只有摘要、没有行的会话也能续跑；
6. 新旧摘要拼起来放得下就不再调 LLM 重写。

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_history_compression_background.py
"""
import asyncio
import os
import pathlib
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import event  # noqa: E402,F401
import chat_history  # noqa: E402
from config import _get_conn  # noqa: E402

llm_mod = sys.modules['event.llm']

# 默认 tier1 = 6、tier2 = 8、compress_chunk_turns = 6：窗口外攒够 6 轮（共 20 轮）就压，压掉窗口外的部分
WINDOW = 14
TRIGGER = 20


def _turn(i: int) -> list[dict]:
    return [{'role': 'user', 'content': f'访客第 {i} 句'},
            {'role': 'assistant', 'content': f'回答 {i}'}]


def _seed(ev, n: int) -> None:
    """像线上那样攒 n 轮：每轮落库、分到 turn_index。只有这样的轮次才能被压进落库的摘要。"""
    for i in range(n):
        _run_turn(ev, i)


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


class _FakeClient:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    async def call(self, **kw):
        if self.error:
            raise self.error
        return self.result


class _ClientPatched:
    def __init__(self, fake):
        self.fake = fake

    def __enter__(self):
        self.saved = llm_mod.client
        llm_mod.client = self.fake

    def __exit__(self, *exc):
        llm_mod.client = self.saved


def _history_text(ev) -> str:
    return '\n'.join(m['content'] for m in ev._build_history()
                     if isinstance(m.get('content'), str))


class BackgroundCompressionTest(unittest.IsolatedAsyncioTestCase):
    async def test_returns_before_compression_finishes(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)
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
            self.assertEqual(len(ev._turns), TRIGGER)
            self.assertIsNone(ev._summary)
            release.set()
            await asyncio.wait_for(ev._compress_task, timeout=1)

        self.assertEqual(ev._summary, '[历史摘要] 前几位访客')
        self.assertEqual(len(ev._turns), WINDOW)

    async def test_turns_added_during_compression_survive(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)
        release = asyncio.Event()

        async def compress(turns):
            await release.wait()
            return '摘要'

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await asyncio.sleep(0)
            new_a, new_b = _turn(100), _turn(101)
            ev._turns += [new_a, new_b]
            release.set()
            await ev._compress_task

        self.assertIs(ev._turns[-1], new_b)
        self.assertIs(ev._turns[-2], new_a)
        self.assertEqual(len(ev._turns), WINDOW + 2)
        self.assertEqual(ev._turns[0][0]['content'], f'访客第 {TRIGGER - WINDOW} 句')

    async def test_only_one_compression_in_flight(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)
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
            _run_turn(ev, TRIGGER)
            await ev._maybe_compress(background=True)
            self.assertIs(ev._compress_task, first)
            release.set()
            await first

        self.assertEqual(calls, [TRIGGER - WINDOW])

    async def test_clear_during_background_compression_writes_nothing_back(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)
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


class FailureTest(unittest.IsolatedAsyncioTestCase):
    async def test_failed_compression_keeps_every_turn_and_backs_off(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)
        calls = []

        async def compress(turns):
            calls.append(len(turns))
            return None   # _compress_turns 失败时的返回值

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await ev._compress_task
            self.assertEqual(len(ev._turns), TRIGGER)
            self.assertIsNone(ev._summary)
            self.assertGreater(ev._compress_retry_at, time.time())
            # 退避期内不再发起
            _run_turn(ev, TRIGGER)
            await ev._maybe_compress(background=True)
            self.assertEqual(calls, [TRIGGER - WINDOW])
            # 退避到期后再试
            ev._compress_retry_at = 0.0
            await ev._maybe_compress(background=True)
            await ev._compress_task
        self.assertEqual(len(calls), 2)
        # 没压下来的轮次一直都在 prompt 里
        text = _history_text(ev)
        for i in range(TRIGGER + 1):
            self.assertIn(f'访客第 {i} 句', text)

    async def test_exception_in_background_keeps_history(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)

        async def compress(turns):
            raise RuntimeError('router down')

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await ev._compress_task     # 异常在任务里被记下，不往外抛

        self.assertEqual(len(ev._turns), TRIGGER)
        self.assertIsNone(ev._summary)

    async def test_compress_turns_returns_none_instead_of_a_placeholder(self):
        with _ClientPatched(_FakeClient(error=RuntimeError('timeout'))):
            self.assertIsNone(await llm_mod._compress_turns([_turn(0)]))
        with _ClientPatched(_FakeClient(result={'content': '  '})):
            self.assertIsNone(await llm_mod._compress_turns([_turn(0)]))

    async def test_failed_rewrite_keeps_the_old_summary(self):
        with _ClientPatched(_FakeClient(error=RuntimeError('timeout'))):
            merged = await llm_mod._rewrite_summary('旧摘要', '新摘要', 10)
        self.assertIn('旧摘要', merged)
        self.assertIn('新摘要', merged)


class ShutdownTest(unittest.IsolatedAsyncioTestCase):
    async def test_exiting_the_event_context_cancels_and_awaits_compression(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)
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
        self.assertEqual(len(ev._turns), TRIGGER)
        self.assertIsNone(ev._summary)

    async def test_exit_without_compression_is_fine(self):
        ev = llm_mod.Event()
        await asyncio.wait_for(ev.__aexit__(None, None, None), timeout=1)
        self.assertIsNone(ev._compress_task)


class VisibleHistoryTest(unittest.IsolatedAsyncioTestCase):
    def test_every_uncompressed_turn_is_in_the_prompt(self):
        # 以前窗口只取最近 14 轮，第 15、16 轮既不在窗口里也还没进摘要
        ev = llm_mod.Event()
        _seed(ev, TRIGGER - 1)
        text = _history_text(ev)
        for i in range(TRIGGER - 1):
            self.assertIn(f'访客第 {i} 句', text)

    async def test_no_turn_drops_out_while_compression_runs(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)
        release = asyncio.Event()

        async def compress(turns):
            await release.wait()
            return '[历史摘要] 前六位访客'

        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await asyncio.sleep(0)
            ev._turns += [_turn(100), _turn(101)]
            text = _history_text(ev)
            for i in list(range(TRIGGER)) + [100, 101]:
                self.assertIn(f'访客第 {i} 句', text)
            release.set()
            await ev._compress_task

        text = _history_text(ev)
        self.assertIn('[历史摘要] 前六位访客', text)
        for i in range(TRIGGER - WINDOW):
            self.assertNotIn(f'访客第 {i} 句', text)
        for i in list(range(TRIGGER - WINDOW, TRIGGER)) + [100, 101]:
            self.assertIn(f'访客第 {i} 句', text)

    async def test_compression_never_shrinks_the_visible_window(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER)

        async def compress(turns):
            return '摘要'

        with _Patched(compress):
            await ev._maybe_compress()
            self.assertEqual(len(ev._turns), WINDOW)
            # 窗口之外还没攒够一块，不再压
            ev._turns += [_turn(100 + i) for i in range(5)]
            await ev._maybe_compress()
            self.assertEqual(len(ev._turns), WINDOW + 5)
            # 攒够 compress_chunk_turns（6）轮就压，不多等一轮
            _run_turn(ev, 105)
            await ev._maybe_compress()
            self.assertEqual(len(ev._turns), WINDOW)

    async def test_no_compression_below_threshold(self):
        ev = llm_mod.Event()
        _seed(ev, TRIGGER - 1)

        async def compress(turns):
            raise AssertionError('不该压缩')

        with _Patched(compress):
            await ev._maybe_compress(background=True)
        self.assertIsNone(ev._compress_task)


def _run_turn(ev, i: int, *, flushes: int = 1) -> None:
    """像 run_forever 那样跑一轮：开头清本轮序号，进行中落盘几次，结束时保存。"""
    ev._current_index = None
    ev._current_turn = [{'role': 'user', 'content': f'访客第 {i} 句'}]
    for _ in range(flushes):
        ev._flush_current_turn({'text': f'访客第 {i} 句'})
    ev._current_turn.append({'role': 'assistant', 'content': f'回答 {i}'})
    ev._save_current_turn({'text': f'访客第 {i} 句'})


def _rows(sid: str) -> list[tuple[int, str]]:
    with _get_conn() as conn:
        rows = conn.execute(
            'SELECT turn_index, messages FROM chat_messages WHERE session_id=? ORDER BY turn_index',
            (sid,)).fetchall()
    return [(r[0], r[1]) for r in rows]


class PersistenceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        chat_history.clear_all()

    async def test_long_session_keeps_every_turn_and_resumes_where_it_left_off(self):
        ev = llm_mod.Event()
        summaries = []

        async def compress(turns):
            text = '、'.join(t[0]['content'] for t in turns)
            summaries.append(text)
            return f'[摘要] {text}'

        with _Patched(compress):
            for i in range(60):
                _run_turn(ev, i, flushes=2)
                await ev._maybe_compress(background=True)
                if ev._compress_task:
                    await ev._compress_task

        rows = _rows(ev._session_id)
        self.assertEqual([r[0] for r in rows], list(range(60)), '每一轮一行、序号不回退')
        for idx, blob in rows:
            self.assertIn(f'访客第 {idx} 句', blob)
        self.assertGreater(len(summaries), 3)

        resumed = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertEqual(resumed['session_id'], ev._session_id)
        self.assertEqual(resumed['summary'], ev._summary)
        self.assertEqual(resumed['turns'], ev._turns)
        self.assertEqual(resumed['next_index'], 60)
        # 摘要 + 续跑回来的轮次恰好覆盖 0..59，不重不漏
        self.assertEqual(resumed['indexes'], list(range(60 - len(ev._turns), 60)))
        self.assertIn('访客第 0 句', resumed['summary'])

    def test_restart_before_the_first_compression_resumes_every_turn(self):
        # 新会话还没压缩过（或压缩一直失败）时重启：不能当成老会话只读回 10 轮
        ev = llm_mod.Event()
        for i in range(TRIGGER - 1):
            _run_turn(ev, i)
        resumed = chat_history.get_last_session_turns(limit=10, max_uncovered=30)
        self.assertIsNone(resumed['summary'])
        self.assertEqual(resumed['turns'], ev._turns)
        self.assertEqual(resumed['indexes'], list(range(TRIGGER - 1)))
        self.assertEqual(resumed['next_index'], TRIGGER - 1)

    async def test_turns_arriving_during_a_slow_compression_are_not_cut(self):
        # 一次压缩还没回来又进来 14 轮（展厅里语音 + 传感器事件）。在跑的那批算进
        # history_turns（30）的话，先切掉这批里还没进摘要的轮次，再多就切掉更新的。
        ev = llm_mod.Event()
        release = asyncio.Event()

        async def compress(turns):
            await release.wait()
            return '[摘要] ' + '、'.join(t[0]['content'] for t in turns)

        total = TRIGGER + 14
        with _Patched(compress):
            for i in range(TRIGGER):
                _run_turn(ev, i)
            await ev._maybe_compress(background=True)
            await asyncio.sleep(0)
            for i in range(TRIGGER, total):
                _run_turn(ev, i)
                await ev._maybe_compress(background=True)
            text = _history_text(ev)
            for i in range(total):
                self.assertIn(f'访客第 {i} 句', text, '压缩还没回来时 prompt 里缺了这一轮')
            release.set()
            await ev._compress_task

        text = _history_text(ev)
        for i in range(total):
            self.assertIn(f'访客第 {i} 句', text, '压缩完成后这一轮既不在摘要里也不在历史里')

    async def test_bot_turn_that_was_flushed_leaves_no_row(self):
        ev = llm_mod.Event()
        _run_turn(ev, 0)
        ev._current_index = None
        ev._current_turn = [{'role': 'user', 'content': 'bot 输入'}]
        ev._flush_current_turn({'text': 'bot 输入'})
        self.assertEqual(len(_rows(ev._session_id)), 2)
        ev._discard_current_row()
        _run_turn(ev, 1)
        rows = _rows(ev._session_id)
        self.assertEqual([r[0] for r in rows], [0, 1])
        self.assertNotIn('bot 输入', rows[1][1])

    def test_legacy_session_resumes_by_recency_not_index(self):
        # 修复前的库：turn_index 回退覆盖过，序号和时间对不上
        sid = chat_history.create_session()
        with _get_conn() as conn:   # 修复前建的会话没有 summary_through
            conn.execute('UPDATE chat_sessions SET summary_through = NULL WHERE id = ?', (sid,))
            conn.commit()
        for idx, text in ((0, '最早'), (1, '最新'), (2, '较早')):
            chat_history.save_turn(sid, idx, [{'role': 'user', 'content': text}])
            time.sleep(0.01)
        chat_history.save_turn(sid, 1, [{'role': 'user', 'content': '最新'}])
        resumed = chat_history.get_last_session_turns(limit=2)
        self.assertIsNone(resumed['summary'])
        self.assertEqual([t[0]['content'] for t in resumed['turns']], ['较早', '最新'])
        self.assertEqual(resumed['next_index'], 3)

    async def test_legacy_session_compressed_after_resume_loses_nothing_on_next_restart(self):
        # 修复前的会话：序号和时间顺序对不上。续跑后先压掉一部分，再重启：摘要和每一轮
        # 还没压缩的都要读回来。直接拿老序号算「摘要覆盖到第几号」的话，序号小、时间新
        # 的那几轮会被当成已覆盖。
        sid = chat_history.create_session()
        with _get_conn() as conn:
            conn.execute('UPDATE chat_sessions SET summary_through = NULL WHERE id = ?', (sid,))
            conn.commit()
        for idx, i in zip((8, 3, 9, 1, 5), range(5)):   # 按时间是第 0..4 句，序号是乱的
            chat_history.save_turn(sid, idx, _turn(i))
            time.sleep(0.01)

        def resume():   # 同 Event.__aenter__ 里的续跑
            ev = llm_mod.Event()
            last = chat_history.get_last_session_turns(limit=10, max_uncovered=30)
            ev._turns = last['turns']
            ev._turn_index = {id(t): i for t, i in zip(ev._turns, last['indexes'])}
            ev._summary = last['summary']
            ev._next_index = last['next_index']
            ev._session_id = last['session_id']
            return ev

        ev = resume()
        self.assertEqual([t[0]['content'] for t in ev._turns],
                         [f'访客第 {i} 句' for i in range(5)])

        async def compress(turns):
            return '[摘要] ' + '、'.join(t[0]['content'] for t in turns)

        with _Patched(compress):
            ok = await ev._compress_old_turns(ev._turns[:2], ev._history_gen, pressured=False)
        self.assertTrue(ok)
        _run_turn(ev, 5)

        again = resume()
        self.assertEqual(again._summary, '[摘要] 访客第 0 句、访客第 1 句')
        self.assertEqual([t[0]['content'] for t in again._turns],
                         [f'访客第 {i} 句' for i in range(2, 6)])

    async def test_overflow_compression_persists_through_the_same_path(self):
        ev = llm_mod.Event()
        for i in range(5):
            _run_turn(ev, i)

        async def compress(turns):
            return '[摘要] 溢出'

        with _Patched(compress):
            ok = await ev._compress_old_turns(ev._turns[:-2], ev._history_gen, pressured=True)
        self.assertTrue(ok)
        resumed = chat_history.get_last_session_turns()
        self.assertEqual(resumed['summary'], '[摘要] 溢出')
        self.assertEqual(resumed['indexes'], [3, 4])

    async def test_slow_summary_write_does_not_block_the_event_loop(self):
        # 库被别处占着时 SQLite 最多等 5 秒；摘要落库要在线程里做，主循环照常处理访客
        ev = llm_mod.Event()
        for i in range(TRIGGER):
            _run_turn(ev, i)
        real_save = chat_history.save_rolling_summary
        writing = asyncio.Event()
        loop = asyncio.get_running_loop()

        def slow_save(*args):
            loop.call_soon_threadsafe(writing.set)
            time.sleep(0.5)
            real_save(*args)

        async def compress(turns):
            return '[摘要] 慢写'

        ticks = 0

        async def heartbeat():
            nonlocal ticks
            await writing.wait()
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        chat_history.save_rolling_summary = slow_save
        try:
            with _Patched(compress):
                beat = asyncio.create_task(heartbeat())
                await ev._maybe_compress(background=True)
                await ev._compress_task
                beat.cancel()
        finally:
            chat_history.save_rolling_summary = real_save
        self.assertGreater(ticks, 10, '写摘要的 0.5 秒里主循环应该一直在跑')
        self.assertEqual(chat_history.get_last_session_turns()['summary'], '[摘要] 慢写')


    async def test_failed_summary_write_keeps_the_turns_until_it_lands(self):
        # 摘要没写进库（比如 database is locked）就不能把这批轮次从内存里拿掉：
        # 否则重启时库里还是旧的 summary_through，后面再多攒几轮这批就既不在摘要里也读不回来
        ev = llm_mod.Event()
        for i in range(TRIGGER):
            _run_turn(ev, i)
        before = list(ev._turns)
        real_save = chat_history.save_rolling_summary

        def locked(*args):
            raise RuntimeError('database is locked')

        async def compress(turns):
            return '[摘要] ' + '、'.join(t[0]['content'] for t in turns)

        chat_history.save_rolling_summary = locked
        try:
            with _Patched(compress):
                await ev._maybe_compress(background=True)
                await ev._compress_task
        finally:
            chat_history.save_rolling_summary = real_save
        self.assertEqual(ev._turns, before, '写库失败时一轮都不能少')
        self.assertIsNone(ev._summary)
        self.assertEqual(ev._compress_failures, 1)
        self.assertGreater(ev._compress_retry_at, time.time())

        # 这时候重启：库里没有摘要，全部轮次都读得回来
        resumed = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertIsNone(resumed['summary'])
        self.assertEqual(resumed['indexes'], list(range(TRIGGER)))

        # 退避过后库好了：压缩照常落库，摘要 + 续跑轮次覆盖全部
        ev._compress_retry_at = 0.0
        with _Patched(compress):
            await ev._maybe_compress(background=True)
            await ev._compress_task
        self.assertEqual(ev._compress_failures, 0)
        resumed = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertEqual(resumed['summary'], ev._summary)
        self.assertEqual(resumed['turns'], ev._turns)
        covered = [i for i in range(TRIGGER) if f'访客第 {i} 句' in resumed['summary']]
        self.assertEqual(covered + resumed['indexes'], list(range(TRIGGER)))

    async def test_turns_with_no_row_stay_until_a_summary_can_hold_them(self):
        # 建会话时库就坏了：这几轮没有行、也没分到序号，摘要无处落库。这时把它们从内存
        # 拿掉，重启后就哪里都没有了 —— 要留着，等库好了和后面有序号的轮次一起进摘要
        ev = llm_mod.Event()
        real_create = chat_history.create_session

        def broken(*args, **kw):
            raise RuntimeError('database is locked')

        chat_history.create_session = broken
        try:
            for i in range(3):
                _run_turn(ev, i)
        finally:
            chat_history.create_session = real_create
        self.assertIsNone(ev._session_id)
        unsaved = list(ev._turns)

        async def compress(turns):
            return '[摘要] ' + '、'.join(t[0]['content'] for t in turns)

        with _Patched(compress):
            ok = await ev._compress_old_turns(list(unsaved), ev._history_gen, pressured=False)
        self.assertFalse(ok)
        self.assertEqual(ev._turns, unsaved, '摘要落不了库时一轮都不能少')
        self.assertIsNone(ev._summary)
        self.assertEqual(ev._compress_failures, 1)

        # 库好了：后面的轮次建出会话、分到序号，一起压进摘要并落库
        for i in range(3, 8):
            _run_turn(ev, i)
        with _Patched(compress):
            ok = await ev._compress_old_turns(ev._turns[:5], ev._history_gen, pressured=False)
        self.assertTrue(ok)
        resumed = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertEqual(resumed['summary'], ev._summary)
        self.assertEqual(resumed['turns'], ev._turns)
        for i in range(5):
            self.assertIn(f'访客第 {i} 句', resumed['summary'])
        self.assertEqual([t[0]['content'] for t in resumed['turns']],
                         [f'访客第 {i} 句' for i in range(5, 8)])

    async def test_turn_whose_row_failed_lives_on_in_the_summary_and_its_index_is_not_reused(self):
        # save_turn 失败的轮次已经分到序号、只是没有行。摘要覆盖到它之后，重启得接着
        # 摘要之后编号；只看现存的行会把序号发回去，下一轮被当成已压缩，下次重启读不回来
        ev = llm_mod.Event()
        for i in range(4):
            _run_turn(ev, i)
        real_save_turn = chat_history.save_turn

        def locked(*args):
            raise RuntimeError('database is locked')

        chat_history.save_turn = locked
        try:
            for i in range(4, 6):
                _run_turn(ev, i)
        finally:
            chat_history.save_turn = real_save_turn

        async def compress(turns):
            return '[摘要] ' + '、'.join(t[0]['content'] for t in turns)

        with _Patched(compress):
            ok = await ev._compress_old_turns(list(ev._turns), ev._history_gen, pressured=False)
        self.assertTrue(ok)
        for i in range(6):
            self.assertIn(f'访客第 {i} 句', ev._summary)

        resumed = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertEqual(resumed['summary'], ev._summary)
        self.assertEqual(resumed['turns'], [])
        self.assertEqual(resumed['next_index'], 6)

        # 重启后接着跑一轮，再重启：这一轮要读得回来
        ev2 = llm_mod.Event()
        ev2._session_id = resumed['session_id']
        ev2._summary = resumed['summary']
        ev2._next_index = resumed['next_index']
        _run_turn(ev2, 6)
        again = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertEqual([t[0]['content'] for t in again['turns']], ['访客第 6 句'])

    async def test_session_with_only_a_summary_still_resumes(self):
        # 会话建好了，但库被锁、每轮 save_turn 都失败；之后库好了，摘要落库成功、内存里的轮次
        # 删掉。库里这个会话一行都没有（turn_count = 0），只有摘要 —— 重启也得把它接回来
        ev = llm_mod.Event()
        real_save_turn = chat_history.save_turn

        def locked(*args):
            raise RuntimeError('database is locked')

        chat_history.save_turn = locked
        try:
            for i in range(6):
                _run_turn(ev, i)
        finally:
            chat_history.save_turn = real_save_turn
        self.assertEqual(_rows(ev._session_id), [])

        async def compress(turns):
            return '[摘要] ' + '、'.join(t[0]['content'] for t in turns)

        with _Patched(compress):
            ok = await ev._compress_old_turns(list(ev._turns), ev._history_gen, pressured=False)
        self.assertTrue(ok)
        self.assertEqual(ev._turns, [])

        resumed = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertIsNotNone(resumed, '只有摘要的会话被跳过了，这 6 轮对话就没了')
        self.assertEqual(resumed['session_id'], ev._session_id)
        self.assertEqual(resumed['summary'], ev._summary)
        self.assertEqual(resumed['turns'], [])
        self.assertEqual(resumed['next_index'], 6)

    async def test_cancelled_compressions_late_write_cannot_overwrite_a_newer_summary(self):
        # 后台压缩正在写库时被取消（溢出强制压缩接替它），线程不会停。它晚写完的话，
        # 库里就成了较旧的摘要、覆盖到的序号也更小，和内存对不上
        import threading
        ev = llm_mod.Event()
        for i in range(TRIGGER):
            _run_turn(ev, i)
        real_save = chat_history.save_rolling_summary
        loop = asyncio.get_running_loop()
        writing = asyncio.Event()
        gate = threading.Event()
        first_done = threading.Event()
        calls = []

        def save(sid, summary, through):
            calls.append(summary)
            if len(calls) == 1:
                loop.call_soon_threadsafe(writing.set)
                gate.wait(2)
                real_save(sid, summary, through)
                first_done.set()
            else:
                real_save(sid, summary, through)

        n = 0

        async def compress(turns):
            nonlocal n
            n += 1
            return f'[摘要{n}] ' + '、'.join(t[0]['content'] for t in turns)

        chat_history.save_rolling_summary = save
        try:
            with _Patched(compress):
                await ev._maybe_compress(background=True)
                await writing.wait()
                ev._cancel_compression()
                loop.call_later(0.2, gate.set)
                ok = await ev._compress_old_turns(ev._turns[:-2], ev._history_gen, pressured=True)
            await asyncio.to_thread(first_done.wait, 2)
        finally:
            gate.set()
            chat_history.save_rolling_summary = real_save
        self.assertTrue(ok)
        self.assertEqual(len(calls), 2)
        resumed = chat_history.get_last_session_turns(max_uncovered=30)
        self.assertEqual(resumed['summary'], ev._summary, '库里必须是较新的那份摘要')
        self.assertTrue(ev._summary.startswith('[摘要2]'))
        self.assertEqual(resumed['turns'], ev._turns)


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
