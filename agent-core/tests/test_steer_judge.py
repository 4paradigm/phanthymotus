"""
test_steer_judge.py — 主 agent 忙时，新事件怎么处理（interrupt_mode: judge）。

设计稿 asr-dialogue-design §5。分三块：

* **规则层**（steer_judge.rule_verdict）—— 纯函数，一张表测完。
* **模型判定**（steer_judge.Judge）—— 同一时刻最多一个请求、判定期间到的事件攒着一起判、
  失败一律 queue、只有会话语音能 ignore。用假的 LLM。
* **落结论**（collector）—— 四个结论分别走现有的四条路，改道每轮最多两次。

另有一条回归：barge-in 阈值以前读 `payload.duration_ms`，而 ASR 走 DDS、字段叫
`audio_duration_ms`，于是这个阈值从来没有生效过。

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_steer_judge.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from collections import deque
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import collector  # noqa: E402
import config  # noqa: E402
import event_bus  # noqa: E402
import event.skills as skills_tools  # noqa: E402  (先于 config 被打补丁导入：它会牵进 client)
import steer_judge  # noqa: E402
from steer_judge import Facts, rule_verdict  # noqa: E402

ASR_SOURCE = 'dds:/robot/mic/asr'


def asr_event(text: str, **fields) -> dict:
    """DDS 路进来的 ASR 事件：JSON 在 text 里，payload 是空的。"""
    body = {'text': text, 'priority': 1, **fields}
    return {'source': ASR_SOURCE, 'text': json.dumps(body, ensure_ascii=False),
            'payload': {}, 'ts': 1.0}


def rules(facts: Facts, speech=None, threshold=500):
    return rule_verdict(facts, barge_in_threshold_ms=threshold,
                        recent_robot_speech=speech or [])


# ── 规则层 ──────────────────────────────────────────────────────────────────

class RuleTableTest(unittest.TestCase):

    def asr(self, text, **kw):
        return Facts(source=ASR_SOURCE, text=text, is_asr=True, **kw)

    def dlg(self, text, **kw):
        return self.asr(text, dialogue=True, **kw)

    def test_wake_word_steers(self):
        self.assertEqual(rules(self.asr('帮我打一张访客证', kws_triggered=True))[0], 'steer')

    def test_bare_wake_steers(self):
        self.assertEqual(rules(self.asr('【唤醒】', kws_triggered=True, wake_only=True))[0],
                         'steer')

    def test_stop_words_interrupt(self):
        for text in ('停', '停下', '别说了', '等一下', '闭嘴', 'Stop.', 'stop', '停停停',
                     '停！', '别说了，我问你个事', '等一下，我还有问题'):
            with self.subTest(text=text):
                self.assertEqual(rules(self.dlg(text))[0], 'interrupt')

    def test_stop_word_inside_a_longer_clause_is_not_a_stop(self):
        """只看开头会把「停车场在哪」判成打断。"""
        for text in ('停车场在哪', '等一下午我们去哪', '别说了那么多废话吗'):
            with self.subTest(text=text):
                self.assertIsNone(rules(self.dlg(text)))

    def test_stop_word_beats_the_short_utterance_threshold(self):
        """一句「停」常常不到 500 ms —— 它不能被附和阈值吃掉。"""
        self.assertEqual(rules(self.dlg('停', duration_ms=280))[0], 'interrupt')
        self.assertEqual(rules(self.asr('停', duration_ms=280))[0], 'interrupt')

    def test_stop_word_beats_wake_word(self):
        self.assertEqual(rules(self.asr('停下', kws_triggered=True))[0], 'interrupt')

    def test_backchannel_in_dialogue_is_ignored(self):
        for text in ('嗯', '好', '对', '哦', '啊', '嗯嗯', '好的', '对对', '嗯。', 'OK'):
            with self.subTest(text=text):
                self.assertEqual(rules(self.dlg(text, duration_ms=900))[0], 'ignore')

    def test_short_real_words_are_not_backchannel(self):
        for text in ('几点', '不要', '是吗', '谢谢'):
            with self.subTest(text=text):
                self.assertIsNone(rules(self.dlg(text, duration_ms=900)))

    def test_one_character_dialogue_speech_is_backchannel(self):
        """sensevoice 把「嗯」写成「う。」「呢？」（Orin6 12-12），词表永远对不上。"""
        for text in ('う。', '呢？', '嘿', '要'):
            with self.subTest(text=text):
                self.assertEqual(rules(self.dlg(text, duration_ms=900))[0], 'ignore')

    def test_one_character_stop_word_still_interrupts(self):
        self.assertEqual(rules(self.dlg('停', duration_ms=900))[0], 'interrupt')

    def test_short_dialogue_speech_is_ignored(self):
        self.assertEqual(rules(self.dlg('那个什么', duration_ms=300))[0], 'ignore')

    def test_backchannel_outside_dialogue_is_not_ignored(self):
        """ignore 只对会话中的语音生效。"""
        self.assertNotEqual((rules(self.asr('嗯', duration_ms=900)) or ('',))[0], 'ignore')

    def test_short_non_dialogue_asr_keeps_the_old_barge_in_drop(self):
        self.assertEqual(rules(self.asr('那个什么', duration_ms=300))[0], steer_judge.DROP)

    def test_zero_threshold_disables_the_duration_rules(self):
        self.assertIsNone(rules(self.dlg('那个什么', duration_ms=300), threshold=0))
        self.assertIsNone(rules(self.asr('那个什么', duration_ms=300), threshold=0))

    def test_echo_is_dropped(self):
        speech = ['好的，请问您贵姓？']
        self.assertEqual(rules(self.dlg('贵姓', robot_speaking=True, duration_ms=900),
                               speech)[0], steer_judge.DROP)

    def test_echo_needs_robot_speaking(self):
        speech = ['好的，请问您贵姓？']
        self.assertIsNone(rules(self.dlg('贵姓', duration_ms=900), speech))

    def test_echo_matches_across_number_spellings(self):
        """ASR 写 16400，播报原文是「一万六千四百」（Orin6 12-12 漏过的那句）。"""
        speech = ['北京市全市面积约一万六千四百平方公里。']
        for heard in ('全市面积约16400', '好的，全市面积约16400。', '对，16400。'):
            with self.subTest(heard=heard):
                self.assertEqual(rules(self.dlg(heard, robot_speaking=True, duration_ms=1500),
                                       speech)[0], steer_judge.DROP)

    def test_overlapping_but_different_speech_is_not_echo(self):
        speech = ['好的，请问您贵姓？']
        self.assertIsNone(rules(self.dlg('王芳，帮我们两个都打', robot_speaking=True,
                                         duration_ms=1500), speech))

    def test_queue_only_sources(self):
        for source in ('acp:speak-1', 'scheduler:task:abc', 'subagent:xyz'):
            with self.subTest(source=source):
                self.assertEqual(rules(Facts(source=source, text='x'))[0], 'queue')

    def test_duplicate_is_dropped(self):
        self.assertEqual(rules(self.dlg('洗手间在哪', duplicate=True))[0], steer_judge.DROP)

    def test_bot_channel_keeps_its_special_handling(self):
        self.assertEqual(rules(Facts(source='dds:/channel/request/x', bot_channel=True))[0],
                         steer_judge.DEFER)

    def test_plain_dialogue_speech_goes_to_the_model(self):
        self.assertIsNone(rules(self.dlg('中午吃啥', duration_ms=1200)))

    def test_human_message_goes_to_the_model(self):
        self.assertIsNone(rules(Facts(source='dds:/remote_control/message', text='去会议室')))


class EchoScoreTest(unittest.TestCase):

    def test_fragment_of_the_spoken_sentence_scores_high(self):
        self.assertGreaterEqual(steer_judge.echo_score('您贵姓', '好的，请问您贵姓？'), 0.99)

    def test_garbled_fragment_still_scores_high(self):
        self.assertGreaterEqual(steer_judge.echo_score('请问贵姓', '好的，请问您贵姓？'), 0.6)

    def test_unrelated_speech_scores_low(self):
        self.assertLess(steer_judge.echo_score('中午吃啥', '好的，请问您贵姓？'), 0.6)


# ── collector：事件字段从哪读 ────────────────────────────────────────────────

class AsrFieldsTest(unittest.TestCase):

    def test_dds_event_reads_text_json(self):
        f = collector._event_facts(asr_event('你好', audio_duration_ms=420, dialogue=True,
                                             robot_speaking=True, session_id='s1',
                                             speaker_id='p-3'))
        self.assertEqual(f.duration_ms, 420)
        self.assertTrue(f.dialogue and f.robot_speaking and f.is_asr)
        self.assertEqual((f.session_id, f.speaker, f.text), ('s1', 'p-3', '你好'))

    def test_payload_json_string_is_read(self):
        ev = {'source': ASR_SOURCE, 'text': '你好',
              'payload': json.dumps({'audio_duration_ms': 300, 'kws_triggered': True})}
        f = collector._event_facts(ev)
        self.assertEqual(f.duration_ms, 300)
        self.assertTrue(f.kws_triggered)

    def test_legacy_duration_ms_still_read(self):
        ev = {'source': ASR_SOURCE, 'text': '你好', 'payload': {'duration_ms': 250}}
        self.assertEqual(collector._event_facts(ev).duration_ms, 250)


# ── collector 运行时的公共夹具 ───────────────────────────────────────────────

class CollectorHarness(unittest.IsolatedAsyncioTestCase):
    mode = 'steer'

    async def asyncSetUp(self):
        self._patches = [
            mock.patch.object(config, 'main', {
                'core': {'project_running': True},
                'event': {'llm': {}},
                'subagent': {},
            }),
            mock.patch.object(event_bus, '_queue', asyncio.Queue()),
            mock.patch.object(collector, '_output', asyncio.Queue()),
            mock.patch.object(collector, '_steering_queue', asyncio.Queue(maxsize=32)),
            mock.patch.object(collector, '_priority_pending', deque()),
            mock.patch.object(collector, '_bg_buffer', deque()),
            mock.patch.object(collector, '_source_ring', {}),
            mock.patch.object(collector, '_busy', False),
            mock.patch.object(collector, '_interrupt_mode', self.mode),
            mock.patch.object(collector, '_barge_in_threshold_ms', 500),
            mock.patch.object(collector, '_robot_speech', deque(maxlen=3)),
            mock.patch.object(collector, '_dialogue_log', deque(maxlen=40)),
            mock.patch.object(collector, '_recent_tool_calls', deque(maxlen=5)),
            mock.patch.object(collector, '_last_dialogue', None),
            mock.patch.object(collector, '_turn_steers', 0),
            mock.patch('api.motus_stream.push_event', mock.AsyncMock()),
        ]
        for p in self._patches:
            p.start()
        self.pushed = __import__('api.motus_stream', fromlist=['x']).push_event
        self.cancel = asyncio.Event()
        self.reconsider = asyncio.Event()
        collector.set_cancel_event(self.cancel)
        collector.set_reconsider_event(self.reconsider)
        self.worker = asyncio.ensure_future(collector._drain_loop())

    async def asyncTearDown(self):
        self.worker.cancel()
        await asyncio.gather(self.worker, return_exceptions=True)
        collector.set_cancel_event(None)
        collector.set_reconsider_event(None)
        for p in reversed(self._patches):
            p.stop()

    async def feed(self, *events):
        for ev in events:
            await event_bus._queue.put(ev)
        for _ in range(20):
            await asyncio.sleep(0)
            if event_bus._queue.empty():
                break
        for _ in range(5):
            await asyncio.sleep(0)

    def steered(self):
        return [collector._extract_asr_text_field(e) for e in collector._steering_queue._queue]


class NumeralFoldingTest(unittest.TestCase):
    def test_conversions(self):
        f = steer_judge._cn_numerals_to_digits
        cases = {'一万六千四百': '16400', '三千': '3000', '十五': '15', '一百零五': '105',
                 '两亿三千万': '230000000', '一六四': '164', '三点五': '3.5',
                 '有点累': '有点累', '等一下': '等1下', '第十二层': '第12层'}
        for cn, want in cases.items():
            with self.subTest(cn=cn):
                self.assertEqual(f(cn), want)


class IdleEchoTest(CollectorHarness):
    """空闲时不判定，但回声要先挡掉：机器人一说完这一轮就结束，最后几个字的回声
    恰好这时转写出来，以前直接开新一轮去回答自己（Orin6 12-12）。"""
    mode = 'steer'

    async def test_echo_is_dropped_while_idle(self):
        collector.note_robot_speech('北京市全市面积约一万六千四百平方公里。')
        await self.feed(asr_event('对，16400。', dialogue=True, robot_speaking=True,
                                  audio_duration_ms=1200))
        self.assertTrue(collector._output.empty())

    async def test_non_echo_still_starts_a_turn_while_idle(self):
        collector.note_robot_speech('北京市全市面积约一万六千四百平方公里。')
        await self.feed(asr_event('那上海呢？', dialogue=True, robot_speaking=True,
                                  audio_duration_ms=1200))
        self.assertFalse(collector._output.empty())

    async def test_similar_text_without_robot_speaking_starts_a_turn(self):
        collector.note_robot_speech('北京市全市面积约一万六千四百平方公里。')
        await self.feed(asr_event('全市面积约16400', dialogue=True, audio_duration_ms=1200))
        self.assertFalse(collector._output.empty())


class BargeInRegressionTest(CollectorHarness):
    """修复前：DDS 进来的 300 ms 语音照样 steer —— 阈值读的字段根本不存在。"""
    mode = 'steer'

    async def test_short_dds_asr_is_dropped_while_busy(self):
        collector._busy = True
        await self.feed(asr_event('那个什么', audio_duration_ms=300))
        self.assertEqual(self.steered(), [])
        self.assertFalse(self.reconsider.is_set())

    async def test_long_dds_asr_still_steers(self):
        collector._busy = True
        await self.feed(asr_event('洗手间在哪', audio_duration_ms=900))
        self.assertEqual(self.steered(), ['洗手间在哪'])
        self.assertTrue(self.reconsider.is_set())

    async def test_short_stop_word_is_not_dropped(self):
        collector._busy = True
        await self.feed(asr_event('停', audio_duration_ms=250))
        self.assertEqual(self.steered(), ['停'])

    async def test_short_wake_utterance_is_not_dropped(self):
        collector._busy = True
        await self.feed(asr_event('你好', audio_duration_ms=250, kws_triggered=True))
        self.assertEqual(self.steered(), ['你好'])

    async def test_short_speech_while_idle_still_starts_a_turn(self):
        await self.feed(asr_event('嗯', audio_duration_ms=200))
        self.assertEqual(collector._output.qsize(), 1)



# ── 模型判定器（独立于 collector）─────────────────────────────────────────────

class FakeLLM:
    """按事件文本查表回结论；可以卡住（gate）、超时、抛错、胡说。"""

    def __init__(self, table=None, *, raw=None, error=None, delay=0.0):
        self.table = table or {}
        self.raw = raw
        self.error = error
        self.delay = delay
        self.gate: asyncio.Event | None = None
        self.calls: list[list[dict]] = []
        self.models: list = []

    async def __call__(self, messages, model):
        self.calls.append(messages)
        self.models.append(model)
        if self.gate is not None:
            await self.gate.wait()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        if self.raw is not None:
            return self.raw
        events = [json.loads(line) for line in messages[-1]['content'].split('## 待判定的事件\n')[1].splitlines()]
        return json.dumps({'verdicts': [
            {'id': e['id'], 'verdict': self.table.get(e['text'], 'queue'), 'reason': 'r'}
            for e in events]}, ensure_ascii=False)


class JudgeTest(unittest.IsolatedAsyncioTestCase):

    def make(self, llm, *, timeout=1.0, rate=30, clock=None):
        self.applied = []

        async def apply(ev, facts, verdict, reason, by, seq):
            self.applied.append((facts.text, verdict, reason, by))

        kwargs = {'clock': clock} if clock else {}
        return steer_judge.Judge(call=llm, apply=apply, context=lambda fl: {'trigger': 't'},
                                 settings=lambda: ('small-model', timeout),
                                 rate_per_min=rate, **kwargs)

    def submit(self, judge, text, **kw):
        facts = Facts(source=ASR_SOURCE, text=text, is_asr=True, **kw)
        judge.submit({'text': text}, facts, 1)

    async def settle(self, judge):
        for _ in range(50):
            await asyncio.sleep(0)
        await judge.idle()

    async def test_verdicts_are_applied_and_model_is_passed(self):
        llm = FakeLLM({'中午吃啥': 'ignore', '王芳帮我们两个都打': 'steer'})
        judge = self.make(llm)
        self.submit(judge, '中午吃啥', dialogue=True)
        await self.settle(judge)
        self.submit(judge, '王芳帮我们两个都打', dialogue=True)
        await self.settle(judge)
        self.assertEqual([(a[0], a[1], a[3]) for a in self.applied],
                         [('中午吃啥', 'ignore', 'model'), ('王芳帮我们两个都打', 'steer', 'model')])
        self.assertEqual(llm.models, ['small-model', 'small-model'])
        judge.stop()

    async def test_one_request_in_flight_and_arrivals_are_batched(self):
        llm = FakeLLM({'a': 'queue', 'b': 'steer', 'c': 'ignore'})
        llm.gate = asyncio.Event()
        judge = self.make(llm)
        self.submit(judge, 'a', dialogue=True)
        for _ in range(5):
            await asyncio.sleep(0)
        self.assertEqual(len(llm.calls), 1)          # a 在飞
        self.submit(judge, 'b', dialogue=True)
        self.submit(judge, 'c', dialogue=True)
        for _ in range(5):
            await asyncio.sleep(0)
        self.assertEqual(len(llm.calls), 1)          # b、c 攒着，不另发请求
        llm.gate.set()
        await self.settle(judge)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(judge.batches, [1, 2])      # 第二次一起判
        self.assertEqual(judge.max_in_flight, 1)
        self.assertEqual([a[:2] for a in self.applied],
                         [('a', 'queue'), ('b', 'steer'), ('c', 'ignore')])
        judge.stop()

    async def test_timeout_means_queue(self):
        llm = FakeLLM({'x': 'interrupt'}, delay=0.5)
        judge = self.make(llm, timeout=0.05)
        self.submit(judge, 'x', dialogue=True)
        await asyncio.sleep(0.15)
        await self.settle(judge)
        self.assertEqual(self.applied[0][1], 'queue')
        self.assertIn('超时', self.applied[0][2])
        judge.stop()

    async def test_error_means_queue(self):
        judge = self.make(FakeLLM(error=RuntimeError('502')))
        self.submit(judge, 'x', dialogue=True)
        await self.settle(judge)
        self.assertEqual(self.applied[0][1], 'queue')
        judge.stop()

    async def test_unparseable_output_means_queue(self):
        judge = self.make(FakeLLM(raw='我觉得应该打断'))
        self.submit(judge, 'x', dialogue=True)
        await self.settle(judge)
        self.assertEqual(self.applied[0][1], 'queue')
        judge.stop()

    async def test_missing_or_invalid_verdict_means_queue(self):
        raw = json.dumps({'verdicts': [{'id': 1, 'verdict': 'explode'}]})
        judge = self.make(FakeLLM(raw=raw))
        self.submit(judge, 'x', dialogue=True)
        self.submit(judge, 'y', dialogue=True)
        await self.settle(judge)
        self.assertEqual([a[1] for a in self.applied], ['queue', 'queue'])
        judge.stop()

    async def test_only_dialogue_speech_may_be_ignored(self):
        judge = self.make(FakeLLM({'去会议室': 'ignore', '中午吃啥': 'ignore'}))
        judge.submit({}, Facts(source='dds:/remote_control/message', text='去会议室'), 1)
        self.submit(judge, '中午吃啥', dialogue=True)
        await self.settle(judge)
        self.assertEqual([a[:2] for a in self.applied],
                         [('去会议室', 'queue'), ('中午吃啥', 'ignore')])
        judge.stop()

    async def test_fenced_json_is_parsed(self):
        raw = '```json\n{"verdicts":[{"id":1,"verdict":"steer","reason":"在问机器人"}]}\n```'
        judge = self.make(FakeLLM(raw=raw))
        self.submit(judge, 'x', dialogue=True)
        await self.settle(judge)
        self.assertEqual(self.applied[0][1:3], ('steer', '在问机器人'))
        judge.stop()

    async def test_rate_cap_falls_back_to_queue_without_calling(self):
        now = [100.0]
        llm = FakeLLM({'x': 'steer'})
        judge = self.make(llm, rate=2, clock=lambda: now[0])
        for text in ('x', 'x', 'x'):
            self.submit(judge, text, dialogue=True)
            await self.settle(judge)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual([a[1] for a in self.applied], ['steer', 'steer', 'queue'])
        self.assertFalse(judge.rate_ok())
        now[0] += 61
        self.assertTrue(judge.rate_ok())
        judge.stop()

    def test_prompt_carries_the_context(self):
        messages = steer_judge.build_messages(
            {'trigger': '打访客证', 'goals': ['打两张访客证'], 'tool_calls': ['speak({})'],
             'robot_speech': '请问您贵姓', 'dialogue': ['p-1：打一张访客证', '机器人：请问您贵姓']},
            [{'id': 1, 'text': '中午吃啥', 'speaker': 'p-2'}])
        user = messages[-1]['content']
        for needle in ('打访客证', '打两张访客证', 'speak({})', '请问您贵姓', 'p-1：打一张访客证',
                       '中午吃啥', 'p-2'):
            self.assertIn(needle, user)


# ── collector：结论落到哪条路 ────────────────────────────────────────────────

class JudgeModeTest(CollectorHarness):
    mode = 'judge'

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.llm = FakeLLM({'中午吃啥': 'ignore', '王芳帮我们两个都打': 'steer',
                            '快过来有人摔倒了': 'interrupt', '洗手间在哪': 'queue'})
        self._judge_patch = mock.patch.object(collector, '_judge', steer_judge.Judge(
            call=self.llm, apply=collector._apply_verdict, context=collector._judge_context,
            settings=lambda: (None, 1.0)))
        self._judge_patch.start()
        collector.set_busy(True)

    async def asyncTearDown(self):
        collector._judge.stop()
        self._judge_patch.stop()
        collector._busy = False
        await super().asyncTearDown()

    async def judged(self, *events):
        await self.feed(*events)
        for _ in range(30):
            await asyncio.sleep(0)
        await collector._judge.idle()
        for _ in range(10):
            await asyncio.sleep(0)

    def activity(self):
        return [c.args[0]['payload'] for c in self.pushed.await_args_list
                if c.args[0]['type'] == 'steer_judge']

    async def test_steer_goes_to_steering_queue_and_reconsiders(self):
        await self.judged(asr_event('王芳帮我们两个都打', dialogue=True, audio_duration_ms=1500))
        self.assertEqual(self.steered(), ['王芳帮我们两个都打'])
        self.assertTrue(self.reconsider.is_set())
        self.assertFalse(self.cancel.is_set())

    async def test_queue_goes_to_steering_queue_without_reconsider(self):
        await self.judged(asr_event('洗手间在哪', dialogue=True, audio_duration_ms=1500))
        self.assertEqual(self.steered(), ['洗手间在哪'])
        self.assertFalse(self.reconsider.is_set())

    async def test_interrupt_cancels_the_turn(self):
        await self.judged(asr_event('快过来有人摔倒了', dialogue=True, audio_duration_ms=1500))
        self.assertTrue(self.cancel.is_set())
        self.assertEqual(len(collector._priority_pending), 1)

    async def test_ignore_goes_to_background_and_activity_stream(self):
        await self.judged(asr_event('中午吃啥', dialogue=True, audio_duration_ms=1500,
                                    speaker_id='p-2'))
        self.assertEqual(self.steered(), [])
        self.assertFalse(self.reconsider.is_set())
        self.assertEqual(len(collector._bg_buffer), 1)
        bg = collector._bg_buffer[0]
        self.assertTrue(collector._is_log_type(bg))
        types = [c.args[0]['type'] for c in self.pushed.await_args_list]
        self.assertIn('asr_background', types)
        self.assertEqual(self.activity()[-1]['verdict'], 'ignore')
        self.assertEqual(self.activity()[-1]['speaker'], 'p-2')

    async def test_stop_word_interrupts_without_calling_the_model(self):
        await self.judged(asr_event('别说了', dialogue=True, audio_duration_ms=300))
        self.assertTrue(self.cancel.is_set())
        self.assertEqual(self.llm.calls, [])
        self.assertEqual(self.activity()[-1]['by'], 'rule')

    async def test_wake_word_steers_without_calling_the_model(self):
        await self.judged(asr_event('帮我查一下天气', kws_triggered=True))
        self.assertEqual(self.steered(), ['帮我查一下天气'])
        self.assertEqual(self.llm.calls, [])

    async def test_echo_is_dropped_without_calling_the_model(self):
        collector.note_robot_speech('好的，请问您贵姓？')
        await self.judged(asr_event('贵姓', dialogue=True, robot_speaking=True,
                                    audio_duration_ms=900))
        self.assertEqual(self.steered(), [])
        self.assertEqual(len(collector._bg_buffer), 0)
        self.assertEqual(self.llm.calls, [])

    async def test_acp_receipt_queues_quietly(self):
        ev = {'source': 'acp:navi-1', 'payload': {'type': 'action_complete', 'status': 'completed'},
              'text': json.dumps({'type': 'action_complete', 'status': 'completed'}), 'ts': 1.0}
        await self.judged(ev)
        self.assertEqual(collector._steering_queue.qsize(), 1)
        self.assertFalse(self.reconsider.is_set())
        self.assertEqual(self.activity(), [])

    async def test_third_steer_in_a_turn_becomes_queue(self):
        for i in range(3):
            await self.judged(asr_event(f'改主意了{i}', kws_triggered=True))
        self.assertEqual(collector._steering_queue.qsize(), 3)
        verdicts = [a['verdict'] for a in self.activity()]
        self.assertEqual(verdicts, ['steer', 'steer', 'queue'])

    async def test_steer_cap_resets_on_a_new_turn(self):
        for i in range(2):
            await self.judged(asr_event(f'改主意了{i}', kws_triggered=True))
        collector.set_busy(False)
        collector.set_busy(True)
        await self.judged(asr_event('再改一次', kws_triggered=True))
        self.assertEqual(self.activity()[-1]['verdict'], 'steer')

    async def test_turn_ending_during_judging_starts_a_turn_directly(self):
        self.llm.gate = asyncio.Event()
        await self.feed(asr_event('中午吃啥', dialogue=True, audio_duration_ms=1500))
        collector._busy = False          # 这一轮在判定期间结束
        self.llm.gate.set()
        await collector._judge.idle()
        for _ in range(10):
            await asyncio.sleep(0)
        self.assertEqual(collector._output.qsize(), 1)
        self.assertEqual(len(collector._bg_buffer), 0)

    async def test_verdict_for_a_previous_turn_does_not_steer_the_new_one(self):
        self.llm.gate = asyncio.Event()
        await self.feed(asr_event('王芳帮我们两个都打', dialogue=True, audio_duration_ms=1500))
        collector.set_busy(False)
        collector.set_busy(True)         # 新的一轮
        self.llm.gate.set()
        await collector._judge.idle()
        for _ in range(10):
            await asyncio.sleep(0)
        self.assertFalse(self.reconsider.is_set())
        self.assertEqual(self.activity()[-1]['verdict'], 'queue')

    async def test_judge_sees_the_session_dialogue(self):
        collector._dialogue_log.clear()
        collector.note_turn_started({'text': '<event>打一张访客证</event>'})
        await self.judged(asr_event('打一张访客证', dialogue=True, session_id='s9',
                                    speaker_id='p-1', kws_triggered=True))
        collector.note_robot_speech('好的，请问您贵姓？')
        await self.judged(asr_event('王芳帮我们两个都打', dialogue=True, session_id='s9',
                                    speaker_id='p-1', audio_duration_ms=1500))
        user = self.llm.calls[-1][-1]['content']
        self.assertIn('p-1：打一张访客证', user)
        self.assertIn('机器人：好的，请问您贵姓？', user)
        self.assertIn('打一张访客证</event>', user)

    async def test_idle_dialogue_starts_a_turn_without_judging(self):
        collector.set_busy(False)
        await self.feed(asr_event('中午吃啥', dialogue=True, audio_duration_ms=1500))
        self.assertEqual(collector._output.qsize(), 1)
        self.assertEqual(self.llm.calls, [])


class DialogueUnderSteerModeTest(JudgeModeTest.__mro__[1]):
    """默认的 steer 模式下，连续对话的语音也要走判定 —— 否则每句话都作废一次推理。"""
    mode = 'steer'

    async def test_dialogue_speech_is_judged_under_steer(self):
        llm = FakeLLM({'中午吃啥': 'ignore'})
        with mock.patch.object(collector, '_judge', steer_judge.Judge(
                call=llm, apply=collector._apply_verdict, context=collector._judge_context,
                settings=lambda: (None, 1.0))):
            collector.set_busy(True)
            await self.feed(asr_event('中午吃啥', dialogue=True, audio_duration_ms=1500))
            for _ in range(30):
                await asyncio.sleep(0)
            await collector._judge.idle()
            self.assertEqual(len(llm.calls), 1)
            self.assertFalse(self.reconsider.is_set())
            self.assertEqual(self.steered(), [])
            collector._judge.stop()
            collector._busy = False

    async def test_non_dialogue_speech_keeps_plain_steer(self):
        collector.set_busy(True)
        await self.feed(asr_event('洗手间在哪', audio_duration_ms=1500))
        self.assertEqual(self.steered(), ['洗手间在哪'])
        self.assertTrue(self.reconsider.is_set())
        collector._busy = False


class ModeConfigTest(unittest.TestCase):

    def test_judge_is_an_accepted_mode(self):
        before = collector.get_interrupt_mode()
        try:
            collector.set_interrupt_mode('judge')
            self.assertEqual(collector.get_interrupt_mode(), 'judge')
            collector.set_interrupt_mode('bogus')
            self.assertEqual(collector.get_interrupt_mode(), 'judge')
        finally:
            collector.set_interrupt_mode(before)

    def test_judge_model_defaults_to_bg_model(self):
        cfg = {'event': {'llm': {}}, 'subagent': {'bg_model': 'qwen-turbo'}}
        with mock.patch.object(config, 'main', cfg):
            self.assertEqual(collector._judge_settings(), ('qwen-turbo', 2.5))
        cfg = {'event': {'llm': {'steer_judge_model': 'tiny', 'steer_judge_timeout_ms': 1200}},
               'subagent': {'bg_model': 'qwen-turbo'}}
        with mock.patch.object(config, 'main', cfg):
            self.assertEqual(collector._judge_settings(), ('tiny', 1.2))



# ── end_dialogue ─────────────────────────────────────────────────────────────

class EndDialogueTest(CollectorHarness):
    mode = 'steer'

    async def asyncSetUp(self):
        await super().asyncSetUp()
        import ros2_bridge
        self.published = []
        self._pub = mock.patch.object(
            ros2_bridge, 'publish',
            lambda topic, data: self.published.append((topic, json.loads(data))) or True)
        self._pub.start()

    async def asyncTearDown(self):
        self._pub.stop()
        await super().asyncTearDown()

    async def call_tool(self):
        return await skills_tools.end_dialogue()  # event.skills 被 event/__init__ 换成了 Tools() 实例

    async def test_no_session_known(self):
        out = await self.call_tool()
        self.assertIn('没有连续对话会话', out)
        self.assertEqual(self.published, [])

    async def test_publishes_on_the_asr_topic_of_the_latest_session(self):
        await self.feed(asr_event('打一张访客证', dialogue=True, session_id='s1',
                                  session_opened_by='wake'))
        await self.feed({**asr_event('洗手间在哪', dialogue=True, session_id='s2'),
                         'source': 'dds:/front/mic/asr'})
        out = await self.call_tool()
        self.assertEqual(self.published,
                         [('/front/mic/asr/dialogue_control', {'op': 'end', 'session_id': 's2'})])
        self.assertIn('s2', out)

    async def test_second_call_does_not_republish(self):
        await self.feed(asr_event('好了谢谢没事了', dialogue=True, session_id='s1'))
        await self.call_tool()
        out = await self.call_tool()
        self.assertEqual(len(self.published), 1)
        self.assertIn('已经结束', out)

    async def test_late_utterance_of_the_ended_session_does_not_reopen_it(self):
        await self.feed(asr_event('再见', dialogue=True, session_id='s1'))
        await self.call_tool()
        await self.feed(asr_event('拜拜', dialogue=True, session_id='s1'))
        self.assertTrue(collector.last_dialogue()['ended'])
        await self.feed(asr_event('你好', kws_triggered=True, session_id='s3'))
        self.assertFalse(collector.last_dialogue()['ended'])

    async def test_bridge_down_is_reported(self):
        import ros2_bridge
        await self.feed(asr_event('再见', dialogue=True, session_id='s1'))
        with mock.patch.object(ros2_bridge, 'publish', lambda t, d: False):
            out = await self.call_tool()
        self.assertIn('失败', out)
        self.assertFalse(collector.last_dialogue()['ended'])

    def test_end_dialogue_is_a_registered_system_tool(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'src', 'event', 'llm.py')
        with open(path, encoding='utf-8') as fh:
            src = fh.read()
        self.assertIn("('end_dialogue', event.skills.end_dialogue)", src)


if __name__ == '__main__':
    unittest.main()
