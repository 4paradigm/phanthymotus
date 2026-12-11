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


if __name__ == '__main__':
    unittest.main()
