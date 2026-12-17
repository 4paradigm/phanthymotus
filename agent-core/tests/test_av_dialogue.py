"""AV 多人连续对话路由、社交短应答、打断与会话轨迹去重回归测试。

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_av_dialogue.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import av_dialogue  # noqa: E402
import collector  # noqa: E402
import config  # noqa: E402
import event_bus  # noqa: E402
import hooks as hooks_mod  # noqa: E402
import steer_judge  # noqa: E402

EPOCH = 'a' * 32
ASR_TOPIC = '/robot/mic/asr'
ASR_SOURCE = 'dds:' + ASR_TOPIC


def make_asr_event(text: str, *, session_id: str | None = 's1', track: int | None = 1,
                   state: str = 'bound', changed: bool = False, dialogue: bool = True,
                   robot_speaking: bool = False, kws_triggered: bool = False,
                   wake_only: bool = False, audio_end_ts: float | None = None,
                   source: str = ASR_SOURCE, with_av: bool = True, **extra) -> dict:
    body = {
        'text': text,
        'priority': 1,
        'dialogue': dialogue,
        'robot_speaking': robot_speaking,
        'kws_triggered': kws_triggered,
        'wake_only': wake_only,
        'audio_duration_ms': extra.pop('audio_duration_ms', 1200),
        'audio_end_ts': time.time() - 0.1 if audio_end_ts is None else audio_end_ts,
        **extra,
    }
    if session_id is not None:
        body['session_id'] = session_id
    if with_av:
        av = {'state': state, 'source_topic': ASR_TOPIC}
        if state == 'bound' and track is not None:
            av.update(track=f'{EPOCH}:{track}', x=0.35, changed=changed)
        body['av_dialogue'] = av
    return {'source': source, 'text': json.dumps(body, ensure_ascii=False), 'payload': {}, 'ts': time.time()}


class FakeHooks:
    def __init__(self, *, bindings=None, resources=frozenset({'mouth'}), mouth_busy=False,
                 busy_map=None, fire_result=None, delay=0.0):
        self._bindings = bindings if bindings is not None else {
            'on_notify': [{'mcp_id': 'q1', 'tool': 'tts', 'action': 'speak', 'params': {}}],
            'on_interrupt_speak': [{'mcp_id': 'q1', 'tool': 'tts', 'action': 'stop', 'params': {}}],
        }
        self._resources = resources
        self._mouth_busy = mouth_busy
        self._busy_map = dict(busy_map or {})
        self._fire_result = fire_result if fire_result is not None else [
            {'hook': 'on_notify', 'mcp_id': 'q1', 'tool': 'tts', 'result': {'accepted': True, 'state': 'ok'}}
        ]
        self._delay = delay
        self.calls: list[tuple[str, dict]] = []

    def list_hooks(self):
        return self._bindings

    def has_bindings(self, hook_id):
        return bool(self._bindings.get(hook_id))

    def notify_resources(self, hook_id='on_notify'):
        return self._resources

    def notify_resource_busy(self, hook_id='on_notify'):
        if hook_id in self._busy_map:
            return self._busy_map[hook_id]
        return self._mouth_busy

    async def fire(self, hook_id, **kwargs):
        self.calls.append((hook_id, kwargs))
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._fire_result


class PlanAndHintTest(unittest.TestCase):
    def test_track_validation_and_reply_hint(self):
        good = {'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound', 'track': f'{EPOCH}:12', 'changed': False}}
        self.assertEqual(av_dialogue.track_of(good), f'{EPOCH}:12')
        self.assertIn('同一临时轨迹', av_dialogue.reply_hint(good))

        switched = {'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound', 'track': f'{EPOCH}:13', 'changed': True}}
        self.assertIn('已变化', av_dialogue.reply_hint(switched))

        bad_track = {'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound', 'track': 'not-hex:1'}}
        self.assertIsNone(av_dialogue.track_of(bad_track))
        self.assertIn('不猜测提问者身份', av_dialogue.reply_hint(bad_track))

    def test_plan_routes_all_dialogue_cases(self):
        # 紧急停止词一律保留给原有逻辑。
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '停下', 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}, []), ('normal', ''))
        # 无 av_dialogue 或无 session_id 不介入。
        self.assertEqual(av_dialogue.plan({'session_id': 's1', 'text': '嗯'}, []), ('normal', ''))
        self.assertEqual(av_dialogue.plan({'text': '嗯', 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}, []), ('normal', ''))

        # 机器人播报时：回声与附和忽略；“打断一下”和唤醒词走 barge；其余回退正常路径。
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '北京市面积', 'robot_speaking': True,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}}, ['北京市面积约一万六千平方公里']), ('ignore', ''))
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '嗯嗯', 'robot_speaking': True,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}}, []), ('ignore', ''))
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '打断一下', 'robot_speaking': True,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}}, []), ('barge', ''))
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '打断一下，换个问题', 'robot_speaking': True,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}}, []), ('barge', ''))
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '小智帮我查一下', 'robot_speaking': True,
             'kws_triggered': True, 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}}, []), ('barge', ''))
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '不是回声的追问', 'robot_speaking': True,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}}, ['今天天气晴']), ('normal', ''))
        # 非 robot_speaking 但音频检测到回放重叠：忽略，不误归属。
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '喇叭漏音', 'robot_speaking': False,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}}, []), ('ignore', ''))

        # 唤醒空喊与在听确认。
        route, line = av_dialogue.plan(
            {'session_id': 's1', 'text': '【唤醒】', 'wake_only': True,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'wake'}}, [])
        self.assertEqual(route, 'listen')
        self.assertIn('我在听', line)
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '你在听吗？', 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}, [])[0], 'listen')

        # 对话中的附和“嗯”静默忽略，唤醒词不忽略。
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '嗯', 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}, []), ('ignore', ''))
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '嗯', 'kws_triggered': True,
             'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}, []), ('answer', ''))

        # 多人同时说话歧义与听不清：走澄清话术。
        route, line = av_dialogue.plan(
            {'session_id': 's1', 'text': '开灯往前走', 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'ambiguous'}}, [])
        self.assertEqual(route, 'clarify')
        self.assertIn('一次一位', line)
        route, line = av_dialogue.plan(
            {'session_id': 's1', 'text': '...', 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}, [])
        self.assertEqual(route, 'clarify')
        self.assertIn('没听清', line)

        # 正常提问。
        self.assertEqual(av_dialogue.plan(
            {'session_id': 's1', 'text': '会议室怎么走', 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}, []), ('answer', ''))


class VoiceRouterTest(unittest.IsolatedAsyncioTestCase):
    async def test_opt_in_canvas_and_endpoint_safety_guards(self):
        router = av_dialogue.VoiceRouter()
        fields = {'session_id': 's1', 'text': '你在听吗', 'audio_end_ts': time.time() - 0.1,
                  'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}}
        hooks = FakeHooks()
        noted = []

        # Without canvas metadata the router stays silent.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('AV_DIALOGUE_ASR_TOPIC', None)
            self.assertEqual(
                await router.route(ASR_SOURCE, {**fields, 'av_dialogue': {}}, busy=False, recent=[], hooks=hooks, note=noted.append),
                'normal')
        self.assertEqual(hooks.calls, [])

        # 来源不匹配、多语音端点、非 mouth 资源均拒绝自动播报。
        with self.subTest(source=ASR_SOURCE):
            self.assertEqual(
                await router.route('dds:/other/asr', fields, busy=False, recent=[], hooks=hooks, note=noted.append),
                'normal')
            multi = FakeHooks(bindings={
                'on_notify': [{'mcp_id': 'a', 'tool': 'tts'}, {'mcp_id': 'b', 'tool': 'tts'}],
                'on_interrupt_speak': [{'mcp_id': 'a', 'tool': 'tts'}],
            })
            self.assertEqual(
                await router.route(ASR_SOURCE, fields, busy=False, recent=[], hooks=multi, note=noted.append),
                'normal')
            non_mouth = FakeHooks(resources=frozenset({'screen'}))
            self.assertEqual(
                await router.route(ASR_SOURCE, fields, busy=False, recent=[], hooks=non_mouth, note=noted.append),
                'normal')
            # 过期的 audio_end_ts（>3s）不再补播短应答。
            stale = {**fields, 'audio_end_ts': time.time() - 5.0}
            self.assertEqual(
                await router.route(ASR_SOURCE, stale, busy=False, recent=[], hooks=hooks, note=noted.append),
                'handled')
        self.assertEqual(hooks.calls, [])

    async def test_clarify_falls_back_during_cooldown_or_after_delay(self):
        router = av_dialogue.VoiceRouter()
        hooks = FakeHooks()
        for elapsed, delay in ((0, 0), (5, 4)):
            router.last_prompt = time.monotonic() - elapsed
            fields = json.loads(make_asr_event('Question', state='ambiguous',
                                               audio_end_ts=time.time() - delay)['text'])
            self.assertEqual(await router.route(ASR_SOURCE, fields, busy=False, recent=[],
                                                hooks=hooks, note=lambda _: None), 'normal')
        self.assertFalse(hooks.calls)

    async def test_listen_clarify_barge_and_cooldown(self):
        router = av_dialogue.VoiceRouter()
        noted = []
        with self.subTest(source=ASR_SOURCE):
            # 1) “嗯”直接忽略，不触碰 TTS。
            hooks = FakeHooks()
            r = await router.route(
                ASR_SOURCE,
                {'session_id': 's1', 'text': '嗯', 'audio_end_ts': time.time() - 0.1,
                 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'bound'}},
                busy=False, recent=[], hooks=hooks, note=noted.append)
            self.assertEqual(r, 'handled')
            self.assertEqual(hooks.calls, [])

            # 2) 纯“打断一下”在嘴忙时只触发 on_interrupt_speak 并返回 handled（不另开 LLM 轮次）。
            busy_hooks = FakeHooks(mouth_busy=True)
            r = await router.route(
                ASR_SOURCE,
                {'session_id': 's1', 'text': '打断一下', 'robot_speaking': True,
                 'audio_end_ts': time.time() - 0.1, 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}},
                busy=True, recent=[], hooks=busy_hooks, note=noted.append)
            self.assertEqual(r, 'handled')
            self.assertEqual([c[0] for c in busy_hooks.calls], ['on_interrupt_speak'])

            # 3) 带后续问题的“打断一下，明天天气怎样”停播报并走 steer。
            busy_hooks2 = FakeHooks(mouth_busy=True)
            r = await router.route(
                ASR_SOURCE,
                {'session_id': 's1', 'text': '打断一下，明天天气怎样', 'robot_speaking': True,
                 'audio_end_ts': time.time() - 0.1, 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}},
                busy=True, recent=[], hooks=busy_hooks2, note=noted.append)
            self.assertEqual(r, 'steer')
            self.assertEqual([c[0] for c in busy_hooks2.calls], ['on_interrupt_speak'])

            # 4) 唤醒空喊直连 on_notify 播报固定应答并记录回声文本，3s 内冷却不重复播。
            idle_hooks = FakeHooks(mouth_busy=False)
            wake_fields = {'session_id': 's1', 'text': '【唤醒】', 'wake_only': True,
                           'audio_end_ts': time.time() - 0.1, 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'wake'}}
            r1 = await router.route(ASR_SOURCE, wake_fields, busy=False, recent=[],
                                    hooks=idle_hooks, note=noted.append)
            r2 = await router.route(ASR_SOURCE, wake_fields, busy=False, recent=[],
                                    hooks=idle_hooks, note=noted.append)
            self.assertEqual((r1, r2), ('handled', 'handled'))
            self.assertEqual(len(idle_hooks.calls), 1)
            self.assertEqual(idle_hooks.calls[0][0], 'on_notify')
            self.assertTrue(idle_hooks.calls[0][1].get('barrier_aware'))
            self.assertEqual(noted, ['嗯，我在听，您请说。'])

    async def test_speaking_is_screen_only_even_with_legacy_gesture_binding(self):
        free_hooks = FakeHooks()
        free_hooks._bindings.update({k: [{}] for k in ("on_speaking", "on_speak_gesture", "on_hearing")})
        self.assertTrue(av_dialogue.fire_speaking_hooks(free_hooks))
        await asyncio.sleep(0)
        self.assertEqual(free_hooks.calls, [("on_speaking", {})])

        # 3) VoiceRouter 直连播报与打断分别联动 on_speaking / on_hearing。
        router = av_dialogue.VoiceRouter()
        noted = []
        with self.subTest(source=ASR_SOURCE):
            talk_hooks = FakeHooks(bindings=free_hooks._bindings, mouth_busy=False,
                                   busy_map={'on_notify': False, 'on_speak_gesture': False})
            r = await router.route(
                ASR_SOURCE,
                {'session_id': 's1', 'text': '【唤醒】', 'wake_only': True,
                 'audio_end_ts': time.time() - 0.1, 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'wake'}},
                busy=False, recent=[], hooks=talk_hooks, note=noted.append)
            await asyncio.sleep(0)
            self.assertEqual(r, 'handled')
            self.assertEqual([c[0] for c in talk_hooks.calls],
                             ['on_notify', 'on_speaking'])

            barge_hooks = FakeHooks(bindings=free_hooks._bindings, mouth_busy=True,
                                    busy_map={'on_notify': True})
            r2 = await router.route(
                ASR_SOURCE,
                {'session_id': 's1', 'text': '打断一下', 'robot_speaking': True,
                 'audio_end_ts': time.time() - 0.1, 'av_dialogue': {'source_topic': ASR_TOPIC, 'state': 'overlap'}},
                busy=True, recent=[], hooks=barge_hooks, note=noted.append)
            await asyncio.sleep(0)
            self.assertEqual(r2, 'handled')
            self.assertEqual([c[0] for c in barge_hooks.calls],
                             ['on_interrupt_speak', 'on_hearing'])


class CollectorAVDialogueIntegrationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._patches = [
            mock.patch.object(config, 'main', {'core': {'project_running': True}, 'event': {'llm': {}}}),
            mock.patch.object(event_bus, '_queue', asyncio.Queue()),
            mock.patch.object(collector, '_output', asyncio.Queue()),
            mock.patch.object(collector, '_steering_queue', asyncio.Queue(maxsize=32)),
            mock.patch.object(collector, '_priority_pending', deque()),
            mock.patch.object(collector, '_bg_buffer', deque()),
            mock.patch.object(collector, '_source_ring', {}),
            mock.patch.object(collector, '_busy', False),
            mock.patch.object(collector, '_interrupt_mode', 'steer'),
            mock.patch.object(collector, '_barge_in_threshold_ms', 500),
            mock.patch.object(collector, '_robot_speech', deque(maxlen=3)),
            mock.patch.object(collector, '_dialogue_log', deque(maxlen=40)),
            mock.patch.object(collector, '_recent_tool_calls', deque(maxlen=5)),
            mock.patch.object(collector, '_last_dialogue', None),
            mock.patch.object(collector, '_turn_steers', 0),
            mock.patch.object(collector, '_judge', None),
            mock.patch.object(collector, '_voice_router', av_dialogue.VoiceRouter()),
        ]
        for p in self._patches:
            p.start()
        self.cancel = asyncio.Event()
        self.reconsider = asyncio.Event()
        collector.set_cancel_event(self.cancel)
        collector.set_reconsider_event(self.reconsider)
        self._drain_task = asyncio.create_task(collector._drain_loop())

    async def asyncTearDown(self):
        self._drain_task.cancel()
        await asyncio.gather(self._drain_task, return_exceptions=True)
        collector.set_cancel_event(None)
        collector.set_reconsider_event(None)
        for p in reversed(self._patches):
            p.stop()

    async def feed(self, ev):
        await event_bus._queue.put(ev)
        for _ in range(20):
            await asyncio.sleep(0)
            if event_bus._queue.empty():
                break
        for _ in range(5):
            await asyncio.sleep(0)

    async def test_unwired_asr_has_no_av_hooks_or_turn_marker(self):
        with mock.patch.object(av_dialogue, 'fire_hook_async') as fire:
            await self.feed(make_asr_event('Can you hear me?', with_av=False))
            ev = collector._output.get_nowait()
            self.assertFalse(ev.get('_av_turn'))
            fire.assert_not_called()

    async def test_slow_voice_does_not_block_another_event(self):
        release = asyncio.Event()
        started = asyncio.Event()

        async def slow(*args, **kwargs):
            started.set()
            await release.wait()
            return [{'result': {'accepted': True}}]

        fake = FakeHooks()
        with mock.patch.dict('sys.modules', {'hooks': fake}), mock.patch.object(fake, 'fire', slow):
            try:
                await self.feed(make_asr_event('【唤醒】', wake_only=True))
                self.assertTrue(started.is_set())
                await self.feed(make_asr_event('Another question', with_av=False))
                self.assertFalse(collector._output.empty())
            finally:
                release.set()
                await asyncio.gather(*collector._voice_router.pending)

    async def test_dedup_distinguishes_two_tracks_and_sessions_with_same_text(self):
        collector.set_busy(True)
        # 人 A（轨迹 1）经由 _drain_loop 排队问“洗手间在哪”
        await self.feed(make_asr_event('洗手间在哪', session_id='s1', track=1))
        self.assertEqual(collector._steering_queue.qsize(), 1)

        # 同一会话、同一轨迹再次问相同问题 -> 应判重复并被 _drain_loop 丢弃
        ev_a_dup = make_asr_event('洗手间在哪', session_id='s1', track=1)
        self.assertTrue(collector._event_facts(ev_a_dup).duplicate)
        await self.feed(ev_a_dup)
        self.assertEqual(collector._steering_queue.qsize(), 1)

        # 同一会话、另一人（轨迹 2）问同一句话 -> 不得误判重复，进入队列！
        ev_b = make_asr_event('洗手间在哪', session_id='s1', track=2, changed=True)
        facts_b = collector._event_facts(ev_b)
        self.assertFalse(facts_b.duplicate)
        self.assertEqual(facts_b.speaker, f'临时轨迹-{EPOCH}:2')
        await self.feed(ev_b)
        self.assertEqual(collector._steering_queue.qsize(), 2)

        # 不同会话即使同轨迹号问同一句话 -> 不得误判重复，进入队列！
        ev_s2 = make_asr_event('洗手间在哪', session_id='s2', track=1)
        self.assertFalse(collector._event_facts(ev_s2).duplicate)
        await self.feed(ev_s2)
        self.assertEqual(collector._steering_queue.qsize(), 3)

        # 非会话传统 ASR（无 session_id、无 speaker）仍保持按文本去重
        await self.feed(make_asr_event('普通指令', session_id=None, dialogue=False, with_av=False))
        self.assertEqual(collector._steering_queue.qsize(), 4)
        ev_plain_dup = make_asr_event('普通指令', session_id=None, dialogue=False, with_av=False)
        self.assertTrue(collector._event_facts(ev_plain_dup).duplicate)
        await self.feed(ev_plain_dup)
        self.assertEqual(collector._steering_queue.qsize(), 4)

    async def test_ambiguous_transcript_never_reaches_llm_in_batch_or_steering(self):
        # 1) 空闲批处理路径：多人混合转写必须改写为纯口头澄清 JSON，不暴露原始混合文本。
        amb = make_asr_event('打开灯往前走两米', session_id='s1', state='ambiguous')
        rendered_batch = collector._format_priority_batch([amb])
        self.assertIn('一次一位', rendered_batch)
        self.assertNotIn('往前走两米', rendered_batch)

        # 2) 忙时 steering 出队路径：同样必须改写混合转写，并为正常换人提问附上 reply_hint。
        collector._steering_queue.put_nowait(amb)
        changed_q = make_asr_event('今天天气怎么样', session_id='s1', track=2, changed=True)
        collector._steering_queue.put_nowait(changed_q)
        steered = await collector.drain_steering()
        self.assertEqual(len(steered), 2)
        self.assertIn('一次一位', steered[0]['text'])
        self.assertNotIn('往前走两米', steered[0]['text'])
        self.assertIn('当前发言轨迹已变化', steered[1]['text'])

    async def test_drain_loop_routes_backchannel_and_barge_distinctly(self):
        fake_hooks = FakeHooks(mouth_busy=True)
        with mock.patch.object(hooks_mod, 'list_hooks', fake_hooks.list_hooks), \
                mock.patch.object(hooks_mod, 'notify_resources', fake_hooks.notify_resources), \
                mock.patch.object(hooks_mod, 'notify_resource_busy', fake_hooks.notify_resource_busy), \
                mock.patch.object(hooks_mod, 'fire', fake_hooks.fire):
            # “嗯”被静默吸收，既不开新 turn 也不触发中断播报。
            await self.feed(make_asr_event('嗯', session_id='s1', track=1))
            self.assertTrue(collector._output.empty())
            self.assertEqual(fake_hooks.calls, [])

            # “打断一下”在播报中只请求中断播报，不把打断词送给 LLM。
            await self.feed(make_asr_event('打断一下', session_id='s1', state='overlap',
                                           robot_speaking=True))
            self.assertTrue(collector._output.empty())
            self.assertEqual([c[0] for c in fake_hooks.calls], ['on_interrupt_speak'])

            # 忙时“打断一下，换个问题”既停播报又进入 steer 队列。
            collector.set_busy(True)
            await self.feed(make_asr_event('打断一下，换个问题', session_id='s1', state='overlap',
                                           robot_speaking=True))
            self.assertEqual([c[0] for c in fake_hooks.calls], ['on_interrupt_speak', 'on_interrupt_speak'])
            self.assertTrue(self.reconsider.is_set())
            steered = await collector.drain_steering()
            self.assertEqual(len(steered), 1)
            self.assertIn('换个问题', steered[0]['text'])

    async def test_collector_fires_on_hearing_for_real_speech_but_not_echo_or_backchannel(self):
        hearing_hooks = FakeHooks(bindings={
            'on_notify': [{'mcp_id': 'q1', 'tool': 'tts', 'action': 'speak', 'params': {}}],
            'on_interrupt_speak': [{'mcp_id': 'q1', 'tool': 'tts', 'action': 'interrupt_all', 'params': {}}],
            'on_hearing': [{'mcp_id': 'q1', 'tool': 'expression', 'action': 'play', 'params': {'emotion': 'listening'}}],
        })
        collector.note_robot_speech('北京市全市面积约一万六千四百平方公里。')
        with mock.patch.object(hooks_mod, 'list_hooks', hearing_hooks.list_hooks), \
                mock.patch.object(hooks_mod, 'has_bindings', hearing_hooks.has_bindings), \
                mock.patch.object(hooks_mod, 'notify_resources', hearing_hooks.notify_resources), \
                mock.patch.object(hooks_mod, 'notify_resource_busy', hearing_hooks.notify_resource_busy), \
                mock.patch.object(hooks_mod, 'fire', hearing_hooks.fire):
            # 1) 回声与附和“嗯”不得触发 on_hearing。
            await self.feed(make_asr_event('对，16400。', session_id='s1', state='overlap', robot_speaking=True))
            await self.feed(make_asr_event('嗯', session_id='s1', track=1))
            await asyncio.sleep(0)
            self.assertEqual(hearing_hooks.calls, [])

            # 2) 真正的前景提问触发 on_hearing。
            await self.feed(make_asr_event('明天天气怎么样', session_id='s1', track=1))
            await asyncio.sleep(0)
            self.assertEqual([c[0] for c in hearing_hooks.calls], ['on_hearing'])

    async def test_barge_routes_fire_on_hearing_exactly_once(self):
        barge_hooks = FakeHooks(mouth_busy=True, bindings={
            'on_notify': [{'mcp_id': 'q1', 'tool': 'tts', 'action': 'speak', 'params': {}}],
            'on_interrupt_speak': [{'mcp_id': 'q1', 'tool': 'tts', 'action': 'interrupt_all', 'params': {}}],
            'on_hearing': [{'mcp_id': 'q1', 'tool': 'expression', 'action': 'play', 'params': {'emotion': 'listening'}}],
        })
        with mock.patch.object(hooks_mod, 'list_hooks', barge_hooks.list_hooks), \
                mock.patch.object(hooks_mod, 'has_bindings', barge_hooks.has_bindings), \
                mock.patch.object(hooks_mod, 'notify_resources', barge_hooks.notify_resources), \
                mock.patch.object(hooks_mod, 'notify_resource_busy', barge_hooks.notify_resource_busy), \
                mock.patch.object(hooks_mod, 'fire', barge_hooks.fire):
            # 1) 忙时带问题打断（steer 路径）：精确触发 1 次 on_hearing。
            collector.set_busy(True)
            await self.feed(make_asr_event('打断一下，换个问题', session_id='s1', state='overlap',
                                           robot_speaking=True))
            if collector._voice_router.pending:
                await asyncio.gather(*list(collector._voice_router.pending))
            await asyncio.sleep(0)
            self.assertEqual([c[0] for c in barge_hooks.calls].count('on_hearing'), 1)
            self.assertEqual([c[0] for c in barge_hooks.calls].count('on_interrupt_speak'), 1)

            # 2) 空闲时带问题打断（normal 路径）：精确触发 1 次 on_hearing。
            barge_hooks.calls.clear()
            collector.set_busy(False)
            await self.feed(make_asr_event('打断一下，查下天气', session_id='s1', state='overlap',
                                           robot_speaking=True))
            if collector._voice_router.pending:
                await asyncio.gather(*list(collector._voice_router.pending))
            await asyncio.sleep(0)
            self.assertEqual([c[0] for c in barge_hooks.calls].count('on_hearing'), 1)
            self.assertEqual([c[0] for c in barge_hooks.calls].count('on_interrupt_speak'), 1)

            # 3) 纯打断短语（handled 路径）：精确触发 1 次 on_hearing。
            barge_hooks.calls.clear()
            await self.feed(make_asr_event('打断一下', session_id='s1', state='overlap',
                                           robot_speaking=True))
            if collector._voice_router.pending:
                await asyncio.gather(*list(collector._voice_router.pending))
            await asyncio.sleep(0)
            self.assertEqual([c[0] for c in barge_hooks.calls].count('on_hearing'), 1)
            self.assertEqual([c[0] for c in barge_hooks.calls].count('on_interrupt_speak'), 1)


if __name__ == '__main__':
    unittest.main()
