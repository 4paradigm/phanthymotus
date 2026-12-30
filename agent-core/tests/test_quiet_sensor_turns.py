"""没回应的传感器轮不进大模型历史，但照样落库。

U1 前台现场（2026-12-24）：有人走近时 zone_watch 发 zone_dwell，skill 要求每次都开口。
模型有几次直接 finish 之后，历史里就留下「zone_dwell → finish」的样例，后面越来越多次
照着学：最近 14 轮里有 0–1 条这种样例时 11 次开口 8 次，有 2 条以上时 9 次只开口 1 次。
用同样的请求重放，改 skill、改系统提示词都没用，只去掉这些样例就每次都开口。

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_quiet_sensor_turns.py
"""
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import event  # noqa: E402,F401
import collector  # noqa: E402
from config import _get_conn  # noqa: E402

llm_mod = sys.modules['event.llm']

ZONE = 'dds:/remote_control/camera/objects/zone_events'
MIC = 'dds:/remote_control/mic/clean/asr'
DWELL = {'event': 'zone_dwell', 'zone': 'entrance', 'label': 'person'}


def _trigger(*events) -> dict:
    """用 collector 真正的格式化函数拼触发消息，格式改了这里会跟着失败。"""
    batch = collector._format_priority_batch(
        [{'source': s, 'ts': 1798083394.0, 'text': json.dumps(p, ensure_ascii=False)} for s, p in events])
    return {'role': 'user', 'content': f'<status time="2026-12-24 11:36:34">\n</status>\n\n{batch}'}


def _notice(source: str, payload: dict) -> dict:
    return {'role': 'user', 'content':
            f'[system notification source={source}]\n{json.dumps(payload, ensure_ascii=False)}'}


def _call(name: str, args: str = '{}', content: str = '') -> list[dict]:
    cid = f'call_{name}'
    return [{'role': 'assistant', 'content': content, 'tool_calls': [
                {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': args}}]},
            {'role': 'tool', 'tool_call_id': cid, 'content': '完成'}]


FINISH = _call('finish')
SPEAK = _call('mcp__tts__speak', '{"text": "您好"}')
QUIET = [_trigger((ZONE, DWELL)), *FINISH]


class TestQuietSensorTurn(unittest.TestCase):

    def test_sensor_event_then_bare_finish_is_quiet(self):
        self.assertTrue(llm_mod._is_quiet_sensor_turn(QUIET))
        self.assertTrue(llm_mod._is_quiet_sensor_turn(
            [_trigger((ZONE, DWELL), (ZONE, DWELL)), _notice(ZONE, DWELL), *FINISH]))

    def test_anything_else_stays_visible(self):
        done = {'type': 'action_complete', 'action_id': 'print-1', 'status': 'completed'}
        cases = {
            '开了口': [_trigger((ZONE, DWELL)), *SPEAK, *FINISH],
            '写了 content': [_trigger((ZONE, DWELL)), *_call('finish', content='有人来了')],
            '有人说话': [_trigger((MIC, {'text': '小范不用了'})), *FINISH],
            '同一批里有人说话': [_trigger((ZONE, DWELL), (MIC, {'text': '你好'})), *FINISH],
            '中途有人说话': [_trigger((ZONE, DWELL)), _notice(MIC, {'text': '你好'}), *FINISH],
            '动作回执': [_trigger(('dds:/acp/complete', done)), *FINISH],
            '中途收到动作回执': [_trigger((ZONE, DWELL)), _notice('dds:/acp/complete', done), *FINISH],
            '内部事件': [_trigger(('subagent', {'text': '后台任务完成'})), *FINISH],
            '没跑完就被打断': [_trigger((ZONE, DWELL))],
            '普通文本': [{'role': 'user', 'content': '你好'}, *FINISH],
            '空轮次': [],
        }
        for name, turn in cases.items():
            with self.subTest(name):
                self.assertFalse(llm_mod._is_quiet_sensor_turn(turn))


class TestHistory(unittest.TestCase):

    def setUp(self):
        with _get_conn() as conn:
            conn.execute('DELETE FROM chat_messages')
            conn.execute('DELETE FROM chat_sessions')
        self.ev = llm_mod.Event()

    def _save(self, turn):
        self.ev._current_turn = list(turn)
        self.ev._current_index = None                      # 和 _one_turn 开头一样：新的一轮
        self.ev._save_current_turn({'source': 'test', 'text': 'x'})

    def test_quiet_turns_are_saved_but_not_sent_to_the_model(self):
        spoke = [_trigger((ZONE, DWELL)), *SPEAK, *FINISH]
        for turn in (spoke, QUIET, QUIET, spoke, QUIET):
            self._save(turn)
        with _get_conn() as conn:
            rows = conn.execute('SELECT messages FROM chat_messages').fetchall()
        self.assertEqual(len(rows), 5)                     # 库里一轮不少
        self.assertEqual(len(self.ev._turns), 5)           # 压缩进摘要时也还在
        history = self.ev._build_history()
        self.assertEqual(sum(m['role'] == 'user' for m in history), 2)

    def test_quiet_turns_do_not_use_up_the_full_detail_window(self):
        long_result = 'x' * 300
        said = [{'role': 'user', 'content': '我是来面试的'}, *_call('mcp__badge__list')]
        said[-1] = {**said[-1], 'content': long_result}
        self._save(said)
        for _ in range(8):                                 # 比 tier1（6 轮）多
            self._save(QUIET)
        self.assertIn(long_result, [m.get('content') for m in self.ev._build_history()])


if __name__ == '__main__':
    unittest.main()
