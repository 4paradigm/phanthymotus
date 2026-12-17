"""
steer_judge.py — 主 agent 忙时，新来的事件该怎么处理。

`interrupt_mode: judge` 的判定部分。collector 只在**主 agent 正在跑一轮**时才问这里；
空闲时事件直接开新一轮，一个字都不判（设计稿 §5）。

两层，先便宜的后贵的：

1. **规则层**（`rule_verdict`，纯函数，不调模型）—— 唤醒词、停止词、附和、回声、
   回执类来源、重复。它定得了的事件毫秒级出结论，唤醒词和停止词因此不会被模型拖慢。
2. **模型判定**（`Judge`）—— 规则定不了的，交给一个小模型四选一。

结论只有四个，每个都对应 collector 里早就有的一种处理，没有新的执行路径：

    interrupt  掐断这一轮、停止说话   = interrupt 模式现在做的（_cancel_event）
    steer      作废当前推理、带新消息重来 = steer 模式现在做的（steering_queue + reconsider）
    queue      工具间隙再带进去        = steering_queue，但不叫醒推理
    ignore     送后台旁听              = P=0 的 asr_background 走的那条路

规则层另有两个只有它能给的结论：`drop`（回声、重复 —— 连后台都不该进）和 `defer`
（bot 渠道的消息，保持原来的特殊处理：等这一轮结束再单独一轮）。

**这个模块不碰 collector 的任何状态。** 规则层只看传进来的 `Facts`，`Judge` 通过构造时
传进来的回调取上下文、调模型、落结论。这样两者都能脱离事件循环和真模型单独测。
"""

from __future__ import annotations

import asyncio
import difflib
import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Awaitable, Callable

VERDICTS = ('interrupt', 'steer', 'queue', 'ignore')
DROP = 'drop'
DEFER = 'defer'

# 这些来源的事件忙时只排队、不作废在飞的推理：它们不是有人在跟机器人说话，晚一轮
# 看到没有损失。名字和 #474（fix/u1-front-desk）里 steer 模式用的那份一致，两边合并
# 时应当只留一份。
QUEUE_ONLY_SOURCES = ('acp', 'scheduler', 'subagent')

# 同一轮里最多改道几次。第 3 次起降为 queue：一群人轮流说话时，每句都作废一次推理，
# 主 agent 就永远做不完这一轮（U1 前台 12-09 实测，访客等了 63 s）。
STEER_CAP_PER_TURN = 2

# 每分钟最多发几次判定请求。超了就只走规则层，规则定不了的一律 queue —— 宁可晚一点，
# 也不让一屋子闲聊把判定模型的账单刷上去。
RATE_CAP_PER_MIN = 30

# 停止词：**整句**或**第一个分句**就是它时才算。只看「以它开头」会把「停车场在哪」
# 判成打断。
STOP_WORDS = frozenset({
    '停', '停下', '停下来', '停一下', '停止', '别说了', '别说', '不要说了',
    '等一下', '等等', '等会', '等会儿', '闭嘴', 'stop',
})

# 附和：整句（去掉标点后）在这张表里，或者不超过 2 个字且每个字都是语气字。
AV_INTERRUPTS = {"打断一下", "请等一下", "稍等一下", "先听我说", "让我说完", "等一等"}
AV_FEEDBACK = {"你在听吗", "你还在听吗", "你听得到吗", "你能听见我吗"}


BACKCHANNEL = frozenset({
    '嗯', '嗯嗯', '好', '好的', '好好', '对', '对对', '对的', '哦', '哦哦', '啊', '呃', '额',
    '噢', '喔', '行', '是', '是的', '嗯哼', '唔', 'ok', 'okay', 'yes', 'yeah', 'mhm', 'uh', 'um',
})
_BACKCHANNEL_CHARS = frozenset('嗯好对哦啊呃额噢喔哈唔诶欸行是')

# 回声判定的相似度门槛：听到的字里有多少比例能在机器人刚说的话里按顺序找到。
ECHO_SIMILARITY = 0.6

_STRIP_RE = re.compile(r'[\W_]+', re.UNICODE)
_CLAUSE_SPLIT_RE = re.compile(r'[\s,，.。!！?？;；:：、…~～]+')


def normalize(text: str) -> str:
    """去掉标点和空白、转小写。CJK 字符在 Python 的 `\\w` 里，不会被删。"""
    return _STRIP_RE.sub('', text or '').lower()


def first_clause(text: str) -> str:
    for part in _CLAUSE_SPLIT_RE.split(text or ''):
        if part.strip():
            return part
    return ''


def is_stop_utterance(text: str) -> bool:
    """整句或第一个分句是停止词（含「停停停」这种重复）。"""
    clause = normalize(first_clause(text))
    if not clause:
        return False
    if clause in STOP_WORDS:
        return True
    for word in STOP_WORDS:
        n = len(word)
        if len(clause) > n and len(clause) % n == 0 and clause == word * (len(clause) // n):
            return True
    return False


def is_backchannel(text: str) -> bool:
    """附和：词表里的整句、≤2 个语气字，或只有一个字。

    「只有一个字」是 Orin6 12-12 实测加的：sensevoice 把一声「嗯」写成「う。」或
    「呢？」，词表永远对不上，每一声都白跑一次模型判定（~1 s）。一个字的话在主
    agent 忙的时候不足以改变它在做的事；停止词（「停」）和唤醒词在这条规则之前
    判，不受影响；主 agent 空闲时不过规则层，一个字的回答（「要」）照常开一轮。
    """
    n = normalize(text)
    if not n:
        return False
    if n in BACKCHANNEL or len(n) == 1:
        return True
    return len(n) <= 2 and all(c in _BACKCHANNEL_CHARS for c in n)


# ── 中文数字 → 阿拉伯数字（只给回声比对用）─────────────────────────────────
# ASR 把数字写成「16400」，播报原文是「一万六千四百」—— 字面上一个字都对不上，
# 回声规则因此漏过（Orin6 12-12：「全市面积约16400」被当成新问题开了一轮）。
# 两边都换成阿拉伯数字再比。「一下」「一句」里的「一」两边同样会变成 1，不影响比对。
_CN_DIGITS = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
              '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_CN_UNITS = {'十': 10, '百': 100, '千': 1000}
_CN_BIG = {'万': 10_000, '亿': 100_000_000}
_CN_NUM_RE = re.compile('[零〇一二两三四五六七八九十百千万亿点]+')


def _cn_int(run: str) -> str:
    if not any(c in _CN_UNITS or c in _CN_BIG for c in run):
        return ''.join(str(_CN_DIGITS[c]) for c in run if c in _CN_DIGITS)  # 逐位读：一六四
    total = section = number = 0
    for c in run:
        if c in _CN_DIGITS:
            number = _CN_DIGITS[c]
        elif c in _CN_UNITS:
            section += (number or (1 if c == '十' else 0)) * _CN_UNITS[c]
            number = 0
        elif c == '万':
            total += (section + number) * 10_000   # 两亿三千万：万只乘它前面这一节
            section = number = 0
        elif c == '亿':
            total = (total + section + number) * 100_000_000
            section = number = 0
    return str(total + section + number)


def _cn_numerals_to_digits(text: str) -> str:
    def convert(m: 're.Match') -> str:
        run = m.group(0)
        lead = len(run) - len(run.lstrip('点'))
        run = run.strip('点')            # 「有点」「一点」里落单的「点」不是小数点
        if not any(c in _CN_DIGITS or c in _CN_UNITS for c in run):
            return m.group(0)
        whole, _, frac = run.partition('点')
        out = _cn_int(whole) if whole else '0'
        if frac:
            out += '.' + ''.join(str(_CN_DIGITS[c]) for c in frac if c in _CN_DIGITS)
        tail = len(m.group(0)) - lead - len(run)
        return '点' * lead + out + '点' * tail
    return _CN_NUM_RE.sub(convert, text or '')


def _echo_form(text: str) -> str:
    return normalize(_cn_numerals_to_digits(text))


def echo_score(heard: str, spoken: str) -> float:
    """听到的那句有多大比例是机器人自己刚说的话（按顺序匹配的字数 / 听到的字数）。

    分母用「听到的」不用「说的」：回声消除漏出来的通常是一整句里的两三个字
    （设计稿 §8 里的「贵姓」），拿它和整句比整体相似度会很低，但它的每个字都在
    那句话里。
    """
    h, s = _echo_form(heard), _echo_form(spoken)
    if not h or not s:
        return 0.0
    if h in s:
        return 1.0
    matcher = difflib.SequenceMatcher(None, h, s, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(h)


def is_echo(heard: str, recent_speech: list[str],
            threshold: float = ECHO_SIMILARITY) -> bool:
    return any(echo_score(heard, spoken) >= threshold for spoken in recent_speech)


def is_dialogue_echo(facts: 'Facts', recent_speech: list[str]) -> bool:
    """会话中的语音、说的时候机器人在出声、内容像它刚说的话 —— 机器人自己的回声。

    规则层在主 agent 忙时用它；collector 在主 agent **空闲**时也要先用它挡一下：
    机器人一说完这一轮就结束了，而它最后几个字的回声恰好在这时转写出来，以前直接
    开新一轮，机器人去回答自己说过的话，回答的回声又开下一轮（Orin6 12-12 实测）。
    """
    return bool(facts.dialogue and facts.robot_speaking and facts.text
                and is_echo(facts.text, recent_speech))


@dataclass
class Facts:
    """规则层需要知道的、关于一条事件的全部事实。由 collector 从事件里抽出来。

    `duplicate` / `bot_channel` 依赖 collector 的队列状态，所以由它算好了放进来，
    规则表本身保持是纯函数。
    """
    source: str = ''
    text: str = ''
    is_asr: bool = False
    dialogue: bool = False
    kws_triggered: bool = False
    wake_only: bool = False
    robot_speaking: bool = False
    duration_ms: float = 0.0
    session_id: str | None = None
    session_opened_by: str | None = None
    speaker: str = ''
    bot_channel: bool = False
    duplicate: bool = False

    @property
    def queue_only_source(self) -> bool:
        source = self.source.lower()
        return any(key in source for key in QUEUE_ONLY_SOURCES)


def is_barge_in_backchannel(facts: Facts, threshold_ms: int) -> bool:
    """steer / interrupt / followup 模式沿用的 barge-in 过滤：太短的语音不算打断。

    唤醒词和停止词豁免。这条阈值以前读错了字段（`duration_ms`，ASR 发的是
    `audio_duration_ms`），从来没生效过；修好之后，一句不到 500 ms 的「停」会第一次
    被它吃掉 —— 所以豁免必须和修复一起上。
    """
    if not facts.is_asr or threshold_ms <= 0:
        return False
    if facts.kws_triggered or is_stop_utterance(facts.text):
        return False
    return 0 < facts.duration_ms < threshold_ms


def rule_verdict(facts: Facts, *, barge_in_threshold_ms: int,
                 recent_robot_speech: list[str]) -> tuple[str, str] | None:
    """规则层。返回 (结论, 原因)，定不了时返回 None 交给模型。

    顺序就是优先级：先挡掉保持原样的特殊情况，再按「越确定、越要快」排。
    """
    if facts.bot_channel:
        return DEFER, 'bot 渠道消息，保持原有处理：本轮结束后单独一轮'
    if facts.duplicate:
        return DROP, '和已在排队的事件相同'
    if facts.queue_only_source:
        return 'queue', '回执 / 定时检查 / 子代理汇报，只排队'
    if facts.is_asr and is_stop_utterance(facts.text):
        return 'interrupt', '停止词'
    if facts.is_asr and facts.kws_triggered:
        return 'steer', '叫了唤醒词'
    if facts.dialogue:
        if is_dialogue_echo(facts, recent_robot_speech):
            return DROP, '回声：和机器人正在说的话高度相似'
        if is_backchannel(facts.text):
            return 'ignore', '附和'
        if barge_in_threshold_ms > 0 and 0 < facts.duration_ms < barge_in_threshold_ms:
            return 'ignore', f'语音短于 {barge_in_threshold_ms} ms'
    elif is_barge_in_backchannel(facts, barge_in_threshold_ms):
        return DROP, f'语音短于 {barge_in_threshold_ms} ms（barge-in 阈值）'
    return None


def finalize_verdict(verdict: str, facts: Facts) -> tuple[str, str]:
    """模型给的结论落地前的两道硬约束。返回 (结论, 附注)。

    * 不认识的结论 → queue。
    * 只有会话中的语音可以 ignore。人发来的消息（飞书、远程控制）最低也是 queue，
      不能因为模型一句「不是对你说的」就被丢到后台。
    """
    if verdict not in VERDICTS:
        return 'queue', f'无效结论 {verdict!r}，按 queue'
    if verdict == 'ignore' and not facts.dialogue:
        return 'queue', '非会话语音不能忽略，改为 queue'
    return verdict, ''


# ── 模型判定 ─────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
你是机器人主 agent 的「忙时判定器」。主 agent 正在处理一件事时，又来了新的事件。
你只需要为每个新事件选一个处理方式，不要回答事件本身。

四个选项：
- interrupt：立刻停下当前这一轮并停止说话。只用于对方明确要机器人马上停、或情况紧急。
- steer：作废当前推理，带着新消息重新想。用于对方在对机器人说话、且内容会改变当前要做的事（纠正、补充、换话题、新的请求）。
- queue：不打断，等当前步骤的间隙再带进去。用于和机器人有关、但不急的内容，或拿不准的时候。
- ignore：不是对机器人说的（旁人之间的闲聊、自言自语、电视里的声音），送去后台旁听。只能用于 dialogue=true 的语音。

判断依据：当前这一轮在做什么、机器人正在说什么、这次对话最近说过的话（谁说的）。
同一个人紧接着机器人的问题回答，通常是对机器人说的；两个人之间互相说的话、和当前话题无关的闲聊，通常不是。
拿不准时选 queue，不要选 interrupt。

只输出一个 JSON 对象，不要任何其他文字：
{"verdicts": [{"id": <事件 id>, "verdict": "interrupt|steer|queue|ignore", "reason": "<不超过 20 字>"}]}
"""


def build_messages(context: dict, events: list[dict]) -> list[dict]:
    """拼判定请求。`context` 由 collector 给，`events` 是待判定事件的摘要（带 id）。"""
    lines = []
    trigger = context.get('trigger') or '（未知）'
    lines.append(f'## 当前这一轮的触发事件\n{trigger}')
    goals = context.get('goals') or []
    if goals:
        lines.append('## 进行中的任务\n' + '\n'.join(f'- {g}' for g in goals))
    tools = context.get('tool_calls') or []
    lines.append('## 最近的工具调用\n' + ('\n'.join(f'- {t}' for t in tools) or '（无）'))
    speech = context.get('robot_speech') or '（没有）'
    lines.append(f'## 机器人正在 / 刚刚说的话\n{speech}')
    dialogue = context.get('dialogue') or []
    if dialogue:
        lines.append('## 这次对话最近说过的话\n' + '\n'.join(f'- {d}' for d in dialogue))
    lines.append('## 待判定的事件\n' + '\n'.join(
        json.dumps(e, ensure_ascii=False) for e in events))
    return [
        {'role': 'system', 'content': _SYSTEM_PROMPT},
        {'role': 'user', 'content': '\n\n'.join(lines)},
    ]


def parse_verdicts(content: str, ids: list[int]) -> dict[int, tuple[str, str]] | None:
    """从模型输出里取 {id: (verdict, reason)}。整体解析不了返回 None。

    容忍 ```json 围栏、前后多余文字、顶层直接是列表、只有一个事件时省略 id。
    """
    if not content:
        return None
    text = content.strip()
    start_obj, start_list = text.find('{'), text.find('[')
    candidates = []
    if start_obj != -1:
        candidates.append(text[start_obj:text.rfind('}') + 1])
    if start_list != -1:
        candidates.append(text[start_list:text.rfind(']') + 1])
    data = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            break
        except (ValueError, TypeError):
            continue
    if data is None:
        return None
    if isinstance(data, dict):
        items = data.get('verdicts')
        if items is None and 'verdict' in data:
            items = [data]
    else:
        items = data
    if not isinstance(items, list):
        return None
    out: dict[int, tuple[str, str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        verdict = str(item.get('verdict', '')).strip().lower()
        reason = str(item.get('reason', '') or '')[:80]
        raw_id = item.get('id')
        if raw_id is None and len(ids) == 1:
            raw_id = ids[0]
        try:
            out[int(raw_id)] = (verdict, reason)
        except (TypeError, ValueError):
            continue
    return out


@dataclass
class _Pending:
    ev: dict
    facts: Facts
    turn_seq: int


ApplyFn = Callable[[dict, Facts, str, str, str, int], Awaitable[None]]


class Judge:
    """模型判定器。**同一时刻最多一个请求在飞。**

    判定进行中又来的事件先攒着，这一次判完再把攒下的一起判。VAD 把一句话切成几段时，
    后面几段会在这个等待里自然合到一起，不用再单独做一步合并（设计稿 §5）。

    回调：
      call(messages, model) -> str       调模型，返回文本
      apply(ev, facts, verdict, reason, by, turn_seq)  落结论（collector 实现）
      context(pending_facts) -> dict     当前这一轮的上下文
      settings() -> (model, timeout_s)   每次调用前现读配置，改了不用重启
    """

    def __init__(self, *, call: Callable[[list[dict], str | None], Awaitable[str]],
                 apply: ApplyFn, context: Callable[[list[Facts]], dict],
                 settings: Callable[[], tuple[str | None, float]],
                 rate_per_min: int = RATE_CAP_PER_MIN,
                 clock: Callable[[], float] = time.monotonic):
        self._call = call
        self._apply = apply
        self._context = context
        self._settings = settings
        self._rate = rate_per_min
        self._clock = clock
        self._pending: list[_Pending] = []
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task | None = None
        self._calls: deque = deque()
        self.in_flight = 0          # 测试用：任一时刻不应超过 1
        self.max_in_flight = 0
        self.batches: list[int] = []  # 测试用：每次调用判了几个事件

    # 限流 ---------------------------------------------------------------------

    def _prune(self) -> None:
        horizon = self._clock() - 60.0
        while self._calls and self._calls[0] < horizon:
            self._calls.popleft()

    def rate_ok(self) -> bool:
        self._prune()
        return len(self._calls) < self._rate

    # 入口 ---------------------------------------------------------------------

    def submit(self, ev: dict, facts: Facts, turn_seq: int) -> None:
        self._pending.append(_Pending(ev, facts, turn_seq))
        if self._wake is None:
            self._wake = asyncio.Event()
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.ensure_future(self._run())

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    async def idle(self) -> None:
        """测试用：等到没有在判、也没有攒着的事件。"""
        while self._pending or self.in_flight:
            await asyncio.sleep(0)
            if self._task is not None and self._task.done():
                break

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    # 循环 ---------------------------------------------------------------------

    async def _run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            if not self._pending:
                continue
            batch, self._pending = self._pending, []
            try:
                await self._judge(batch)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - 判定器不能死
                print(f'[steer_judge] batch failed ({type(error).__name__}: {error}); '
                      f'{len(batch)} event(s) → queue')
                for p in batch:
                    await self._safe_apply(p, 'queue', '判定器内部错误，按 queue', 'model')

    async def _safe_apply(self, p: _Pending, verdict: str, reason: str, by: str) -> None:
        try:
            await self._apply(p.ev, p.facts, verdict, reason, by, p.turn_seq)
        except Exception as error:  # noqa: BLE001
            print(f'[steer_judge] apply failed: {type(error).__name__}: {error}')

    async def _judge(self, batch: list[_Pending]) -> None:
        if not self.rate_ok():
            for p in batch:
                await self._safe_apply(p, 'queue', f'判定超过每分钟 {self._rate} 次，按 queue', 'rule')
            return
        ids = list(range(1, len(batch) + 1))
        summaries = []
        for i, p in zip(ids, batch):
            f = p.facts
            entry = {'id': i, 'source': f.source, 'text': f.text}
            if f.dialogue:
                entry['dialogue'] = True
            if f.speaker:
                entry['speaker'] = f.speaker
            if f.robot_speaking:
                entry['robot_speaking'] = True
            if f.session_opened_by:
                entry['session_opened_by'] = f.session_opened_by
            summaries.append(entry)
        model, timeout_s = self._settings()
        try:
            context = self._context([p.facts for p in batch])
        except Exception as error:  # noqa: BLE001 - 少点上下文也能判
            print(f'[steer_judge] context failed: {error}')
            context = {}
        messages = build_messages(context, summaries)

        self._calls.append(self._clock())
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.batches.append(len(batch))
        failure = ''
        parsed = None
        t0 = time.monotonic()
        try:
            content = await asyncio.wait_for(self._call(messages, model), timeout=timeout_s)
            parsed = parse_verdicts(content, ids)
            if parsed is None:
                failure = f'判定输出解析失败，按 queue'
                print(f'[steer_judge] unparseable output: {str(content)[:200]!r}')
        except asyncio.TimeoutError:
            failure = f'判定超时（{int(timeout_s * 1000)} ms），按 queue'
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            failure = f'判定失败（{type(error).__name__}），按 queue'
            print(f'[steer_judge] call failed: {type(error).__name__}: {error}')
        finally:
            self.in_flight -= 1
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        print(f'[steer_judge] judged {len(batch)} event(s) in {elapsed_ms} ms'
              + (f' — {failure}' if failure else ''))

        for i, p in zip(ids, batch):
            if failure:
                await self._safe_apply(p, 'queue', failure, 'model')
                continue
            verdict, reason = parsed.get(i, ('', ''))
            if not verdict:
                await self._safe_apply(p, 'queue', '判定输出缺这一条，按 queue', 'model')
                continue
            final, note = finalize_verdict(verdict, p.facts)
            await self._safe_apply(p, final, f'{reason}（{note}）' if note else reason, 'model')
