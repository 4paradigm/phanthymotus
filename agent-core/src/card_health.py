"""卡片故障监视：发现已启动的卡片坏了，先自动重启它，救不回来再叫人。

以前没有任何一处会在启动**之后**再看卡片一眼。一张卡片中途报 `state: "error"`、
或者它所在的服务不再应答，画布仍然显示运行中，机器人就一直聋着或瞎着，直到有人
走过去发现。U1 前台 2026-12-27 就这样停听了 26 小时。

判断全部由这里的固定规则完成，不经过大模型 —— 听不见的时候，大模型根本没有机会
被唤醒。通知走 hooks（`on_card_fault` / `on_card_recovered`），由哪张卡片、发到哪里
由声明了 `x-hooks` 的驱动决定，这里不认识任何具体的卡片。

只监视「经 mcp_call_tool 启动、且没有被停掉」的卡片：操作者停掉的卡片不算故障。
"""

from __future__ import annotations

import asyncio
import socket
import time
from dataclasses import dataclass, field

import config
import hooks
from tool_config import find_tool

CHECK_INTERVAL_S = 20
INFO_TIMEOUT_S = 10
# 连续几次都坏才算故障。感知这类服务会自己重启内部进程，其间短暂报 error；
# 给它一分钟，免得两边抢着重启。
FAULT_CHECKS = 3
START_TIMEOUT_S = 120
# 重启之后多久还没好，才认定重启没用。
RESTART_GRACE_S = 60
# 模型冷加载可以很久，和 start-project 的上限一致。
LOADING_LIMIT_S = 900
# 反复「重启就好、过会儿又坏」的卡片，不能无限地自己重启而不告诉人。
RESTART_WINDOW_S = 3600
MAX_RESTARTS = 3
NOTIFY_RETRY_S = 60

HOOK_FAULT = 'on_card_fault'
HOOK_RECOVERED = 'on_card_recovered'

OK, LOADING, ERROR, OFFLINE, DROPPED = 'ok', 'loading', 'error', 'offline', 'dropped'


@dataclass
class Card:
    mcp_id: str
    tool: str
    card_id: str
    start_args: dict
    # 最近一次正常时 info 报的 state；None = 还没有成功问到过。
    healthy_state: str | None = None
    answered: bool = False
    # ── 当前这次故障 ──
    bad: int = 0
    since: float = 0.0
    verdict: str = OK
    reason: str = ''
    restarted_at: float = 0.0
    alarmed: bool = False
    # ── 跨故障 ──
    restarts: list = field(default_factory=list)

    def clear_fault(self) -> None:
        self.bad, self.since, self.verdict, self.reason = 0, 0.0, OK, ''
        self.restarted_at, self.alarmed = 0.0, False


_cards: dict[str, Card] = {}
_last_notify_try = 0.0


# ── 谁在跑 ───────────────────────────────────────────────────────────────────

def note_stop(arguments: dict) -> None:
    """有人要停这张卡片。请求发出前就记，停止失败也算不再监视。"""
    if arguments.get('action') == 'stop':
        _cards.pop(arguments.get('instance_id') or '', None)


def note_start(mcp_id: str, tool: str, arguments: dict, result) -> None:
    """一张卡片启动成功：记下它的启动参数，重启时原样再用。"""
    card_id = arguments.get('instance_id') or ''
    if arguments.get('action') != 'start' or not card_id:
        return
    from api.config import tool_state_of
    if (not isinstance(result, dict) or result.get('code') != 200
            or tool_state_of(result)[0] == 'error'):
        _cards.pop(card_id, None)
        return
    _cards[card_id] = Card(mcp_id, tool, card_id, dict(arguments))


def _restartable(card: Card) -> bool:
    """能不能不问人就重启。

    执行器不行；驱动着别的卡片的处理器（导航、VLA，启动参数里带着下游的控制接口）
    也不行：机器人在没人下令时重新进入运动控制，比停着更糟。它们只报警。
    """
    if card.start_args.get('control_interface') or card.start_args.get('control_interfaces'):
        return False
    return find_tool(card.mcp_id, card.tool).get('type') in ('sensor', 'processor')


# ── 检查 ─────────────────────────────────────────────────────────────────────

async def _call(card: Card, arguments: dict, timeout_s: float) -> dict:
    """直接调卡片，不经过 note_start / note_stop —— 自己的重启不该改动监视名单。"""
    from api.mcp_manage import MCPCallRequest, call_card
    try:
        return await asyncio.wait_for(
            call_card(card.mcp_id, MCPCallRequest(tool=card.tool, arguments=arguments),
                      timeout_s=timeout_s),
            timeout_s + 2)
    except Exception as error:  # noqa: BLE001 - 问不到就是问不到，原因给人看
        return {'code': 500, 'message': str(error) or type(error).__name__}


async def _probe(card: Card) -> tuple[str, str]:
    from api.config import payload_of, stop_rules, tool_state_of
    arguments = {'action': 'info', 'instance_id': card.card_id}
    for key in ('input_topic', 'input_topics'):
        if key in card.start_args:
            arguments[key] = card.start_args[key]
    result = await _call(card, arguments, INFO_TIMEOUT_S)
    if result.get('code') != 200:
        # 有的卡片从来就不会答 info。只有以前答过、现在不答了才是变坏。
        return (OFFLINE, '所在的服务没有应答') if card.answered else (OK, '')
    card.answered = True
    state, message = tool_state_of(result)
    # 只认卡片明说的 state。光有 error 字段的，多半是不认识 info 这个动作。
    if 'state' not in payload_of(result):
        return OK, ''
    if state in stop_rules(find_tool(card.mcp_id, card.tool))['failed']:
        return ERROR, message or '卡片报告故障'
    if state == 'loading':
        return LOADING, ''
    if (card.verdict in (OFFLINE, DROPPED) and state == 'idle'
            and card.healthy_state not in (None, 'idle')):
        # 服务回来了，但它重启过，不记得自己在跑这张卡片。
        return DROPPED, '所在的服务重启过，卡片没有恢复运行'
    card.healthy_state = state
    return OK, ''


async def _restart(card: Card) -> None:
    now = time.monotonic()
    card.restarted_at = now
    card.restarts.append(now)
    print(f'[card-health] restarting {card.tool} ({card.card_id}): {card.reason}')
    await _call(card, {'action': 'stop', 'instance_id': card.card_id}, INFO_TIMEOUT_S)
    if not _still_ours(card):
        return
    result = await _call(card, card.start_args, START_TIMEOUT_S)
    if not _still_ours(card):
        # 重启到一半，操作者按了停止。别把他停掉的东西留在运行状态。
        if _cards.get(card.card_id) is None:
            await _call(card, {'action': 'stop', 'instance_id': card.card_id}, INFO_TIMEOUT_S)
        return
    print(f'[card-health] restart of {card.tool} ({card.card_id}) → code={result.get("code")}')


def _still_ours(card: Card) -> bool:
    return _cards.get(card.card_id) is card and _watching()


def _watching() -> bool:
    """项目在跑，而且没有正在进行的启动或停止。"""
    from api import config as api_config
    task = api_config._start_project_task
    return (bool((config.main.get('core') or {}).get('project_running'))
            and (task is None or task.done())
            and not api_config.teardown_running())


async def _check(card: Card) -> str:
    """看一张卡片。返回 'fault'（该报警）、'recovered'（报过警、现在好了）或 ''。"""
    verdict, reason = await _probe(card)
    if not _still_ours(card):
        return ''
    now = time.monotonic()
    if verdict == LOADING:
        if not card.bad or now - card.since < LOADING_LIMIT_S:
            return ''
        verdict, reason = ERROR, '一直停在加载中'
    if verdict == OK:
        if not card.bad:
            return ''
        print(f'[card-health] {card.tool} ({card.card_id}) recovered after '
              f'{now - card.since:.0f}s, restarted={bool(card.restarted_at)}')
        recovered = card.alarmed
        card.clear_fault()
        return 'recovered' if recovered else ''

    if not card.bad:
        card.since = now
        print(f'[card-health] {card.tool} ({card.card_id}) {verdict}: {reason}')
    card.bad += 1
    card.verdict, card.reason = verdict, reason
    if card.bad < FAULT_CHECKS:
        return ''
    card.restarts = [t for t in card.restarts if now - t < RESTART_WINDOW_S]
    if (verdict != OFFLINE and not card.restarted_at
            and len(card.restarts) < MAX_RESTARTS and _restartable(card)):
        await _restart(card)
        return ''
    if card.restarted_at and now - card.restarted_at < RESTART_GRACE_S:
        return ''
    return '' if card.alarmed else 'fault'


# ── 通知 ─────────────────────────────────────────────────────────────────────

def _robot_name() -> str:
    return (config.main.get('peer_settings') or {}).get('display_name') or socket.gethostname()


def fault_text(cards: list[Card]) -> str:
    now = time.monotonic()
    lines = [f'【{_robot_name()}】有卡片出故障，没能自动恢复，请帮忙看一下：']
    for card in cards:
        tried = '，自动重启过仍未恢复' if card.restarted_at else ''
        if not card.restarted_at and len(card.restarts) >= MAX_RESTARTS:
            tried = f'，一小时内已自动重启 {len(card.restarts)} 次，仍反复出错'
        minutes = max(1, round((now - card.since) / 60))
        lines.append(f'- {card.tool}：{card.reason[:80]}（已持续约 {minutes} 分钟{tried}）')
    lines.append('处理办法：打开机器人的控制网页，点「停止」，等全部停下后再点「启动」。')
    return '\n'.join(lines)


def recovered_text(cards: list[Card]) -> str:
    return f'【{_robot_name()}】{"、".join(c.tool for c in cards)} 已恢复正常，不用处理了。'


def _delivered(results: list[dict]) -> bool:
    """至少有一个绑定收下了这条通知。"""
    for item in results or []:
        outcome = item.get('result')
        if 'error' in item or not isinstance(outcome, dict):
            continue
        if not outcome.get('error') and outcome.get('state') != 'error':
            return True
    return False


async def _notify(hook_id: str, text: str) -> bool:
    print(f'[card-health] {hook_id}: {text}')
    # 发出去之后的「已送达」回执不是新消息，不能唤醒大模型 —— 否则机器人会
    # 对着空气说「通知已发送」。
    return _delivered(await hooks.fire(hook_id, {'text': text}, silent_completion=True))


async def check_once() -> None:
    global _last_notify_try
    if not _watching():
        return
    cards = list(_cards.values())
    outcomes = await asyncio.gather(*(_check(c) for c in cards), return_exceptions=True)
    faulty, recovered = [], []
    for card, outcome in zip(cards, outcomes):
        if isinstance(outcome, BaseException):
            print(f'[card-health] check of {card.tool} ({card.card_id}) failed: {outcome!r}')
        elif outcome == 'fault':
            faulty.append(card)
        elif outcome == 'recovered':
            recovered.append(card)
    if recovered:
        await _notify(HOOK_RECOVERED, recovered_text(recovered))
    if faulty and time.monotonic() - _last_notify_try >= NOTIFY_RETRY_S:
        _last_notify_try = time.monotonic()
        # 没有任何卡片接这个 hook，就只留日志，不反复重试。
        if await _notify(HOOK_FAULT, fault_text(faulty)) or not hooks.has_bindings(HOOK_FAULT):
            for card in faulty:
                card.alarmed = True


async def run() -> None:
    while True:
        await asyncio.sleep(CHECK_INTERVAL_S)
        try:
            await check_once()
        except Exception as error:  # noqa: BLE001 - 监视本身不能因为一次意外就停
            print(f'[card-health] check failed: {error!r}')
