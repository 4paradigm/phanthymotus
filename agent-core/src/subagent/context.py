"""
context.py — Isolated context management for subagents.

Each subagent has its own prompt, conversation history, and compression logic,
completely separate from the main agent's context window.
"""

from __future__ import annotations
import json
import pathlib

from .protocol import SubagentSpec


# Subagent-specific base prompt (minimal safety rules + conventions)
_BASE_PROMPT_HEAD = """\
你是一个子代理（subagent），由主代理（coordinator）创建来执行特定任务。

## 规则
- 聚焦于你被分配的任务，不要偏离目标
- 完成任务后调用 subagent_finish 并输出结果
- 无法完成时调用 subagent_fail 并说明原因
- 可用 subagent_report 向主代理汇报中间进度（默认存入记忆库；urgent=true 时立即通知）
- 你不能创建其他子代理
- 你不能修改长期记忆或管理任务
"""

_SAFETY_RESTRICTED = """\
## 安全
- 执行器/电机类命令前必须通过 subagent_report(urgent=true) 请求主代理确认
- Sensor 读取类操作可以自由执行
"""

_SAFETY_MCP_AUTHORIZED = """\
## 安全
- 主代理已授权你直接调用分配给你的 MCP 工具；请严格遵循工具描述与实测回执逐步执行
- 遇到异常、安全风险或持续无法推进时，及时通过 subagent_report(urgent=true) 或 subagent_fail 上报
"""

_BASE_PROMPT_TAIL = """\
## 工具使用最佳实践
- 工具参数必须符合 schema
- 一次只做一件事，等待结果再决定下一步
- **memory_recall**: 检索历史信息（对话记录、过去的任务结果、监控结论）。参数：query(关键词), source('all'/'subagent'/'conversation'), time_range('1h'/'1d'/'7d'/空)
- **WebSearch**: 搜索结果可能很长。提取关键信息后继续，不要反复搜索相同内容
- **PythonExec**: 适合数据计算和格式化处理
- 如果一个工具调用失败，换一种方式尝试，不要重复相同调用

## 输出规范
- subagent_finish 的 output 应简洁有结构（使用 markdown）
- 控制在 2000 字以内，抓重点
- 如果信息量大，用标题/列表组织
"""

_BASE_PROMPT_TAIL_MCP = """\
## 工具使用最佳实践
- 工具参数必须符合 schema，每次只发起一个动作，等待实测回执与新画面再决定下一步
- 调工具时正文可留空或只写一句简短观察（<= 20 字），避免在对话中堆砌冗长猜测
- 如果一个工具调用失败或无位移，换一种方式尝试，不要重复相同调用
- subagent_finish 的 output 简洁有结构，突出实测视觉结果与交接要点
"""

# 保留旧常量名供兼容引用
_BASE_PROMPT = f'{_BASE_PROMPT_HEAD}\n{_SAFETY_RESTRICTED}\n{_BASE_PROMPT_TAIL}'


def _extract_text(content) -> str:
    """从 str 或多模态 content part 列表中提取纯文本（忽略 base64 图像体）。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                if p.get('type') == 'text':
                    t = p.get('text', '')
                    if t:
                        parts.append(str(t))
                elif p.get('type') == 'image_url':
                    parts.append('[图片]')
            elif p is not None:
                parts.append(str(p))
        return '\n'.join(parts)
    if content is None:
        return ''
    return str(content)


def _count_images(content) -> int:
    if not isinstance(content, list):
        return 0
    return sum(1 for p in content if isinstance(p, dict) and p.get('type') == 'image_url')


def _strip_images_from_msg(msg: dict, *, keep_last_n: int = 0) -> dict:
    """返回一份折叠掉图像块的副本，完整保留同条消息里的文本与数值回执。"""
    content = msg.get('content')
    if not isinstance(content, list):
        return msg
    img_indices = [i for i, p in enumerate(content)
                   if isinstance(p, dict) and p.get('type') == 'image_url']
    if not img_indices:
        return msg
    keep_idx = set(img_indices[-keep_last_n:]) if keep_last_n > 0 else set()
    if len(keep_idx) == len(img_indices):
        return msg
    texts: list[str] = []
    kept_parts: list[dict] = []
    dropped = 0
    for i, p in enumerate(content):
        if isinstance(p, dict) and p.get('type') == 'image_url':
            if i in keep_idx:
                kept_parts.append(p)
            else:
                dropped += 1
        elif isinstance(p, dict) and p.get('type') == 'text':
            t = p.get('text', '')
            if t:
                texts.append(str(t))
                kept_parts.append(p)
        elif p is not None:
            texts.append(str(p))
            kept_parts.append({'type': 'text', 'text': str(p)})
    placeholder = f'（此处原含 {dropped} 张历史图片，已折叠以节省上下文）'
    if kept_parts and keep_idx:
        kept_parts.append({'type': 'text', 'text': placeholder})
        return {**msg, 'content': kept_parts}
    folded = ('\n'.join(texts) + '\n' + placeholder) if texts else placeholder
    return {**msg, 'content': folded}


def apply_image_budget(messages: list[dict], max_images: int) -> list[dict]:
    """视图级图片预算控制（不修改原始历史）：保留首图 + 最近图，折叠中间旧图。"""
    if max_images <= 0:
        return messages
    img_entries = [(i, _count_images(m.get('content')))
                   for i, m in enumerate(messages) if _count_images(m.get('content')) > 0]
    total = sum(c for _, c in img_entries)
    if total <= max_images:
        return messages

    kept: dict[int, int] = {}  # msg_idx -> number of images kept from that msg
    remaining = max_images

    # 1. 最新一条含图消息优先保留（确保当前观测永远可见）
    newest_idx, newest_cnt = img_entries[-1]
    take_newest = min(newest_cnt, remaining)
    kept[newest_idx] = take_newest
    remaining -= take_newest

    # 2. 若还有额度，钉住最早一条含图消息（保留初始场景基线）
    if remaining > 0 and len(img_entries) > 1:
        first_idx, first_cnt = img_entries[0]
        if first_cnt <= remaining:
            kept[first_idx] = first_cnt
            remaining -= first_cnt

    # 3. 剩余额度从新到旧连续回填最近观测；遇装不下的近期多图帧立即停止，
    #    绝不跳过近期多图帧去回填更早的陈旧单图裁剪帧。
    for idx, cnt in reversed(img_entries[1:-1]):
        if remaining <= 0 or cnt > remaining:
            break
        kept[idx] = cnt
        remaining -= cnt

    out = []
    for i, msg in enumerate(messages):
        if _count_images(msg.get('content')) == 0:
            out.append(msg)
        elif i in kept:
            out.append(_strip_images_from_msg(msg, keep_last_n=kept[i]))
        else:
            out.append(_strip_images_from_msg(msg, keep_last_n=0))
    return out


def _compact_json_node(value, depth: int = 0):
    """通用 JSON 节点精简：保留标量、短数值向量与核心嵌套摘要，剔除冗长数组/矩阵元数据。"""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, str):
        return value if len(value) <= 80 else value[:77] + '...'
    if isinstance(value, list):
        if len(value) <= 6 and all(isinstance(x, (int, float, bool)) for x in value):
            return [round(x, 4) if isinstance(x, float) else x for x in value]
        if len(value) <= 4 and all(isinstance(x, str) and len(x) <= 24 for x in value):
            return list(value)
        return None
    if isinstance(value, dict):
        if depth >= 3:
            return None
        # 若字典的值几乎全是向量/列表（如 3x3 旋转矩阵），在历史回合折叠掉
        if value and all(isinstance(v, list) for v in value.values()):
            return None
        out = {}
        seen_serialized: set[str] = set()
        for k, v in value.items():
            compacted = _compact_json_node(v, depth + 1)
            if compacted is None or compacted == {} or compacted == []:
                continue
            if isinstance(compacted, dict):
                sig = json.dumps(compacted, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
                if sig in seen_serialized:
                    continue
                seen_serialized.add(sig)
            out[k] = compacted
        return out or None
    return None


def _compact_tool_text(text: str, max_chars: int = 680) -> str:
    """把过长的历史工具回执文本（尤其是嵌套 JSON 遥测）精简为紧凑可读摘要。"""
    if len(text) <= max_chars:
        return text
    # 分离 apply_image_budget 追加的折叠占位行，避免破坏 JSON 解析
    marker = '\n（此处原含 '
    body, suffix = (text.split(marker, 1)[0], marker + text.split(marker, 1)[1]) if marker in text else (text, '')
    stripped = body.strip()
    if stripped.startswith('{') and stripped.endswith('}'):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                compact = _compact_json_node(parsed, depth=0) or {}
                serialized = json.dumps(compact, ensure_ascii=False, separators=(',', ':'))
                # 若仍超长，优先裁剪冗余/计划类嵌套键，尽量保留 actual/result/data 等实测结果，保证合法 JSON
                _keep_last = {'actual', 'result', 'data', 'error'}
                while len(serialized) > max_chars and compact:
                    nested_keys = [k for k, v in compact.items() if isinstance(v, (dict, list))]
                    if not nested_keys:
                        break
                    heaviest = max(
                        nested_keys,
                        key=lambda k: (
                            0 if k in _keep_last else 1,
                            len(json.dumps(compact[k], ensure_ascii=False, separators=(',', ':'))),
                        ),
                    )
                    compact.pop(heaviest, None)
                    serialized = json.dumps(compact, ensure_ascii=False, separators=(',', ':'))
                if len(serialized) <= max_chars:
                    return f'{serialized}{suffix}'
        except (ValueError, TypeError):
            pass
    return f'{body[:max_chars]}…(历史回执已精简){suffix}'


def compact_old_tool_results(
    messages: list[dict],
    *,
    keep_recent_tools: int = 4,
    max_old_chars: int = 680,
) -> list[dict]:
    """视图级历史工具回执精简（不修改原始历史）：保留最近 N 条工具回执完整原文，精简更早的长文本/JSON。"""
    tool_indices = [i for i, m in enumerate(messages) if m.get('role') == 'tool']
    if len(tool_indices) <= keep_recent_tools:
        return messages
    protected = set(tool_indices[-keep_recent_tools:])
    out = []
    for i, msg in enumerate(messages):
        if msg.get('role') != 'tool' or i in protected or _count_images(msg.get('content')) > 0:
            out.append(msg)
            continue
        content = msg.get('content')
        if isinstance(content, str) and len(content) > max_old_chars:
            out.append({**msg, 'content': _compact_tool_text(content, max_chars=max_old_chars)})
        else:
            out.append(msg)
    return out


class SubagentContext:
    """Manages isolated context for a single subagent."""

    # How many recent turns survive a compression pass verbatim. At 2 a research
    # subagent forgot its own last-but-one search: on Orin5 it re-ran "support and
    # resistance" in rounds 2, 6 and 9 and "analyst price target" in rounds 0, 1, 5
    # and 8, because a single WebSearch turn can exceed the threshold on its own and
    # compression fired nearly every round.
    _KEEP_RECENT_TURNS = 4

    def __init__(self, spec: SubagentSpec, compress_threshold: int = 40000):
        self._spec = spec
        # 硬件视觉伺服子代理每步回传 ~2KB 数值遥测，50 轮约 100KB；若沿用 40KB 默认阈值
        # 会在中途触发摘要压缩并抹掉初始场景与早期坐标，故在 allow_mcp=True 且未显式覆盖时放宽。
        if getattr(spec, 'allow_mcp', False) and compress_threshold == 40000:
            compress_threshold = 160000
        self._compress_threshold = compress_threshold
        self._system_prompt = self._build_system(spec)
        self._turns: list[list[dict]] = []
        self._summary: str | None = None
        self._image_cap_override: int | None = None

    def _build_system(self, spec: SubagentSpec) -> str:
        """Build subagent system prompt."""
        allow_mcp = getattr(spec, 'allow_mcp', False)
        safety = _SAFETY_MCP_AUTHORIZED if allow_mcp else _SAFETY_RESTRICTED
        tail = _BASE_PROMPT_TAIL_MCP if allow_mcp else _BASE_PROMPT_TAIL
        parts = [_BASE_PROMPT_HEAD, safety, tail]
        parts.append(f'\n## 你的任务\n{spec.goal}')
        if spec.system_prompt_extra:
            parts.append(f'\n## 附加说明\n{spec.system_prompt_extra}')
        parts.append(f'\n## 约束\n- 最多 {spec.max_rounds} 轮对话完成任务')
        return '\n'.join(parts)

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def turns(self) -> list[list[dict]]:
        return self._turns

    @turns.setter
    def turns(self, value: list[list[dict]]):
        self._turns = value

    @property
    def summary(self) -> str | None:
        return self._summary

    @summary.setter
    def summary(self, value: str | None):
        self._summary = value

    def build_messages(self, inbox_messages: list[dict] | None = None) -> list[dict]:
        """Build full message list for LLM call.

        Returns: [system, (summary if exists), history turns..., inbox messages...]
        """
        messages = [{'role': 'system', 'content': self._system_prompt}]

        # Context seed 始终锚定在首条 user 消息，不因 _turns 非空而在第 2 轮蒸发
        if self._spec.context_seed:
            messages.append({
                'role': 'user',
                'content': f'[上下文信息]\n{self._spec.context_seed}'
            })

        # Compressed summary of old turns
        if self._summary:
            messages.append({
                'role': 'user',
                'content': f'[历史摘要]\n{self._summary}'
            })
            messages.append({
                'role': 'assistant',
                'content': '了解，继续执行任务。'
            })

        # History turns
        for turn in self._turns:
            messages.extend(turn)

        # Inbox messages from parent
        if inbox_messages:
            for msg in inbox_messages:
                messages.append({
                    'role': 'user',
                    'content': f'[来自主代理] {msg["text"]}'
                })

        cap = (self._image_cap_override if self._image_cap_override is not None
               else getattr(self._spec, 'max_images', 8))
        viewed = apply_image_budget(messages, cap)
        if getattr(self._spec, 'allow_mcp', False):
            viewed = compact_old_tool_results(viewed)
        return viewed

    def tighten_image_budget(self, cap: int = 2) -> bool:
        """上下文溢出应急：收紧视图级图片上限，返回是否进一步收紧。"""
        current = (self._image_cap_override if self._image_cap_override is not None
                   else getattr(self._spec, 'max_images', 8))
        if current == 0 or current > cap:
            self._image_cap_override = cap
            return True
        if cap > 0 and current > 0:
            self._image_cap_override = max(1, current // 2) if current > 1 else 0
            return self._image_cap_override != current
        return False

    def add_turn(self, messages: list[dict]) -> None:
        """Add a completed round's messages to history."""
        self._turns.append(messages)

    def needs_compression(self) -> bool:
        """Check if total text history exceeds compression threshold (excluding raw image base64)."""
        total = 0
        for turn in self._turns:
            for msg in turn:
                total += len(_extract_text(msg.get('content', '')))
                for tc in (msg.get('tool_calls') or []):
                    total += len(tc.get('function', {}).get('arguments', '') or '')
        return total > self._compress_threshold

    async def compress(self, llm_client=None, model_override: str | None = None) -> None:
        """Compress old turns into a summary, keeping the most recent turns verbatim."""
        keep = self._KEEP_RECENT_TURNS
        if len(self._turns) <= keep:
            return

        old_turns = self._turns[:-keep]
        self._turns = self._turns[-keep:]

        # Build text representation of old turns (skip raw base64 image payloads)
        text_parts = []
        for turn in old_turns:
            for msg in turn:
                role = msg.get('role', 'unknown')
                text = _extract_text(msg.get('content', ''))
                if text:
                    # Tool results are the findings; an assistant's prose about them
                    # can be re-derived, so give the tool output the bigger window.
                    cap = 1500 if role == 'tool' else 500
                    text_parts.append(f'[{role}] {text[:cap]}')
                tool_calls = msg.get('tool_calls', [])
                if tool_calls:
                    for tc in tool_calls:
                        fn = tc.get('function', {})
                        text_parts.append(f'[tool_call] {fn.get("name", "?")}')

        old_text = '\n'.join(text_parts)

        # Ask LLM to compress.
        #
        # "简洁" alone makes this a prose summary, and a prose summary of a search
        # round is "查询了英伟达股价相关信息" — which reads as *done* while carrying
        # none of the answer, so the subagent searches the same thing again. What has
        # to survive is the facts themselves: numbers, names, URLs, and which queries
        # are already spent.
        compress_messages = [
            {'role': 'system', 'content': (
                '将以下对话历史压缩为摘要，供同一个 agent 继续执行任务时阅读。要求：\n'
                '1. 逐条保留已查到的事实：具体数字、日期、名称、结论、来源 URL。宁可长也不要丢数据。\n'
                '2. 列出已经调用过的工具和查询内容，标明哪些已经有答案、哪些没查到，避免重复检索。\n'
                '3. 不要写"已了解/已分析"这类空话，只写内容本身。\n'
                '用中文输出。'
            )},
            {'role': 'user', 'content': old_text[:16000]},  # cap input
        ]

        try:
            import client as _client
            result = await _client.call(compress_messages, [], model_override=model_override, trace_id='subagent:compress')
            new_summary = result.get('content', '')
            if self._summary:
                self._summary = f'{self._summary}\n\n{new_summary}'
            else:
                self._summary = new_summary
        except Exception:
            # Compression LLM call failed — fallback to simple text truncation
            # Keep key info (tool results, decisions) without LLM summarization
            fallback_parts = []
            for turn in old_turns:
                for msg in turn:
                    role = msg.get('role', '')
                    text = _extract_text(msg.get('content', ''))
                    if role == 'tool' and text:
                        fallback_parts.append(text[:500])
                    elif role == 'assistant' and text:
                        fallback_parts.append(text[:100])
            fallback = '\n'.join(fallback_parts)[:6000]
            if self._summary:
                self._summary = f'{self._summary}\n\n[简要回顾] {fallback}'
            else:
                self._summary = f'[简要回顾] {fallback}'

    def to_checkpoint(self) -> dict:
        """Serialize context state for persistence (fold base64 images to avoid DB bloat)."""
        compact_turns = [
            [_strip_images_from_msg(m, keep_last_n=0) for m in turn]
            for turn in self._turns
        ]
        return {
            'turns': compact_turns,
            'summary': self._summary,
        }

    def restore_from_checkpoint(self, turns: list, summary: str) -> None:
        """Restore context from persisted state."""
        self._turns = turns
        self._summary = summary or None
