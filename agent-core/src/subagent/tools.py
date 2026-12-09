"""
tools.py — System tools exposed to the main agent for subagent management.

These tools are registered in event/llm.py's _sys_tools and allow the main agent
to spawn, manage, and query subagents via its normal tool-calling interface.
"""

from __future__ import annotations
import json
import typing
from typing import Annotated

from .protocol import SubagentSpec, P_CRITICAL, P_HIGH, P_NORMAL, P_LOW
from .manager import SubagentManager


class SubagentTools:
    """Wrapper that produces tool functions bound to a SubagentManager instance."""

    def __init__(self, manager: SubagentManager):
        self._mgr = manager

    def _build_context_with_history(self, explicit_context: str, goal: str) -> str:
        """构建 subagent 初始上下文。

        注入确定性信息（任务列表）+ 最近决策摘要。
        subagent 可通过 memory_recall 自行按需检索更多历史。
        """
        sections = []

        # 1. 活跃任务列表（确定性上下文，保证任务意图传递）
        try:
            import task_store
            active = task_store.active_tasks()
            if active:
                task_lines = [f'  - [{t.id}] {t.goal}{" — " + t.progress if t.progress else ""}' for t in active]
                sections.append(f'[当前活跃任务]\n' + '\n'.join(task_lines))
        except (ImportError, AttributeError):
            pass

        # 2. 最近 10 轮 main agent 对话（足够理解上下文）
        try:
            from event.llm import get_recent_context
            recent = get_recent_context(max_turns=10)
            if recent:
                sections.append(f'[主代理最近对话]\n{recent}')
        except (ImportError, AttributeError):
            pass

        # 3. LLM 显式传入的 context
        if explicit_context:
            sections.append(f'[额外上下文]\n{explicit_context}')

        # 4. 提示 subagent 可使用 memory_recall
        sections.append('[提示] 如需更多历史信息，可使用 memory_recall 工具检索。')

        return '\n\n'.join(sections) if sections else ''

    @staticmethod
    def _resolve_skill_instructions(skill: str, instructions: str) -> tuple[str | None, str | None]:
        """按 slug 读取已启用技能的完整 instruction 原文，与额外 instructions 拼接。

        返回 (combined_instructions, error_message)。
        """
        slug = (skill or '').strip()
        if not slug:
            return instructions, None
        import sys as _sys
        skills_mod = _sys.modules.get('event.skills')
        if skills_mod is None:
            import event.skills as skills_mod  # type: ignore[no-redef]
        avail = skills_mod.visible_skills()
        matched = next((s for s in avail if s.get('slug') == slug), None)
        if not matched:
            avail_slugs = ', '.join(s.get('slug', '') for s in avail) or '（无）'
            return None, f'参数错误: 未找到已启用的技能 "{slug}"（可用: {avail_slugs}）'
        body = str(matched.get('instruction') or '').strip()
        header = f'[技能规范: {matched.get("name") or slug} (v{matched.get("version", "")})]\n{body}'
        extra = (instructions or '').strip()
        combined = f'{header}\n\n{extra}' if extra else header
        return combined, None

    async def subagent_spawn(
        self,
        goal: Annotated[str, "子代理的任务目标描述"],
        priority: Annotated[int, "优先级: 0=紧急 1=高 2=普通 3=低, -1=自动继承"] = -1,
        tools: Annotated[str, "工具过滤: '*'=全部, 逗号分隔的 fnmatch 模式"] = '*',
        model: Annotated[str, "LLM模型覆盖,为空则用默认模型"] = '',
        max_rounds: Annotated[int, "最大推理轮数，0=用系统配置的默认值"] = 0,
        context: Annotated[str, "传递给子代理的初始上下文信息"] = '',
        allow_mcp: Annotated[bool, "是否允许调用画布已绑定的 MCP 设备/能力工具，默认 false"] = False,
        instructions: Annotated[str, "可选的附加指令/SOP（追加到子代理系统提示词）"] = '',
        max_images: Annotated[int, "子代理上下文最多保留的图片数（保留首图+最近图，0=不限），默认 8"] = 8,
        skill: Annotated[str, "可选：按 slug 原样注入已启用技能的完整指令到子代理系统提示词（避免手动转述遗漏要点）"] = '',
    ) -> str:
        """创建子代理异步执行任务。返回 agent_id 用于后续查询。适合不需要立即结果的后台任务。"""
        # priority=-1 表示自动继承: 反转映射 turn priority → subagent priority
        if priority < 0:
            import collector
            priority = max(0, min(3, 3 - collector._current_turn_priority))
        else:
            priority = max(0, min(3, priority))
        context_seed = self._build_context_with_history(context, goal)
        tool_filter = None if tools == '*' else [t.strip() for t in tools.split(',') if t.strip()]

        # 默认 deny MCP 工具（subagent 通常不需要 tts/asr/channel 等硬件工具），
        # 除非 allow_mcp=True 或 tools 显式包含 mcp 模式
        effective_allow_mcp = bool(allow_mcp) or bool(tool_filter and any('mcp' in t for t in tool_filter))
        tool_deny = None if effective_allow_mcp else ['mcp__*']

        if isinstance(max_images, bool) or not isinstance(max_images, int) or max_images < 0:
            return '参数错误: max_images 必须为非负整数'
        combined_instructions, skill_err = self._resolve_skill_instructions(skill, instructions)
        if skill_err:
            return skill_err
        spec = SubagentSpec(
            goal=goal,
            priority=priority,
            model=model or None,
            tool_filter=tool_filter,
            tool_deny=tool_deny,
            max_rounds=max_rounds,
            system_prompt_extra=combined_instructions or '',
            context_seed=context_seed,
            allow_mcp=effective_allow_mcp,
            max_images=max_images,
        )
        agent_id = await self._mgr.spawn(spec)
        return f'子代理已创建: id={agent_id}, priority={spec.priority}, 任务: {goal[:80]}'

    async def subagent_spawn_sync(
        self,
        goal: Annotated[str, "子代理的任务目标描述"],
        priority: Annotated[int, "优先级: 0=紧急 1=高 2=普通 3=低"] = 0,
        tools: Annotated[str, "工具过滤: '*'=全部, 逗号分隔的 fnmatch 模式"] = '*',
        model: Annotated[str, "LLM模型覆盖,为空则用默认模型"] = '',
        max_rounds: Annotated[int, "最大推理轮数，0=用系统配置的默认值"] = 0,
        context: Annotated[str, "传递给子代理的初始上下文信息"] = '',
        timeout: Annotated[int, "等待超时秒数"] = 120,
        allow_mcp: Annotated[bool, "是否允许调用画布已绑定的 MCP 设备/能力工具，默认 false"] = False,
        instructions: Annotated[str, "可选的附加指令/SOP（追加到子代理系统提示词）"] = '',
        max_images: Annotated[int, "子代理上下文最多保留的图片数（保留首图+最近图，0=不限），默认 8"] = 8,
        skill: Annotated[str, "可选：按 slug 原样注入已启用技能的完整指令到子代理系统提示词（避免手动转述遗漏要点）"] = '',
    ) -> str:
        """创建子代理并等待结果返回。适合需要立即获得结果的查询类任务。会阻塞当前轮直到完成。"""
        context_seed = self._build_context_with_history(context, goal)
        tool_filter = None if tools == '*' else [t.strip() for t in tools.split(',') if t.strip()]

        # 默认 deny MCP 工具，除非 allow_mcp=True 或 tools 显式包含 mcp 模式
        effective_allow_mcp = bool(allow_mcp) or bool(tool_filter and any('mcp' in t for t in tool_filter))
        tool_deny = None if effective_allow_mcp else ['mcp__*']

        if isinstance(max_images, bool) or not isinstance(max_images, int) or max_images < 0:
            return '参数错误: max_images 必须为非负整数'
        combined_instructions, skill_err = self._resolve_skill_instructions(skill, instructions)
        if skill_err:
            return skill_err
        spec = SubagentSpec(
            goal=goal,
            priority=max(0, min(3, priority)),
            model=model or None,
            tool_filter=tool_filter,
            tool_deny=tool_deny,
            max_rounds=max_rounds,
            system_prompt_extra=combined_instructions or '',
            context_seed=context_seed,
            allow_mcp=effective_allow_mcp,
            max_images=max_images,
        )
        result = await self._mgr.spawn_and_wait(spec, timeout=float(timeout))
        if result.status == 'completed':
            return f'[子代理完成] {result.output}'
        # Output first, error second: a run that stopped early can still have written
        # up real findings (status 'partial'), and `error or output` put the reason it
        # stopped in front of the answer and dropped the answer entirely.
        if result.output:
            suffix = f'\n（{result.error}）' if result.error else ''
            return f'[子代理{result.status}] {result.output}{suffix}'
        return f'[子代理{result.status}] {result.error or "(无输出)"}'

    async def subagent_status(
        self,
        id: Annotated[str, "子代理 ID（留空则列出所有活跃子代理）"] = '',
    ) -> str:
        """查看子代理状态。不传 id 则列出所有活跃子代理。"""
        if id:
            status = self._mgr.get_status(id)
            if not status:
                return f'未找到子代理 {id}'
            return status.to_display()
        else:
            active = self._mgr.list_active()
            if not active:
                return '当前没有活跃的子代理。'
            lines = [s.to_display() for s in active]
            return f'活跃子代理 ({len(active)}):\n' + '\n'.join(lines)

    async def subagent_cancel(
        self,
        id: Annotated[str, "要取消的子代理 ID"],
        reason: Annotated[str, "取消原因"] = '',
    ) -> str:
        """取消一个运行中或排队中的子代理。"""
        ok = await self._mgr.cancel(id, reason)
        if ok:
            return f'子代理 {id} 已取消。'
        return f'无法取消子代理 {id}（可能已完成或不存在）。'

    async def subagent_message(
        self,
        id: Annotated[str, "目标子代理 ID"],
        text: Annotated[str, "发送给子代理的消息内容"],
    ) -> str:
        """向运行中的子代理发送消息/指令。消息会追加到其上下文中。"""
        ok = self._mgr.send_message(id, text)
        if ok:
            return f'消息已发送给子代理 {id}。'
        return f'无法发送消息（子代理 {id} 未在运行）。'

    async def subagent_result(
        self,
        id: Annotated[str, "子代理 ID"],
    ) -> str:
        """获取已完成子代理的结果。"""
        result = self._mgr.get_result(id)
        if not result:
            # Check if still active
            status = self._mgr.get_status(id)
            if status:
                return f'子代理 {id} 尚未完成 (status={status.status}, round={status.rounds_completed})'
            return f'未找到子代理 {id} 的结果。'
        parts = [f'状态: {result.status}']
        if result.output:
            parts.append(f'输出: {result.output}')
        if result.error:
            parts.append(f'错误: {result.error}')
        parts.append(f'用时: {result.duration_s:.1f}s, 轮数: {result.rounds_used}')
        return '\n'.join(parts)
