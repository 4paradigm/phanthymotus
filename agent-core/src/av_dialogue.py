"""Opt-in turn routing for a local ASR stream. Never drive motion from a transcript."""
import asyncio
import logging
import re
import time

import steer_judge


TRACK = re.compile(r"[0-9a-f]{32}:[1-9][0-9]{0,18}")
def track_of(fields):
    turn = fields.get("av_dialogue")
    if isinstance(turn, dict) and turn.get("state") == "bound":
        key = turn.get("track")
        if isinstance(key, str) and TRACK.fullmatch(key):
            return key
    return None


def plan(fields, recent):
    """Return a route and, only for short social responses, a fixed utterance."""
    turn = fields.get("av_dialogue")
    if not isinstance(turn, dict) or not fields.get("session_id"):
        return "normal", ""
    text = fields.get("text")
    if not isinstance(text, str) or steer_judge.is_stop_utterance(text):
        # Retain all existing stop and emergency handling, including short stops.
        return "normal", ""
    state = turn.get("state")
    normalized = steer_judge.normalize(text)
    if fields.get("robot_speaking") is True or state == "overlap":
        if steer_judge.is_echo(text, recent) or steer_judge.is_backchannel(text):
            return "ignore", ""
        if (fields.get("robot_speaking") is True and
                (steer_judge.normalize(steer_judge.first_clause(text)) in steer_judge.AV_INTERRUPTS
                 or fields.get("kws_triggered") is True)):
            return "barge", ""
        # No playback attribution. Existing AEC/judge handles genuine follow-ups.
        return ("normal" if fields.get("robot_speaking") is True else "ignore"), ""
    if fields.get("wake_only") is True or normalized in steer_judge.AV_FEEDBACK:
        return "listen", "嗯，我在听，您请说。"
    if normalized in {"嗯", "嗯嗯", "哦", "噢", "嗯哼"} and not fields.get("kws_triggered"):
        return "ignore", ""
    if state == "ambiguous":
        return "clarify", "我没分清是谁在说话，能请大家一次一位再说一遍吗？"
    if not normalized or normalized in {"没听清", "那个那个"}:
        return "clarify", "抱歉，我没听清，能再说一遍吗？"
    return "answer", ""


def reply_hint(fields):
    """Help the normal LLM/TTS pipeline address the correct conversational turn."""
    key = track_of(fields)
    if not key:
        return "正常回答，不猜测提问者身份或位置。指代不明确时先简短追问；可按对话情绪配合屏幕表情。"
    if fields["av_dialogue"].get("changed") is True:
        return "当前发言轨迹已变化。回答当前问题，不把上一人的个人信息或指代套用给当前提问者；可按情绪配合屏幕表情。"
    return "结合本轮对话中同一临时轨迹的上下文简洁回答。不要朗读编号或坐标；可按情绪配合屏幕表情，勿抢占移动控制。"


def _has_binding(hooks, hook_id):
    checker = getattr(hooks, "has_bindings", None)
    if callable(checker):
        return bool(checker(hook_id))
    lister = getattr(hooks, "list_hooks", None)
    return bool(lister and lister().get(hook_id))


def fire_hook_async(hooks, hook_id, *, barrier_aware=False):
    """若目标 hook 存在绑定，在当前事件循环中非阻塞触发一次（失败只记日志不抛错）。"""
    if not _has_binding(hooks, hook_id):
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False

    async def _run():
        try:
            if barrier_aware:
                await hooks.fire(hook_id, barrier_aware=True)
            else:
                await hooks.fire(hook_id)
        except Exception:
            logging.exception("AV dialogue lifecycle hook %s failed", hook_id)

    loop.create_task(_run())
    return True


_idle_hook_pending = False


def mark_idle_hook_pending():
    """标记播报结束后需要补发 on_idle（供直连短应答播报与 turn 结束共用）。"""
    global _idle_hook_pending
    _idle_hook_pending = True


def clear_idle_hook_pending():
    global _idle_hook_pending
    _idle_hook_pending = False


def consume_idle_hook_pending():
    global _idle_hook_pending
    was = _idle_hook_pending
    _idle_hook_pending = False
    return was


def fire_speaking_hooks(hooks):
    """Speech dispatch only changes the opt-in screen. Never request body motion."""
    clear_idle_hook_pending()
    return fire_hook_async(hooks, "on_speaking")


def enabled(source, fields):
    turn = fields.get("av_dialogue")
    return bool(isinstance(source, str) and source.startswith("dds:/")
                and isinstance(turn, dict) and fields.get("session_id")
                and turn.get("source_topic") == source[4:])


class VoiceRouter:
    def __init__(self):
        self.last_prompt = -float("inf")

        self.pending = set()

    def submit(self, source, fields, *, busy, recent, hooks, note, on_result):
        """Never block the collector on a device. Only hook routes need a task."""
        if not enabled(source, fields):
            return False
        action, _ = plan(fields, recent)
        if action in ("answer", "normal"):
            return False
        if action == "ignore":
            return True
        if action != "barge" and self.pending:
            return action == "listen"

        async def deliver():
            try:
                result = await self.route(source, fields, busy=busy, recent=recent, hooks=hooks, note=note)
            except Exception:
                logging.exception("AV route unavailable")
                result = "normal"
            if result != "handled":
                try:
                    await on_result(result)
                except Exception:
                    logging.exception("AV route fallback failed")

        task = asyncio.create_task(deliver())
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        return True

    async def route(self, source, fields, *, busy, recent, hooks, note):
        """Return handled, steer or normal. Keep callbacks off other agents/channels."""
        if not enabled(source, fields):
            return "normal"
        action, line = plan(fields, recent)
        if action == "normal" or action == "answer":
            return "normal"
        if action == "ignore":
            return "handled"
        end = fields.get("audio_end_ts")
        if type(end) not in (float, int) or not time.time() - 3 <= end <= time.time():
            return "handled" if action == "listen" else "normal"
        # Only one explicitly wired speech endpoint. Never broadcast to other devices.
        hook = "on_interrupt_speak" if action == "barge" else "on_notify"
        bindings = hooks.list_hooks()
        voice = bindings.get("on_notify", [])
        outputs = bindings.get(hook, [])
        if len(voice) != 1 or len(outputs) != 1:
            return "normal"
        if any(voice[0].get(k) != outputs[0].get(k) for k in ("mcp_id", "tool")):
            return "normal"
        if action != "barge" and (busy or time.monotonic() - self.last_prompt < 3.):
            return "handled" if action == "listen" else "normal"
        try:
            if "mouth" not in hooks.notify_resources("on_notify"):
                return "normal"
            if action == "barge":
                if not hooks.notify_resource_busy("on_notify"):
                    return "normal"
                result = await asyncio.wait_for(hooks.fire(hook), timeout=1.)
                if delivered(result):
                    # 仅说了“打断一下”等纯打断短语时只停播报，不再为打断词本身另开 LLM 轮次。
                    if (steer_judge.normalize(fields.get("text") or "") in steer_judge.AV_INTERRUPTS
                            and not fields.get("kws_triggered")):
                        fire_hook_async(hooks, "on_hearing")
                        return "handled"
                    return "steer" if busy else "normal"
                return "normal"
            if hooks.notify_resource_busy("on_notify"):
                return "normal" if action == "clarify" else "handled"
            result = await asyncio.wait_for(
                hooks.fire(hook, extra_params={"text": line}, barrier_aware=True), timeout=1.)
            if delivered(result):
                note(line)
                fire_speaking_hooks(hooks)
                mark_idle_hook_pending()
                self.last_prompt = time.monotonic()
                return "handled"
        except asyncio.TimeoutError:
            # A request may have reached TTS. Do not send a duplicate.
            return "handled" if action == "listen" else "normal"
        except Exception:
            logging.exception("AV dialogue speech hook unavailable")
        return "normal"


def delivered(results):
    if not results or len(results) != 1 or "error" in results[0]:
        return False
    reply = results[0].get("result")
    return isinstance(reply, dict) and not (
        "error" in reply or "skipped" in reply or reply.get("accepted") is False
        or reply.get("state") in ("failed", "error", "rejected"))
