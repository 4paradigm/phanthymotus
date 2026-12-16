"""Opt-in turn routing for a local ASR stream. Never drive motion from a transcript."""
import asyncio
import logging
import os
import re
import time

import steer_judge


TRACK = re.compile(r"[0-9a-f]{32}:[1-9][0-9]{0,18}")
INTERRUPTS = {"打断一下", "请等一下", "稍等一下", "先听我说", "让我说完", "等一等"}
FEEDBACK = {"你在听吗", "你还在听吗", "你听得到吗", "你能听见我吗"}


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
                (steer_judge.normalize(steer_judge.first_clause(text)) in INTERRUPTS
                 or fields.get("kws_triggered") is True)):
            return "barge", ""
        # No playback attribution. Existing AEC/judge handles genuine follow-ups.
        return ("normal" if fields.get("robot_speaking") is True else "ignore"), ""
    if fields.get("wake_only") is True or normalized in FEEDBACK:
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
        return "正常回答，不猜测提问者身份或位置。指代不明确时先简短追问。"
    if fields["av_dialogue"].get("changed") is True:
        return "当前发言轨迹已变化。回答当前问题，不把上一人的个人信息或指代套用给当前提问者。"
    return "结合本轮对话中同一临时轨迹的上下文简洁回答。不要朗读编号或坐标。"


class VoiceRouter:
    def __init__(self):
        self.last_prompt = -float("inf")

    async def route(self, source, fields, *, busy, recent, hooks, note):
        """Return handled, steer or normal. Keep callbacks off other agents/channels."""
        topic = os.getenv("AV_DIALOGUE_ASR_TOPIC", "")
        if not topic.startswith("/") or not topic.endswith("/asr") or source != "dds:" + topic:
            return "normal"
        action, line = plan(fields, recent)
        if action == "normal" or action == "answer":
            return "normal"
        if action == "ignore":
            return "handled"
        end = fields.get("audio_end_ts")
        if type(end) not in (float, int) or not 0 <= time.time() - end <= 3:
            return "normal" if action == "barge" else "handled"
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
            return "handled" if action == "listen" or not busy else "normal"
        try:
            if "mouth" not in hooks.notify_resources("on_notify"):
                return "normal"
            if action == "barge":
                if not hooks.notify_resource_busy("on_notify"):
                    return "normal"
                result = await asyncio.wait_for(hooks.fire(hook), timeout=1.)
                if delivered(result):
                    # 仅说了“打断一下”等纯打断短语时只停播报，不再为打断词本身另开 LLM 轮次。
                    if (steer_judge.normalize(fields.get("text") or "") in INTERRUPTS
                            and not fields.get("kws_triggered")):
                        return "handled"
                    return "steer" if busy else "normal"
                return "normal"
            if hooks.notify_resource_busy("on_notify"):
                return "handled"
            result = await asyncio.wait_for(
                hooks.fire(hook, extra_params={"text": line}, barrier_aware=True), timeout=1.)
            if delivered(result):
                note(line)
                self.last_prompt = time.monotonic()
                return "handled"
        except asyncio.TimeoutError:
            # A request may have reached TTS. Do not send a duplicate.
            return "normal" if action == "barge" else "handled"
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
