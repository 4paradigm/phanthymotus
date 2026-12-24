"""One local watcher per Core lifespan. Nothing here sends chassis commands."""
import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import time

from .return_plan import DockConfig, preflight
from .signals import audio_path, battery, charge_code, number, obj, require

VOICE = "m20-low-battery-voice"
RETURN = "m20-return-check"
LOG = logging.getLogger("m20_power")


def percent_text(value):
    digits = "零一二三四五六七八九"
    if value == 100:
        return "一百"
    tens, ones = divmod(value, 10)
    if tens == 0:
        return digits[ones]
    return (digits[tens] if tens > 1 else "") + "十" + (digits[ones] if ones else "")


@dataclass(frozen=True)
class Settings:
    driver: str
    perception: str
    threshold_pct: int = 20
    recovery_pct: int = 25
    repeat_s: int = 300
    poll_s: float = 1.0
    max_age_s: float = 3.0
    message: str = "两块电池中，较低的一块还剩百分之{soc}，请及时充电。"
    dock: DockConfig | None = None

    def __post_init__(self):
        for item in (self.driver, self.perception):
            require(isinstance(item, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", item),
                    "bad_mcp_id")
        require(self.driver != self.perception, "same_mcp_id")
        require(type(self.threshold_pct) is int and type(self.recovery_pct) is int
                and 0 <= self.threshold_pct < self.recovery_pct <= 100, "bad_threshold")
        require(type(self.repeat_s) is int and 10 <= self.repeat_s <= 86400, "bad_interval")
        require(number(self.poll_s) and number(self.max_age_s)
                and 0.5 <= self.poll_s <= self.max_age_s <= 3, "bad_clock")
        require(isinstance(self.message, str) and self.message.strip()
                and len(self.message) <= 150 and self.message.count("{soc}") <= 1
                and not re.search(r"[{}\x00-\x1f]", self.message.replace("{soc}", "")),
                "bad_message")
        require(self.dock is None or isinstance(self.dock, DockConfig), "bad_dock")

    @classmethod
    def load(cls, file):
        raw = obj(json.loads(Path(file).read_text(encoding="utf-8-sig")))
        if "dock" in raw:
            raw["dock"] = DockConfig(**obj(raw["dock"]))
        return cls(**raw)


def _speech_outcome(wait, aid):
    """sync() describes the wait. Only the TTS callback describes the utterance."""
    key = {"completed": "results", "timeout": "completed"}.get(wait.get("status"))
    responses = wait.get(key)
    payload = responses.get(aid) if isinstance(responses, dict) else None
    if not isinstance(payload, dict) or payload.get("action_id") != aid:
        return "completion_unconfirmed"
    status = payload.get("status")
    if status in ("cancelled", "failed", "error"):
        return status
    result = payload.get("result")
    frames = result.get("frames") if isinstance(result, dict) else None
    if status != "completed" or type(frames) is not int or frames < 0:
        return "completion_unconfirmed"
    return "completed" if frames else "no_frames"


class Watch:
    def __init__(self, cfg, active, call, clock=time, *, settle=None, note_speech=None):
        self.cfg, self.active, self.call, self.clock = cfg, active, call, clock
        self.settle, self.pending = settle, None
        self.note_speech = note_speech
        self._busy = False
        self.last_receipt = self.last_source = self.last_low = None
        self.next_attempt = 0.0
        self.latched = False

    def _clear(self):
        self.last_low = None
        self.latched = False
        # Even a brief charge transition or a UI toggle cannot remove cooldown.

    async def _read(self, mid, tool, **args):
        return obj(await asyncio.wait_for(self.call(mid, tool, args), timeout=2.0))

    async def tick(self):
        if self._busy:
            return {"voice": "busy"}
        self._busy = True
        report = {}
        try:
            if self.pending:
                # Only collect this watcher's own ACP result. sync keeps an
                # unfinished action in the barrier, even if the callback is late.
                aid, sent = self.pending
                result = await self.settle([aid], timeout=0.02)
                if result["status"] == "cancelled":
                    raise asyncio.CancelledError
                if aid in result.get("pending", ()):
                    if self.clock.monotonic() - sent >= 60:
                        report["acp"] = "completion_unconfirmed"
                else:
                    report["acp"] = _speech_outcome(result, aid)
                    self.pending = None
            await self._cycle(report)
        except (ValueError, TimeoutError, asyncio.TimeoutError, OSError, OverflowError) as exc:
            self.last_low = None
            report["blocked"] = str(exc) if type(exc) is ValueError else type(exc).__name__
        finally:
            self._busy = False
        return report

    def _report(self, report, reading, code, check):
        report.update(min_soc_pct=reading.soc, charge=code)
        if check:
            report["return_check"] = (preflight(self.cfg.dock, reading.soc, code)
                                      if self.cfg.dock else "no_dock_config")

    async def _cycle(self, report):
        cfg, clock = self.cfg, self.clock
        enabled = await self.active()
        voice, check = VOICE in enabled, RETURN in enabled
        if not voice:
            self._clear()
            report["voice"] = "disabled"
        if not voice and not check:
            return

        start = clock.monotonic()
        reading = battery(await self._read(cfg.driver, "battery", action="query"))
        reading.validate_age(clock.monotonic() - start, clock.time(), cfg.max_age_s)
        if self.last_receipt is not None and reading.received <= self.last_receipt:
            require(reading.received == self.last_receipt, "out_of_order")
            report["sample"] = "unchanged"
            return
        if self.last_source is not None:
            require(reading.source is not None, "source_stamp_lost")
        if reading.source is not None:
            require(self.last_source is None or reading.source > self.last_source, "replayed_source")
            self.last_source = reading.source
        self.last_receipt = reading.received
        soc = reading.soc
        report["min_soc_pct"] = soc
        if soc >= cfg.recovery_pct:
            self._clear()
        if soc > cfg.threshold_pct:
            self.last_low = None
            if voice:
                report["voice"] = "recovered" if not self.latched else "hysteresis"
        if not check and (not voice or soc > cfg.threshold_pct):
            return

        # The merged driver's charge_status is raw ROS, without decoded semantics.
        # This request is the matched read-only 1002/6 transaction, never info.
        code = charge_code(await self._read(cfg.driver, "native_basic_status"))
        now = clock.monotonic()
        reading.validate_age(now - start, clock.time(), cfg.max_age_s)
        self._report(report, reading, code, check)
        if not voice:
            self._clear()
            report["voice"] = "disabled"
            return
        if code != 0:
            self._clear()
            report["voice"] = "reported_charging" if code == 2 else "charge_not_idle"
            return
        if soc > cfg.threshold_pct:
            return
        previous, self.last_low = self.last_low, now
        if previous is None or now - previous > cfg.max_age_s + cfg.poll_s:
            report["voice"] = "confirming"
            return
        if now < self.next_attempt:
            report["voice"] = "cooldown"
            return
        if self.pending:
            report["voice"] = "awaiting_acp"
            return

        tts = await self._read(cfg.perception, "tts", action="info")
        speaker = await self._read(cfg.driver, "speaker", action="info")
        report["pcm"] = audio_path(tts, speaker)
        report["frames_before"] = speaker.get("frames_written")
        # A read can span a UI stop, a new charge cycle or a battery recovery.
        # Re-read both just before handing off to the mouth barrier.
        for key in ("min_soc_pct", "charge", "return_check"):
            report.pop(key, None)
        current = battery(await self._read(cfg.driver, "battery", action="query"))
        if current.received == reading.received:
            require(current.soc == reading.soc and current.source == reading.source,
                    "inconsistent_reread")
        else:
            require(current.received > reading.received and (self.last_source is None
                    or (current.source is not None and current.source > self.last_source)),
                    "out_of_order")
        current.validate_age(clock.monotonic() - start, clock.time(), cfg.max_age_s)
        self.last_receipt = current.received
        if current.source is not None:
            self.last_source = current.source
        code = charge_code(await self._read(cfg.driver, "native_basic_status"))
        await asyncio.wait_for(self._dispatch(report, current, code, check, start), timeout=2.0)

    async def _dispatch(self, report, current, code, check, start):
        # Do not carry the cycle's permission across the preflight awaits.
        # Recheck inside the dispatch task, then include DB latency in sample age.
        cfg, clock = self.cfg, self.clock
        enabled = await self.active()
        now = clock.monotonic()
        current.validate_age(now - start, clock.time(), cfg.max_age_s)
        self._report(report, current, code, check and RETURN in enabled)
        if code != 0 or VOICE not in enabled or current.soc > cfg.threshold_pct:
            self._clear()
            report["voice"] = "suppressed"
            return
        text = cfg.message.replace("{soc}", percent_text(current.soc))
        # Reserve before dispatch. A timed-out request may still have been heard.
        self.next_attempt = now + cfg.repeat_s
        result = obj(await self.call(cfg.perception, "tts", {"action":"speak", "text":text}))
        if self.settle and isinstance(result.get("action_id"), str) and result["action_id"].strip():
            self.pending = result["action_id"], now
        if result.get("skipped") == "resource busy":
            self.next_attempt = now + min(5, cfg.repeat_s)
            report["voice"] = "mouth_busy"
            return
        require(result.get("status") == "queued" and isinstance(result.get("action_id"), str)
                and result["action_id"].strip() and result.get("state") != "error",
                "tts_unconfirmed")
        self.latched = True
        report.update(voice="queued", action_id=result["action_id"], playback_confirmed=False)
        if self.note_speech is not None:
            self.note_speech(text)


async def core_call(mid, tool, args):
    import mcp_client
    entry = mcp_client.registry.get(mid, {})
    require(entry.get("online") and tool in entry.get("tools", ()), "card_unavailable")
    speaking = tool == "tts" and args.get("action") == "speak"
    if speaking:
        meta = entry.get("tool_meta", {})
        key = f"mcp__{mid}__tts"
        spec = meta.get(key + "__speak", meta.get(key, {}))
        require("mouth" in (spec.get("resource") or ()) and
                "speak" in (spec.get("completion") or {}).get("actions", ()), "missing_mouth_acp")
        # Independent narration must not join the main agent's ordered actions.
        # Keep the resource barrier so both still share the same mouth.
        token = mcp_client.current_agent_context.set("m20-power")
        try:
            return await mcp_client.call_tool_hook(mid, tool, args, barrier_aware=True)
        finally:
            mcp_client.current_agent_context.reset(token)
    return await mcp_client.call_tool_hook(mid, tool, args, barrier_aware=False)


def _activity_snapshot():
    # ConfigDB uses thread-local SQLite connections. Keep both reads on one
    # worker and return only plain data, never a connection or live mapping.
    import config
    db = config.main
    if (db.get("core") or {}).get("project_running") is not True:
        return frozenset()
    installed = (db.get("skills") or {}).get("installed", [])
    return frozenset(s["slug"] for s in installed
                     if s.get("active") is True and s.get("slug") in (VOICE, RETURN))


async def active():
    return await asyncio.to_thread(_activity_snapshot)


async def run(path):
    try:
        cfg = await asyncio.to_thread(Settings.load, path)
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        LOG.error("M20 monitor disabled: invalid configuration (%s)", type(exc).__name__)
        return
    import collector
    import mcp_client
    watch = Watch(cfg, active, core_call, settle=mcp_client.sync,
                  note_speech=collector.note_robot_speech)
    previous = None
    while True:
        try:
            result = await watch.tick()
            if result != previous:
                LOG.warning("M20 power %s", json.dumps(result, ensure_ascii=False))
                previous = result
        except Exception as exc:
            watch._clear()
            LOG.error("M20 power blocked (%s)", type(exc).__name__)
        await asyncio.sleep(cfg.poll_s)


def start_if_configured(tasks):
    path = os.environ.get("M20_POWER_CONFIG")
    if path:
        tasks.append(asyncio.create_task(run(path), name="m20-power"))
