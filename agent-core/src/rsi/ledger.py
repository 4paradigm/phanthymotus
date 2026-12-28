"""A common, replayable evidence record for all execution modes. Times are Unix seconds."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
from contextlib import closing
from dataclasses import asdict, dataclass, field
from functools import wraps
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from typing import Iterable, Literal, Mapping, TypedDict


class CandidateVersion(TypedDict, total=False):
    l1_sop: str
    l2_params: str
    l3_solver: str
    l4_model: str


class _DecisionTiming(TypedDict, total=False):
    decision_latency_ms: float


class TraceCall(_DecisionTiming):
    kind: Literal["tool", "decision"]
    name: str
    latency_ms: float | None
    error: str | None


class SafetyAbort(TypedDict):
    kind: str
    closest_pair: list[str] | str | None
    min_clearance_m: float | None


class Telemetry(TypedDict, total=False):
    min_clearance_mm: float
    peak_joint_speed: float
    gripper_trajectory: dict
    safety_aborts: list[SafetyAbort]
    hard_latch: bool
    knocked_over: bool
    out_of_bounds: bool


@dataclass(frozen=True)
class Verdict:
    success: bool
    stage_reached: str
    failure_tag: str | None
    cycle_time_s: float
    recovery_count: int = 0
    judge_evidence: dict = field(default_factory=dict)


def hard_latch(telemetry: Telemetry) -> bool:
    aborts = telemetry.get("safety_aborts")
    return bool(telemetry.get("hard_latch")) or (isinstance(aborts, list) and any(
        isinstance(a, dict) and a.get("kind") == "hard_latch" for a in aborts))


@dataclass
class Episode:
    episode_id: str
    task_id: str
    iteration_id: str
    mode: Literal["rua", "deterministic_card", "l3_solver", "vla"]
    candidate_version: CandidateVersion
    env: Literal["sim", "real"]
    started_at: float
    ended_at: float
    telemetry_summary: Telemetry
    verdict: Verdict
    trace: list[TraceCall] = field(default_factory=list)
    keyframes: dict[str, dict[str, str]] = field(default_factory=dict)
    ood: bool = False

    @property
    def duration_s(self) -> float:
        return self.ended_at - self.started_at

    @property
    def latched(self) -> bool:
        return self.verdict.failure_tag == "hard_latch" or hard_latch(self.telemetry_summary)

    @property
    def aborted(self) -> bool:
        return self.latched or self.telemetry_summary.get("safety_aborts") != []


@dataclass(frozen=True)
class Scorecard:
    sr: float
    ood_sr: float | None
    mean_cycle_time_s: float | None
    safety_abort_rate: float
    recovery_rate: float
    total_episodes: int


def scorecard(batch: list[Episode]) -> Scorecard:
    """Only successes have a comparable cycle time; fast failures cannot win."""
    n = len(batch)
    wins = [e for e in batch if e.verdict.success is True and not e.aborted]
    ood = sum(e.ood for e in batch)
    return Scorecard(
        sr=len(wins) / (n or 1), ood_sr=sum(e.ood for e in wins) / ood if ood else None,
        mean_cycle_time_s=fmean(e.verdict.cycle_time_s for e in wins) if wins else None,
        safety_abort_rate=sum(e.aborted for e in batch) / (n or 1),
        recovery_rate=sum(e.verdict.recovery_count > 0 for e in batch) / (n or 1),
        total_episodes=n,
    )


def _unpack(data: dict) -> Episode:
    return Episode(**{**data, "verdict": Verdict(**data["verdict"])})


def _rua_trace(db: sqlite3.Connection, cid: str) -> tuple[list[TraceCall], Telemetry, str | None]:
    """PR #1014: assistant tool_use, followed by a user tool_result (not model output)."""
    calls, pending = [], {}
    telemetry: Telemetry = {"safety_aborts": []}
    verified = None
    rows = db.execute("""SELECT role, blocks_json, elapsed_s FROM messages
                         WHERE conversation_id=? ORDER BY seq""", (cid,))
    for role, raw, elapsed in rows:
        for block in json.loads(raw):
            if role == "assistant" and block.get("type") == "tool_use":
                if block["id"] in pending:
                    raise ValueError("duplicate RUA tool request")
                call: TraceCall = {"kind": "tool", "name": block["name"], "latency_ms": None,
                                   "error": "missing_receipt"}
                if elapsed is not None:
                    call["decision_latency_ms"] = elapsed * 1000
                calls.append(call)
                pending[block["id"]] = call
            elif role == "user" and block.get("type") == "tool_result":
                call = pending.pop(block["tool_use_id"], None)
                if call is None or block.get("tool_name", call["name"]) != call["name"]:
                    raise ValueError("unmatched RUA tool receipt")
                result = block.get("result") or {}
                seconds = block.get("elapsed_s")
                if seconds is None:
                    seconds = elapsed
                call["latency_ms"] = None if seconds is None else seconds * 1000
                verification = block.get("verification") or {}
                if "verification" in block:
                    reason = verification.get("reason")
                    verified = verification.get("status") if isinstance(reason, str) and reason.strip() else "unknown"
                failed = (block.get("is_error") or result.get("status") not in ("ok", "completed")
                          or verification.get("status") == "failed" or result.get("failure_reason")
                          or result.get("settled") is False or result.get("target_reached") is False
                          or result.get("clipped"))
                call["error"] = (result.get("code") or result.get("message") or verification.get("reason")
                                 or result.get("status") or "tool_error") if failed else None
                data = result.get("data")
                if isinstance(data, dict):
                    telemetry["safety_aborts"].extend(data.get("safety_aborts", []))
                    if data.get("hard_latch") is True:
                        telemetry["hard_latch"] = True
    return calls, telemetry, verified


def _rua_episodes(db: sqlite3.Connection, tables: set[str], task_id: str | None, env: str):
    rows = db.execute("""SELECT id, title, status, last_error, created_at, updated_at FROM conversations
                         WHERE status NOT IN ('running', 'stopping', 'waiting_confirm') ORDER BY created_at""")
    for cid, title, status, error, start, end in rows:
        calls, telemetry, verified = _rua_trace(db, cid)
        # An idle conversation is not evidence of a successful physical transfer.
        failure = None
        if hard_latch(telemetry):
            failure = "hard_latch"
        elif telemetry["safety_aborts"]:
            failure = "safety_abort"
        elif error or status == "error":
            failure = "rua_error"
        elif any(c["error"] for c in calls):
            failure = "tool_error"
        elif status != "idle" or verified != "verified":
            failure = "unverified"
        evidence = {"conversation_id": cid, "status": status, "last_error": error,
                    "action_verification": verified}
        if "observations" in tables:
            # bytes is a length, not a blob. Camera files are outside the database.
            evidence["observations"] = [dict(obs_id=oid, camera=camera, width=w, height=h, bytes=size)
                for oid, camera, w, h, size in db.execute("""SELECT obs_id,camera,width,height,bytes
                    FROM observations WHERE conversation_id=? ORDER BY created_at""", (cid,))]
        verdict = Verdict(failure is None, calls[-1]["name"] if calls else "", failure,
                          end - start, judge_evidence=evidence)
        yield Episode(f"rua:{cid}", task_id or title or cid, str(cid), "rua", {}, env, start, end,
                      telemetry, verdict, calls)


def _locked(method):
    """Serialize whole transactions and cursor reads; RUA imports re-enter save()."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return guarded


class EpisodeLedger:
    def __init__(self, data_dir: str | Path | None = None):
        if data_dir is None:
            import config
            data_dir = Path(config.DB_PATH).parent / "rsi"
        self.root = Path(data_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.root / "episodes.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, iteration_id TEXT NOT NULL,
                env TEXT NOT NULL, started_at REAL NOT NULL, duration_s REAL NOT NULL,
                payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS recent_batch ON episodes(task_id, started_at DESC);
        """)

    @_locked
    def close(self) -> None:
        self.db.close()

    @_locked
    def save(self, episode: Episode, images: Mapping[str, bytes] | None = None) -> None:
        """Upsert a completed episode. Labels and external IDs never become paths."""
        e = episode
        aborts = e.telemetry_summary.get("safety_aborts")
        if (not e.episode_id or not e.task_id or e.env not in ("sim", "real")
                or e.mode not in ("rua", "deterministic_card", "l3_solver", "vla")
                or not isinstance(e.candidate_version, dict) or not isinstance(e.trace, list)
                or not isinstance(aborts, list) or any(not isinstance(a, dict) or not
                    {"kind", "closest_pair", "min_clearance_m"} <= a.keys() for a in aborts)
                or not math.isfinite(e.duration_s) or e.duration_s < 0
                or type(e.verdict.success) is not bool or type(e.ood) is not bool
                or e.verdict.cycle_time_s < 0 or e.verdict.recovery_count < 0):
            raise ValueError("invalid episode or missing safety evidence")
        folder = self.root / "keyframes" / sha256(e.episode_id.encode()).hexdigest()
        if folder.resolve() != folder:
            raise ValueError("unsafe keyframe directory")
        for label, data in (images or {}).items():
            digest = sha256(data).hexdigest()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / digest
            if not path.exists():
                with path.open("xb") as f:
                    f.write(data)
            e.keyframes[label] = {"path": str(path.relative_to(self.root)), "sha256": digest}
        for label in e.keyframes:
            self.keyframe(e, label)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO episodes VALUES (?,?,?,?,?,?,?)",
                            (e.episode_id, e.task_id, e.iteration_id, e.env, e.started_at,
                             e.duration_s, json.dumps(asdict(e), allow_nan=False)))

    @_locked
    def get(self, episode_id: str) -> Episode | None:
        row = self.db.execute("SELECT payload FROM episodes WHERE episode_id=?", (episode_id,)).fetchone()
        return _unpack(json.loads(row[0])) if row else None

    def keyframe(self, episode: Episode, label: str) -> bytes:
        """Reconstruct the sole permitted path; never open a path supplied by the client."""
        ref = episode.keyframes[label]
        digest = ref["sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid keyframe digest")
        path = self.root / "keyframes" / sha256(episode.episode_id.encode()).hexdigest() / digest
        if (ref["path"] != str(path.relative_to(self.root)) or path.resolve() != path
                or not path.is_file()):
            raise ValueError("unsafe or missing keyframe")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("corrupt keyframe")
        return data

    @_locked
    def recent(self, task_id: str | None = None, iteration_id: str | None = None, *,
               env: str | None = None, mode: str | None = None, limit: int = 100) -> list[Episode]:
        rows = self.db.execute("""SELECT payload FROM episodes WHERE (? IS NULL OR task_id=?)
            AND (? IS NULL OR iteration_id=?) AND (? IS NULL OR env=?)
            AND (? IS NULL OR json_extract(payload, '$.mode')=?)
            ORDER BY started_at DESC, rowid DESC LIMIT ?""",
            (task_id, task_id, iteration_id, iteration_id, env, env, mode, mode, limit))
        return [_unpack(json.loads(data)) for data, in rows]

    @_locked
    def delete(self, episode_id: str) -> None:
        """Remove the record; retain immutable evidence blobs for audit."""
        with self.db:
            self.db.execute("DELETE FROM episodes WHERE episode_id=?", (episode_id,))

    @_locked
    def import_rua(self, source: str | Path | sqlite3.Connection | Iterable[Mapping], *,
                   task_id: str | None = None, env: Literal["real", "sim"] = "real") -> int:
        """Read native agent.db, rua_episodes(summary_json), or MotionTrace summaries.

        A summary supplies Episode metadata + verdict, with ordered calls and telemetry
        either directly or under motion_trace. Never follow external artifact paths.
        """
        if isinstance(source, (str, Path)):
            with closing(sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro", uri=True)) as db:
                return self.import_rua(db, task_id=task_id, env=env)
        if isinstance(source, sqlite3.Connection):
            tables = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "rua_episodes" not in tables:
                if not {"conversations", "messages"} <= tables:
                    raise ValueError("unknown RUA database schema")
                count = 0
                for episode in _rua_episodes(source, tables, task_id, env):
                    self.save(episode)
                    count += 1
                return count
            rows = source.execute("SELECT summary_json FROM rua_episodes")
            source = (json.loads(raw) for raw, in rows)
        count = 0
        for summary in source:
            data = dict(summary)
            trace = data.pop("motion_trace", {})
            data.pop("keyframes", None)
            data["mode"] = "rua"
            data.setdefault("trace", trace.get("calls", []))
            data.setdefault("telemetry_summary", trace.get("telemetry_summary", {}))
            if "duration_s" in data:
                data.setdefault("ended_at", data["started_at"] + data.pop("duration_s"))
            self.save(_unpack(data))
            count += 1
        return count
