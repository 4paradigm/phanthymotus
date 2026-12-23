"""A common, replayable evidence record for all execution modes. Times are Unix seconds."""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from typing import Iterable, Literal, Mapping, TypedDict


class CandidateVersion(TypedDict, total=False):
    l1_sop: str
    l2_params: str
    l3_solver: str
    l4_model: str


class TraceCall(TypedDict):
    kind: Literal["tool", "decision"]
    name: str
    latency_ms: float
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


class EpisodeLedger:
    def __init__(self, data_dir: str | Path | None = None):
        if data_dir is None:
            import config
            data_dir = Path(config.DB_PATH).parent / "rsi"
        self.root = Path(data_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "episodes.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, iteration_id TEXT NOT NULL,
                env TEXT NOT NULL, started_at REAL NOT NULL, duration_s REAL NOT NULL,
                payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS recent_batch ON episodes(task_id, started_at DESC);
        """)

    def close(self) -> None:
        self.db.close()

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
        for ref in e.keyframes.values():
            path = self.root / ref["path"]
            if (path.parent != folder or Path(ref["path"]).is_absolute() or path.is_symlink()
                    or not path.is_file() or path.name != ref["sha256"]
                    or sha256(path.read_bytes()).hexdigest() != path.name):
                raise ValueError("unsafe or corrupt keyframe")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO episodes VALUES (?,?,?,?,?,?,?)",
                            (e.episode_id, e.task_id, e.iteration_id, e.env, e.started_at,
                             e.duration_s, json.dumps(asdict(e), allow_nan=False)))

    def get(self, episode_id: str) -> Episode | None:
        row = self.db.execute("SELECT payload FROM episodes WHERE episode_id=?", (episode_id,)).fetchone()
        return _unpack(json.loads(row[0])) if row else None

    def recent(self, task_id: str, iteration_id: str | None = None, *,
               env: str | None = None, limit: int = 100) -> list[Episode]:
        rows = self.db.execute("""SELECT payload FROM episodes WHERE task_id=?
            AND (? IS NULL OR iteration_id=?) AND (? IS NULL OR env=?)
            ORDER BY started_at DESC, rowid DESC LIMIT ?""",
            (task_id, iteration_id, iteration_id, env, env, limit))
        return [_unpack(json.loads(data)) for data, in rows]

    def delete(self, episode_id: str) -> None:
        """Remove the record; retain immutable evidence blobs for audit."""
        with self.db:
            self.db.execute("DELETE FROM episodes WHERE episode_id=?", (episode_id,))

    def import_rua(self, source: sqlite3.Connection | Iterable[Mapping]) -> int:
        """Read rua_episodes(summary_json) or an iterable of decoded MotionTrace summaries.

        A summary supplies Episode metadata + verdict, with ordered calls and telemetry
        either directly or under motion_trace. Never follow external artifact paths.
        """
        if isinstance(source, sqlite3.Connection):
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
