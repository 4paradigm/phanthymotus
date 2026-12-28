"""Authenticated RSI evidence, staged versions and explicit operator-run controls."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from rsi.runtime import MCPError, get_runtime

router = APIRouter(prefix="/rsi", tags=["rsi"])
Kind = Literal["control", "perception"]


class Activate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: str


class ClearPause(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm_scene_safe: StrictBool


class LoopStart(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["single", "deliver_all", "tidy_under_desk", "rsi_evolve"]
    dry_run: StrictBool = True
    confirm_operator_present: StrictBool
    max_episodes: int = Field(default=1, ge=1, le=20)
    scene_config: dict | None = None


class Perceive(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    classes: list[str] | None = Field(default=None, max_length=128)
    confidence: float = Field(default=.35, ge=0, le=1)


class PickAndPlace(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    pick: dict
    place: dict
    obstacles: list[dict] = Field(default_factory=list, max_length=128)
    arm: Literal["auto", "left", "right"] = "auto"
    dry_run: StrictBool = True
    confirm_operator_present: StrictBool = False


@contextmanager
def _errors():
    try:
        yield
    except FileNotFoundError as exc:
        raise HTTPException(404, "solver version not found") from exc
    except ValueError as exc:
        raise HTTPException(422, "invalid solver or unconfirmed scene") from exc
    except MCPError as exc:
        raise HTTPException(502, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


def _episode(episode_id: str):
    episode = get_runtime().ledger.get(episode_id)
    if episode is None:
        raise HTTPException(404, "episode not found")
    return episode


@router.get("/status")
async def status():
    return await get_runtime().status()


def _require_operator(body: LoopStart | PickAndPlace) -> None:
    import auth

    if not body.dry_run and not body.confirm_operator_present:
        raise HTTPException(422, "explicit operator presence required for motion")
    if not body.dry_run and not auth.is_enabled():
        raise HTTPException(409, "enable Core authentication before allowing motion")


@router.post("/perceive")
async def perceive(body: Perceive):
    with _errors():
        return await get_runtime().perceive_3d(**body.model_dump())


@router.post("/pick-and-place")
async def pick_and_place(body: PickAndPlace):
    _require_operator(body)
    with _errors():
        return await get_runtime().pick_and_place(**body.model_dump())


@router.post("/loop/start")
async def loop_start(body: LoopStart):
    _require_operator(body)
    with _errors():
        return await get_runtime().start_loop(**body.model_dump())


@router.post("/loop/stop")
async def loop_stop():
    return await get_runtime().stop_loop()


@router.get("/episodes")
async def episodes(task_id: str | None = Query(None, min_length=1, max_length=256),
                   env: Literal["real", "sim"] | None = None,
                   mode: Literal["rua", "deterministic_card", "l3_solver", "vla"] | None = None,
                   limit: int = Query(50, ge=1, le=500)):
    batch = get_runtime().ledger.recent(task_id, env=env, mode=mode, limit=limit)
    return {"episodes": [{"episode_id": e.episode_id, "task_id": e.task_id, "iteration_id": e.iteration_id,
                          "mode": e.mode, "env": e.env, "candidate_version": e.candidate_version,
                          "started_at": e.started_at, "ended_at": e.ended_at, "duration_s": e.duration_s,
                          "success": e.verdict.success, "failure_tag": e.verdict.failure_tag,
                          "stage_reached": e.verdict.stage_reached, "cycle_time_s": e.verdict.cycle_time_s,
                          "safety_abort_count": len(e.telemetry_summary["safety_aborts"]),
                          "keyframes": list(e.keyframes)} for e in batch]}


@router.get("/episodes/{episode_id}")
async def episode_detail(episode_id: str):
    e = _episode(episode_id)
    return {**asdict(e), "duration_s": e.duration_s, "safety_aborts": e.telemetry_summary["safety_aborts"]}


@router.get("/episodes/{episode_id}/keyframe/{label}")
async def keyframe(episode_id: str, label: str):
    e = _episode(episode_id)
    if label in (".", "..") or "\\" in label or "\x00" in label:
        raise HTTPException(404, "invalid keyframe label")
    try:
        data = await asyncio.to_thread(get_runtime().ledger.keyframe, e, label)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(404, "keyframe missing or corrupt") from exc
    if data.startswith(b"\xff\xd8\xff"):
        media = "image/jpeg"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        media = "image/png"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        media = "image/webp"
    else:
        raise HTTPException(415, "unsupported image format")
    return Response(data, media_type=media, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/scorecards")
async def scorecards(task_id: str | None = Query(None, min_length=1, max_length=256)):
    return {"scorecards": get_runtime().scorecards(task_id)}


@router.get("/solvers")
async def solvers():
    return {"solvers": get_runtime().solvers()}


@router.post("/solvers/{kind}/{solver_name}/activate")
async def activate(kind: Kind, solver_name: str, body: Activate):
    with _errors():
        return await get_runtime().switch(kind, solver_name, body.version)


@router.post("/solvers/{kind}/{solver_name}/rollback")
async def rollback(kind: Kind, solver_name: str):
    with _errors():
        return await get_runtime().switch(kind, solver_name)


@router.get("/solvers/{kind}/{solver_name}/{version}/export-diff")
async def export_diff(kind: Kind, solver_name: str, version: str,
                      base_version: str | None = Query(None, min_length=1, max_length=64)):
    with _errors():
        return await asyncio.to_thread(get_runtime().export_solver_pr_diff, kind, solver_name, version,
                                       base_version=base_version)


@router.post("/clear-pause")
async def clear_pause(body: ClearPause):
    with _errors():
        return await get_runtime().clear_operator_pause(body.confirm_scene_safe)
