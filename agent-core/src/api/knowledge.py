"""Dashboard management for the decision core's knowledge base."""

import logging
import sqlite3
from pathlib import PurePath
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictBool
from starlette.concurrency import run_in_threadpool

import canvas_binding
import knowledge

router = APIRouter(prefix="/knowledge")
log = logging.getLogger(__name__)


class Settings(BaseModel):
    enabled: StrictBool


class Restore(BaseModel):
    archive: str


async def _storage_call(scope: str, operation, *args):
    def run():
        knowledge.validate_scope(scope)
        return operation(knowledge.KnowledgeStore(scope), *args)

    try:
        result = await run_in_threadpool(run)
        knowledge.validate_scope(scope)
        return result
    except knowledge.StaleScope as error:
        raise HTTPException(409, str(error)) from error
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except ModuleNotFoundError as error:
        log.exception("Knowledge document parser unavailable")
        raise HTTPException(503, "文档解析组件缺失，请更新 Agent Core") from error
    except (OSError, sqlite3.Error) as error:
        log.exception("Knowledge storage operation failed")
        raise HTTPException(503, "暂时无法访问知识库") from error


@router.get("")
async def status(scope: str | None = None):
    if scope is None:
        scope = canvas_binding.decision_core_for()
    if scope is None:
        return {"scope": None, "enabled": False, "documents": []}

    def describe(store: knowledge.KnowledgeStore) -> dict:
        data = store.status()
        if not data["documents"] and (archives := store.archives()):
            data["archives"] = archives
        return data

    return {"scope": scope, **(await _storage_call(scope, describe))}


@router.post("/restore")
async def restore(scope: str, settings: Restore):
    await _storage_call(scope, knowledge.KnowledgeStore.restore, settings.archive)
    return {"restored": True}


@router.put("/settings")
async def set_enabled(scope: str, settings: Settings):
    await _storage_call(scope, knowledge.KnowledgeStore.set_enabled, settings.enabled)
    return {"enabled": settings.enabled}


@router.post("/documents", status_code=201)
async def upload(request: Request, scope: str, name: str):
    try:
        limit = knowledge.upload_limit(name)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    # Read the file directly. This bounds chunked uploads before any parsing or
    # persistence and never treats the browser's filename as a filesystem path.
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, knowledge.upload_size_error(limit))
        data.extend(chunk)
    return await _storage_call(scope, knowledge.KnowledgeStore.ingest, name, bytes(data))


@router.get("/documents/{identity}")
async def preview(identity: str, scope: str, offset: int = Query(0, ge=0)):
    data = await _storage_call(scope, knowledge.KnowledgeStore.preview, identity, offset)
    if data is None:
        raise HTTPException(404, "资料已被替换或删除，请刷新列表")
    return JSONResponse(data, headers={"Cache-Control": "private, no-store"})


@router.get("/documents/{identity}/original")
async def original(identity: str, scope: str):
    data = await _storage_call(scope, knowledge.KnowledgeStore.original, identity)
    if data is None:
        raise HTTPException(404, "原件不可用，可查看已索引的正文")
    source, content = data
    media_type = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".txt": "text/plain",
        ".md": "text/plain",
    }.get(PurePath(source).suffix.lower(), "application/octet-stream")
    return Response(
        content=content, media_type=media_type, headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(source, safe='')}",
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete("/documents/{identity}")
async def delete(identity: str, scope: str):
    if not await _storage_call(scope, knowledge.KnowledgeStore.remove, identity):
        raise HTTPException(404, "资料已被替换或删除，请刷新列表")
    return {"removed": True}
