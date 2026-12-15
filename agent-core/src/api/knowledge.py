"""Dashboard management for the decision core's knowledge base."""

import logging
import sqlite3

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, StrictBool
from starlette.concurrency import run_in_threadpool

import knowledge

router = APIRouter(prefix="/knowledge")
log = logging.getLogger(__name__)


class Settings(BaseModel):
    enabled: StrictBool


def _active_store(scope: str) -> knowledge.KnowledgeStore:
    if not scope or knowledge.active_scope() != scope:
        raise HTTPException(409, "决策核心已切换，请重新打开配置")
    return knowledge.KnowledgeStore(scope)


async def _storage_call(operation, *args):
    try:
        return await run_in_threadpool(operation, *args)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except ModuleNotFoundError as error:
        log.exception("Knowledge document parser unavailable")
        raise HTTPException(503, "文档解析组件缺失，请更新 Agent Core") from error
    except (OSError, sqlite3.Error) as error:
        log.exception("Knowledge storage operation failed")
        raise HTTPException(503, "暂时无法访问知识库") from error


@router.get("")
async def status():
    scope = knowledge.active_scope()
    if not scope:
        return {"scope": None, "enabled": False, "documents": []}
    data = await _storage_call(knowledge.KnowledgeStore(scope).status)
    return {"scope": scope, **data}


@router.put("/settings")
async def set_enabled(scope: str, settings: Settings):
    await _storage_call(_active_store(scope).set_enabled, settings.enabled)
    return {"enabled": settings.enabled}


@router.post("/documents", status_code=201)
async def upload(request: Request, scope: str, name: str):
    _active_store(scope)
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
    return await _storage_call(_active_store(scope).ingest, name, bytes(data))


@router.delete("/documents/{identity}")
async def delete(identity: str, scope: str):
    if not await _storage_call(_active_store(scope).remove, identity):
        raise HTTPException(404, "资料已被替换或删除，请刷新列表")
    return {"removed": True}
