"""Manage documents on a RAG card through the authenticated dashboard."""

import logging
import sqlite3
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

import config
from knowledge import KnowledgeStore, upload_limit

router = APIRouter(prefix='/knowledge/{card_id}')
log = logging.getLogger(__name__)


def _require_card(card_id: str):
    layout = config.main.get('canvas_layout') or {}
    if not any(c.get('id') == card_id and c.get('mcpId') == 'agentcore' and c.get('toolName') == 'rag'
               for c in layout.get('cards', [])):
        raise HTTPException(409, '知识库卡片已切换，请重新打开配置')


def _run(card_id: str, operation, *args):
    _require_card(card_id)
    try:
        result = operation(KnowledgeStore(card_id), *args)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except (OSError, sqlite3.Error, ModuleNotFoundError) as error:
        log.exception('Knowledge storage or parser unavailable')
        raise HTTPException(503, '暂时无法访问知识库或解析文件') from error
    _require_card(card_id)
    if result is None or result is False:
        raise HTTPException(404, '资料已被替换或删除，请刷新列表')
    return result


@router.get('')
def documents(card_id: str):
    return _run(card_id, KnowledgeStore.documents)


@router.post('', status_code=201)
async def upload(card_id: str, name: str, request: Request):
    name = name.strip()
    try:
        limit = upload_limit(name)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, f'文件超过 {limit // 1024} KiB 上限')
        data.extend(chunk)
    return await run_in_threadpool(_run, card_id, KnowledgeStore.ingest, name, bytes(data))


@router.get('/{key}')
def preview(card_id: str, key: str):
    text = _run(card_id, KnowledgeStore.preview, key)
    return JSONResponse({'text': text}, headers={'Cache-Control': 'private, no-store'})


@router.get('/{key}/original')
def original(card_id: str, key: str):
    name, data = _run(card_id, KnowledgeStore.original, key)
    media = {
        '.pdf': 'application/pdf',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.md': 'text/markdown',
        '.txt': 'text/plain',
    }
    return Response(data, media_type=media[Path(name).suffix.lower()], headers={
        'Content-Disposition': f"attachment; filename*=UTF-8''{quote(name)}",
        'Cache-Control': 'private, no-store',
        'X-Content-Type-Options': 'nosniff',
    })


@router.delete('/{key}')
def delete(card_id: str, key: str):
    return {'deleted': _run(card_id, KnowledgeStore.remove, key)}
