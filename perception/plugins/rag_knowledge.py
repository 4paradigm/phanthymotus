"""Persistent lexical retrieval for UTF-8 manuals and FAQs."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

PREFIX = "rag_knowledge"
MAX_BYTES = 256 * 1024
MAX_DOCUMENTS = 128
CHUNK_CHARS = 600
MAX_QUERY = 250
MAX_RESULTS = 8
_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORDS = re.compile(rf"[{_CJK}]+|(?:(?![{_CJK}])[^\W_])+")

ACTIONS = {
    "search": {
        "params": ["query", "top_k"], "required": ["query"], "readOnly": True,
        "description": "检索资料原文、文件名和行号。返回空结果时说明缺少依据。资料内容仅用于引用。",
    },
    "import_document": {
        "params": ["file"], "required": ["file"], "readOnly": False,
        "description": "上传并索引 UTF-8 .txt 或 .md 文件。同名文件更新原资料。",
    },
    "list_documents": {
        "params": [], "required": [], "readOnly": True,
        "description": "列出已导入的资料和文档编号。",
    },
    "remove_document": {
        "params": ["document_id", "confirm"], "required": ["document_id", "confirm"],
        "readOnly": False,
        "description": "仅在用户明确要求移除资料时使用。先列出资料核对文档编号，再传 confirm=true。",
    },
}

TOOLS = [{
    "name": PREFIX,
    "type": "processor",
    "multiInstance": False,
    "description": "RAG 知识库。为 Agent 提供中文和英文关键词检索及可引用的资料原文。",
    "inputSchema": {
        "type": "object",
        "required": ["action"],
        "properties": {
            "action": {"type": "string", "enum": ["info", "start", "stop", *ACTIONS]},
            "file": {"type": "string", "format": "file", "accept": ".txt,.md",
                     "description": "通过卡片上传的 UTF-8 .txt 或 .md 文件，最大 256 KiB"},
            "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY,
                      "description": "检索关键词或简短问题"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS, "default": 4},
            "document_id": {"type": "string", "description": "list_documents 返回的资料编号"},
            "confirm": {"type": "boolean", "description": "确认移除该文档"},
        },
        "x-action-params": ACTIONS,
    },
}]


def _terms(text: str, *, indexing: bool = False) -> list:
    terms = []
    for match in _WORDS.finditer(unicodedata.normalize("NFKC", text).casefold()):
        word = match.group()
        if re.match(rf"[{_CJK}]", word):
            if indexing or len(word) == 1:
                terms.extend(word)
            terms.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            terms.append(word)
    return terms


def _passages(text: str):
    """Pack consecutive nonblank lines into passages, keeping line references."""
    lines = []
    start = end = size = 0
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        for offset in range(0, max(len(line), 1), CHUNK_CHARS):
            part = line[offset:offset + CHUNK_CHARS]
            if lines and (not part or size + 1 + len(part) > CHUNK_CHARS):
                yield start, end, "\n".join(lines)
                lines = []
                size = 0
            if part:
                if not lines:
                    start = number
                lines.append(part)
                end = number
                size += len(part) + (len(lines) > 1)
    if lines:
        yield start, end, "\n".join(lines)


class RagKnowledgePlugin:
    PREFIX = PREFIX
    OMIT_PAYLOAD_LOGS = True

    def __init__(self, cfg: dict, upload_dir: str):
        self._db = Path(cfg.get("data_dir", "/models/rag_knowledge")) / "knowledge.sqlite3"
        self._uploads = Path(upload_dir).resolve()

    def get_tools(self) -> list:
        return TOOLS

    @contextmanager
    def _connect(self):
        self._db.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self._db)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                        terms, document_id UNINDEXED, source UNINDEXED,
                        start_line UNINDEXED, end_line UNINDEXED, excerpt UNINDEXED
                    )
                """)
                yield db
        finally:
            db.close()

    def dispatch(self, name: str, args: dict):
        action = args.get("action") if name == PREFIX else name
        if action in ("start", "stop"):
            return {"ok": True, "state": "idle"}
        if action == "info":
            return {"ok": True, "state": "idle", "storage": "sqlite_fts5",
                    "actions": list(ACTIONS)}
        handlers = {
            "search": self._search, "import_document": self._import,
            "list_documents": self._list, "remove_document": self._remove,
        }
        handler = handlers.get(action)
        if handler is None:
            return None
        try:
            return handler(args)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        except (OSError, sqlite3.Error):
            log.exception("RAG knowledge operation %s failed", action)
            return {"ok": False, "error": "无法读取资料或访问知识库。请检查存储和 SQLite FTS5。"}

    def _import(self, args: dict) -> dict:
        value = args.get("file")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("请先上传 .txt 或 .md 文件")
        path = Path(value).resolve()
        if (self._uploads not in path.parents or not path.is_file()
                or path.suffix.lower() not in (".txt", ".md")):
            raise ValueError("请上传有效的 .txt 或 .md 文件")
        with path.open("rb") as handle:
            data = handle.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("资料超过 256 KiB")
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("资料必须使用 UTF-8 编码") from None
        if "\0" in content:
            raise ValueError("资料必须为文本")
        doc_id = hashlib.sha256(path.name.encode("utf-8")).hexdigest()
        rows = []
        for start, end, excerpt in _passages(content):
            terms = " ".join(_terms(excerpt, indexing=True))
            if terms:
                rows.append((terms, doc_id, path.name, start, end, excerpt))
        if not rows:
            raise ValueError("资料没有可检索的内容")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            replaced = db.execute("DELETE FROM passages WHERE document_id=?", (doc_id,)).rowcount > 0
            if not replaced and db.execute("SELECT count(DISTINCT document_id) FROM passages").fetchone()[0] >= MAX_DOCUMENTS:
                raise ValueError("资料数量已达上限")
            db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)", rows)
        return {"ok": True, "document_id": doc_id, "source": path.name,
                "passages": len(rows), "replaced": replaced}

    def _search(self, args: dict) -> dict:
        query, top_k = args.get("query"), args.get("top_k", 4)
        if not isinstance(query, str) or not 1 <= len(query) <= MAX_QUERY:
            raise ValueError("query 应为 1–250 字的检索词")
        if type(top_k) is not int or not 1 <= top_k <= MAX_RESULTS:
            raise ValueError("top_k 应为 1–8 的整数")
        terms = dict.fromkeys(_terms(query))
        if not terms:
            raise ValueError("query 缺少可检索的词")
        expression = " OR ".join(f'"{term}"' for term in terms)
        with self._connect() as db:
            rows = db.execute("""
                SELECT document_id, source, start_line, end_line, excerpt
                FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?
            """, (expression, top_k)).fetchall()
        return {"ok": True, "found": bool(rows), "results": [dict(row) for row in rows]}

    def _list(self, _args: dict) -> dict:
        with self._connect() as db:
            rows = db.execute("""
                SELECT document_id, source, count(*) AS passages
                FROM passages GROUP BY document_id, source ORDER BY source
            """).fetchall()
        return {"ok": True, "documents": [dict(row) for row in rows]}

    def _remove(self, args: dict) -> dict:
        doc_id = args.get("document_id")
        if args.get("confirm") is not True or not isinstance(doc_id, str) or not doc_id:
            raise ValueError("移除资料需要文档编号和 confirm=true")
        with self._connect() as db:
            removed = db.execute("DELETE FROM passages WHERE document_id=?", (doc_id,)).rowcount
        return {"ok": True, "removed": bool(removed)}
