"""Local document retrieval for the decision core on the active canvas."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import config

MAX_BYTES = 256 * 1024
MAX_DOCUMENTS = 128
CHUNK_CHARS = 600
MAX_QUERY = 250
MAX_RESULTS = 8
_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORDS = re.compile(rf"[{_CJK}]+|(?:(?![{_CJK}])[^\W_])+")


def active_scope() -> str | None:
    """Return the saved decision card's ID for the current canvas."""
    layout = config.main.get("canvas_layout") or {}
    return next(
        (card["id"] for card in (layout.get("cards") or [])
         if isinstance(card, dict)
         and card.get("mcpId") == "agentcore" and card.get("toolName") == "decision_core"
         and isinstance(card.get("id"), str) and card["id"]),
        None,
    )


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


class KnowledgeStore:
    def __init__(self, scope: str):
        config_db = Path(config.DB_PATH)
        scope_key = hashlib.sha256(scope.encode("utf-8")).hexdigest()
        self._db = config_db.with_suffix(".knowledge") / (scope_key + ".sqlite3")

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
                db.execute("""
                    CREATE TABLE IF NOT EXISTS settings (
                        key TEXT PRIMARY KEY, value INTEGER NOT NULL
                    )
                """)
                yield db
        finally:
            db.close()

    @staticmethod
    def _enabled(db) -> bool:
        row = db.execute("SELECT value FROM settings WHERE key='enabled'").fetchone()
        return bool(row and row["value"])

    def status(self) -> dict:
        if not self._db.is_file():
            return {"enabled": False, "documents": []}
        with self._connect() as db:
            db.execute("BEGIN")
            enabled = self._enabled(db)
            rows = db.execute("""
                SELECT document_id, source, count(*) AS passages
                FROM passages GROUP BY document_id, source ORDER BY source
            """).fetchall()
        return {"enabled": enabled, "documents": [dict(row) for row in rows]}

    def ready(self) -> bool:
        if not self._db.is_file():
            return False
        with self._connect() as db:
            return self._enabled(db) and db.execute("SELECT 1 FROM passages LIMIT 1").fetchone() is not None

    def set_enabled(self, enabled: bool) -> None:
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES ('enabled', ?)", (int(enabled),))

    def ingest(self, name: str, data: bytes) -> dict:
        source = name.strip()
        if (not 1 <= len(source) <= 200 or any(ord(char) < 32 or char in "/\\" for char in source)
                or Path(source).suffix.lower() not in (".txt", ".md")):
            raise ValueError("请选择有效的 .txt 或 .md 文件")
        if len(data) > MAX_BYTES:
            raise ValueError("资料超过 256 KiB")
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("资料必须使用 UTF-8 编码") from None
        if "\0" in content:
            raise ValueError("资料必须为文本")

        identity = hashlib.sha256(source.encode("utf-8") + b"\0" + data).hexdigest()
        rows = []
        for start, end, excerpt in _passages(content):
            terms = " ".join(_terms(excerpt, indexing=True))
            if terms:
                rows.append((terms, identity, source, start, end, excerpt))
        if not rows:
            raise ValueError("资料没有可检索的内容")

        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            same_name = db.execute("SELECT document_id FROM passages WHERE source=? LIMIT 1",
                                   (source,)).fetchone()
            if same_name and same_name["document_id"] == identity:
                return {"document_id": identity, "source": source, "passages": len(rows),
                        "replaced": False}
            if same_name:
                db.execute("DELETE FROM passages WHERE source=?", (source,))
            else:
                total = db.execute("SELECT count(DISTINCT document_id) FROM passages").fetchone()[0]
                if total >= MAX_DOCUMENTS:
                    raise ValueError("资料数量已达上限")
            db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)", rows)
        return {"document_id": identity, "source": source, "passages": len(rows),
                "replaced": bool(same_name)}

    def remove(self, identity: str) -> bool:
        if not self._db.is_file():
            return False
        with self._connect() as db:
            return db.execute("DELETE FROM passages WHERE document_id=?", (identity,)).rowcount > 0

    def search(self, query: str, top_k: int = 4) -> dict:
        if not isinstance(query, str) or not 1 <= len(query) <= MAX_QUERY:
            raise ValueError("query 应为 1–250 字的检索词")
        if type(top_k) is not int or not 1 <= top_k <= MAX_RESULTS:
            raise ValueError("top_k 应为 1–8 的整数")
        terms = dict.fromkeys(_terms(query))
        if not terms:
            raise ValueError("query 缺少可检索的词")
        if not self._db.is_file():
            return {"ok": False, "error": "知识库尚未启用"}
        expression = " OR ".join(f'"{term}"' for term in terms)
        with self._connect() as db:
            db.execute("BEGIN")
            if not self._enabled(db):
                return {"ok": False, "error": "知识库尚未启用"}
            rows = db.execute("""
                SELECT document_id, source, start_line, end_line, excerpt
                FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?
            """, (expression, top_k)).fetchall()
        return {"ok": True, "found": bool(rows), "results": [dict(row) for row in rows]}
