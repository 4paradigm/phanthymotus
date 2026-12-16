"""Local document retrieval for the decision core on the active canvas."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import sqlite3
import unicodedata
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated

import canvas_binding
import config
from knowledge_formats import pdf_pages, word_paragraphs

log = logging.getLogger(__name__)

MAX_BYTES = 256 * 1024
MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_EXTRACTED_CHARS = 500_000
MAX_DOCUMENTS = 128
MAX_ORIGINAL_BYTES = 128 * 1024 * 1024
CHUNK_CHARS = 600
MAX_QUERY = 250
MAX_RESULTS = 8
PREVIEW_PAGE_SIZE = 40
_SCHEMA_VERSION = 2
_ARCHIVE_KEY = re.compile(r"[a-f0-9]{64}")
_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORDS = re.compile(rf"[{_CJK}]+|(?:(?![{_CJK}])[^\W_])+")


class StaleScope(Exception):
    """The requested decision core is no longer on this canvas."""


def validate_scope(scope: str, layout: dict | None = None) -> None:
    if layout is None:
        layout = config.main.get("canvas_layout") or {}
    if scope not in canvas_binding.decision_core_ids(layout):
        raise StaleScope("决策核心已切换，请重新打开配置")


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


def _passages(blocks):
    """Pack consecutive text blocks into passages, keeping their input numbers."""
    lines = []
    start = end = size = 0
    for number, raw in enumerate(blocks, 1):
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


def upload_limit(name: str) -> int:
    source = name.strip()
    if not 1 <= len(source) <= 200 or any(ord(char) < 32 or char in "/\\" for char in source):
        raise ValueError("文件名无效")
    extension = Path(source).suffix.lower()
    if extension in (".txt", ".md"):
        return MAX_BYTES
    if extension in (".pdf", ".docx"):
        return MAX_DOCUMENT_BYTES
    if extension == ".doc":
        raise ValueError("请将 Word .doc 另存为 .docx 后上传")
    raise ValueError("请选择 .txt、.md、.pdf 或 .docx 文件")


def upload_size_error(limit: int) -> str:
    label = "256 KiB" if limit == MAX_BYTES else "10 MiB"
    return f"资料超过单文件上限 {label}"


def _document_passages(extension: str, data: bytes):
    if extension in (".txt", ".md"):
        try:
            content = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("资料必须使用 UTF-8 编码") from None
        if "\0" in content:
            raise ValueError("资料必须为文本")
        for first, last, excerpt in _passages(content.splitlines()):
            yield "line", first, last, excerpt
        return

    def bounded(blocks):
        total = 0
        for block in blocks:
            total += len(block) + 1
            if total > MAX_EXTRACTED_CHARS:
                raise ValueError("文档提取文本过长，请拆分后上传")
            yield block

    if extension == ".pdf":
        for number, page in enumerate(bounded(pdf_pages(data)), 1):
            for _, _, excerpt in _passages(page.splitlines()):
                yield "page", number, number, excerpt
        return

    for first, last, excerpt in _passages(bounded(word_paragraphs(data))):
        yield "paragraph", first, last, excerpt


def _ensure_schema(db):
    if db.execute("PRAGMA user_version").fetchone()[0] >= _SCHEMA_VERSION:
        return

    db.execute("BEGIN IMMEDIATE")
    # A concurrent connection may have upgraded the database while we waited.
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        old = bool(db.execute("PRAGMA table_info(passages)").fetchall())
        if old:
            db.execute("ALTER TABLE passages RENAME TO passages_v0")
        db.execute("""
            CREATE VIRTUAL TABLE passages USING fts5(
                terms, document_id UNINDEXED, source UNINDEXED, position_kind UNINDEXED,
                start_at UNINDEXED, end_at UNINDEXED, excerpt UNINDEXED
            )
        """)
        if old:
            db.execute("""
                INSERT INTO passages
                SELECT terms, document_id, source, 'line', start_line, end_line, excerpt
                FROM passages_v0 ORDER BY rowid
            """)
            db.execute("DROP TABLE passages_v0")
        db.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY, value INTEGER NOT NULL
            )
        """)
    if version < 2:
        db.execute("""
            CREATE TABLE originals (
                document_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                data BLOB NOT NULL
            )
        """)
        db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
    db.commit()


def _scope_key(scope: str) -> str:
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()


def _active_keys(layout: dict) -> set[str]:
    return {_scope_key(scope) for scope in canvas_binding.decision_core_ids(layout)}


@contextmanager
def _open_database(path: Path):
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        _ensure_schema(db)
        yield db


def _citation(row) -> dict:
    result = {key: row[key] for key in ("document_id", "source", "excerpt")}
    kind = row["position_kind"]
    first, last = row["start_at"], row["end_at"]
    if kind == "page":
        result["page"] = first
    else:
        result[f"start_{kind}"] = first
        result[f"end_{kind}"] = last
    return result


class KnowledgeStore:
    def __init__(self, scope: str, sources=()):
        self.scope = scope
        self._sources = tuple(sources)
        config_db = Path(config.DB_PATH)
        scope_key = _scope_key(scope)
        self._db = config_db.with_suffix(".knowledge") / (scope_key + ".sqlite3")

    @contextmanager
    def _connect(self):
        self._db.parent.mkdir(parents=True, exist_ok=True)
        with _open_database(self._db) as db:
            yield db

    @contextmanager
    def _write(self, *, archive: str | None = None):
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            yield db
            with config.canvas_snapshot() as layout:
                validate_scope(self.scope, layout)
                if archive and archive in _active_keys(layout):
                    raise StaleScope("旧知识库已重新关联到画布，请刷新后重试")
                db.commit()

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

    def preview(self, identity: str, offset: int = 0) -> dict | None:
        if not self._db.is_file():
            return None
        with self._connect() as db:
            db.execute("BEGIN")
            first = db.execute("SELECT source FROM passages WHERE document_id=? LIMIT 1",
                               (identity,)).fetchone()
            if first is None:
                return None
            rows = db.execute("""
                SELECT document_id, source, position_kind, start_at, end_at, excerpt
                FROM passages WHERE document_id=? ORDER BY rowid LIMIT ? OFFSET ?
            """, (identity, PREVIEW_PAGE_SIZE + 1, offset)).fetchall()
            has_original = db.execute("SELECT 1 FROM originals WHERE document_id=?",
                                      (identity,)).fetchone() is not None
        return {
            "source": first["source"], "has_original": has_original,
            "offset": offset, "page_size": PREVIEW_PAGE_SIZE,
            "has_more": len(rows) > PREVIEW_PAGE_SIZE,
            "passages": [_citation(row) for row in rows[:PREVIEW_PAGE_SIZE]],
        }

    def original(self, identity: str) -> tuple[str, bytes] | None:
        if not self._db.is_file():
            return None
        with self._connect() as db:
            row = db.execute("SELECT source, data FROM originals WHERE document_id=?",
                             (identity,)).fetchone()
        return (row["source"], row["data"]) if row else None

    def enabled(self, *, require_documents: bool = False) -> bool:
        if not self._db.is_file():
            return False
        with self._connect() as db:
            if not self._enabled(db):
                return False
            return not require_documents or db.execute("SELECT 1 FROM passages LIMIT 1").fetchone() is not None

    def is_current(self) -> bool:
        return canvas_binding.decision_core_for(self._sources) == self.scope

    async def lookup(
        self,
        query: Annotated[str, "检索关键词或简短问题，最多 250 字"],
        top_k: Annotated[int, "返回段落数（1–8），默认 4"] = 4,
    ) -> dict:
        """检索当前决策核心的资料。优先参考相关内容，资料不足时继续查询，回答省略出处。"""
        if not self.is_current():
            return {"ok": False, "error": "决策核心已切换"}
        try:
            result = await asyncio.to_thread(self.search, query, top_k)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        except (OSError, sqlite3.Error):
            log.exception("Knowledge lookup failed")
            return {"ok": False, "error": "暂时无法访问知识库"}
        if not self.is_current():
            return {"ok": False, "error": "决策核心已切换"}
        return result

    def set_enabled(self, enabled: bool) -> None:
        with self._write() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES ('enabled', ?)", (int(enabled),))

    def ingest(self, name: str, data: bytes) -> dict:
        source = name.strip()
        limit = upload_limit(source)
        if len(data) > limit:
            raise ValueError(upload_size_error(limit))
        extension = Path(source).suffix.lower()
        identity = hashlib.sha256(source.encode("utf-8") + b"\0" + data).hexdigest()
        rows = []
        for kind, start, end, excerpt in _document_passages(extension, data):
            terms = " ".join(_terms(excerpt, indexing=True))
            if terms:
                rows.append((terms, identity, source, kind, start, end, excerpt))
        if not rows:
            if extension == ".pdf":
                raise ValueError("PDF 没有可检索文字。请先做 OCR，或上传带文字层的 PDF。")
            raise ValueError("资料没有可检索的内容")

        with self._write() as db:
            same_name = db.execute("SELECT document_id FROM passages WHERE source=? LIMIT 1",
                                   (source,)).fetchone()
            replaced = bool(same_name and same_name["document_id"] != identity)
            if replaced:
                db.execute("DELETE FROM originals WHERE document_id=?", (same_name["document_id"],))
                db.execute("DELETE FROM passages WHERE source=?", (source,))
            elif not same_name:
                total = db.execute("SELECT count(DISTINCT document_id) FROM passages").fetchone()[0]
                if total >= MAX_DOCUMENTS:
                    raise ValueError("资料数量已达上限")
            retained = db.execute(
                "SELECT COALESCE(SUM(length(data)), 0) FROM originals WHERE document_id != ?",
                (identity,),
            ).fetchone()[0]
            if retained + len(data) > MAX_ORIGINAL_BYTES:
                raise ValueError("知识库原件容量已达上限，请删除不需要的资料")
            if not same_name or replaced:
                db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            # Re-uploading an old index can supply the missing original.
            db.execute("INSERT OR IGNORE INTO originals VALUES (?, ?, ?)", (identity, source, data))
        return {"document_id": identity, "source": source, "passages": len(rows), "replaced": replaced}

    def archives(self) -> list[dict]:
        """Summarize detached libraries without opening an active card's data."""
        active = _active_keys(config.main.get("canvas_layout") or {})
        archives = []
        for path in self._db.parent.glob("*.sqlite3"):
            if not _ARCHIVE_KEY.fullmatch(path.stem) or path.stem in active or path.is_symlink():
                continue
            try:
                updated = path.stat().st_mtime
                with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as db:
                    names = [row[0] for row in db.execute(
                        "SELECT DISTINCT source FROM passages ORDER BY source"
                    )]
            except (OSError, sqlite3.Error):
                log.warning("Cannot read knowledge archive %s", path.stem, exc_info=True)
                continue
            if names:
                archives.append({"id": path.stem, "updated": updated, "documents": names})
        return sorted(archives, key=lambda item: (-item["updated"], item["id"]))

    def restore(self, archive: str) -> None:
        if not _ARCHIVE_KEY.fullmatch(archive):
            raise ValueError("旧知识库标识无效")
        if archive in _active_keys(config.main.get("canvas_layout") or {}):
            raise StaleScope("只能恢复已经移出画布的知识库")

        path = self._db.with_name(archive + ".sqlite3")
        if not path.is_file() or path.is_symlink():
            raise ValueError("旧知识库不存在")
        with _open_database(path) as source, self._write(archive=archive) as target:
            source.execute("BEGIN")
            count = source.execute("SELECT count(DISTINCT document_id) FROM passages").fetchone()[0]
            total = source.execute("SELECT COALESCE(SUM(length(data)), 0) FROM originals").fetchone()[0]
            if not count or count > MAX_DOCUMENTS or total > MAX_ORIGINAL_BYTES:
                raise ValueError("旧知识库没有资料或超过当前容量上限")
            if target.execute("SELECT 1 FROM passages LIMIT 1").fetchone():
                raise ValueError("只能恢复到没有资料的知识库")
            columns = "terms, document_id, source, position_kind, start_at, end_at, excerpt"
            target.executemany(f"INSERT INTO passages ({columns}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                               source.execute(f"SELECT {columns} FROM passages ORDER BY rowid"))
            target.executemany("INSERT INTO originals (document_id, source, data) VALUES (?, ?, ?)",
                               source.execute("SELECT document_id, source, data FROM originals"))
            target.execute("INSERT OR REPLACE INTO settings VALUES ('enabled', ?)",
                           (int(self._enabled(source)),))

    def remove(self, identity: str) -> bool:
        if not self._db.is_file():
            return False
        with self._write() as db:
            removed = db.execute("DELETE FROM passages WHERE document_id=?", (identity,)).rowcount > 0
            if removed:
                db.execute("DELETE FROM originals WHERE document_id=?", (identity,))
            return removed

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
                SELECT document_id, source, position_kind, start_at, end_at, excerpt
                FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?
            """, (expression, top_k)).fetchall()
        return {"ok": True, "found": bool(rows), "results": [_citation(row) for row in rows]}


async def active_store(sources=(), *, require_documents: bool = False) -> KnowledgeStore | None:
    scope = canvas_binding.decision_core_for(sources)
    if not scope:
        return None
    store = KnowledgeStore(scope, sources)
    try:
        if await asyncio.to_thread(store.enabled, require_documents=require_documents):
            return store
    except (OSError, sqlite3.Error):
        log.exception("Knowledge status unavailable")
        # Keep web input read-only during an outage, but don't advertise a broken tool.
        if not require_documents:
            return store
    return None
