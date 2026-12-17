"""Per-card SQLite document store and local full-text retrieval."""

import asyncio
import hashlib
import logging
import re
import sqlite3
import unicodedata
from contextlib import closing, contextmanager
from itertools import islice
from pathlib import Path

import canvas_binding
import config
from knowledge_formats import pdf_pages, word_paragraphs

log = logging.getLogger(__name__)
MAX_DOCUMENTS = 128
MAX_BYTES = 128 * 1024 * 1024
MAX_PASSAGES = 4
CHUNK_SIZE = 600
OVERLAP = 60
_CJK = r'\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff'
_WORDS = re.compile(rf'[{_CJK}]+|(?:(?![{_CJK}])[^\W_])+')


def _terms(text: str, *, indexing: bool = False):
    for match in _WORDS.finditer(unicodedata.normalize('NFKC', text).casefold()):
        word = match.group()
        if not re.match(rf'[{_CJK}]', word):
            yield word
        else:
            if indexing or len(word) == 1:
                yield from word
            for i in range(len(word) - 1):
                yield word[i:i + 2]


def upload_limit(name: str) -> int:
    if not 1 <= len(name) <= 200 or any(ord(c) < 32 or c in '/\\' for c in name):
        raise ValueError('文件名无效')
    suffix = Path(name).suffix.lower()
    if suffix in ('.txt', '.md'):
        return 256 * 1024
    if suffix in ('.pdf', '.docx'):
        return 10 * 1024 * 1024
    raise ValueError('请选择 PDF、Word (.docx)、TXT 或 Markdown 文件')


def _extract(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == '.pdf':
        blocks = pdf_pages(data)
    elif suffix == '.docx':
        blocks = word_paragraphs(data)
    else:
        try:
            blocks = [data.decode('utf-8-sig')]
        except UnicodeDecodeError as error:
            raise ValueError('文本文件请使用 UTF-8 编码') from error
    parts = []
    size = 0
    for block in blocks:
        size += len(block) + 1
        if size > 500_000:
            raise ValueError('正文过长，请拆分后上传')
        parts.append(block)
    text = '\n'.join(parts).strip()
    if not text or '\0' in text:
        raise ValueError('未找到可检索的正文，扫描件请先做 OCR')
    return text


class KnowledgeStore:
    def __init__(self, card_id: str):
        key = hashlib.sha256(card_id.encode()).hexdigest()
        self.path = Path(config.DB_PATH).with_suffix('.rag') / f'{key}.sqlite3'

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, original BLOB NOT NULL
            )''')
            db.execute('''CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                terms, document_id UNINDEXED, body UNINDEXED
            )''')
            yield db

    def documents(self) -> list[dict]:
        with self._connect() as db:
            return [{'id': key, 'name': name} for key, name in db.execute(
                'SELECT id, name FROM documents ORDER BY name')]

    def ingest(self, name: str, data: bytes) -> dict:
        if len(data) > upload_limit(name):
            raise ValueError('文件超过大小限制')
        text = _extract(name, data)
        key = hashlib.sha256(name.encode() + b'\0' + data).hexdigest()
        # Overlap neighbouring passages so a phrase spanning a cut remains searchable.
        rows = []
        for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
            body = text[start:start + CHUNK_SIZE]
            rows.append((' '.join(_terms(body, indexing=True)), key, body))
            if start + CHUNK_SIZE >= len(text):
                break
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            count, size = db.execute(
                'SELECT count(*), coalesce(sum(length(original)), 0) FROM documents WHERE name != ?',
                (name,),
            ).fetchone()
            if count >= MAX_DOCUMENTS or size + len(data) > MAX_BYTES:
                raise ValueError('知识库容量不足，请先删除部分资料')
            db.execute('DELETE FROM passages WHERE document_id IN '
                       '(SELECT id FROM documents WHERE name = ?)', (name,))
            db.execute('INSERT OR REPLACE INTO documents VALUES (?, ?, ?)', (key, name, data))
            db.executemany('INSERT INTO passages VALUES (?, ?, ?)', rows)
        return {'id': key, 'name': name}

    def remove(self, key: str) -> bool:
        with self._connect() as db:
            deleted = db.execute('DELETE FROM documents WHERE id = ?', (key,)).rowcount
            db.execute('DELETE FROM passages WHERE document_id = ?', (key,))
            return bool(deleted)

    def original(self, key: str) -> tuple[str, bytes] | None:
        with self._connect() as db:
            return db.execute('SELECT name, original FROM documents WHERE id = ?', (key,)).fetchone()

    def preview(self, key: str) -> str | None:
        with self._connect() as db:
            rows = db.execute('SELECT body FROM passages WHERE document_id = ? ORDER BY rowid', (key,))
            first = rows.fetchone()
            if first:
                return first[0] + ''.join(body[OVERLAP:] for body, in rows)
        return None

    def search(self, query: str) -> list[str]:
        terms = dict.fromkeys(_terms(query[:250]))
        if not terms or not self.path.exists():
            return []
        expression = ' OR '.join(f'"{term}"' for term in terms)
        with self._connect() as db:
            return [row[0] for row in db.execute(
                'SELECT body FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?',
                (expression, MAX_PASSAGES),
            )]


async def retrieve(sources: list[str], query: str) -> list[str] | None:
    """None means no authorized binding. An empty list means no matches."""
    libraries = canvas_binding.bound_libraries(sources)
    if not libraries:
        return None

    def search() -> list[str]:
        matches = []
        for card_id in libraries:
            try:
                matches.append(KnowledgeStore(card_id).search(query))
            except (sqlite3.Error, OSError):
                log.exception('Cannot search RAG card %s', card_id)
        # Interleave by rank, with one shared context budget across cards.
        ordered = (hits[i] for i in range(MAX_PASSAGES) for hits in matches if i < len(hits))
        return list(islice(ordered, MAX_PASSAGES))

    passages = await asyncio.to_thread(search)
    if libraries != canvas_binding.bound_libraries(sources):
        return None
    return passages
