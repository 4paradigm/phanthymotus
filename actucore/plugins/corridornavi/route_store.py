"""Lightweight SQLite persistence for named multi-segment corridor routes.

Zero third-party dependencies (stdlib ``sqlite3``). Default path resides under
``/models/corridornavi/routes.db`` (mounted persistently by
``actucore/deploy/service.yml``); if that directory is not writable (e.g.
unprivileged test environments), falls back gracefully to a temporary path.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

from .policy import SegmentSpec

DEFAULT_DB_PATH = "/models/corridornavi/routes.db"
_NAME_RE = re.compile(r"^[\w\-. \u4e00-\u9fff]{1,64}$")


def validate_route_name(name: str) -> str:
    cleaned = str(name or "").strip()
    if not cleaned or not _NAME_RE.match(cleaned):
        raise ValueError(
            "路线名称不能为空，长度 1–64 字符，仅允许中英文、数字、空格与 _ . -"
        )
    return cleaned


class RouteStore:
    """Thread-safe CRUD store for validated corridor route definitions."""

    def __init__(self, db_path: str | Path | None = None):
        self._lock = threading.RLock()
        self._path = self._resolve_path(db_path or DEFAULT_DB_PATH)
        self._init_db()

    @property
    def path(self) -> str:
        return self._path

    @staticmethod
    def _resolve_path(raw: str | Path) -> str:
        target = Path(str(raw)).expanduser()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Probe writability on parent directory
            if os.access(str(target.parent), os.W_OK):
                return str(target)
        except OSError:
            pass
        fallback = Path(tempfile.gettempdir()) / "corridornavi" / "routes.db"
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return str(fallback)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS routes (
                    name TEXT PRIMARY KEY,
                    description TEXT NOT NULL DEFAULT '',
                    segments_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def save_route(
        self,
        name: str,
        segments: list[dict | SegmentSpec],
        description: str = "",
    ) -> dict:
        route_name = validate_route_name(name)
        if not isinstance(segments, list) or not segments:
            raise ValueError("segments 必须是非空分段列表")
        normalized = []
        for idx, item in enumerate(segments):
            try:
                spec = item if isinstance(item, SegmentSpec) else SegmentSpec.from_dict(item)
                spec.validate()
            except (TypeError, ValueError) as err:
                raise ValueError(f"第 {idx + 1} 段配置无效：{err}") from err
            normalized.append(spec.to_dict())

        desc = str(description or "").strip()[:200]
        now = time.time()
        payload = json.dumps(normalized, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO routes (name, description, segments_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    description = excluded.description,
                    segments_json = excluded.segments_json,
                    updated_at = excluded.updated_at
                """,
                (route_name, desc, payload, now),
            )
            conn.commit()
        return {
            "name": route_name,
            "description": desc,
            "segment_count": len(normalized),
            "segments": normalized,
            "updated_at": round(now, 2),
        }

    def get_route(self, name: str) -> dict | None:
        cleaned = str(name or "").strip()
        if not cleaned:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT name, description, segments_json, updated_at FROM routes WHERE name = ?",
                (cleaned,),
            ).fetchone()
        if row is None:
            return None
        raw_segs = json.loads(row["segments_json"])
        specs = [SegmentSpec.from_dict(s) for s in raw_segs]
        return {
            "name": row["name"],
            "description": row["description"],
            "segments": specs,
            "segments_dict": [s.to_dict() for s in specs],
            "updated_at": round(float(row["updated_at"]), 2),
        }

    def list_routes(self) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT name, description, segments_json, updated_at "
                "FROM routes ORDER BY updated_at DESC, name ASC"
            ).fetchall()
        out = []
        for row in rows:
            segs = json.loads(row["segments_json"])
            total_m = sum(
                float(s.get("distance_m", 0.0))
                for s in segs
                if s.get("action", "follow_corridor") == "follow_corridor"
            )
            out.append(
                {
                    "name": row["name"],
                    "description": row["description"],
                    "segment_count": len(segs),
                    "total_distance_m": round(total_m, 2),
                    "segments": segs,
                    "updated_at": round(float(row["updated_at"]), 2),
                }
            )
        return out

    def delete_route(self, name: str) -> bool:
        cleaned = str(name or "").strip()
        if not cleaned:
            return False
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM routes WHERE name = ?", (cleaned,))
            conn.commit()
            return cur.rowcount > 0
