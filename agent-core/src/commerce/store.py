"""Dedicated SQLite WAL ledger for orders, unified pricing, providers, and refunds.

All operations in this module are synchronous sqlite3 calls intended to be invoked
via `asyncio.to_thread` from async FastAPI handlers / background loops (see core.md).
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import pathlib
import sqlite3
import threading
import time
import weakref
from typing import Any


# Automated in-flight states polled by OrderReconciler.tick() — deliberately excludes
# MANUAL_REVIEW / REFUND_MANUAL so accumulated manual tickets can never starve live orders.
RECONCILABLE_STATUSES = frozenset({
    'CREATING',
    'AWAITING_PAYMENT',
    'PENDING_CHANGE_CONFIRM',
    'CLOSING',
    'LATE_PAID',
    'PAID_QUEUED',
    'DISPATCHING',
    'FULFILLING',
    'NEEDS_RECONCILIATION',
    'REFUNDING',
    'PARTIAL_REFUNDING',
})

# All non-terminal orders visible to operators (and blocking delete_provider).
NON_TERMINAL_STATUSES = RECONCILABLE_STATUSES | frozenset({
    'MANUAL_REVIEW',
    'REFUND_MANUAL',
})


def _default_db_path() -> pathlib.Path:
    env_path = os.environ.get('COMMERCE_DB_PATH', '').strip()
    if env_path:
        return pathlib.Path(env_path)
    prod = pathlib.Path('/opt/phanthy-motus/data/commerce/orders.db')
    if prod.parent.exists() or os.access('/opt/phanthy-motus/data', os.W_OK):
        return prod
    return pathlib.Path('./resource/commerce/orders.db').resolve()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS payment_providers (
    id                    TEXT PRIMARY KEY,
    provider_type         TEXT NOT NULL,
    display_name          TEXT NOT NULL,
    merchant_display_name TEXT NOT NULL,
    config_json           TEXT NOT NULL DEFAULT '{}',
    risk_limits_json      TEXT NOT NULL DEFAULT '{}',
    enabled               INTEGER NOT NULL DEFAULT 1,
    is_default            INTEGER NOT NULL DEFAULT 0,
    last_health_ok        INTEGER,
    last_health_message   TEXT NOT NULL DEFAULT '',
    last_health_at        REAL,
    created_at            REAL NOT NULL,
    updated_at            REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id                 TEXT PRIMARY KEY,
    version            INTEGER NOT NULL DEFAULT 1,
    status             TEXT NOT NULL,
    cashier_card_id    TEXT NOT NULL,
    provider_id        TEXT NOT NULL,
    mcp_id             TEXT NOT NULL,
    tool_name          TEXT NOT NULL,
    target_action      TEXT NOT NULL,
    currency           TEXT NOT NULL DEFAULT 'CNY',
    total_fen          INTEGER NOT NULL CHECK (total_fen > 0),
    paid_fen           INTEGER NOT NULL DEFAULT 0 CHECK (paid_fen >= 0),
    refunded_fen       INTEGER NOT NULL DEFAULT 0 CHECK (refunded_fen >= 0 AND refunded_fen <= paid_fen),
    quote_hash         TEXT NOT NULL,
    machine_ref        TEXT NOT NULL DEFAULT '',
    canonical_request  TEXT NOT NULL,
    display_code       TEXT NOT NULL DEFAULT '',
    origin_channel     TEXT NOT NULL DEFAULT 'voice',
    external_order_id  TEXT,
    vendor_order_id    TEXT,
    auto_fulfills_on_pay INTEGER NOT NULL DEFAULT 0,
    parent_order_id    TEXT,
    active_attempt_id  TEXT,
    grant_jti          TEXT,
    fulfill_nonce      TEXT,
    acp_action_id        TEXT,
    driver_accepted_at   REAL,
    reconcile_attempts   INTEGER NOT NULL DEFAULT 0,
    dispatch_busy_attempts INTEGER NOT NULL DEFAULT 0,
    expires_at           REAL NOT NULL,
    created_at         REAL NOT NULL,
    updated_at         REAL NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_external_unique
    ON orders(provider_id, external_order_id) WHERE external_order_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_orders_acp_action ON orders(acp_action_id);

CREATE TABLE IF NOT EXISTS order_items (
    id                 TEXT PRIMARY KEY,
    order_id           TEXT NOT NULL REFERENCES orders(id),
    item_key           TEXT NOT NULL,
    sku_id             TEXT NOT NULL,
    name               TEXT NOT NULL,
    qty                INTEGER NOT NULL CHECK (qty >= 1),
    list_price_fen     INTEGER NOT NULL CHECK (list_price_fen >= 0),
    unit_price_fen     INTEGER NOT NULL CHECK (unit_price_fen >= 0),
    subtotal_fen       INTEGER NOT NULL CHECK (subtotal_fen = unit_price_fen * qty),
    allocated_paid_fen INTEGER NOT NULL CHECK (allocated_paid_fen >= 0),
    fulfill_status     TEXT NOT NULL DEFAULT 'PENDING',
    vendor_ref         TEXT,
    refund_status      TEXT NOT NULL DEFAULT 'NONE',
    spec_json          TEXT NOT NULL DEFAULT '{}',
    UNIQUE(order_id, item_key)
);

CREATE TABLE IF NOT EXISTS pricebook (
    mcp_id             TEXT NOT NULL,
    tool_name          TEXT NOT NULL,
    sku_id             TEXT NOT NULL,
    display_name       TEXT NOT NULL,
    currency           TEXT NOT NULL DEFAULT 'CNY',
    unit_price_fen     INTEGER CHECK (unit_price_fen > 0),
    ref_price_fen      INTEGER,
    available          INTEGER NOT NULL DEFAULT 1,
    enabled            INTEGER NOT NULL DEFAULT 1,
    updated_by         TEXT NOT NULL DEFAULT 'operator',
    updated_at         REAL NOT NULL,
    PRIMARY KEY (mcp_id, tool_name, sku_id)
);

CREATE TABLE IF NOT EXISTS price_policies (
    mcp_id              TEXT NOT NULL,
    tool_name           TEXT NOT NULL,
    payment_mode        TEXT NOT NULL DEFAULT 'required',
    min_unit_price_fen  INTEGER NOT NULL DEFAULT 100,
    max_unit_price_fen  INTEGER NOT NULL DEFAULT 50000,
    max_order_total_fen INTEGER NOT NULL DEFAULT 100000,
    updated_at          REAL NOT NULL,
    PRIMARY KEY (mcp_id, tool_name)
);

CREATE TABLE IF NOT EXISTS price_audit_log (
    seq                INTEGER PRIMARY KEY AUTOINCREMENT,
    mcp_id             TEXT NOT NULL,
    tool_name          TEXT NOT NULL,
    sku_id             TEXT NOT NULL,
    old_price_fen      INTEGER,
    new_price_fen      INTEGER,
    actor              TEXT NOT NULL,
    reason             TEXT NOT NULL DEFAULT '',
    ts                 REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS sku_mappings (
    provider_id        TEXT NOT NULL,
    external_sku       TEXT NOT NULL,
    mcp_id             TEXT NOT NULL,
    tool_name          TEXT NOT NULL,
    sku_id             TEXT NOT NULL,
    display_name       TEXT NOT NULL DEFAULT '',
    updated_at         REAL NOT NULL,
    PRIMARY KEY (provider_id, external_sku)
);

CREATE TABLE IF NOT EXISTS payment_attempts (
    id                 TEXT PRIMARY KEY,
    order_id           TEXT NOT NULL REFERENCES orders(id),
    out_trade_no       TEXT NOT NULL UNIQUE,
    provider_id        TEXT NOT NULL,
    amount_fen         INTEGER NOT NULL CHECK (amount_fen > 0),
    qr_code_url        TEXT NOT NULL,
    qr_render_mode     TEXT NOT NULL DEFAULT 'encode_qr',
    provider_order_id  TEXT,
    provider_txn_id    TEXT,
    status             TEXT NOT NULL,
    expires_at         REAL NOT NULL,
    paid_at            REAL,
    created_at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_order ON payment_attempts(order_id);

CREATE TABLE IF NOT EXISTS pending_changes (
    confirm_token      TEXT PRIMARY KEY,
    order_id           TEXT NOT NULL REFERENCES orders(id),
    change_type        TEXT NOT NULL,
    proposal_turn_id   TEXT NOT NULL,
    summary_text       TEXT NOT NULL,
    proposed_params    TEXT,
    quoted_preview     TEXT,
    status             TEXT NOT NULL,
    expires_at         REAL NOT NULL,
    created_at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pending_changes_order ON pending_changes(order_id);

CREATE TABLE IF NOT EXISTS refunds (
    out_refund_no      TEXT PRIMARY KEY,
    order_id           TEXT NOT NULL REFERENCES orders(id),
    out_trade_no       TEXT NOT NULL,
    provider_id        TEXT NOT NULL,
    trigger_source     TEXT NOT NULL,
    reason_code        TEXT NOT NULL,
    reason_detail      TEXT NOT NULL,
    item_keys_json     TEXT NOT NULL,
    refund_fen         INTEGER NOT NULL CHECK (refund_fen > 0),
    status             TEXT NOT NULL,
    provider_refund_id TEXT,
    operator_note      TEXT,
    created_at         REAL NOT NULL,
    updated_at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_refunds_provider_ts ON refunds(provider_id, created_at);
CREATE INDEX IF NOT EXISTS idx_refunds_order ON refunds(order_id);

CREATE TABLE IF NOT EXISTS order_audit_log (
    seq                INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id           TEXT NOT NULL,
    event_type         TEXT NOT NULL,
    from_status        TEXT,
    to_status          TEXT,
    actor              TEXT NOT NULL,
    detail_json        TEXT NOT NULL,
    ts                 REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_order ON order_audit_log(order_id);

CREATE TABLE IF NOT EXISTS circuit_breaker_state (
    mcp_id             TEXT NOT NULL,
    tool_name          TEXT NOT NULL,
    paused             INTEGER NOT NULL DEFAULT 0,
    reason             TEXT NOT NULL DEFAULT '',
    provider_id        TEXT NOT NULL DEFAULT '',
    tripped_at         REAL,
    updated_at         REAL NOT NULL,
    PRIMARY KEY (mcp_id, tool_name)
);

CREATE TABLE IF NOT EXISTS commerce_sequences (
    name               TEXT PRIMARY KEY,
    val                INTEGER NOT NULL DEFAULT 0
);
"""


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class _ReentrantOrderLock:
    """Task-reentrant async lock shared across OrderEngine and RefundEngine per order_id.

    Concurrent tasks targeting the same order serialize strictly, while nested
    OrderEngine -> RefundEngine calls inside the same asyncio task re-enter without deadlocking.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task[Any] | None = None
        self._depth: int = 0

    def locked(self) -> bool:
        return self._depth > 0 or self._lock.locked()

    async def __aenter__(self) -> '_ReentrantOrderLock':
        cur = asyncio.current_task()
        if cur is not None and self._owner is cur:
            self._depth += 1
            return self
        await self._lock.acquire()
        self._owner = cur
        self._depth = 1
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        cur = asyncio.current_task()
        if cur is not None and self._owner is not cur:
            raise RuntimeError('_ReentrantOrderLock.__aexit__ called by non-owner task')
        self._depth -= 1
        if self._depth <= 0:
            self._depth = 0
            self._owner = None
            self._lock.release()


class CommerceStore:
    """Thread-safe SQLite WAL store for the commerce subsystem."""

    def __init__(self, db_path: pathlib.Path | str | None = None):
        self._db_path = pathlib.Path(db_path) if db_path else None
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._policy_cache: dict[tuple[str, str], dict[str, Any]] = {}
        # WeakValueDictionary guarantees an order lock is NEVER evicted while any task still
        # holds a reference (even before entering __aenter__), preventing silent lock duplication,
        # while automatically freeing memory once no task references that order_id.
        self._order_locks: weakref.WeakValueDictionary[str, _ReentrantOrderLock] = weakref.WeakValueDictionary()

    def order_lock(self, order_id: str) -> _ReentrantOrderLock:
        """Return the shared task-reentrant async lock for `order_id`."""
        lock = self._order_locks.get(order_id)
        if lock is None:
            lock = _ReentrantOrderLock()
            self._order_locks[order_id] = lock
        return lock

    @property
    def db_path(self) -> pathlib.Path:
        return self._db_path or _default_db_path()

    def _connect(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is not None:
                return self._conn
            path = self.db_path
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), timeout=5.0, check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA journal_mode=WAL;')
            conn.execute('PRAGMA synchronous=FULL;')
            conn.execute('PRAGMA foreign_keys=ON;')
            conn.execute('PRAGMA busy_timeout=5000;')
            conn.executescript(_SCHEMA_SQL)
            # Idempotent migrations for existing orders.db files.
            cols = {r['name'] for r in conn.execute('PRAGMA table_info(orders)').fetchall()}
            if 'dispatch_busy_attempts' not in cols:
                conn.execute('ALTER TABLE orders ADD COLUMN dispatch_busy_attempts INTEGER NOT NULL DEFAULT 0')
            if 'driver_accepted_at' not in cols:
                conn.execute('ALTER TABLE orders ADD COLUMN driver_accepted_at REAL')
            if 'vendor_order_id' not in cols:
                conn.execute('ALTER TABLE orders ADD COLUMN vendor_order_id TEXT')
            if 'auto_fulfills_on_pay' not in cols:
                conn.execute('ALTER TABLE orders ADD COLUMN auto_fulfills_on_pay INTEGER NOT NULL DEFAULT 0')
            att_cols = {r['name'] for r in conn.execute('PRAGMA table_info(payment_attempts)').fetchall()}
            if 'qr_render_mode' not in att_cols:
                conn.execute("ALTER TABLE payment_attempts ADD COLUMN qr_render_mode TEXT NOT NULL DEFAULT 'encode_qr'")
            self._conn = conn
            return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def next_display_code(self) -> str:
        """Atomically allocate a monotonic pickup code (never relies on COUNT(*))."""
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                conn.execute(
                    "INSERT INTO commerce_sequences (name, val) VALUES ('display_code', 1) "
                    "ON CONFLICT(name) DO UPDATE SET val = val + 1"
                )
                row = conn.execute(
                    "SELECT val FROM commerce_sequences WHERE name = 'display_code'"
                ).fetchone()
                seq = int(row['val']) if row else 1
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            letter = chr(ord('A') + ((seq - 1) // 999) % 26)
            num = ((seq - 1) % 999) + 1
            return f'{letter}{num:03d}'

    # ── Providers ─────────────────────────────────────────────────────────────

    def _parse_provider(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d['config'] = json.loads(d.pop('config_json') or '{}')
        d['risk_limits'] = json.loads(d.pop('risk_limits_json') or '{}')
        d['enabled'] = bool(d['enabled'])
        d['is_default'] = bool(d['is_default'])
        if d['last_health_ok'] is not None:
            d['last_health_ok'] = bool(d['last_health_ok'])
        return d

    def list_providers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connect().execute(
                'SELECT * FROM payment_providers ORDER BY is_default DESC, created_at ASC'
            ).fetchall()
            return [self._parse_provider(r) for r in rows if r is not None]

    def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM payment_providers WHERE id = ?', (provider_id,)
            ).fetchone()
            return self._parse_provider(row)

    def insert_provider(
        self,
        *,
        provider_id: str,
        provider_type: str,
        display_name: str,
        merchant_display_name: str,
        config: dict[str, Any],
        risk_limits: dict[str, Any],
        enabled: bool,
        is_default: bool,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                if is_default:
                    conn.execute('UPDATE payment_providers SET is_default = 0')
                else:
                    cnt = conn.execute('SELECT COUNT(*) FROM payment_providers').fetchone()[0]
                    if cnt == 0:
                        is_default = True
                conn.execute(
                    """
                    INSERT INTO payment_providers (
                        id, provider_type, display_name, merchant_display_name,
                        config_json, risk_limits_json, enabled, is_default,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        provider_id, provider_type, display_name, merchant_display_name,
                        json.dumps(config, ensure_ascii=False),
                        json.dumps(risk_limits, ensure_ascii=False),
                        1 if enabled else 0,
                        1 if is_default else 0,
                        now, now,
                    ),
                )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return self.get_provider(provider_id)  # type: ignore[return-value]

    def update_provider(
        self,
        provider_id: str,
        *,
        display_name: str | None = None,
        merchant_display_name: str | None = None,
        config: dict[str, Any] | None = None,
        risk_limits: dict[str, Any] | None = None,
        enabled: bool | None = None,
        is_default: bool | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                if is_default:
                    conn.execute('UPDATE payment_providers SET is_default = 0')
                sets = ['updated_at = ?']
                vals: list[Any] = [now]
                if display_name is not None:
                    sets.append('display_name = ?')
                    vals.append(display_name)
                if merchant_display_name is not None:
                    sets.append('merchant_display_name = ?')
                    vals.append(merchant_display_name)
                if config is not None:
                    sets.append('config_json = ?')
                    vals.append(json.dumps(config, ensure_ascii=False))
                if risk_limits is not None:
                    sets.append('risk_limits_json = ?')
                    vals.append(json.dumps(risk_limits, ensure_ascii=False))
                if enabled is not None:
                    sets.append('enabled = ?')
                    vals.append(1 if enabled else 0)
                if is_default is not None:
                    sets.append('is_default = ?')
                    vals.append(1 if is_default else 0)
                vals.append(provider_id)
                conn.execute(f'UPDATE payment_providers SET {", ".join(sets)} WHERE id = ?', vals)
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return self.get_provider(provider_id)  # type: ignore[return-value]

    def record_provider_health(self, provider_id: str, ok: bool, message: str, ts: float) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                'UPDATE payment_providers SET last_health_ok = ?, last_health_message = ?, last_health_at = ? WHERE id = ?',
                (1 if ok else 0, message[:500], ts, provider_id),
            )

    def delete_provider(self, provider_id: str) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute('DELETE FROM payment_providers WHERE id = ?', (provider_id,))

    def count_non_terminal_orders_for_provider(self, provider_id: str) -> int:
        placeholders = ','.join('?' for _ in NON_TERMINAL_STATUSES)
        with self._lock:
            row = self._connect().execute(
                f'SELECT COUNT(*) FROM orders WHERE provider_id = ? AND status IN ({placeholders})',
                (provider_id, *NON_TERMINAL_STATUSES),
            ).fetchone()
            return int(row[0]) if row else 0

    # ── Pricebook & Policies ──────────────────────────────────────────────────

    def upsert_catalog_sku(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        sku_id: str,
        display_name: str,
        currency: str = 'CNY',
        ref_price_fen: int | None = None,
        available: bool = True,
    ) -> dict[str, Any]:
        """Insert new SKU with unit_price_fen=NULL, or refresh metadata without touching operator price."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                INSERT INTO pricebook (
                    mcp_id, tool_name, sku_id, display_name, currency,
                    unit_price_fen, ref_price_fen, available, enabled, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, 1, 'catalog_sync', ?)
                ON CONFLICT(mcp_id, tool_name, sku_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    currency = excluded.currency,
                    ref_price_fen = excluded.ref_price_fen,
                    available = excluded.available
                """,
                (mcp_id, tool_name, sku_id, display_name, currency, ref_price_fen, 1 if available else 0, now),
            )
            return self.get_price_entry(mcp_id, tool_name, sku_id)  # type: ignore[return-value]

    def get_price_entry(self, mcp_id: str, tool_name: str, sku_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM pricebook WHERE mcp_id = ? AND tool_name = ? AND sku_id = ?',
                (mcp_id, tool_name, str(sku_id)),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d['available'] = bool(d['available'])
            d['enabled'] = bool(d['enabled'])
            return d

    def list_prices(self, mcp_id: str | None = None, tool_name: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            q = 'SELECT * FROM pricebook'
            clauses = []
            args: list[Any] = []
            if mcp_id:
                clauses.append('mcp_id = ?')
                args.append(mcp_id)
            if tool_name:
                clauses.append('tool_name = ?')
                args.append(tool_name)
            if clauses:
                q += ' WHERE ' + ' AND '.join(clauses)
            q += ' ORDER BY mcp_id, tool_name, sku_id'
            rows = self._connect().execute(q, args).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d['available'] = bool(d['available'])
                d['enabled'] = bool(d['enabled'])
                out.append(d)
            return out

    def set_sku_price(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        sku_id: str,
        unit_price_fen: int,
        display_name: str | None = None,
        currency: str = 'CNY',
        enabled: bool | None = None,
        actor: str = 'operator',
        reason: str = '',
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                existing = self.get_price_entry(mcp_id, tool_name, sku_id)
                old_fen = existing['unit_price_fen'] if existing else None
                name = display_name if display_name is not None else (existing['display_name'] if existing else str(sku_id))
                en = (existing['enabled'] if existing else True) if enabled is None else bool(enabled)
                ref_fen = existing['ref_price_fen'] if existing else None
                avail = existing['available'] if existing else True
                conn.execute(
                    """
                    INSERT INTO pricebook (
                        mcp_id, tool_name, sku_id, display_name, currency,
                        unit_price_fen, ref_price_fen, available, enabled, updated_by, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(mcp_id, tool_name, sku_id) DO UPDATE SET
                        display_name = excluded.display_name,
                        currency = excluded.currency,
                        unit_price_fen = excluded.unit_price_fen,
                        enabled = excluded.enabled,
                        updated_by = excluded.updated_by,
                        updated_at = excluded.updated_at
                    """,
                    (
                        mcp_id, tool_name, str(sku_id), name, currency,
                        int(unit_price_fen), ref_fen, 1 if avail else 0, 1 if en else 0, actor, now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO price_audit_log (
                        mcp_id, tool_name, sku_id, old_price_fen, new_price_fen, actor, reason, ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (mcp_id, tool_name, str(sku_id), old_fen, int(unit_price_fen), actor, reason, now),
                )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return self.get_price_entry(mcp_id, tool_name, sku_id)  # type: ignore[return-value]

    def list_price_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connect().execute(
                'SELECT * FROM price_audit_log ORDER BY seq DESC LIMIT ?', (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def default_price_policy(mcp_id: str, tool_name: str) -> dict[str, Any]:
        return {
            'mcp_id': mcp_id,
            'tool_name': tool_name,
            'payment_mode': 'required',
            'min_unit_price_fen': 100,
            'max_unit_price_fen': 50000,
            'max_order_total_fen': 100000,
            'updated_at': 0.0,
        }

    def warm_policy_cache(self) -> None:
        """Preload/refresh all persisted price policies into memory (call off event loop)."""
        with self._lock:
            rows = self._connect().execute('SELECT * FROM price_policies').fetchall()
            self._policy_cache = {(r['mcp_id'], r['tool_name']): dict(r) for r in rows}

    def get_price_policy_cached(self, mcp_id: str, tool_name: str) -> dict[str, Any]:
        """Zero-SQLite in-memory lookup safe for synchronous prompt/schema presentation on event loop.

        Note: `OrderReconciler.tick()` refreshes this cache every 10s, so toggling a device's
        `payment_mode` to `disabled` can take up to 10s to appear in prompt presentation
        (while runtime call gates always read SQLite directly).
        """
        cached = self._policy_cache.get((mcp_id, tool_name))
        if cached is not None:
            return dict(cached)
        return self.default_price_policy(mcp_id, tool_name)

    def get_price_policy(self, mcp_id: str, tool_name: str) -> dict[str, Any]:
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM price_policies WHERE mcp_id = ? AND tool_name = ?',
                (mcp_id, tool_name),
            ).fetchone()
            if row is not None:
                d = dict(row)
                self._policy_cache[(mcp_id, tool_name)] = dict(d)
                return d
            return self.default_price_policy(mcp_id, tool_name)

    def list_price_policies(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connect().execute(
                'SELECT * FROM price_policies ORDER BY mcp_id, tool_name'
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_price_policy(
        self,
        *,
        mcp_id: str,
        tool_name: str,
        payment_mode: str,
        min_unit_price_fen: int,
        max_unit_price_fen: int,
        max_order_total_fen: int,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                INSERT INTO price_policies (
                    mcp_id, tool_name, payment_mode, min_unit_price_fen,
                    max_unit_price_fen, max_order_total_fen, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mcp_id, tool_name) DO UPDATE SET
                    payment_mode = excluded.payment_mode,
                    min_unit_price_fen = excluded.min_unit_price_fen,
                    max_unit_price_fen = excluded.max_unit_price_fen,
                    max_order_total_fen = excluded.max_order_total_fen,
                    updated_at = excluded.updated_at
                """,
                (mcp_id, tool_name, payment_mode, int(min_unit_price_fen),
                 int(max_unit_price_fen), int(max_order_total_fen), now),
            )
            policy = self.get_price_policy(mcp_id, tool_name)
            self._policy_cache[(mcp_id, tool_name)] = dict(policy)
            return policy

    # ── SKU Mappings (External OMS) ───────────────────────────────────────────

    def list_sku_mappings(self, provider_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connect().execute(
                'SELECT * FROM sku_mappings WHERE provider_id = ? ORDER BY external_sku',
                (provider_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_sku_mapping(
        self, *, provider_id: str, external_sku: str, mcp_id: str, tool_name: str, sku_id: str, display_name: str = ''
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            self._connect().execute(
                """
                INSERT INTO sku_mappings (provider_id, external_sku, mcp_id, tool_name, sku_id, display_name, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider_id, external_sku) DO UPDATE SET
                    mcp_id = excluded.mcp_id,
                    tool_name = excluded.tool_name,
                    sku_id = excluded.sku_id,
                    display_name = excluded.display_name,
                    updated_at = excluded.updated_at
                """,
                (provider_id, str(external_sku), mcp_id, tool_name, str(sku_id), display_name, now),
            )
            row = self._connect().execute(
                'SELECT * FROM sku_mappings WHERE provider_id = ? AND external_sku = ?',
                (provider_id, str(external_sku)),
            ).fetchone()
            return dict(row)

    def get_sku_mapping(self, provider_id: str, external_sku: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM sku_mappings WHERE provider_id = ? AND external_sku = ?',
                (provider_id, str(external_sku)),
            ).fetchone()
            return _row_to_dict(row)

    # ── Orders, Attempts, Pending Changes, Refunds ───────────────────────────

    def _hydrate_order(self, conn: sqlite3.Connection, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d['auto_fulfills_on_pay'] = bool(d.get('auto_fulfills_on_pay'))
        d['canonical_request'] = json.loads(d['canonical_request'])
        items = conn.execute(
            'SELECT * FROM order_items WHERE order_id = ? ORDER BY item_key', (d['id'],)
        ).fetchall()
        d['items'] = [{**dict(it), 'spec': json.loads(it['spec_json'] or '{}')} for it in items]
        attempts = conn.execute(
            'SELECT * FROM payment_attempts WHERE order_id = ? ORDER BY created_at DESC', (d['id'],)
        ).fetchall()
        d['attempts'] = [dict(a) for a in attempts]
        d['active_attempt'] = next(
            (a for a in d['attempts'] if a['id'] == d.get('active_attempt_id')),
            d['attempts'][0] if d['attempts'] else None,
        )
        pending = conn.execute(
            "SELECT * FROM pending_changes WHERE order_id = ? AND status = 'PENDING' ORDER BY created_at DESC LIMIT 1",
            (d['id'],),
        ).fetchone()
        if pending is not None:
            pc = dict(pending)
            pc['proposed_params'] = json.loads(pc['proposed_params']) if pc.get('proposed_params') else None
            pc['quoted_preview'] = json.loads(pc['quoted_preview']) if pc.get('quoted_preview') else None
            d['pending_change'] = pc
        else:
            d['pending_change'] = None
        refunds = conn.execute(
            'SELECT * FROM refunds WHERE order_id = ? ORDER BY created_at DESC', (d['id'],)
        ).fetchall()
        d['refunds'] = [{**dict(rf), 'item_keys': json.loads(rf['item_keys_json'] or '[]')} for rf in refunds]
        return d

    def create_order_with_attempt(
        self,
        *,
        order: dict[str, Any],
        items: list[dict[str, Any]],
        attempt: dict[str, Any] | None = None,
        actor: str = 'system',
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                conn.execute(
                    """
                    INSERT INTO orders (
                        id, version, status, cashier_card_id, provider_id,
                        mcp_id, tool_name, target_action, currency,
                        total_fen, paid_fen, refunded_fen, quote_hash, machine_ref,
                        canonical_request, display_code, origin_channel,
                        external_order_id, vendor_order_id, auto_fulfills_on_pay,
                        parent_order_id, active_attempt_id,
                        expires_at, created_at, updated_at
                    ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order['id'], order['status'], order['cashier_card_id'], order['provider_id'],
                        order['mcp_id'], order['tool_name'], order['target_action'], order['currency'],
                        int(order['total_fen']), int(order.get('paid_fen', 0)),
                        order['quote_hash'], order.get('machine_ref', ''),
                        json.dumps(order['canonical_request'], ensure_ascii=False),
                        order.get('display_code', ''), order.get('origin_channel', 'voice'),
                        order.get('external_order_id'), order.get('vendor_order_id'),
                        1 if order.get('auto_fulfills_on_pay') else 0,
                        order.get('parent_order_id'),
                        attempt['id'] if attempt else None,
                        float(order['expires_at']), now, now,
                    ),
                )
                for it in items:
                    conn.execute(
                        """
                        INSERT INTO order_items (
                            id, order_id, item_key, sku_id, name, qty,
                            list_price_fen, unit_price_fen, subtotal_fen, allocated_paid_fen,
                            fulfill_status, vendor_ref, refund_status, spec_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, 'NONE', ?)
                        """,
                        (
                            it['id'], order['id'], it['item_key'], str(it['sku_id']), it['name'], int(it['qty']),
                            int(it['list_price_fen']), int(it['unit_price_fen']),
                            int(it['subtotal_fen']), int(it['allocated_paid_fen']),
                            it.get('vendor_ref'),
                            json.dumps(it.get('spec') or {}, ensure_ascii=False),
                        ),
                    )
                if attempt:
                    conn.execute(
                        """
                        INSERT INTO payment_attempts (
                            id, order_id, out_trade_no, provider_id, amount_fen,
                            qr_code_url, qr_render_mode, provider_order_id, provider_txn_id,
                            status, expires_at, paid_at, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            attempt['id'], order['id'], attempt['out_trade_no'], attempt['provider_id'],
                            int(attempt['amount_fen']), attempt['qr_code_url'],
                            str(attempt.get('qr_render_mode') or 'encode_qr'),
                            attempt.get('provider_order_id', ''), attempt.get('provider_txn_id', ''),
                            attempt['status'], float(attempt['expires_at']), attempt.get('paid_at'), now,
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO order_audit_log (order_id, event_type, from_status, to_status, actor, detail_json, ts)
                    VALUES (?, 'ORDER_CREATED', NULL, ?, ?, ?, ?)
                    """,
                    (order['id'], order['status'], actor,
                     json.dumps({'total_fen': order['total_fen'], 'tool': order['tool_name']}, ensure_ascii=False),
                     now),
                )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return self.get_order(order['id'])  # type: ignore[return-value]

    def finalize_creating_order(
        self,
        *,
        order_id: str,
        expected_version: int,
        attempt_id: str,
        total_fen: int,
        quote_hash: str,
        expires_at: float,
        qr_code_url: str,
        qr_render_mode: str = 'encode_qr',
        provider_order_id: str = '',
        vendor_order_id: str | None = None,
        auto_fulfills_on_pay: bool = False,
        item_updates: list[dict[str, Any]] | None = None,
        actor: str = 'system',
    ) -> dict[str, Any] | None:
        """Atomically promote a write-ahead CREATING order to AWAITING_PAYMENT once gateway QR is ready."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                cur = conn.execute(
                    """
                    UPDATE orders
                    SET status = 'AWAITING_PAYMENT',
                        version = version + 1,
                        total_fen = ?,
                        quote_hash = ?,
                        vendor_order_id = ?,
                        auto_fulfills_on_pay = ?,
                        expires_at = ?,
                        updated_at = ?
                    WHERE id = ? AND version = ? AND status = 'CREATING'
                    """,
                    (
                        int(total_fen),
                        quote_hash,
                        vendor_order_id,
                        1 if auto_fulfills_on_pay else 0,
                        float(expires_at),
                        now,
                        order_id,
                        int(expected_version),
                    ),
                )
                if cur.rowcount != 1:
                    conn.execute('ROLLBACK')
                    return None
                conn.execute(
                    """
                    UPDATE payment_attempts
                    SET amount_fen = ?,
                        qr_code_url = ?,
                        qr_render_mode = ?,
                        provider_order_id = ?,
                        expires_at = ?
                    WHERE id = ? AND order_id = ?
                    """,
                    (
                        int(total_fen),
                        qr_code_url,
                        str(qr_render_mode or 'encode_qr'),
                        provider_order_id or '',
                        float(expires_at),
                        attempt_id,
                        order_id,
                    ),
                )
                for it in (item_updates or []):
                    conn.execute(
                        """
                        UPDATE order_items
                        SET allocated_paid_fen = ?, vendor_ref = COALESCE(?, vendor_ref)
                        WHERE order_id = ? AND item_key = ?
                        """,
                        (
                            int(it['allocated_paid_fen']),
                            it.get('vendor_ref'),
                            order_id,
                            it['item_key'],
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO order_audit_log (order_id, event_type, from_status, to_status, actor, detail_json, ts)
                    VALUES (?, 'ORDER_QR_READY', 'CREATING', 'AWAITING_PAYMENT', ?, ?, ?)
                    """,
                    (
                        order_id,
                        actor,
                        json.dumps({'total_fen': int(total_fen), 'provider_order_id': provider_order_id or ''}, ensure_ascii=False),
                        now,
                    ),
                )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return self.get_order(order_id)

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            row = conn.execute('SELECT * FROM orders WHERE id = ?', (order_id,)).fetchone()
            return self._hydrate_order(conn, row)

    def get_order_by_out_trade_no(self, out_trade_no: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            att = conn.execute(
                'SELECT order_id FROM payment_attempts WHERE out_trade_no = ?', (out_trade_no,)
            ).fetchone()
            if att is None:
                return None
            row = conn.execute('SELECT * FROM orders WHERE id = ?', (att['order_id'],)).fetchone()
            return self._hydrate_order(conn, row)

    def attempt_belongs_to_order(self, order_id: str, out_trade_no: str) -> bool:
        """Verify that `out_trade_no` is an actual payment attempt recorded under `order_id`."""
        with self._lock:
            row = self._connect().execute(
                'SELECT 1 FROM payment_attempts WHERE order_id = ? AND out_trade_no = ? LIMIT 1',
                (order_id, out_trade_no),
            ).fetchone()
            return row is not None

    def get_order_by_external_id(self, provider_id: str, external_order_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                'SELECT * FROM orders WHERE provider_id = ? AND external_order_id = ?',
                (provider_id, external_order_id),
            ).fetchone()
            return self._hydrate_order(conn, row)

    def get_order_by_acp_action_id(self, action_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            row = conn.execute('SELECT * FROM orders WHERE acp_action_id = ?', (action_id,)).fetchone()
            return self._hydrate_order(conn, row)

    def list_orders(
        self,
        *,
        status: str | None = None,
        statuses: list[str] | None = None,
        mcp_id: str | None = None,
        tool_name: str | None = None,
        cashier_card_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            q = 'SELECT * FROM orders'
            clauses = []
            args: list[Any] = []
            if status:
                clauses.append('status = ?')
                args.append(status)
            if statuses:
                placeholders = ','.join('?' for _ in statuses)
                clauses.append(f'status IN ({placeholders})')
                args.extend(statuses)
            if mcp_id:
                clauses.append('mcp_id = ?')
                args.append(mcp_id)
            if tool_name:
                clauses.append('tool_name = ?')
                args.append(tool_name)
            if cashier_card_id:
                clauses.append('cashier_card_id = ?')
                args.append(cashier_card_id)
            if clauses:
                q += ' WHERE ' + ' AND '.join(clauses)
            q += ' ORDER BY created_at DESC LIMIT ?'
            args.append(int(limit))
            rows = conn.execute(q, args).fetchall()
            return [self._hydrate_order(conn, r) for r in rows if r is not None]

    def list_active_orders(
        self, limit: int = 20, *, cashier_card_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.list_orders(
            statuses=sorted(NON_TERMINAL_STATUSES),
            cashier_card_id=cashier_card_id,
            limit=limit,
        )

    def list_recent_closed_orders_for_late_poll(
        self,
        since_ts: float,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Lightweight query of recently CANCELLED/EXPIRED attempts still open/closing/closed.

        Used by OrderReconciler in polling-only deployments (no public webhook) to catch
        payments that settled at the gateway seconds after close/expiry and auto-refund them.
        """
        now = time.time()
        with self._lock:
            rows = self._connect().execute(
                """
                SELECT o.id AS order_id, o.provider_id, a.out_trade_no, o.updated_at, a.status AS attempt_status, a.expires_at
                FROM orders o
                JOIN payment_attempts a ON a.order_id = o.id
                WHERE o.status IN ('CANCELLED', 'EXPIRED')
                  AND (
                      (a.status IN ('OPEN', 'CLOSING', 'CLOSED') AND o.updated_at >= ?)
                      OR (a.status = 'UNREVOKED' AND (o.updated_at >= ? OR a.expires_at >= ?))
                  )
                ORDER BY o.updated_at DESC
                LIMIT ?
                """,
                (float(since_ts), float(since_ts), float(now - 120.0), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_oldest_order_by_status(
        self,
        status: str,
        *,
        mcp_id: str | None = None,
        tool_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the single oldest order (FIFO by created_at ASC) matching status & device."""
        with self._lock:
            conn = self._connect()
            clauses = ['status = ?']
            args: list[Any] = [status]
            if mcp_id:
                clauses.append('mcp_id = ?')
                args.append(mcp_id)
            if tool_name:
                clauses.append('tool_name = ?')
                args.append(tool_name)
            q = f'SELECT * FROM orders WHERE {" AND ".join(clauses)} ORDER BY created_at ASC LIMIT 1'
            row = conn.execute(q, args).fetchone()
            return self._hydrate_order(conn, row) if row is not None else None

    def count_queued_paid_orders(self, mcp_id: str, tool_name: str) -> int:
        with self._lock:
            row = self._connect().execute(
                "SELECT COUNT(*) FROM orders WHERE mcp_id = ? AND tool_name = ? "
                "AND status IN ('PAID_QUEUED', 'DISPATCHING', 'FULFILLING')",
                (mcp_id, tool_name),
            ).fetchone()
            return int(row[0]) if row else 0

    def transition_order(
        self,
        order_id: str,
        *,
        expected_version: int,
        to_status: str,
        expected_from: set[str] | frozenset[str],
        updates: dict[str, Any] | None = None,
        actor: str = 'system',
        event_type: str = 'STATUS_CHANGED',
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Atomic optimistic-lock CAS state transition. Returns updated order or None on CAS conflict.

        Requires an explicit non-empty `expected_from` set AND enforces store-level terminal-state
        invariants so REFUNDED/CANCELLED/EXPIRED/FULFILLED orders can never be illegally resurrected.
        """
        if not expected_from:
            raise ValueError('transition_order requires a non-empty expected_from set')
        now = time.time()
        allowed_cols = {
            'paid_fen', 'refunded_fen', 'active_attempt_id', 'grant_jti',
            'fulfill_nonce', 'acp_action_id', 'driver_accepted_at',
            'reconcile_attempts', 'dispatch_busy_attempts', 'expires_at',
            'vendor_order_id', 'auto_fulfills_on_pay',
        }
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                cur = conn.execute('SELECT status, version FROM orders WHERE id = ?', (order_id,)).fetchone()
                if cur is None or cur['version'] != expected_version:
                    conn.execute('ROLLBACK')
                    return None
                from_status = cur['status']
                if from_status not in expected_from:
                    conn.execute('ROLLBACK')
                    return None
                # Store-level terminal-state guard (defense-in-depth independent of caller):
                if from_status == 'REFUNDED':
                    conn.execute('ROLLBACK')
                    return None
                if from_status in ('CANCELLED', 'EXPIRED') and to_status != 'LATE_PAID':
                    conn.execute('ROLLBACK')
                    return None
                if from_status == 'FULFILLED' and to_status not in (
                    'REFUNDING', 'PARTIAL_REFUNDING', 'PARTIAL_REFUNDED',
                    'REFUNDED', 'MANUAL_REVIEW', 'REFUND_MANUAL',
                ):
                    conn.execute('ROLLBACK')
                    return None

                sets = ['status = ?', 'version = version + 1', 'updated_at = ?']
                vals: list[Any] = [to_status, now]
                for k, v in (updates or {}).items():
                    if k not in allowed_cols:
                        raise ValueError(f'Disallowed update column: {k}')
                    sets.append(f'{k} = ?')
                    vals.append((1 if v else 0) if k == 'auto_fulfills_on_pay' else v)
                vals.extend([order_id, expected_version])
                res = conn.execute(
                    f'UPDATE orders SET {", ".join(sets)} WHERE id = ? AND version = ?',
                    vals,
                )
                if res.rowcount != 1:
                    conn.execute('ROLLBACK')
                    return None
                conn.execute(
                    """
                    INSERT INTO order_audit_log (order_id, event_type, from_status, to_status, actor, detail_json, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (order_id, event_type, from_status, to_status, actor,
                     json.dumps(detail or {}, ensure_ascii=False), now),
                )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return self.get_order(order_id)

    def update_attempt(
        self,
        out_trade_no: str,
        *,
        status: str | None = None,
        provider_order_id: str | None = None,
        provider_txn_id: str | None = None,
        paid_at: float | None = None,
    ) -> None:
        with self._lock:
            sets: list[str] = []
            vals: list[Any] = []
            if status is not None:
                sets.append('status = ?')
                vals.append(status)
            if provider_order_id is not None:
                sets.append('provider_order_id = ?')
                vals.append(provider_order_id)
            if provider_txn_id is not None:
                sets.append('provider_txn_id = ?')
                vals.append(provider_txn_id)
            if paid_at is not None:
                sets.append('paid_at = ?')
                vals.append(paid_at)
            if not sets:
                return
            vals.append(out_trade_no)
            self._connect().execute(
                f'UPDATE payment_attempts SET {", ".join(sets)} WHERE out_trade_no = ?',
                vals,
            )

    def create_pending_change(
        self,
        *,
        confirm_token: str,
        order_id: str,
        change_type: str,
        proposal_turn_id: str,
        summary_text: str,
        proposed_params: dict[str, Any] | None,
        quoted_preview: dict[str, Any] | None,
        expires_at: float,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute(
                "UPDATE pending_changes SET status = 'ABORTED' WHERE order_id = ? AND status = 'PENDING'",
                (order_id,),
            )
            conn.execute(
                """
                INSERT INTO pending_changes (
                    confirm_token, order_id, change_type, proposal_turn_id,
                    summary_text, proposed_params, quoted_preview, status, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    confirm_token, order_id, change_type, proposal_turn_id,
                    summary_text,
                    json.dumps(proposed_params, ensure_ascii=False) if proposed_params is not None else None,
                    json.dumps(quoted_preview, ensure_ascii=False) if quoted_preview is not None else None,
                    float(expires_at), now,
                ),
            )
            row = conn.execute(
                'SELECT * FROM pending_changes WHERE confirm_token = ?', (confirm_token,)
            ).fetchone()
            return dict(row)

    def get_pending_change(self, confirm_token: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM pending_changes WHERE confirm_token = ?', (confirm_token,)
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d['proposed_params'] = json.loads(d['proposed_params']) if d.get('proposed_params') else None
            d['quoted_preview'] = json.loads(d['quoted_preview']) if d.get('quoted_preview') else None
            return d

    def update_pending_change_status(self, confirm_token: str, status: str) -> None:
        with self._lock:
            self._connect().execute(
                'UPDATE pending_changes SET status = ? WHERE confirm_token = ?',
                (status, confirm_token),
            )

    def abort_all_pending_changes(self, order_id: str) -> None:
        with self._lock:
            self._connect().execute(
                "UPDATE pending_changes SET status = 'ABORTED' WHERE order_id = ? AND status = 'PENDING'",
                (order_id,),
            )

    def update_item_outcomes(self, order_id: str, outcomes: list[dict[str, Any]]) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                for out in outcomes:
                    item_key = str(out.get('item_key') or '')
                    if not item_key:
                        continue
                    raw_status = str(out.get('status') or '').lower()
                    fstatus = 'SUCCEEDED' if raw_status in ('succeeded', 'success', 'completed') else 'FAILED'
                    vendor_ref = str(out.get('vendor_ref') or '')
                    conn.execute(
                        "UPDATE order_items SET fulfill_status = ?, vendor_ref = COALESCE(NULLIF(?, ''), vendor_ref) "
                        'WHERE order_id = ? AND item_key = ?',
                        (fstatus, vendor_ref, order_id, item_key),
                    )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise

    # ── Refunds & Circuit Breaker ─────────────────────────────────────────────

    def get_refund(self, out_refund_no: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM refunds WHERE out_refund_no = ?', (out_refund_no,)
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d['item_keys'] = json.loads(d['item_keys_json'] or '[]')
            return d

    def list_pending_refunds(self, limit: int = 50) -> list[dict[str, Any]]:
        """List all PENDING refunds across all orders (including duplicate-payment refunds on FULFILLED orders)."""
        with self._lock:
            rows = self._connect().execute(
                "SELECT * FROM refunds WHERE status = 'PENDING' ORDER BY created_at ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d['item_keys'] = json.loads(d['item_keys_json'] or '[]')
                out.append(d)
            return out

    def reserve_refund(
        self,
        *,
        out_refund_no: str,
        order_id: str,
        out_trade_no: str,
        provider_id: str,
        trigger_source: str,
        reason_code: str,
        reason_detail: str,
        item_keys: list[str],
        refund_fen: int,
        operator_note: str = '',
        is_duplicate_attempt: bool = False,
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically insert refund record + mark items REFUNDING, enforcing paid_fen bound.

        Returns `(created_new, refund_record)`. If `out_refund_no` already exists,
        returns `(False, existing_record)` for idempotency.

        When `is_duplicate_attempt=True` (refunding a second distinct `out_trade_no` that arrived
        after the primary order already left AWAITING_PAYMENT), the ledger records the payout in
        `refunds` (so risk limits & reconciler polling track it) without charging it against the
        primary order's `paid_fen` or mutating `order_items`.
        """
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                existing = conn.execute(
                    'SELECT * FROM refunds WHERE out_refund_no = ?', (out_refund_no,)
                ).fetchone()
                if existing is not None:
                    conn.execute('COMMIT')
                    d = dict(existing)
                    d['item_keys'] = json.loads(d['item_keys_json'] or '[]')
                    return False, d

                ord_row = conn.execute(
                    'SELECT paid_fen, refunded_fen, status FROM orders WHERE id = ?', (order_id,)
                ).fetchone()
                if ord_row is None:
                    raise ValueError(f'Order not found: {order_id}')

                if is_duplicate_attempt:
                    if item_keys:
                        raise ValueError('Duplicate-attempt refund must not target primary order items')
                    att_row = conn.execute(
                        'SELECT amount_fen FROM payment_attempts WHERE order_id = ? AND out_trade_no = ?',
                        (order_id, out_trade_no),
                    ).fetchone()
                    if att_row is None or int(refund_fen) <= 0 or int(refund_fen) > int(att_row['amount_fen']):
                        raise ValueError(f'Duplicate-attempt refund amount {refund_fen} invalid for {out_trade_no}')
                else:
                    if trigger_source == 'AUTO' and ord_row['status'] == 'FULFILLED':
                        raise PermissionError('FULFILLED orders are permanently locked against automatic refund')

                    # Sum in-flight PENDING, NEEDS_MANUAL, and REPORTED primary refunds so
                    # concurrent or follow-up manual refunds cannot exceed paid_fen.
                    in_flight = conn.execute(
                        "SELECT COALESCE(SUM(refund_fen), 0) FROM refunds "
                        "WHERE order_id = ? AND status IN ('PENDING', 'NEEDS_MANUAL', 'REPORTED') "
                        "AND reason_code != 'DUPLICATE_PAYMENT'",
                        (order_id,),
                    ).fetchone()[0]
                    if int(ord_row['refunded_fen']) + int(in_flight) + int(refund_fen) > int(ord_row['paid_fen']):
                        raise ValueError(
                            f'Refund amount {refund_fen} exceeds remaining refundable balance '
                            f'(paid={ord_row["paid_fen"]}, refunded={ord_row["refunded_fen"]}, reserved={in_flight})'
                        )

                    for ik in item_keys:
                        res = conn.execute(
                            "UPDATE order_items SET refund_status = 'REFUNDING' "
                            "WHERE order_id = ? AND item_key = ? AND refund_status = 'NONE'",
                            (order_id, ik),
                        )
                        if res.rowcount != 1:
                            raise ValueError(f'Order item {ik} already refunding/refunded or missing')

                conn.execute(
                    """
                    INSERT INTO refunds (
                        out_refund_no, order_id, out_trade_no, provider_id,
                        trigger_source, reason_code, reason_detail, item_keys_json,
                        refund_fen, status, operator_note, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
                    """,
                    (
                        out_refund_no, order_id, out_trade_no, provider_id,
                        trigger_source, reason_code, reason_detail,
                        json.dumps(item_keys, ensure_ascii=False),
                        int(refund_fen), operator_note, now, now,
                    ),
                )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return True, self.get_refund(out_refund_no)  # type: ignore[return-value]

    def finalize_refund(
        self,
        out_refund_no: str,
        *,
        status: str,
        provider_refund_id: str = '',
        detail: str = '',
        actor: str | None = None,
    ) -> dict[str, Any]:
        """Settle a refund record and update order.refunded_fen + order_items.refund_status.

        Note: settling a primary refund to `SUCCEEDED` atomically increments `orders.version`,
        so callers MUST re-read the order before issuing a subsequent CAS `transition_order`.
        """
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute('BEGIN IMMEDIATE')
            try:
                rf = conn.execute(
                    'SELECT * FROM refunds WHERE out_refund_no = ?', (out_refund_no,)
                ).fetchone()
                if rf is None:
                    raise ValueError(f'Refund not found: {out_refund_no}')
                prev_status = rf['status']
                item_keys = json.loads(rf['item_keys_json'] or '[]')
                is_dup = rf['reason_code'] == 'DUPLICATE_PAYMENT'
                conn.execute(
                    "UPDATE refunds SET status = ?, provider_refund_id = COALESCE(NULLIF(?, ''), provider_refund_id), "
                    'updated_at = ? WHERE out_refund_no = ?',
                    (status, provider_refund_id, now, out_refund_no),
                )
                if is_dup:
                    # Duplicate-attempt refund: update the duplicate attempt's status without mutating
                    # the primary order's refunded_fen or order_items.
                    att_st = 'REFUNDED' if status == 'SUCCEEDED' else (
                        'REFUND_PENDING' if status == 'PENDING' else 'REFUND_FAILED'
                    )
                    conn.execute(
                        'UPDATE payment_attempts SET status = ? WHERE out_trade_no = ?',
                        (att_st, rf['out_trade_no']),
                    )
                elif status == 'SUCCEEDED' and prev_status != 'SUCCEEDED':
                    conn.execute(
                        'UPDATE orders SET refunded_fen = refunded_fen + ?, version = version + 1, updated_at = ? WHERE id = ?',
                        (int(rf['refund_fen']), now, rf['order_id']),
                    )
                    for ik in item_keys:
                        conn.execute(
                            "UPDATE order_items SET refund_status = 'REFUNDED' WHERE order_id = ? AND item_key = ?",
                            (rf['order_id'], ik),
                        )
                elif status == 'REPORTED':
                    for ik in item_keys:
                        conn.execute(
                            "UPDATE order_items SET refund_status = 'REPORTED' WHERE order_id = ? AND item_key = ?",
                            (rf['order_id'], ik),
                        )
                elif status == 'NEEDS_MANUAL':
                    for ik in item_keys:
                        conn.execute(
                            "UPDATE order_items SET refund_status = 'NEEDS_MANUAL' WHERE order_id = ? AND item_key = ?",
                            (rf['order_id'], ik),
                        )
                elif status == 'FAILED' and prev_status == 'PENDING':
                    for ik in item_keys:
                        conn.execute(
                            "UPDATE order_items SET refund_status = 'NONE' WHERE order_id = ? AND item_key = ?",
                            (rf['order_id'], ik),
                        )
                audit_actor = actor or rf['trigger_source'].lower()
                conn.execute(
                    """
                    INSERT INTO order_audit_log (order_id, event_type, from_status, to_status, actor, detail_json, ts)
                    VALUES (?, 'REFUND_SETTLED', ?, ?, ?, ?, ?)
                    """,
                    (rf['order_id'], prev_status, status, audit_actor,
                     json.dumps({'out_refund_no': out_refund_no, 'refund_fen': rf['refund_fen'],
                                 'provider_refund_id': provider_refund_id, 'detail': detail}, ensure_ascii=False),
                     now),
                )
                conn.execute('COMMIT')
            except Exception:
                conn.execute('ROLLBACK')
                raise
            return self.get_refund(out_refund_no)  # type: ignore[return-value]

    def auto_refund_stats(self, provider_id: str, window_seconds: int) -> dict[str, int]:
        now = time.time()
        window_since = now - max(60, int(window_seconds))
        day_since = now - 86400
        with self._lock:
            conn = self._connect()
            w_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, COALESCE(SUM(refund_fen), 0) AS total_fen
                FROM refunds
                WHERE provider_id = ? AND trigger_source = 'AUTO'
                  AND status IN ('PENDING', 'SUCCEEDED') AND created_at >= ?
                """,
                (provider_id, window_since),
            ).fetchone()
            d_row = conn.execute(
                """
                SELECT COALESCE(SUM(refund_fen), 0) AS total_fen
                FROM refunds
                WHERE provider_id = ? AND trigger_source = 'AUTO'
                  AND status IN ('PENDING', 'SUCCEEDED') AND created_at >= ?
                """,
                (provider_id, day_since),
            ).fetchone()
            return {
                'window_count': int(w_row['cnt']) if w_row else 0,
                'window_fen': int(w_row['total_fen']) if w_row else 0,
                'daily_fen': int(d_row['total_fen']) if d_row else 0,
            }

    def get_circuit_breaker(self, mcp_id: str, tool_name: str) -> dict[str, Any]:
        with self._lock:
            row = self._connect().execute(
                'SELECT * FROM circuit_breaker_state WHERE mcp_id = ? AND tool_name = ?',
                (mcp_id, tool_name),
            ).fetchone()
            if row is None:
                return {'mcp_id': mcp_id, 'tool_name': tool_name, 'paused': False, 'reason': '', 'provider_id': ''}
            d = dict(row)
            d['paused'] = bool(d['paused'])
            return d

    def list_paused_breakers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connect().execute(
                'SELECT * FROM circuit_breaker_state WHERE paused = 1 ORDER BY updated_at DESC'
            ).fetchall()
            return [{**dict(r), 'paused': True} for r in rows]

    def set_circuit_breaker(
        self, mcp_id: str, tool_name: str, *, paused: bool, reason: str = '', provider_id: str = ''
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            self._connect().execute(
                """
                INSERT INTO circuit_breaker_state (mcp_id, tool_name, paused, reason, provider_id, tripped_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mcp_id, tool_name) DO UPDATE SET
                    paused = excluded.paused,
                    reason = excluded.reason,
                    provider_id = excluded.provider_id,
                    tripped_at = CASE WHEN excluded.paused = 1 THEN excluded.tripped_at ELSE NULL END,
                    updated_at = excluded.updated_at
                """,
                (mcp_id, tool_name, 1 if paused else 0, reason, provider_id, now if paused else None, now),
            )
            return self.get_circuit_breaker(mcp_id, tool_name)

    def append_audit(
        self, order_id: str, event_type: str, *,
        from_status: str | None = None, to_status: str | None = None,
        actor: str = 'system', detail: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._connect().execute(
                """
                INSERT INTO order_audit_log (order_id, event_type, from_status, to_status, actor, detail_json, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (order_id, event_type, from_status, to_status, actor,
                 json.dumps(detail or {}, ensure_ascii=False), time.time()),
            )

    def list_audit_log(self, order_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connect().execute(
                'SELECT * FROM order_audit_log WHERE order_id = ? ORDER BY seq ASC', (order_id,)
            ).fetchall()
            return [{**dict(r), 'detail': json.loads(r['detail_json'] or '{}')} for r in rows]


commerce_store = CommerceStore()
atexit.register(commerce_store.close)
