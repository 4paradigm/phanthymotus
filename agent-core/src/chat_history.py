"""Persistent chat history storage."""

import json
import re
import time
import uuid

from config import _get_conn


KIND_MAIN = 'main'
KIND_SUBAGENT = 'subagent'
KIND_BG_SUBAGENT = 'bg_subagent'


def create_session(kind: str = KIND_MAIN) -> str:
    """Create a new chat session, return its ID.

    `kind` separates the main agent's own conversation from delegated ones, so the
    history UI can group them without parsing the summary text.
    """
    sid = str(uuid.uuid4())
    with _get_conn() as conn:
        # summary_through = -1：「还没压缩过，turn_index 从 0 起单调递增」。续跑据此读回
        # 全部未压缩轮次；NULL 只留给修复前写的老会话（序号不可信，按时间取最后几轮）。
        # 不这样标，新会话在第一次压缩完成前重启，也会被当成老会话只读回 10 轮。
        conn.execute(
            'INSERT INTO chat_sessions (id, started_at, kind, summary_through) VALUES (?, ?, ?, -1)',
            (sid, time.time(), kind)
        )
        conn.commit()
    return sid


def save_turn(session_id: str, turn_index: int, turn_messages: list[dict]):
    """Persist a turn, overwriting any previous write at the same index.

    Callers write a turn repeatedly while it is still running — once per LLM round —
    so the history UI can show a turn in progress instead of only after it ends.
    That makes this an upsert, and makes turn_count a recount rather than a
    counter increment.
    """
    now = time.time()
    blob = json.dumps(turn_messages, ensure_ascii=False, default=str)
    with _get_conn() as conn:
        row = conn.execute(
            'SELECT id, created_at FROM chat_messages WHERE session_id = ? AND turn_index = ?',
            (session_id, turn_index)
        ).fetchone()
        if row:
            rowid = row[0]
            conn.execute(
                'UPDATE chat_messages SET messages = ?, updated_at = ? WHERE id = ?',
                (blob, now, rowid)
            )
        else:
            cursor = conn.execute(
                'INSERT INTO chat_messages (session_id, turn_index, messages, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?)',
                (session_id, turn_index, blob, now, now)
            )
            rowid = cursor.lastrowid
        conn.execute(
            'UPDATE chat_sessions SET ended_at = ?, '
            'turn_count = (SELECT COUNT(*) FROM chat_messages WHERE session_id = ?) '
            'WHERE id = ?',
            (now, session_id, session_id)
        )
        # Sync FTS index
        try:
            _ensure_fts(conn)
            conn.execute('DELETE FROM chat_messages_fts WHERE rowid = ?', (rowid,))
            conn.execute(
                'INSERT INTO chat_messages_fts(rowid, content) VALUES (?, ?)',
                (rowid, blob)
            )
        except Exception:
            pass  # FTS is non-critical
        conn.commit()


_EVENT_TAG_RE = re.compile(r'</?event\b[^>]*>')


def summary_text(text: str) -> str:
    """把一条 trigger 压成人能读的一行，供会话列表当标题用。

    trigger 的文本常常是 `<event source="dds:/…" channel="…" ts="…">\\n{"text": "早上好。"}`
    这种信封。直接截 100 字的结果是整行都是 source/channel/ts，真正说了什么被截在
    外面 —— 列表里那一条长这样：`<event source="dds:/remote_control/message"
    channel="remote_web" ts="2026-09-14T11:05:38">\\n{"text": …`，看不出是哪次对话。
    """
    body = _EVENT_TAG_RE.sub('', text).strip()
    if body.startswith('{'):
        try:
            data = json.loads(body)
            if isinstance(data, dict) and isinstance(data.get('text'), str):
                body = data['text'].strip()
        except (ValueError, TypeError):
            pass
    return body or text.strip()


def update_summary(session_id: str, text: str):
    """Set session summary (first user trigger text)."""
    text = summary_text(text)
    # Truncate to 100 chars for display
    summary = (text[:100] + '…') if len(text) > 100 else text
    with _get_conn() as conn:
        conn.execute(
            'UPDATE chat_sessions SET summary = ? WHERE id = ? AND summary = \'\'',
            (summary, session_id)
        )
        conn.commit()


# 有轮次，或者有 rolling summary（轮次全没写进库、只剩摘要的会话）
_NON_EMPTY = "(turn_count > 0 OR COALESCE(rolling_summary, '') != '')"


def list_sessions(limit: int = 50, offset: int = 0) -> tuple[list[dict], int]:
    """Return recent sessions and total count. Excludes empty sessions.

    A session with no turn rows but a rolling summary is not empty: if every save_turn
    failed while SQLite was locked and the summary landed later, the summary is the
    only record of that conversation. It is listed, and its detail shows the summary.

    Ordered by last activity, not by start: a long-running session that just spoke
    belongs at the top, and ordering by `started_at` buried it under subagents that
    started later but finished long ago.
    """
    with _get_conn() as conn:
        conn.row_factory = None
        total = conn.execute(f'SELECT COUNT(*) FROM chat_sessions WHERE {_NON_EMPTY}').fetchone()[0]
        rows = conn.execute(
            'SELECT id, started_at, ended_at, summary, turn_count, kind '
            f'FROM chat_sessions WHERE {_NON_EMPTY} '
            'ORDER BY COALESCE(ended_at, started_at) DESC LIMIT ? OFFSET ?',
            (limit, offset)
        ).fetchall()
    sessions = [
        {'id': r[0], 'started_at': r[1], 'ended_at': r[2], 'summary': r[3],
         'turn_count': r[4], 'kind': r[5] or KIND_MAIN,
         'last_at': r[2] or r[1]}
        for r in rows
    ]
    return sessions, total


def get_session_messages(session_id: str) -> list[list[dict]]:
    """Return all turns for a session, ordered by turn_index."""
    return [t['messages'] for t in get_session_turns(session_id)]


def get_session_turns(session_id: str) -> list[dict]:
    """Return all turns with their timestamps, ordered by turn_index.

    `started_at` is when the turn's first message was written, `updated_at` when it
    was last rewritten — for a turn still running they differ, and the UI labels
    each turn with the latter.
    """
    with _get_conn() as conn:
        conn.row_factory = None
        rows = conn.execute(
            'SELECT messages, created_at, updated_at FROM chat_messages '
            'WHERE session_id = ? ORDER BY turn_index',
            (session_id,)
        ).fetchall()
    return [
        {'messages': json.loads(r[0]), 'started_at': r[1], 'updated_at': r[2] or r[1]}
        for r in rows
    ]


def delete_session(session_id: str):
    """Delete a session and all its messages."""
    with _get_conn() as conn:
        conn.execute('DELETE FROM chat_messages WHERE session_id = ?', (session_id,))
        conn.execute('DELETE FROM chat_sessions WHERE id = ?', (session_id,))
        conn.commit()


def delete_sessions(session_ids: list[str]):
    """Delete multiple sessions."""
    if not session_ids:
        return
    placeholders = ','.join('?' * len(session_ids))
    with _get_conn() as conn:
        conn.execute(f'DELETE FROM chat_messages WHERE session_id IN ({placeholders})', session_ids)
        conn.execute(f'DELETE FROM chat_sessions WHERE id IN ({placeholders})', session_ids)
        conn.commit()


def clear_all():
    """Delete all sessions and messages, and the conclusions drawn from them.

    `subagent_conclusions` is written by `subagent/agent.py` and
    `subagent/manager.py` and read back by `memory_recall`
    (`event/llm.py`, `source in ('all', 'subagent')`). It therefore holds the
    *same* memory as the chat tables, one abstraction layer up — a background
    monitor's summary of what was said, a daily digest of it.

    Clearing the chat tables alone left that behind, so after "清除历史" the
    agent could still recall conversations the operator had deleted and answer
    out of them. Measured on Orin5 2026-10-17: `chat_messages` started at
    17:13 while `subagent_conclusions` still held 1048 rows going back to
    09-04 — six weeks of conclusions about deleted conversations. The symptom
    is not a visible row anywhere; it is the agent simply still knowing
    something, which is why it took a report of "感觉清除不干净" rather than a
    bug to find.

    **Only the wholesale clear can do this.** A conclusion carries `agent_id`,
    `goal` and `created_at` but no `session_id` (see `config.py`'s DDL), so
    `delete_session` / `delete_sessions` have nothing to join on and leave
    conclusions behind. That gap is real and deliberate rather than
    overlooked: guessing by timestamp would delete another session's
    conclusions.
    """
    with _get_conn() as conn:
        conn.execute('DELETE FROM chat_messages')
        conn.execute('DELETE FROM chat_sessions')
        try:
            conn.execute('DELETE FROM chat_messages_fts')
        except Exception:
            pass
        # Separate try: a deployment predating the conclusions table must still
        # get its chat tables cleared rather than failing the whole reset.
        try:
            conn.execute('DELETE FROM subagent_conclusions')
        except Exception:
            pass
        conn.commit()


# ── FTS5 全文搜索 ─────────────────────────────────────────────────────────────

def _ensure_fts(conn=None):
    """确保 FTS5 虚拟表存在。"""
    if conn is None:
        conn = _get_conn()
    conn.execute('''
        CREATE VIRTUAL TABLE IF NOT EXISTS chat_messages_fts
        USING fts5(content, content_rowid='id', tokenize='unicode61')
    ''')


def rebuild_fts():
    """重建 FTS 索引（首次或数据修复时调用）。"""
    with _get_conn() as conn:
        _ensure_fts(conn)
        conn.execute('DELETE FROM chat_messages_fts')
        conn.execute('''
            INSERT INTO chat_messages_fts(rowid, content)
            SELECT id, messages FROM chat_messages
        ''')
        conn.commit()


def uses_knowledge(turn: list[dict]) -> bool:
    """Keep instance-specific data out of shared prompts, including older saved turns."""
    return any(
        "_web_scope" in message or any(
            (call.get("function") or {}).get("name") == "search_knowledge"
            for call in message.get("tool_calls") or [] if isinstance(call, dict)
        )
        for message in turn if isinstance(message, dict)
    )


def search(query: str, limit: int = 10) -> list[dict]:
    """全文搜索历史对话。"""
    with _get_conn() as conn:
        _ensure_fts(conn)
        try:
            rows = conn.execute('''
                SELECT cm.session_id, cm.turn_index, cm.messages, cm.created_at
                FROM chat_messages_fts fts
                JOIN chat_messages cm ON cm.id = fts.rowid
                WHERE fts MATCH ?
                ORDER BY rank
                LIMIT ?
            ''', (query, limit)).fetchall()
        except Exception:
            return []
    results = []
    for session_id, turn_index, messages_json, ts in rows:
        messages = json.loads(messages_json)
        if uses_knowledge(messages):
            continue
        texts = []
        for m in messages:
            content = m.get('content', '')
            if isinstance(content, str) and content:
                texts.append(content[:200])
        results.append({
            'session_id': session_id,
            'turn_index': turn_index,
            'ts': ts,
            'preview': ' | '.join(texts)[:300],
        })
    return results


# ── 重启续跑 ──────────────────────────────────────────────────────────────────

def get_last_session_turns(limit: int = 10, max_uncovered: int = 30) -> dict | None:
    """获取主代理最近一个 session 的历史，用于重启续跑。

    只认 main：子代理的对话也存在同一张表里，而"最近的一个 session"现在几乎总是
    某个后台子代理的 —— 它们每轮都落盘。续跑到那上面，主代理会把一段后台监控的
    transcript 当成自己的历史接着往下写，并且之后每个 turn 都追加进那个会话。
    老记录的 kind 列是迁移时统一填的 'main'，所以还要排掉带 `[subagent:` 前缀的。

    会话存过 rolling summary（`summary_through` 非空）时，读回的是摘要 + 摘要之后
    **全部**还没压缩的轮次（最多 max_uncovered 轮）—— 重启前后模型看到的是同一份
    历史。以前只读回最后 `limit` 轮，摘要不落盘，重启一次压缩过的记忆就全没了
    （U1 前台 2026-12-08：重启前摘要 1976 字，重启后从 552 字重新攒）。

    max_uncovered 是有意的上限，和内存里的硬上限 `history_turns` 同一个数：未压缩轮次
    只有压缩一直失败时才会超过它，那时内存里也只留最近这么多轮；更早的仍在库里，
    search_history 能搜到，只是不进 prompt。

    修复前写的老会话（`summary_through` 为 NULL）：turn_index 取的是内存窗口长度，
    压缩、裁剪、重启后会回退并覆盖旧行，序号和时间顺序对不上（U1 上第 14 行是
    15:28 的对话，15–17 行是 14:46 的）。在它上面直接用「摘要覆盖到第几号」会把
    序号小、时间新、还没压缩的轮次当成已覆盖，下次重启读不回来。所以第一次续跑时
    就地按**写入时间**重新编号成 0..n-1，再把最后 `limit` 轮之前的标成不续跑（和
    以前只读回最后 `limit` 轮一样）。之后它和新会话走同一套规则。

    只有摘要、一行都没有的会话也要续跑：库被锁时每轮 save_turn 都失败、之后摘要落库成功，
    这些对话只存在于摘要里，按 turn_count 筛会把它们整个漏掉。

    返回 {'session_id', 'turns', 'indexes', 'summary', 'next_index'}。
    """
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, rolling_summary, summary_through FROM chat_sessions "
            f"WHERE {_NON_EMPTY} "
            "AND kind = 'main' AND summary NOT LIKE '[subagent:%' "
            'ORDER BY COALESCE(ended_at, started_at) DESC LIMIT 1'
        ).fetchone()
        if not row:
            return None
        session_id, summary, through = row
        if through is None:
            through = _renumber_legacy_session(conn, session_id, limit)
            summary = None
        rows = conn.execute(
            'SELECT turn_index, messages FROM chat_messages '
            'WHERE session_id=? AND turn_index > ? ORDER BY turn_index DESC LIMIT ?',
            (session_id, through, max_uncovered)
        ).fetchall()
        top = conn.execute(
            'SELECT MAX(turn_index) FROM chat_messages WHERE session_id=?', (session_id,)
        ).fetchone()[0]
    if not rows and not summary:
        return None
    rows = [(index, json.loads(raw)) for index, raw in reversed(rows)]
    rows = [(index, turn) for index, turn in rows if not uses_knowledge(turn)]
    return {
        'session_id': session_id,
        'turns': [r[1] for r in rows],
        'indexes': [r[0] for r in rows],
        'summary': summary or None,
        # 摘要覆盖到的序号也算用过：那几轮的行可能没写进库（save_turn 失败），只在摘要里。
        # 只按现存的行算，新轮次会拿到 ≤ summary_through 的序号，下次重启被当成已压缩。
        'next_index': max(top if top is not None else -1, through) + 1,
    }


def _renumber_legacy_session(conn, session_id: str, limit: int) -> int:
    """把修复前的会话按写入时间重新编号为 0..n-1，返回续跑起点（只续最后 limit 轮）。

    行的 id 不变，FTS 按 rowid 关联，不受影响。(session_id, turn_index) 上没有唯一
    约束，逐行改写即可。
    """
    ids = [r[0] for r in conn.execute(
        'SELECT id FROM chat_messages WHERE session_id=? '
        'ORDER BY COALESCE(updated_at, created_at), id', (session_id,))]
    for new_index, rowid in enumerate(ids):
        conn.execute('UPDATE chat_messages SET turn_index = ? WHERE id = ?', (new_index, rowid))
    through = max(-1, len(ids) - limit - 1)
    conn.execute(
        'UPDATE chat_sessions SET summary_through = ?, rolling_summary = NULL WHERE id = ?',
        (through, session_id))
    conn.commit()
    return through


def get_rolling_summary(session_id: str) -> str | None:
    """会话已压缩部分的摘要（没有就是 None）。历史页面展示用。"""
    with _get_conn() as conn:
        row = conn.execute(
            'SELECT rolling_summary FROM chat_sessions WHERE id = ?', (session_id,)
        ).fetchone()
    return (row[0] or None) if row else None


def save_rolling_summary(session_id: str, summary: str, through: int) -> None:
    """记下主会话的 rolling summary，以及它覆盖到的最后一个 turn_index。"""
    with _get_conn() as conn:
        conn.execute(
            'UPDATE chat_sessions SET rolling_summary = ?, summary_through = ? WHERE id = ?',
            (summary, through, session_id)
        )
        conn.commit()


def delete_turn(session_id: str, turn_index: int) -> None:
    """删掉一轮（turn 进行中落过盘、结束时又决定不进历史的那种）。"""
    with _get_conn() as conn:
        row = conn.execute(
            'SELECT id FROM chat_messages WHERE session_id = ? AND turn_index = ?',
            (session_id, turn_index)
        ).fetchone()
        if not row:
            return
        conn.execute('DELETE FROM chat_messages WHERE id = ?', (row[0],))
        try:
            _ensure_fts(conn)
            conn.execute('DELETE FROM chat_messages_fts WHERE rowid = ?', (row[0],))
        except Exception:
            pass  # FTS is non-critical
        conn.execute(
            'UPDATE chat_sessions SET '
            'turn_count = (SELECT COUNT(*) FROM chat_messages WHERE session_id = ?) '
            'WHERE id = ?',
            (session_id, session_id)
        )
        conn.commit()
