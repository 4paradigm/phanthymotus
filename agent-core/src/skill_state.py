"""skill_state.py — 技能的业务状态，按技能分开存在 data.db 里。

技能要跨轮、跨重启记住的东西（前台的排队、交接给谁了、今天打印过几张）原先只能让
模型用 Read / Write 维护一个 JSON 文件：每次读全文件、改一处、整个写回；跨日要自己
翻归档、用 Bash 备份。U1 前台实测这是长思考的主要来源之一，而且两个并发的写者
（主 agent 和 subagent）会互相覆盖。

这里只做一件事：(slug, key) → JSON 值，单键读写，带更新时间。是否「过期」由技能
指令按 `updated_at` 自己判断 —— 什么算一天、什么该清，是业务规则，不是存储的事。
"""

import json
import pathlib
import sqlite3
import time

import config

# 单个值的上限。状态是索引和计数，不是文档；大东西应该写文件。
MAX_VALUE_CHARS = 20_000
MAX_KEYS_PER_SKILL = 200


def _conn() -> sqlite3.Connection:
    db_path = pathlib.Path(config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute('''
        CREATE TABLE IF NOT EXISTS skill_state (
            slug TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (slug, key)
        )
    ''')
    return conn


def get(slug: str, key: str = '') -> dict:
    """一个键 → {key, value, updated_at}；不给键 → 这个技能的全部键。"""
    with _conn() as conn:
        if key:
            row = conn.execute(
                'SELECT key, value, updated_at FROM skill_state WHERE slug = ? AND key = ?',
                (slug, key)).fetchone()
            rows = [row] if row else []
        else:
            rows = conn.execute(
                'SELECT key, value, updated_at FROM skill_state WHERE slug = ? ORDER BY key',
                (slug,)).fetchall()
    return {k: {'value': json.loads(v), 'updated_at': ts} for k, v, ts in rows}


def set(slug: str, key: str, value) -> None:
    text = json.dumps(value, ensure_ascii=False)
    if len(text) > MAX_VALUE_CHARS:
        raise ValueError(f'值太大（{len(text)} 字，上限 {MAX_VALUE_CHARS}）。大内容请写文件，这里存路径。')
    with _conn() as conn:
        exists = conn.execute('SELECT 1 FROM skill_state WHERE slug = ? AND key = ?',
                              (slug, key)).fetchone()
        if not exists:
            count = conn.execute('SELECT COUNT(*) FROM skill_state WHERE slug = ?',
                                 (slug,)).fetchone()[0]
            if count >= MAX_KEYS_PER_SKILL:
                raise ValueError(f'这个技能已有 {count} 个键（上限 {MAX_KEYS_PER_SKILL}），先删掉不用的。')
        conn.execute(
            'INSERT OR REPLACE INTO skill_state (slug, key, value, updated_at) VALUES (?, ?, ?, ?)',
            (slug, key, text, time.time()))


def delete(slug: str, key: str = '') -> int:
    """删一个键；不给键就清空这个技能的全部状态。返回删掉的条数。"""
    with _conn() as conn:
        if key:
            cur = conn.execute('DELETE FROM skill_state WHERE slug = ? AND key = ?', (slug, key))
        else:
            cur = conn.execute('DELETE FROM skill_state WHERE slug = ?', (slug,))
        return cur.rowcount
