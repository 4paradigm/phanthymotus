"""Named canvases; existing readers continue to use the active config rows."""

import json
from uuid import uuid4


INDEX = 'canvas_library:index'
SHOWROOM = 'showroom'


class CanvasConflict(ValueError):
    pass


def catalog(conn):
    row = conn.execute('SELECT value FROM config WHERE key=?', (INDEX,)).fetchone()
    if row:
        return json.loads(row[0])
    return {'active': SHOWROOM, 'generation': '', 'names': {SHOWROOM: '展厅'}}


def check_write(state, generation):
    if state['generation'] and state['generation'] != generation:
        raise CanvasConflict('当前画布已切换，请刷新后再试')
    if state['generation'] and state['active'] == SHOWROOM:
        raise CanvasConflict('展厅原版已保护，请先另存为开发画布')


def _put(conn, key, value):
    conn.execute('INSERT OR REPLACE INTO config(key,value) VALUES (?,?)', (key, value))


def change(conn, generation, action, name='', target=''):
    with conn:
        conn.execute('BEGIN IMMEDIATE')
        state = catalog(conn)
        if generation != state['generation']:
            raise CanvasConflict('画布已切换，请刷新后再试')
        current = state['active']
        names = state['names']
        if action == 'switch':
            if target not in names or target == current:
                raise CanvasConflict('请选择另一张已有画布')
        elif action in ('new', 'copy'):
            name = name.strip()
            if not name or len(name) > 64 or name in names.values():
                raise CanvasConflict('画布名称不能为空、重复或超过 64 个字符')
            target = uuid4().hex
            names[target] = name
        else:
            raise CanvasConflict('未知画布操作')
        rows = dict(conn.execute("SELECT key,value FROM config WHERE key='canvas_layout' OR key GLOB 'tool_config:*'"))
        if current != SHOWROOM or not state['generation']:
            _put(conn, 'canvas_library:' + current, json.dumps(rows))
        if action == 'switch':
            saved = conn.execute('SELECT value FROM config WHERE key=?', ('canvas_library:' + target,)).fetchone()
            if saved is None:
                raise CanvasConflict('找不到目标画布的快照，未切换')
            rows = json.loads(saved[0])
        elif action == 'new':
            rows = {key: value for key, value in rows.items() if key.startswith('tool_config:') and key.count(':') == 2}
        conn.execute("DELETE FROM config WHERE key='canvas_layout' OR key GLOB 'tool_config:*'")
        conn.executemany('INSERT INTO config(key,value) VALUES (?,?)', rows.items())
        state.update(active=target, generation=uuid4().hex)
        _put(conn, INDEX, json.dumps(state))
        return state
