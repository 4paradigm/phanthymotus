"""Named canvases; existing readers continue to use the active config rows."""

import hashlib
import json
from uuid import uuid4
from canvas_config_keys import shared_rows


INDEX = 'canvas_library:index'
SHOWROOM = 'showroom'


class CanvasConflict(ValueError):
    pass


def default_state():
    return {'active': SHOWROOM, 'generation': '', 'names': {SHOWROOM: '展厅'}}


def is_protected(state, canvas_id=None):
    return bool(state['generation']) and (canvas_id or state['active']) == SHOWROOM


def public_state(state):
    return {**state, 'protected': is_protected(state), 'protected_ids': [
        canvas_id for canvas_id in state['names'] if is_protected(state, canvas_id)]}


def catalog(conn):
    row = conn.execute('SELECT value FROM config WHERE key=?', (INDEX,)).fetchone()
    if row:
        return json.loads(row[0])
    return default_state()


def check_write(state, generation):
    if state['generation'] and state['generation'] != generation:
        raise CanvasConflict('当前画布已切换，请刷新后再试')
    if is_protected(state):
        raise CanvasConflict('展厅原版已保护，请先另存为开发画布')


def _put(conn, key, value):
    conn.execute('INSERT OR REPLACE INTO config(key,value) VALUES (?,?)', (key, value))


def _destination(conn, state, generation, action, name, target):
    if generation != state['generation']:
        raise CanvasConflict('画布已切换，请刷新后再试')
    if action == 'switch':
        if target not in state['names'] or target == state['active']:
            raise CanvasConflict('请选择另一张已有画布')
        saved = conn.execute('SELECT value FROM config WHERE key=?', ('canvas_library:' + target,)).fetchone()
        if saved is None:
            raise CanvasConflict('找不到目标画布的快照，未切换')
        return json.loads(saved[0])
    if action not in ('new', 'copy', 'snapshot'):
        raise CanvasConflict('未知画布操作')
    if not name.strip() or len(name.strip()) > 64 or name.strip() in state['names'].values():
        raise CanvasConflict('画布名称不能为空、重复或超过 64 个字符')
    return None


def departing_devices(conn, generation, action, name, target):
    destination = _destination(conn, catalog(conn), generation, action, name, target)
    if action in ('copy', 'snapshot'):
        return []
    row = conn.execute("SELECT value FROM config WHERE key='canvas_layout'").fetchone()
    old = json.loads(row[0]).get('cards', []) if row else []
    new = json.loads((destination or {}).get('canvas_layout', '{}')).get('cards', [])
    def identity(card):
        return card.get('mcpId'), card.get('toolName'), card.get('id', '')
    retained = {identity(card) for card in new}
    return [card for card in old if card.get('mcpId') and card.get('toolName') and identity(card) not in retained]


def change(conn, generation, action, name='', target=''):
    with conn:
        conn.execute('BEGIN IMMEDIATE')
        state = catalog(conn)
        destination = _destination(conn, state, generation, action, name, target)
        current = state['active']
        names = state['names']
        if action != 'switch':
            target = uuid4().hex
            names[target] = name.strip()
        rows = dict(conn.execute("SELECT key,value FROM config WHERE key='canvas_layout' OR key GLOB 'tool_config:*'"))
        if not is_protected(state):
            _put(conn, 'canvas_library:' + current, json.dumps(rows))
        if action == 'snapshot':
            _put(conn, 'canvas_library:' + target, json.dumps(rows))
            if not state['generation']:
                state['generation'] = uuid4().hex
            _put(conn, INDEX, json.dumps(state))
            return state
        if destination is not None:
            rows = destination
        elif action == 'new':
            services = conn.execute("SELECT value FROM config WHERE key='services'").fetchone()
            devices = (json.loads(services[0]) or {}).get('mcp') if services else []
            cards = (json.loads(rows.get('canvas_layout', '{}')) or {}).get('cards')
            rows = shared_rows(rows, cards or [], devices or [])
        conn.execute("DELETE FROM config WHERE key='canvas_layout' OR key GLOB 'tool_config:*'")
        conn.executemany('INSERT INTO config(key,value) VALUES (?,?)', rows.items())
        state.update(active=target, generation=uuid4().hex)
        _put(conn, INDEX, json.dumps(state))
        return state


def offline_canvas(conn, target, *, revision=None, generation=None, document=None):
    with conn:
        conn.execute('BEGIN' if revision is None else 'BEGIN IMMEDIATE')
        state = catalog(conn)
        if target == state['active']:
            raise CanvasConflict('这是机器人当前画布，不能离线修改或删除')
        if target not in state['names']:
            raise CanvasConflict('该画布已删除，请刷新列表')
        key = 'canvas_library:' + target
        row = conn.execute('SELECT value FROM config WHERE key=?', (key,)).fetchone()
        if not row:
            raise CanvasConflict('画布快照不存在，请刷新列表')
        version = hashlib.sha256(row[0].encode()).hexdigest()
        if revision is None:
            rows = json.loads(row[0])
            return {'revision': version, 'generation': state['generation'],
                    'layout': json.loads(rows.get('canvas_layout', '{}')),
                    'configs': {name[len('tool_config:'):]: json.loads(value) for name, value in rows.items()
                                if name.startswith('tool_config:')}}
        if revision != version or generation != state['generation']:
            raise CanvasConflict('画布已变更，请重新打开后再操作')
        if document is None:
            conn.execute('DELETE FROM config WHERE key=?', (key,))
            del state['names'][target]
            _put(conn, INDEX, json.dumps(state))
        else:
            rows = {'canvas_layout': json.dumps(document['layout'])}
            rows.update({'tool_config:' + name: json.dumps(value) for name, value in document['configs'].items()})
            _put(conn, key, json.dumps(rows))
        return {'library': public_state(state)}
