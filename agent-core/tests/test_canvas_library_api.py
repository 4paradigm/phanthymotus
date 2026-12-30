import asyncio
import os
import pathlib
import sys
import tempfile
from unittest.mock import AsyncMock

import fastapi
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import config
from api import canvas
from canvas_config_keys import tool_config_key


@pytest.fixture(autouse=True)
def isolated_canvas(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DB_PATH', str(tmp_path / 'core.db'))
    monkeypatch.setattr(canvas, '_editor_session', None)
    monkeypatch.setattr(canvas, '_broadcast', lambda event: None)


def test_editor_handoff():
    app = fastapi.FastAPI()
    app.include_router(canvas.router)
    client = TestClient(app)
    original = {'cards': [{'id': 'screen', 'mcpId': 'display', 'toolName': 'text'}]}
    config.main['canvas_layout'] = original
    params = {'action': 'copy', 'name': '开发', 'session_id': 'session', 'generation': ''}
    assert client.post('/canvas/library', json=params).status_code == 423
    assert client.post('/canvas/claim-edit', json={'session_id': 'session'}).status_code == 200
    config.main['core'] = {'project_running': True}
    assert client.post('/canvas/library', json=params).status_code == 409
    config.main['core'] = {'project_running': False}
    config.main['canvas_stop_pending'] = True
    assert client.post('/canvas/library', json=params).status_code == 409
    config.main['canvas_stop_pending'] = False
    dev = client.post('/canvas/library', json=params).json()['library']
    assert dev['protected'] is False
    assert client.get('/canvas/layout').json()['data'] == original
    stale = client.put('/canvas/tool-config/display/text/screen', json={'label': '旧'})
    assert stale.status_code == 409 and '请刷新' in stale.json()['detail']
    assert client.post('/canvas/layout', json={'session_id': 'session'}).status_code == 409
    show = client.post('/canvas/library', json={**params, 'action': 'switch', 'target': 'showroom',
                                               'generation': dev['generation']}).json()['library']
    assert client.post('/canvas/layout', json={'session_id': 'session', 'generation': show['generation']}).status_code == 409
    assert client.get('/canvas/layout').json()['data'] == original
    assert show['protected'] and show['active'] in show['protected_ids']
    from api import solutions
    app.include_router(solutions.router)
    result = client.post('/solutions/apply', json={'confirm': True, 'session_id': 'session',
        'generation': show['generation'], 'includes': ['canvas'], 'payload': {'formatVersion': 1}})
    assert result.json() == {'code': 409, 'error': '展厅原版已保护，请先另存为开发画布'}
    assert client.get('/canvas/layout').json()['data'] == original


def test_offline_edit_and_delete_never_touch_live_canvas_or_stop_receipt(monkeypatch):
    from api import config as project
    app = fastapi.FastAPI()
    app.include_router(canvas.router)
    client = TestClient(app)
    session = {'session_id': 'session'}
    assert client.post('/canvas/claim-edit', json=session).is_success
    card = {'id': 'a', 'mcpId': 'missing', 'toolName': 'screen'}
    config.main['canvas_layout'] = {'cards': [card]}
    config.main['tool_config:missing:screen'] = {'label': '展厅'}
    config.main['canvas_stop_pending'] = {'cards': [card]}
    stop = AsyncMock(side_effect=AssertionError('offline request touched a device'))
    monkeypatch.setattr(project, 'stop_cards', stop)
    def library(action, generation, **options):
        return client.post('/canvas/library', json={**session, 'action': action, 'generation': generation, **options})
    saved = library('snapshot', '', name='开发').json()['library']
    target = next(key for key, name in saved['names'].items() if name == '开发')
    path = f'/canvas/library/{target}/offline'
    draft = client.get(path).json()
    payload = {**session, **draft, 'layout': {'cards': []}, 'configs': {'missing:screen': {'label': '开发'}}}
    assert client.put(path, json={**payload, 'session_id': 'other'}).status_code == 423
    assert client.put(path, json=payload).is_success
    assert client.get(path).json()['configs'] == payload['configs']
    assert client.request('DELETE', path, json=payload).status_code == 409
    assert library('switch', saved['generation'], target=target).status_code == 409
    assert config.main['canvas_layout'] == {'cards': [card]}
    assert config.main['tool_config:missing:screen'] == {'label': '展厅'}
    assert config.main['canvas_stop_pending'] == {'cards': [card]}
    stop.assert_not_awaited()

    show_path = '/canvas/library/showroom/offline'
    assert client.request('DELETE', show_path, json=payload).status_code == 409
    config.main['canvas_stop_pending'] = False
    stop.side_effect = None
    stop.return_value = [{'ok': True}]
    assert library('switch', saved['generation'], target=target).is_success
    assert config.main['canvas_layout'] == payload['layout']
    assert config.main['tool_config:missing:screen'] == {'label': '开发'}
    assert client.request('DELETE', path, json=payload).status_code == 409
    showroom = {**client.get(show_path).json(), **session}
    assert client.put(show_path, json={**showroom, 'layout': {'cards': []}}).is_success
    showroom = {**client.get(show_path).json(), **session}
    deleted = client.request('DELETE', show_path, json=showroom).json()['library']
    assert 'showroom' not in deleted['names'] and 'canvas_library:showroom' not in config.main
    assert library('snapshot', deleted['generation'], name='展厅').is_success


@pytest.mark.parametrize('instance_id', ['', 'screen'], ids=['shared', 'instance'])
def test_delete_tool_config_only_changes_current_development_copy(instance_id):
    app = fastapi.FastAPI()
    app.include_router(canvas.router)
    client = TestClient(app)
    path = '/canvas/tool-config/display/text' + (f'/{instance_id}' if instance_id else '')
    original = {'label': '展厅'}
    config.main[tool_config_key('display', 'text', instance_id)] = original
    session = {'session_id': 'session'}
    assert client.post('/canvas/claim-edit', json=session).status_code == 200
    dev = client.post('/canvas/library', json={**session, 'action': 'copy', 'name': '开发',
                                               'generation': ''}).json()['library']
    stale = client.delete(path)
    assert stale.status_code == 409 and '请刷新' in stale.json()['detail']
    assert client.get(path).json()['data'] == original
    assert client.delete(path, params={'generation': dev['generation']}).status_code == 200
    assert client.get(path).json()['data'] is None

    show = client.post('/canvas/library', json={**session, 'action': 'switch', 'target': 'showroom',
                                                'generation': dev['generation']}).json()['library']
    stale = client.delete(path, params={'generation': dev['generation']})
    assert stale.status_code == 409 and '请刷新' in stale.json()['detail']
    protected = client.delete(path, params={'generation': show['generation']})
    assert protected.status_code == 409 and '请先另存为开发画布' in protected.json()['detail']
    assert client.get(path).json()['data'] == original


@pytest.mark.parametrize('fails', [False, True])
async def test_switch_waits_for_layout_save(monkeypatch, fails):
    from api import config as project
    await canvas.claim_edit({'session_id': 'session'})
    entered, finish = asyncio.Event(), asyncio.Event()

    async def cleanup(*args):
        entered.set()
        await finish.wait()
        if fails:
            raise RuntimeError('save failed')

    monkeypatch.setattr(project, 'stop_removed_cards', cleanup)
    change = canvas.CanvasChange(action='copy', name='开发', session_id='session', generation='')
    save = asyncio.create_task(canvas.save_layout(canvas.CanvasLayout(session_id='session')))
    await asyncio.wait_for(entered.wait(), 2)
    with pytest.raises(fastapi.HTTPException, match='仍在保存'):
        await canvas.change_canvas(change)
    finish.set()
    if fails:
        with pytest.raises(RuntimeError, match='save failed'):
            await save
    else:
        await save
    assert (await canvas.change_canvas(change))['code'] == 200


@pytest.mark.parametrize('interrupted', [False, True], ids=['device-timeout', 'restart'])
async def test_unconfirmed_stop_is_retryable(monkeypatch, interrupted):
    from api import config as project, motus_stream
    monkeypatch.setattr(motus_stream, 'push_event', AsyncMock())
    monkeypatch.setattr(project, '_stop_setup_task', None)
    monkeypatch.setattr(project, '_stop_teardown_task', None)
    card = {'mcpId': 'device', 'toolName': 'sensor', 'id': 'a'}
    config.main['canvas_layout'] = {'cards': [card]}
    await canvas.claim_edit({'session_id': 'session'})
    change = canvas.CanvasChange(action='copy', name='开发', session_id='session', generation='')
    entered, finish = asyncio.Event(), asyncio.Event()

    async def stop(cards, progress):
        assert cards == [card] and progress
        entered.set()
        await finish.wait()
        return [{'ok': False, 'tool': 'sensor', 'card_id': 'a', 'error': 'timeout'}]

    monkeypatch.setattr(project, 'stop_cards', stop)
    await project.api_stop_project()
    await asyncio.wait_for(entered.wait(), 2)
    with pytest.raises(fastapi.HTTPException, match='正在停止'):
        await canvas.change_canvas(change)
    if interrupted:
        project._stop_teardown_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await project._stop_teardown_task
        project._stop_setup_task = project._stop_teardown_task = None
    else:
        finish.set()
        await project._stop_teardown_task
    config.main['canvas_layout'] = {'cards': []}
    with pytest.raises(fastapi.HTTPException, match='重试停止') as conflict:
        await canvas.change_canvas(change)
    assert conflict.value.headers['X-Canvas-Stop-State'] == 'unconfirmed'
    assert 'device / sensor' in conflict.value.detail
    retry = AsyncMock(return_value=[{'ok': True}])
    monkeypatch.setattr(project, 'stop_cards', retry)
    await project.api_stop_project()
    await project._stop_teardown_task
    retry.assert_awaited_once_with([card], progress=True)
    assert (await canvas.change_canvas(change))['code'] == 200


async def test_restart_with_empty_stop_receipt_requires_retry(monkeypatch):
    from api import config as project, motus_stream
    monkeypatch.setattr(project, '_stop_setup_task', None)
    monkeypatch.setattr(project, '_stop_teardown_task', None)
    monkeypatch.setattr(config, 'volatile_stop', None)
    monkeypatch.setattr(motus_stream, 'push_event', AsyncMock())
    config.persist_project_stop({'cards': []})
    await canvas.claim_edit({'session_id': 'session'})
    change = canvas.CanvasChange(action='copy', name='开发', session_id='session', generation='')

    with pytest.raises(fastapi.HTTPException, match='重试停止') as conflict:
        await canvas.change_canvas(change)
    assert conflict.value.status_code == 409
    assert conflict.value.headers['X-Canvas-Stop-State'] == 'unconfirmed'
    assert '检查设备连接' not in conflict.value.detail
    await project.api_stop_project()
    await project._stop_teardown_task
    assert config.main['canvas_stop_pending'] is False
    assert (await canvas.change_canvas(change))['code'] == 200


def test_qq_wiring_obeys_same_protection_as_web():
    from channel import qq_canvas
    from canvas_library import change, public_state
    assert not public_state(canvas.library_state())['protected']
    assert qq_canvas.wire('legacy', notify=False)
    original = config.main['canvas_layout']
    dev = change(config._get_conn(), '', 'copy', '开发')
    assert not public_state(dev)['protected']
    assert qq_canvas.wire('development', notify=False)
    show = change(config._get_conn(), dev['generation'], 'switch', target='showroom')
    assert public_state(show)['protected']
    assert not qq_canvas.wire('new-channel', notify=False)
    assert config.main['canvas_layout'] == original


async def test_switch_keeps_original_until_departing_device_confirms(monkeypatch):
    from api import mcp_manage
    card = {'id': 'screen', 'mcpId': 'display', 'toolName': 'text'}
    config.main['canvas_layout'] = {'cards': [card]}
    await canvas.claim_edit({'session_id': 'session'})
    req = canvas.CanvasChange(action='new', name='空白', session_id='session', generation='')
    stop = AsyncMock(side_effect=[TimeoutError(), {'code': 200, 'data': {'state': 'idle'}}])
    monkeypatch.setattr(mcp_manage, 'mcp_call_tool', stop)
    with pytest.raises(fastapi.HTTPException, match='仍在原画布'):
        await canvas.change_canvas(req)
    assert config.main['canvas_layout'] == {'cards': [card]}
    assert canvas.library_state()['generation'] == ''
    assert (await canvas.change_canvas(req))['code'] == 200
    assert stop.await_count == 2
    for call in stop.await_args_list:
        device, request = call.args
        assert (device, request.tool, request.arguments) == ('display', 'text', {'action': 'stop', 'instance_id': 'screen'})


async def test_never_deployed_card_can_be_removed_from_copy_without_editing_showroom():
    card = {'id': 'screen', 'mcpId': 'missing-display', 'toolName': 'text'}
    original = {'cards': [card]}
    config.main['services'] = {'mcp': []}
    config.main['canvas_layout'] = original
    await canvas.claim_edit({'session_id': 'session'})

    async def change(action, generation, **options):
        request = canvas.CanvasChange(action=action, generation=generation, session_id='session', **options)
        return (await canvas.change_canvas(request))['library']

    with pytest.raises(fastapi.HTTPException, match='另存为开发副本') as blocked:
        await change('new', '', name='空白')
    assert blocked.value.status_code == 409 and 'missing-display / text' in blocked.value.detail
    assert config.main['canvas_layout'] == original
    dev = await change('copy', '', name='开发')
    assert config.main['canvas_layout'] == original
    await canvas.save_layout(canvas.CanvasLayout(session_id='session', generation=dev['generation'], cards=[]))
    blank = await change('new', dev['generation'], name='空白')
    show = await change('switch', blank['generation'], target='showroom')
    assert show['protected'] and config.main['canvas_layout'] == original


async def test_snapshot_after_failed_stop_does_not_activate_or_discard_receipt(monkeypatch):
    from api import config as project, motus_stream
    monkeypatch.setattr(motus_stream, 'push_event', AsyncMock())
    card = {'id': 'screen', 'mcpId': 'missing-display', 'toolName': 'text'}
    original = {'cards': [card]}
    key = tool_config_key('missing-display', 'text', 'screen')
    config.main[key] = {'label': '展厅'}
    config.main['services'] = {'mcp': []}
    config.main['canvas_layout'] = original
    await canvas.claim_edit({'session_id': 'session'})
    async def change(action, generation='', **options):
        return (await canvas.change_canvas(canvas.CanvasChange(
            action=action, session_id='session', generation=generation, **options)))['library']

    await project._do_stop_project()
    with pytest.raises(fastapi.HTTPException, match='重试停止'):
        await change('copy', name='开发')
    saved = await change('snapshot', name='开发')
    copy_id = next(key for key, name in saved['names'].items() if name == '开发')
    assert saved['active'] == 'showroom' and saved['protected']
    assert config.main['canvas_layout'] == original and config.main[key] == {'label': '展厅'}
    await project._do_stop_project()
    assert config.main['canvas_stop_pending'] == {'cards': [card]}
    for action, options in [('new', {'name': '空白'}), ('switch', {'target': copy_id})]:
        with pytest.raises(fastapi.HTTPException, match='重试停止'):
            await change(action, saved['generation'], **options)

    from api import mcp_manage
    monkeypatch.setattr(mcp_manage, 'mcp_call_tool', AsyncMock(return_value={'code': 200, 'data': {'state': 'idle'}}))
    await project._do_stop_project()
    active = await change('switch', saved['generation'], target=copy_id)
    assert active['active'] == copy_id and not active['protected']
    assert config.main['canvas_layout'] == original and config.main[key] == {'label': '展厅'}


async def test_switch_unblocks_after_config_timeout(monkeypatch):
    from api import mcp_manage
    import tool_config
    started = asyncio.Event()
    async def hang(*args):
        started.set()
        await asyncio.Event().wait()
    events = []
    monkeypatch.setattr(canvas, '_broadcast', events.append)
    monkeypatch.setattr(tool_config, 'find_tool', lambda *_: {})
    monkeypatch.setattr(tool_config, 'plan_config_calls', lambda *_: [({'mode': 'on'}, {})])
    monkeypatch.setattr(mcp_manage, 'mcp_call_tool', hang)
    monkeypatch.setattr(canvas, 'CONFIG_PUSH_TIMEOUT_S', 0.1)
    await canvas.claim_edit({'session_id': 'session'})
    canvas.apply_tool_config('device', 'sensor', {'mode': 'on'})
    await asyncio.wait_for(started.wait(), 1)
    req = canvas.CanvasChange(action='new', name='开发', session_id='session', generation='')
    with pytest.raises(fastapi.HTTPException, match='仍在保存'):
        await canvas.change_canvas(req)
    await asyncio.wait_for(asyncio.gather(*canvas._config_tasks), 1)
    assert any(event['type'] == 'tool_config_timeout' for event in events)
    assert (await canvas.change_canvas(req))['code'] == 200
