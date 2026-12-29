import os
import pathlib
import sys
import tempfile

import fastapi
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'test.db'))

import config
from api import canvas


def test_editor_handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DB_PATH', str(tmp_path / 'core.db'))
    monkeypatch.setattr(canvas, '_editor_session', None)
    monkeypatch.setattr(canvas, '_broadcast', lambda event: None)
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
    assert client.get('/canvas/layout').json()['data'] == original
    assert client.put('/canvas/tool-config/display/text/screen', json={'label': '旧'}).status_code == 409
    assert client.post('/canvas/layout', json={'session_id': 'session'}).status_code == 409
    show = client.post('/canvas/library', json={**params, 'action': 'switch', 'target': 'showroom',
                                               'generation': dev['generation']}).json()['library']
    assert client.post('/canvas/layout', json={'session_id': 'session', 'generation': show['generation']}).status_code == 409
    assert client.get('/canvas/layout').json()['data'] == original
