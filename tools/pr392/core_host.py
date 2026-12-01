"""Real Core inspection router + DDS bridge, isolated integration host.
This deliberately exercises the production data plane, not full start.py lifecycle.
"""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import ros2_bridge
from api import inspection
ROOT=Path('/src392')
@asynccontextmanager
async def lifespan(app):
    ros2_bridge.start(asyncio.get_running_loop())
    for k in ('a','b'):
        inspection._topic_registry['/pr392/'+k]={'format':'image/jpeg','mcp_id':'pr392','registered_at':0}
    yield
    ros2_bridge.stop()
app=FastAPI(lifespan=lifespan)
app.include_router(inspection.ws_router)
app.include_router(inspection.router,prefix='/api')
@app.get('/control/{key}/{mode}')
def control(key:str,mode:str):
    assert key in ('a','b') and mode in ('start','stop','bad')
    Path('/tmp/pr392/'+key).write_text(mode)
    return {'ok':True}
@app.get('/js/monitor-dashboard.js')
def dashboard():
    code=(ROOT/'web/js/monitor-dashboard.js').read_text()
    code=code.replace("import { RENDERERS }        from './renderers/registry.js';", "import { CameraRenderer } from './renderers/camera.js'; const RENDERERS=[CameraRenderer];")
    code+='\nexport function fixture(){_grid=document.getElementById("monitor-dashboard-grid");_createCard("/pr392/a","image/jpeg","online",0,0,2,2);_createCard("/pr392/b","image/jpeg","online",2,0,2,2);} export function reconnect(){_cards.get("/pr392/a").ws.close();}\n'
    return Response(code,media_type='text/javascript')
@app.get('/')
def index():
    return Response('''<meta charset="utf-8"><link rel="stylesheet" href="/css/style.css"><style>body{display:block;padding:20px}#monitor-dashboard-grid{display:grid;grid-template-columns:repeat(4,1fr);grid-auto-rows:160px;gap:12px}</style><h2>PR392 SOFTWARE TEST INPUT — ROS → Core inspection → Browser</h2><div id="monitor-dashboard-grid"></div><script type="module">import {fixture,deactivate,reconnect} from '/js/monitor-dashboard.js';fixture();window.stopMonitor=deactivate;window.reconnect=reconnect;window.ready=true;</script>''',media_type='text/html')
app.mount('/',StaticFiles(directory=ROOT/'web'))
