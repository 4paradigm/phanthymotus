"""Full Core application, with test-only registration and page/control routes."""
import asyncio
from contextlib import asynccontextmanager
import start
import core_host
from api import inspection
app=start.app
original=app.router.lifespan_context
@asynccontextmanager
async def lifespan(app):
    async with original(app):
        for k in ('a','b'):
            inspection._topic_registry['/pr392/'+k]={'format':'image/jpeg','mcp_id':'pr392','registered_at':0}
        yield
app.router.lifespan_context=lifespan
routes=[r for r in core_host.app.routes if getattr(r,'path','') in ('/','/js/monitor-dashboard.js','/control/{key}/{mode}')]
app.router.routes[0:0]=routes
