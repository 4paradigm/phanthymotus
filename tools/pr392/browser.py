from pathlib import Path
from playwright.sync_api import sync_playwright, expect
import json, os
BASE=os.environ.get('PR392_BASE','http://127.0.0.1:16392')
OUT=Path(__file__).parent/'evidence';OUT.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    page=browser.new_page(viewport={'width':1200,'height':900})
    errors=[];frames=[]
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('websocket',lambda ws: ws.on('framereceived', lambda data: frames.append(data if isinstance(data,str) else 'binary')))
    def mode(k,m): page.request.get(BASE+'/control/'+k+'/'+m)
    mode('a','stop');mode('b','start')
    page.goto(BASE);page.wait_for_function('window.ready')
    a=page.locator('[data-topic="/pr392/a"]');b=page.locator('[data-topic="/pr392/b"]')
    page.wait_for_timeout(11000)
    expect(a.locator('.monitor-card-empty')).to_be_visible();expect(a.locator('.monitor-video-stale')).to_be_hidden()
    print('PASS initial waiting with real Core heartbeats',flush=True)
    mode('a','start');expect(a.locator('.monitor-card-empty')).to_be_hidden(timeout=7000)
    page.screenshot(path=str(OUT/'normal.png'))
    mode('a','stop');page.wait_for_timeout(11000)
    expect(a.locator('.monitor-video-stale')).to_be_visible();expect(b.locator('.monitor-video-stale')).to_be_hidden()
    assert a.locator('img').evaluate('(e)=>e.naturalWidth')>0
    assert any('ping' in f for f in frames)
    page.screenshot(path=str(OUT/'stale.png'));print('PASS stopped with heartbeats, retention, independent cards',flush=True)
    mode('a','bad');page.wait_for_timeout(2000);expect(a.locator('.monitor-video-stale')).to_be_visible()
    mode('a','start');expect(a.locator('.monitor-video-stale')).to_be_hidden(timeout=7000)
    mode('a','bad');page.wait_for_timeout(11000);expect(a.locator('.monitor-video-stale')).to_be_visible()
    assert a.locator('img').evaluate('(e)=>e.naturalWidth')>0
    page.screenshot(path=str(OUT/'corrupt.png'));print('PASS bad frames do not renew freshness',flush=True)
    mode('a','start');expect(a.locator('.monitor-video-stale')).to_be_hidden(timeout=7000)
    page.evaluate('window.reconnect()');page.wait_for_timeout(7000)
    expect(a.locator('.monitor-video-stale')).to_be_hidden();assert a.locator('img').evaluate('(e)=>e.naturalWidth')>0
    page.reload();page.wait_for_function('window.ready');expect(page.locator('[data-topic="/pr392/a"] .monitor-card-empty')).to_be_hidden(timeout=7000)
    page.screenshot(path=str(OUT/'recovered.png'))
    page.evaluate('window.stopMonitor()');page.wait_for_timeout(11000);assert page.locator('.monitor-card').count()==0
    assert not errors,errors
    (OUT/'browser.json').write_text(json.dumps({'page_errors':errors,'binary_frames':frames.count('binary'),'heartbeats':sum('ping' in f for f in frames),'checks':'waiting normal stop heartbeat corrupt recovery multicard refresh reconnect deactivate'},indent=2))
    print('PASS recovery, reconnect, refresh, deactivate; no page errors',flush=True)
    browser.close()
