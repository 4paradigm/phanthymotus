"""Real ROS publisher -> real Core -> production Monitor module in Edge."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parent
with sync_playwright() as p:
 browser=p.chromium.launch(channel='msedge',headless=True)
 page=browser.new_page(ignore_https_errors=True,viewport={'width':1400,'height':1000})
 errors=[];page.on('pageerror',lambda e: errors.append(str(e)))
 def setup():
  page.goto('https://localhost:18426/api/topics')
  page.evaluate('''async()=>{
   document.body.innerHTML='<link rel="stylesheet" href="/css/style.css"><h2>PR424 software-only ROS inputs — isolated local Core</h2><div id="monitor-dashboard-grid"></div>';
   window.sockets=[]; const WS=window.WebSocket;
   window.WebSocket=class extends WS {constructor(...args){super(...args);sockets.push(this)}};
   window.urls=new Set();const create=URL.createObjectURL.bind(URL),revoke=URL.revokeObjectURL.bind(URL);
   URL.createObjectURL=b=>{const u=create(b);urls.add(u);return u};URL.revokeObjectURL=u=>{urls.delete(u);revoke(u)};
   const im=document.createElement('script');im.type='importmap';im.textContent=JSON.stringify({imports:{three:'https://cdn.jsdelivr.net/npm/three@0.164/build/three.module.js','three/addons/':'https://cdn.jsdelivr.net/npm/three@0.164/examples/jsm/'}});document.head.append(im);window.monitor=await import('/js/monitor-dashboard.js');monitor.activate();
  }''')
 setup()
 page.evaluate('''async()=>{
 const post=(path,data)=>fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}).then(r=>r.json());
 await post('/api/canvas/claim-edit',{session_id:'pr424-test'});
 const result=await post('/api/canvas/layout',{session_id:'pr424-test',cards:[{id:'pr424',mcpId:'software-test',toolName:'synthetic',topicOut:['png','jpeg','depth','fields'].map(n=>({topic:'/pr424/'+n}))}]});
 if(result.code!==200)throw Error(JSON.stringify(result));monitor.deactivate();monitor.activate();
 }''')
 png='[data-topic="/pr424/png"] img'
 page.wait_for_function('''()=>document.querySelector('[data-topic="/pr424/png"] img')?.naturalWidth===320''')
 page.wait_for_function('''()=>document.querySelector('[data-topic="/pr424/jpeg"] img')?.naturalWidth===320''')
 page.wait_for_function('''()=>{const c=document.querySelector('[data-topic="/pr424/depth"] canvas');return c&&c.getContext('2d').getImageData(0,0,1,1).data[3]===255}''')
 page.locator('[data-topic="/pr424/fields"] [data-mode="kv"]').click()
 # Observe a full publish cycle including omitted status preservation and scalar -> object.
 for keys in [['status','measurement.min','measurement.max'],['status','measurement.min'],['status','measurement'],['status','measurement.max']]:
  page.wait_for_function('''expected=>{const keys=[...document.querySelectorAll('[data-topic="/pr424/fields"] .kv-key')].map(e=>e.textContent).sort();return JSON.stringify(keys)===JSON.stringify(expected.sort())}''',arg=keys,timeout=20000)
 page.evaluate('window.scrollTo(0,0)');page.screenshot(path=str(root/'ros-core-monitor.png'),full_page=True)
 before=page.evaluate('sockets.length')
 page.evaluate('sockets.filter(s=>s.url.endsWith("/pr424/png")).forEach(s=>s.close())')
 page.wait_for_function('(n)=>sockets.length>n',arg=before,timeout=12000)
 page.wait_for_function('''()=>sockets.filter(s=>s.url.endsWith('/pr424/png')).at(-1)?.readyState===1''')
 setup() # Real navigation/refresh; Monitor rebuilds persisted layout and gets cached/live frames.
 page.wait_for_function('''()=>document.querySelector('[data-topic="/pr424/png"] img')?.naturalWidth===320''')
 page.evaluate('monitor.deactivate()')
 page.wait_for_function('()=>sockets.every(s=>s.readyState===3)&&urls.size===0')
 assert not errors,errors
 (root/'browser-result.json').write_text(json.dumps({'png':True,'jpeg':True,'depth':True,'fieldTransitions':True,'refresh':True,'websocketReconnect':True,'socketAndBlobCleanup':True,'pageErrors':errors},indent=2))
 browser.close()
