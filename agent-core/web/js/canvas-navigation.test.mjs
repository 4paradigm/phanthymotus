import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8');
const handlers = source.slice(source.indexOf('let _navGesture ='),source.indexOf('async function _executeCard('))
  + source.slice(source.indexOf('function _formatCallResult('),source.indexOf('function _showResult('));

function fixture(inputOnly=false) {
  const events = {}, requests = [], responses = [];
  let timer;
  function control(name) {
    return {disabled:false, addEventListener(type,f){ events[name+type]=f; },
      setAttribute(k,v){ assert.equal(k,'aria-pressed'); this.pressed=v; }};
  }
  const button=control('hold'), stop=control('stop');
  const fields={'.canvas-nav-switch':button,'.canvas-nav-stop':stop,
    '[data-key="action"]':{value:'navigate_to'},'[data-key="target"]':{value:'desk'}};
  const el={...control('card'),isConnected:true,querySelector:k=>fields[k],contains:()=>false};
  const env={_projectRunning:true,_isEditor:true,_clearing:false,
    window:control('window'),document:{...control('doc'),hidden:false,hasFocus:()=>true},
    setTimeout:f=>(timer=f),clearTimeout:()=>{timer=null;}, performance,AbortSignal,
    _ensureEdit:async()=>true, _showToast(){}, _showResult(_,text,error){responses.push({text,error});},
    fetch(url,opts) {
      assert.equal(url,'/api/mcp/site/call');
      return new Promise((resolve,reject)=>requests.push({...JSON.parse(opts.body),reject,
        reply(data){resolve({ok:true,json:async()=>({code:200,data:[{text:JSON.stringify(data)}]})});}}));
    }};
  runInNewContext(handlers,env);
  if (inputOnly) fields['[data-key="action"]'].value='navigation_status';
  const launch=env._bindNavRequest(el,'site',inputOnly);
  const key={code:'Space',isTrusted:true,preventDefault(){}};
  return {el,button,requests,responses,events,env,launch,
    down:props=>events.holdkeydown({...key,...props}),up:()=>events.windowkeyup(key),tick:()=>timer()};
}
const settle=()=>new Promise(resolve=>setImmediate(resolve));
const held=n=>({state:'holding',canvas_challenge:n.repeat(32)});

test('show a real confirmation request without submitting a decision',async()=>{
  const f=fixture();
  f.down();
  f.requests[0].reply(held('a'));
  await settle();
  f.launch();
  f.tick();
  f.requests[1].reply({...held('b'),state:'running',decision:'not_requested'});
  await settle();
  assert.match(f.button.textContent,/暂勿确认/);
  for (const [index,decision,expected] of [[2,'pending',/独立输入端/],[3,'accepted',/目标已确认/]]) {
    f.tick();
    assert.deepEqual(Object.keys(f.requests[index].arguments).sort(),['action','canvas_challenge']);
    assert.equal(f.requests[index].arguments.action,'canvas_hold');
    f.requests[index].reply({...held('c'),decision});
    await settle();
    assert.match(f.button.textContent,expected);
  }
  f.up();
  assert.equal(f.requests[4].arguments.action,'stop_navigation');
});

test('a suspended page cannot finish the initial binding after resuming',async()=>{
  const f=fixture();
  let now=0;
  f.env.performance={now:()=>now};
  f.down();
  f.requests[0].reply({state:'waiting_assignment',motion_authorized:false});
  await settle();
  now=1500;
  f.tick();
  assert.deepEqual(f.requests[1].arguments,{action:'stop_navigation'});
});

test('an early click is discarded during binding, never queued',async()=>{
  const f=fixture();
  f.down();
  f.requests[0].reply({state:'waiting_assignment',motion_authorized:false});
  await settle();
  f.launch();
  f.tick();
  assert.deepEqual(f.requests[1].arguments,{action:'canvas_hold',canvas_challenge:'begin'});
  f.requests[1].reply(held('a'));
  await settle();
  f.tick();
  assert.deepEqual(f.requests[2].arguments,{action:'canvas_hold',canvas_challenge:'a'.repeat(32)});
  f.requests[2].reply({state:'waiting_assignment',motion_authorized:false});
  await settle();
  assert.deepEqual(f.requests[3].arguments,{action:'stop_navigation'});
});

test('Escape invalidates even a queued launch and a delayed reply cannot restart it',async()=>{
  const f=fixture();
  const escape=()=>f.events.windowkeydown({code:'Escape',isTrusted:true});
  escape();
  f.down();
  f.requests[0].reply(held('a'));
  await settle();
  f.tick();
  f.launch();
  escape();
  escape();
  f.up();
  assert.deepEqual(f.requests.map(r=>r.arguments.action),['canvas_hold','canvas_hold','stop_navigation']);
  f.requests[1].reply(held('b'));
  f.requests[2].reply({state:'released'});
  await settle();
  f.launch();
  assert.equal(f.requests.length,3);
  assert.equal(f.button.pressed,'false');
});

test('input-only gestures cannot submit goals or stop a live assignment',async()=>{
  const f=fixture(true);
  f.down();
  f.requests[0].reply({...held('a'),state:'input_only',input_state:'receiving',
    motion_authorized:false,samples:1});
  await settle();
  f.launch();
  f.tick();
  assert.deepEqual(f.requests[1].arguments,{action:'canvas_hold',canvas_challenge:'a'.repeat(32)});
  f.up();
  assert.deepEqual(f.requests[2].arguments,{action:'canvas_hold',canvas_challenge:'release'});
  f.requests[2].reply({state:'input_only',input_state:'released',motion_authorized:false,
    samples:2,max_gap_ms:35});
  await settle();
  assert.match(f.responses[0].text,/35 ms。未授权运动/);
});

test('synthetic, auto-repeat, inactive and unheld clicks do not send',()=>{
  const f=fixture();
  f.launch();
  f.down({isTrusted:false});
  f.down({repeat:true});
  f.env._projectRunning=false;
  f.down();
  assert.equal(f.requests.length,0);
});

test('hold is not a target, separate execute is single use, release wins in flight',async()=>{
  const f=fixture();
  f.down();
  assert.deepEqual(f.requests[0].arguments,{action:'canvas_hold',canvas_challenge:'begin'});
  f.requests[0].reply(held('a'));
  await settle();
  f.tick();
  assert.deepEqual(f.requests[1].arguments,{action:'canvas_hold',canvas_challenge:'a'.repeat(32)});
  f.requests[1].reply(held('b'));
  await settle();
  f.launch();
  f.launch();
  f.tick();
  assert.deepEqual(f.requests[2].arguments,{action:'navigate_to',target:'desk',canvas_challenge:'b'.repeat(32)});
  f.up();
  assert.deepEqual(f.requests[3].arguments,{action:'stop_navigation'});
  f.requests[3].reply({state:'released',standstill_verified:false});
  f.requests[2].reply({...held('c'),state:'running'});
  await settle();
  assert.equal(f.responses.length,1);
  assert.match(f.responses[0].text,/核对底盘停稳/);
  assert.equal(f.button.pressed,'false');
});

test('focus, visibility, edits and page loss revoke without waiting for a pulse',async()=>{
  for (const event of ['windowblur','windowpagehide','docvisibilitychange','cardchange','cardfocusout']) {
    const f=fixture();
    f.down();
    f.events[event]({});
    f.up();
    assert.equal(f.requests.length,2);
    assert.deepEqual(f.requests[1].arguments,{action:'stop_navigation'});
    f.requests[1].reply({state:'error',reason:'unconfirmed'});
    await settle();
    assert.equal(f.responses[0].error,true);
  }
});

test('disconnect cannot cause a retry or a queued target',async()=>{
  const f=fixture();
  f.down();
  f.requests[0].reject(new Error('offline'));
  await settle();
  f.launch();
  assert.equal(f.requests.length,2);
  assert.deepEqual(f.requests[1].arguments,{action:'stop_navigation'});
  f.requests[1].reject(new Error('offline'));
  await settle();
  assert.match(f.responses[0].text,/停止未确认/);
});

test('editor loss, hidden or removed card prevents the next heartbeat',async()=>{
  for (const where of ['_isEditor','_projectRunning','isConnected']){
    const f=fixture();
    f.down();
    f.requests[0].reply(held('a'));
    await settle();
    (where==='isConnected'?f.el:f.env)[where]=false;
    f.tick();
    assert.deepEqual(f.requests[1].arguments,{action:'stop_navigation'});
  }
});
