/**
 * canvas.js — Orchestration canvas with zoom/pan support.
 *
 * Architecture:
 *   #canvas-area  (overflow:hidden, captures wheel/pointer events)
 *     └─ #canvas-viewport  (transform: translate(tx,ty) scale(zoom))
 *          └─ .canvas-card  (positioned absolute, in world-space coords)
 *
 * Zoom: mouse wheel (centered on cursor), +/− buttons
 * Pan:  middle-button drag OR space+drag
 * Cards: pointer-capture drag within viewport (world coords)
 */

import { showToast } from './toast.js';
import { canvasDrafts } from './canvas-drafts.js';

import { showTopicDetail } from './detail-panel.js';
import { showToolDetail, isToolConfigured, isInstanceConfigured, openInstanceConfigModal, hasSharedRequired, refreshToolConfigs } from './sidebar.js';
import { startMicStream, stopMicStream, isMicActive, isMicSuspended } from './mic-stream.js';
import { startCameraStream, stopCameraStream, isCameraActive, warmPermission } from './camera-stream.js';
import { fetchInstanceConfig, micOptions, cameraOptions, describeMediaError } from './browser-source.js';
import { sessionCredential, sessionId } from './session.js';
import { getToken } from './auth.js';
// Shared with the monitor dashboard so both sides shape the `info` call the
// same way, and with api/config.py's _start_and_resolve so the canvas and the
// start agree about what a card consumes.
import { inputArgs, inputKey } from './topic-derive.js';
// **静态 import,不是 handler 里的 `await import()`。** 停止的那三个事件是同一毫秒
// 到的(backend 并行跑完健康的卡片),动态 import 的 then 要等一个微任务,于是
// `project_stop_begin` 还没建好状态,紧随其后的 project_stop_item 全被
// `if (_teardown)` 丢掉 —— 而 applyDone 把没有结果的项算作失败,界面于是报
// 「6 台设备未停止」,后端日志同时写着 3/6。真机上复现过一次。
import {
  newTeardown as _newTeardown, applyItem as _applyTeardownItem,
  applyDone as _applyTeardownDone, failedItems as _teardownFailed,
  chipLabel as _teardownLabel, autoHideMs as _teardownAutoHide,
  detailHtml as _teardownDetailHtml,
} from './teardown-chip.js';

let _canvasEl   = null;
let _viewport   = null;
let _emptyEl    = null;
let _zoomLabel  = null;
let _connSvg    = null;
let _cards      = [];   // [{ id, mcpId, toolName, driverName, x, y, el }]
let _allMcps    = [];

// ── Editor Lock ──────────────────────────────────────────────────────────────
// The session id comes from session.js (per-tab, see the rationale there) and is
// also sent on the /ws/motus connection — the backend releases this session's
// lock shortly after that socket drops, so closing/killing the tab frees the
// canvas without depending on an unload handler firing.
//
// The lock also expires after 60s of *idleness*, tab open or not. Holding it
// therefore means proving activity: _pingEdit below renews it from real user
// input. Nothing else may renew — a poll that renewed would make an open tab
// immortal, which is the bug this replaces.
const _sessionId = sessionId();
const _sessionCredential = sessionCredential();
let _isEditor = false;
let _currentEditor = null;  // session_id of current editor (null = no one)
let _editorInstance = null;
let _editorRevision = -1;
let _editorGeneration;
let _editorSyncing = false;
let _handoffLoad = null;
let _takeover = null;
let _takeoverDeadline = 0;
let _takeoverBusy = false;
const EDITOR_SAVE_TIMEOUT_MS = 4000;
let _takeoverChecked = false;
let _draftStore = null;
let _draftEditing = null;
let _switchingCanvas = false;
let _draftWriteFailed = false;
const _queuedDrafts = new Map();
let _handledTakeover = null;
const _pastEditorInstances = new Set();
let _clearing = false;
let _layoutGen = 0;  // bumped on every _reloadLayout; see _clearCanvas

function _canvasBusy() { return _switchingCanvas || _takeoverBusy; }

/**
 * Ensure current session holds the edit lock, auto-claiming it if free.
 * Returns true if editing may proceed, false if the canvas is occupied by
 * another session (in which case a toast + locked UI state is shown).
 */
async function _ensureEdit({ forClear = false } = {}) {
  if (_canvasBusy()) return false;
  if (_draftEditing) return true;
  if (_clearing && !forClear) {
    _showToast('正在清空画布，请稍候');
    return false;
  }
  if (_editorSyncing) return false;
  if (_isEditor) return true;
  const layoutAtClaim = _layoutGen;
  try {
    const resp = await fetch('/api/canvas/claim-edit', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: _sessionCredential }),
    });
    const data = await resp.json();
    if (resp.ok) {
      _applyEditorState(data, { announce: false });
      const mayEdit = _isEditor && !_draftEditing && !_canvasBusy()
        && _layoutGen === layoutAtClaim && (!_clearing || forClear);
      if (mayEdit) _showToast('已自动获取编辑权限');
      return mayEdit;
    }
    if ('editor' in data) _applyEditorState(data);
    _showToast('画布正被其他用户编辑，可申请接管');
    return false;
  } catch {
    _showToast('无法获取编辑权限，请检查网络');
    return false;
  }
}

// Thin wrapper over the shared implementation so every existing call site
// keeps working unchanged; the canvas still hosts its toast inside _canvasEl.
function _showToast(msg) {
  showToast(msg, _canvasEl);
}

// Connection state
let _connections = [];  // [{id, fromCardId, fromPortIdx, toCardId, toPortIdx, format, fromTopic}]
let _execConnections = []; // [{id, fromCardId, toCardId, toToolName, toMcpId}]
let _draggingConn = null; // {fromCardId, fromPortEl, format, topic, tempPath, type?}

// Live connector DOM, keyed by connection id. Connectors are updated in place
// rather than torn down and rebuilt on every redraw: a redraw runs on every
// pointermove of a card drag, and recreating the paths there dropped the
// :hover that was keeping the × button open and re-bound every listener 60x a
// second.
const _connEls = new Map();  // connId -> {hit, line, btn}

// Card being dragged right now (null when idle). The MCP poll must not swap
// card elements out from under an active pointer capture — see updateCanvasMcps.
let _draggingCardId = null;
let _mcpsPendingRefresh = false;

// Project run state.
//
// `_projectRunning` starts false, which is a guess, not knowledge — the real
// answer only arrives when /api/config/project-running resolves. The canvas
// meanwhile renders and becomes clickable: measured on Orin 5, cards and their
// × buttons are on screen at t=318ms and this is still false until t=470ms.
// Every edit guard reads it, so for that window all of them were open on a
// running project, and the operation went through in silence — a card delete
// claimed the edit lock, stopped the plugin instance, and saved the layout.
// The window has no upper bound: it is however long that request takes, and it
// is longest exactly when the machine is busy starting the project.
//
// `_projectStateKnown` closes it by separating "stopped" from "not yet known"
// and refusing edits for both.
let _projectRunning = false;
let _projectStateKnown = false;

export function isProjectRunning() { return _projectRunning; }

/** Cards on the canvas for this tool — `[{ id }]`, empty when there are none.
 *
 * The sidebar asks so it can step out of the way: once a tool has a card, that
 * card's dialog configures everything (tool-level fields included), and a
 * second entry point is how one card's settings and another's drift apart.
 * The sidebar's own form stays for the case it is the only one there is — a
 * tool with no card yet, which still has to be configurable before you can
 * usefully place one.
 */
export function cardsForTool(mcpId, toolName) {
  return _cards.filter(c => c.mcpId === mcpId && c.toolName === toolName)
               .map(c => ({ id: c.id }));
}

/** Why editing is refused right now, or '' when it is allowed. */
function _projectEditLockReason() {
  if (!_projectStateKnown) return '正在确认运行状态，请稍候重试';
  if (_projectRunning) return '请停止智能控制后修改';
  return '';
}

function _editLockReason() {
  return _clearing ? '正在清空画布，请稍候' : _draftEditing ? '' : _projectEditLockReason();
}

/**
 * Refuse an edit if the project is running — or if we cannot yet tell.
 *
 * Returns true when the caller must stop. Says so with a toast: these refusals
 * used to go only to _logActivity, which appends a line to the activity strip
 * at the bottom of the page, interleaved with the mcp_call/mcp_result traffic.
 * Clicking × on a card therefore looked like nothing happened at all. Every
 * other user-facing refusal in this file already uses a toast; these three
 * (delete card, draw connection, delete connection) were the exceptions.
 */
function _refuseEdit() {
  const reason = _editLockReason();
  if (!reason) return false;
  _showToast(reason);
  _logActivity('warn', reason);
  return true;
}

/** Same question without the toast, for paths that show their own rejection. */
function _editsLocked() { return _editLockReason() !== ''; }

/**
 * Ask the backend for the run state, retrying until it answers.
 *
 * Editing is refused while the answer is unknown, so giving up would leave the
 * canvas read-only until the next reload. Backs off to 5s and keeps trying;
 * a WebSocket `project_state` event resolves it too, whichever lands first.
 */
function _syncProjectState(delay = 500) {
  return fetch('/api/config/project-running')
    .then(r => r.json())
    .then(d => { _applyProjectState(d.running); return true; })
    .catch(() => {
      if (!_projectStateKnown) {
        setTimeout(() => _syncProjectState(Math.min(delay * 2, 5000)), delay);
      }
      return false;
    });
}

/**
 * Re-arm the browser camera and microphone after a page load.
 *
 * These two are the only parts of a running project that live in the page
 * rather than on the robot: the dashboard's own video and audio devices are
 * captured here and republished as `/remote_control/camera` and
 * `/remote_control/mic`. Everything else survives a refresh because it is
 * server-side state — which is exactly what made this hard to see. After a
 * refresh the backend still said "running", every card still said "running",
 * and the camera panel still showed a picture (the last frame, which new
 * WebSocket connections are sent from cache). The one thing that had actually
 * stopped was the source, so every downstream topic — poses, overlay, gestures
 * — went quiet while the UI claimed everything was fine.
 *
 * Both were only ever started inside the start-project handler, so nothing
 * restarted them on load. Guarded three ways: the project must already be
 * running, the card must be on the canvas, and the permission must already be
 * granted. The last one matters — a page that pops a camera dialog on every
 * load would be worse than the bug. Where the permission cannot be queried
 * (Safari does not implement it for camera), we say so rather than prompting.
 */
async function _granted(name) {
  try {
    const status = await navigator.permissions.query({ name });
    return status.state === 'granted';
  } catch {
    return null;  // cannot tell — not the same as "no"
  }
}

function _browserWsUrl(path) {
  const wsProto = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${wsProto}://${location.host}${path}`;
}

function _syncMicBtn(card, active) {
  const micBtn = card.el?.querySelector('.canvas-mic-btn');
  if (micBtn) {
    micBtn.textContent = active ? '\u23F9 停止录音' : '\uD83C\uDF99 开始录音';
    micBtn.classList.toggle('recording', active);
  }
}

/**
 * The one way a `remote_mic` card's microphone is started — start-project and
 * the post-refresh re-arm both come through here.
 *
 * Both used to call the streamer with no options, so the device saved on the
 * card never reached getUserMedia and the browser opened its default. The
 * card's own instance config is read fresh at every start, so a device changed
 * while stopped takes effect on the next start. See browser-source.js for why a
 * failed read is an error rather than "no device chosen".
 *
 * Resolves true when capturing, false when a stop cancelled it; rejects with an
 * operator-readable message.
 */
function _startCardMic(card) {
  let deviceId = '';
  return startMicStream(_browserWsUrl('/ws/mic'), (active) => _syncMicBtn(card, active),
    async () => {
      const opts = micOptions(await fetchInstanceConfig(card.mcpId, card.toolName, card.id));
      deviceId = opts.deviceId;
      return opts;
    },
  ).catch((err) => { throw new Error(describeMediaError(err, 'microphone', deviceId)); });
}

/**
 * Same for `remote_camera`, whose saved device, fps and width were ignored the
 * same way. `warm` takes the permission prompt first (see _startProject); the
 * returned `ready` settles once that is done, or as soon as the start finishes
 * if it never got that far.
 */
function _startCardCamera(card, { warm = false } = {}) {
  let deviceId = '';
  let warmed;
  const ready = new Promise((resolve) => { warmed = resolve; });
  const run = startCameraStream(_browserWsUrl('/ws/camera'), () => {}, async () => {
    try {
      const opts = cameraOptions(await fetchInstanceConfig(card.mcpId, card.toolName, card.id));
      deviceId = opts.deviceId;
      if (warm) await warmPermission(deviceId);
      return opts;
    } finally {
      warmed();
    }
  }).catch((err) => { throw new Error(describeMediaError(err, 'camera', deviceId)); });
  // An already-running or already-starting stream never calls getOptions.
  run.then(warmed, warmed);
  return { run, ready };
}

async function _rearmBrowserSources() {
  if (_draftEditing || !_projectRunning) return;

  const cameraCard = _cards.find(c => c.toolName === 'remote_camera');
  if (cameraCard && !isCameraActive()) {
    const ok = await _granted('camera');
    if (ok === false || ok === null) {
      _logActivity('warn', ok === null
        ? '浏览器摄像头需要手动重新开启（此浏览器无法查询权限状态）'
        : '浏览器摄像头未授权，刷新后未自动恢复');
    } else {
      _startCardCamera(cameraCard).run
        .then(ok => { if (ok) _logActivity('project', '刷新后已恢复浏览器摄像头'); })
        .catch(err => _logActivity('warn', `刷新后恢复：${err.message}`));
    }
  }

  const micCard = _cards.find(c => c.toolName === 'remote_mic');
  if (micCard && !isMicActive()) {
    const ok = await _granted('microphone');
    if (ok === false || ok === null) {
      _logActivity('warn', ok === null
        ? '浏览器麦克风需要手动重新开启（此浏览器无法查询权限状态）'
        : '浏览器麦克风未授权，刷新后未自动恢复');
    } else {
      _startCardMic(micCard)
        .then(ok => {
          if (!ok) return;
          // Not "已恢复" while the browser still holds the audio graph — that
          // claim is what made a silent microphone look healthy.
          if (isMicSuspended()) {
            _logActivity('warn', '浏览器麦克风已重新连接，但浏览器要求先在页面上点一下才会开始收音');
          } else {
            _logActivity('project', '刷新后已恢复浏览器麦克风');
          }
        })
        .catch(err => _logActivity('warn', `刷新后恢复：${err.message}`));
    }
  }
}

/** Record what the backend says about the run state, and unblock editing. */
function _applyProjectState(running) {
  _projectRunning = !!running;
  _projectStateKnown = true;
  _syncProjectBtn();
  _updateEditorUI();
  document.querySelectorAll('.canvas-exec-btn').forEach(btn => {
    btn.classList.toggle('locked', !_projectRunning);
  });
  // Idempotent: startMicStream/startCameraStream return the in-flight start
  // rather than opening a second stream, so the start-project path and the
  // cross-tab project_state event cannot double-start. (Checking "is it
  // active" was not enough: a stream only becomes active once it is fully up.)
  if (_projectRunning && !_draftEditing) _rearmBrowserSources();
}
export function redrawCanvas() { _scheduleRedraw(); }
export function ensureEdit() { return _draftEditing ? Promise.resolve(false) : _ensureEdit(); }
export function isEditingDraft() { return !!_draftEditing; }
export function readDraftConfig(mcpId, toolName, instanceId = '') {
  return _draftEditing?.find(entry => entry.mcp_id === mcpId && entry.tool_name === toolName
    && entry.instance_id === instanceId)?.values || {};
}
export function saveDraftConfig(mcpId, toolName, writes) {
  if (!_draftEditing) return false;
  for (const [instance_id, values] of writes) {
    if (!Object.keys(values).length) continue;
    const merged = { ...readDraftConfig(mcpId, toolName, instance_id), ...values };
    _draftEditing = _draftEditing.filter(entry =>
      entry.mcp_id !== mcpId || entry.tool_name !== toolName || entry.instance_id !== instance_id);
    _draftEditing.push({ mcp_id: mcpId, tool_name: toolName, instance_id, values: merged });
  }
  return _saveWorkingDraft();
}
export function isEditor() { return _isEditor; }

/**
 * Discard the in-memory canvas and re-read it from the server.
 * Used after a solution is loaded — the backend rewrote canvas_layout directly,
 * so what's on screen is stale.
 */
export function reloadFromServer() { return _reloadLayout(); }


/**
 * Programmatically add a card to the canvas (used by mobile tap-to-add).
 * Returns true if added, false if rejected.
 */
export async function addCardFromSidebar({ mcpId, toolName, driverName, hasConfig, multiInstance }) {
  if (_refuseEdit()) return false;
  if (!(await _ensureEdit())) return false;
  if (!_draftEditing && hasConfig && !isToolConfigured(mcpId, toolName)) return false;
  if (!multiInstance) {
    const existing = _cards.find(c => c.mcpId === mcpId && c.toolName === toolName);
    if (existing) return false;
  }
  // Position at viewport center in world coordinates
  const rect = _canvasEl.getBoundingClientRect();
  const cx = (rect.width / 2 - _tx) / _zoom;
  const cy = (rect.height / 2 - _ty) / _zoom;
  let x = cx - 130, y = cy - 70;
  ({ x, y } = _findNonOverlappingPos(x, y));
  const id = 'card-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  _addCard({ id, mcpId, toolName, driverName, x, y }, true);
  return true;
}

// ── Viewport transform state ──────────────────────────────────────────────────
let _zoom = 1;
let _tx   = 0;
let _ty   = 0;

const ZOOM_MIN  = 0.25;
const ZOOM_MAX  = 2.5;
const ZOOM_STEP = 0.1;

// ── Per-client viewport persistence ───────────────────────────────────────────
//
// Where you are looking is a property of *this* viewer, not of the shared
// document. It used to be written only inside _saveLayout, which returns early
// unless this session holds the editor lock — and the lock has to be claimed
// explicitly, so for an ordinary viewer the transform was never stored anywhere
// and every refresh snapped back to wherever the last editor had left it.
// localStorage also keeps one person's panning from yanking everyone else's view
// on their next load, which sharing it through the layout did.
const VIEWPORT_KEY = 'canvas-viewport-v1';

let _viewportTimer = null;
/** Remember this browser's zoom/pan. Debounced — a pinch fires continuously. */
function _saveViewport() {
  if (_draftEditing) return;
  clearTimeout(_viewportTimer);
  _viewportTimer = setTimeout(() => {
    try {
      localStorage.setItem(VIEWPORT_KEY, JSON.stringify({ zoom: _zoom, tx: _tx, ty: _ty }));
    } catch { /* private mode or quota — a remembered view is a nicety, never a blocker */ }
  }, 300);
}

/**
 * This browser's last transform, or null if it has none.
 *
 * Validated rather than trusted: a NaN or an out-of-range zoom coming back out
 * of storage would render the canvas blank or microscopic, and — being
 * persisted — it would do so on every subsequent load with no way back short of
 * clearing site data.
 */
function _loadViewport() {
  let raw = null;
  try { raw = localStorage.getItem(VIEWPORT_KEY); } catch { return null; }
  if (!raw) return null;
  try {
    const v = JSON.parse(raw);
    if (!Number.isFinite(v?.zoom) || !Number.isFinite(v?.tx) || !Number.isFinite(v?.ty)) return null;
    return { zoom: Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, v.zoom)), tx: v.tx, ty: v.ty };
  } catch { return null; }
}

/** Called after any zoom or pan the user drove. */
function _viewportChanged() {
  _saveViewport();
  _debouncedSave();  // keeps the server copy current when this session is the editor
}

// ── Init ─────────────────────────────────────────────────────────────────────

export async function initCanvas(initialMcps) {
  _canvasEl  = document.getElementById('canvas-area');
  _viewport  = document.getElementById('canvas-viewport');
  _emptyEl   = document.getElementById('canvas-empty');
  _zoomLabel = document.getElementById('canvas-zoom-label');
  _connSvg   = document.getElementById('canvas-connectors-svg');
  if (!_canvasEl || !_viewport) return;

  if (initialMcps) _allMcps = initialMcps;

  _setupZoomPan();
  _setupDropZone();
  _setupControlButtons();
  _setupPortDrag();
  _setupPortTooltip();
  _syncGeometryObservers();

  // Load persisted layout
  try {
    const layoutRes = await fetch('/api/canvas/layout');
    const layoutJson = await layoutRes.json();

    const saved = layoutJson.data?.cards || [];
    for (const c of saved) {
      _addCard(c, false);
    }
    // Restore connections — filter out any that reference cards no longer in the layout
    const cardIds = new Set(_cards.map(c => c.id));
    _connections = (layoutJson.data?.connections || []).filter(
      c => cardIds.has(c.fromCardId) && cardIds.has(c.toCardId)
    );
    _execConnections = (layoutJson.data?.execConnections || []).filter(
      c => cardIds.has(c.fromCardId) && cardIds.has(c.toCardId)
    );
    _resolveAllTopics();
    _scheduleRedraw();

    // Cards whose topic_out is derived resolve inside _resolveAllTopics now
    // (_revalidateDerivedTopics). The bespoke recovery that used to live here
    // only fetched for cards with an *empty* out-port that also had an outgoing
    // connection, which missed both a stale non-empty topic and a leaf card like
    // TTS.

    // Restore the viewport. This browser's own last position wins over the one
    // in the shared layout, which is only ever whatever the last editor left;
    // the layout copy is the fallback for a browser that has none of its own.
    const savedView  = _loadViewport();
    const serverView = layoutJson.data?.transform;
    if (savedView) {
      ({ zoom: _zoom, tx: _tx, ty: _ty } = savedView);
      _applyTransform();
    } else if (serverView) {
      _zoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, serverView.zoom ?? 1));
      _tx   = serverView.tx ?? 0;
      _ty   = serverView.ty ?? 0;
      _applyTransform();
    }

    // First visit on a phone: a transform set on a desktop frames nothing
    // useful at this width, so fit the cards instead — and remember the result,
    // so the next load restores rather than re-fits. Only when this browser has
    // no view of its own: re-fitting unconditionally, as this did before,
    // discarded the pinch-zoom the user had just set on every single refresh.
    if (window.innerWidth <= 768 && _cards.length > 0 && !savedView) {
      _fitToViewport();
      _saveViewport();
    }

    // Initialize editor lock state from layout response
    _applyEditorState(layoutJson, { layoutLoaded: true, announce: false });
  } catch { /* start empty */ }

  // Show editor status bar
  _updateEditorUI();
  void _loadDraftStore();

  // Restore project running state from backend. Editing stays refused until
  // this answers, so a failure must not leave the canvas locked for good —
  // retry until it does. The old version swallowed the error and left
  // `_projectRunning` at its false default, which read as "stopped" and opened
  // every guard on a robot that was in fact running.
  _syncProjectState();

  // Cross-tab sync: listen for project_state / editor-lock / layout events via WebSocket
  const { onMotusEvent } = await import('./motus-stream.js');
  onMotusEvent(null, (event) => {
    if (event.type === 'project_state') {
      const running = !!event.payload?.running;
      // Applied even when it matches what we hold: this is also the first
      // authoritative answer some page loads get, and it is what marks the
      // state known.
      if (running !== _projectRunning || !_projectStateKnown) _applyProjectState(running);
    } else if (event.type === 'project_stop_begin') {
      // 订阅是全局的，所以**哪个标签页点的停止都一样**显示收尾进度。以前连点的那个
      // 标签页都看不到任何东西。
      _teardown = _newTeardown(event.payload?.cards || []);
      _renderTeardown();
    } else if (event.type === 'project_stop_item') {
      if (_teardown) {
        _applyTeardownItem(_teardown, event.payload || {});
        _renderTeardown();
      }
    } else if (event.type === 'project_stop_done') {
      if (_teardown) {
        _applyTeardownDone(_teardown);
        _renderTeardown();
        const failed = _teardownFailed(_teardown);
        if (failed.length) {
          // 这条必须进活动流：芯片会被收起、页面会被刷新，而「有一台设备没停下来」
          // 是之后排查时唯一的线索。
          _logActivity('warn', `设备收尾：${failed.length} 台未停止（`
            + `${failed.map((f) => f.tool).join('、')}）—— 可能仍在运行`);
          // 手机上还要再说一次。活动流在 768px 以下是**默认关着的抽屉**，所以上面
          // 那一行在手机上等于没写；而这是全流程唯一的坏消息。
          if (window.matchMedia('(max-width: 768px)').matches) {
            _showToast(`${failed.length} 台设备未停止，可能仍在运行`);
          }
        } else {
          _logActivity('project', '设备收尾完成，全部已停止');
        }
      }
    } else if (event.type === 'canvas_editor') {
      if (event.payload) _applyEditorState(event.payload);
    } else if (event.type === 'tool_config_updated') {
      _refreshConfiguredTopics(event.payload || {});
    } else if (event.type === 'canvas_layout') {
      // Ignore the echo of our own autosave; readers reload to follow the editor.
      if (!_isEditor && !_editorSyncing && (event.payload?.editor || '') !== _sessionId) _scheduleReload();
    }
  });

  // Re-sync state when tab becomes visible (fallback for WS disconnect)
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) {
      _checkEditStatus();
      _syncProjectState();
    }
  });

  _syncEmptyState();
}

export function updateCanvasMcps(mcps) {
  if (_draftEditing) { _allMcps = mcps; return; }
  _allMcps = mcps || [];
  // This runs on a 10s poll and can replace card elements wholesale. Doing that
  // mid-drag detaches the element that holds the pointer capture: the drag
  // handler keeps writing style.left/top to the orphan and keeps advancing
  // cardData.x/y (which is what gets saved), while the card on screen snaps
  // back to where the rebuild put it. Saved position and rendered position then
  // disagree permanently, which reads as "the connections drifted".
  if (_draggingCardId) { _mcpsPendingRefresh = true; return; }
  let topicsChanged = false;
  for (const card of _cards) {
    const mcp = _allMcps.find(m => m.id === card.mcpId);
    if (!mcp) continue;
    const nameEl = card.el.querySelector('.canvas-card-driver');
    if (nameEl) nameEl.textContent = mcp.server_name || mcp.name || mcp.id;

    // Update persisted topics from live tool data (when driver comes online)
    const tools = mcp.tools || [];
    const toolObj = tools.find(t => (typeof t === 'string' ? t : t.name) === card.toolName);

    // multiInstance tools have per-card instance topics (set by connections + start()).
    // Tool-schema-level data from pings must NOT overwrite instance-specific topics.
    const liveTopicIn  = typeof toolObj === 'object' ? toolObj.topic_in  : null;
    const liveTopicOut = typeof toolObj === 'object' ? toolObj.topic_out : null;
    if (typeof toolObj === 'object' && toolObj.multiInstance) {
      // (skip topic update — fall through to configSchema check below)
    } else {
      if (liveTopicIn  && liveTopicIn.length  && JSON.stringify(liveTopicIn)  !== JSON.stringify(card.topicIn))  {
        // Don't overwrite dynamic instance topics with static empty-topic values from MCP tool definition
        if (liveTopicIn.some(t => t.topic) || !card.topicIn?.some(t => t.topic)) { card.topicIn  = liveTopicIn;  topicsChanged = true; }
      }
      if (card.topicOutFrom === undefined && liveTopicOut && liveTopicOut.length && JSON.stringify(liveTopicOut) !== JSON.stringify(card.topicOut)) {
        if (liveTopicOut.some(t => t.topic) || !card.topicOut?.some(t => t.topic)) { card.topicOut = liveTopicOut; topicsChanged = true; }
      }
    }
    // Re-fetch driver-inferred topics for static (non-multiInstance) cards that still have no real topic path
    // For multiInstance tools, topics are input-dependent and must be resolved after connection
    // Only fetch once (not on every poll) — mark card to avoid repeated calls
    if (!card.topicOut?.some(t => t.topic) && liveTopicOut?.length && !toolObj?.multiInstance && !card._topicFetched) {
      card._topicFetched = true;
      _fetchTopicsFromDriver(card, []);
    }

    // Also trigger rebuild if instance-config button presence doesn't match live configSchema
    if (!topicsChanged) {
      const liveConfigSchema = typeof toolObj === 'object' ? toolObj.configSchema : null;
      const liveHasInstanceFields = liveConfigSchema &&
        Object.values(liveConfigSchema.properties || {}).some(d => d.scope === 'instance');
      const hasBtn = !!card.el.querySelector('.canvas-card-instance-cfg-btn');
      if (!!liveHasInstanceFields !== hasBtn) topicsChanged = true;
    }
  }
  if (topicsChanged) {
    // Rebuild cards that have new port counts
    for (const card of _cards) {
      const newEl = _buildCardEl({ id: card.id, mcpId: card.mcpId, toolName: card.toolName, driverName: card.driverName, x: card.x, y: card.y, topicIn: card.topicIn, topicOut: card.topicOut, topicOutFrom: card.topicOutFrom });
      card.el.replaceWith(newEl);
      card.el = newEl;
      _makeDraggable(newEl, card);
    }
    _syncGeometryObservers();
    _resolveAllTopics();
    _scheduleRedraw();
    _debouncedSave();
  }
}

// ── Zoom / Pan ────────────────────────────────────────────────────────────────

function _applyTransform() {
  _viewport.style.transform = `translate(${_tx}px, ${_ty}px) scale(${_zoom})`;
  if (_zoomLabel) _zoomLabel.textContent = Math.round(_zoom * 100) + '%';
}

function _fitToViewport() {
  if (!_cards.length) return;
  const rect = _canvasEl.getBoundingClientRect();
  const padding = 30;
  // Find bounding box of all cards in world coords (with port margins)
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  const cardW = window.innerWidth <= 768 ? 220 : 260;
  for (const c of _cards) {
    minX = Math.min(minX, c.x - 20); // port extends left
    minY = Math.min(minY, c.y);
    maxX = Math.max(maxX, c.x + cardW + 20); // port extends right
    maxY = Math.max(maxY, c.y + 160);
  }
  const contentW = maxX - minX;
  const contentH = maxY - minY;
  const availW = rect.width - padding * 2;
  const availH = rect.height - padding * 2;
  _zoom = Math.min(availW / contentW, availH / contentH, 1);
  _zoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, _zoom));
  // Center content
  _tx = padding + (availW - contentW * _zoom) / 2 - minX * _zoom;
  _ty = padding + (availH - contentH * _zoom) / 2 - minY * _zoom;
  _applyTransform();
}

// ── Touch helpers ─────────────────────────────────────────────────────────────
function _getTouchDist(touches) {
  const dx = touches[0].clientX - touches[1].clientX;
  const dy = touches[0].clientY - touches[1].clientY;
  return Math.hypot(dx, dy);
}
function _getTouchCenter(touches) {
  return {
    x: (touches[0].clientX + touches[1].clientX) / 2,
    y: (touches[0].clientY + touches[1].clientY) / 2
  };
}

function _zoomAt(clientX, clientY, delta) {
  const rect    = _canvasEl.getBoundingClientRect();
  const mouseX  = clientX - rect.left;
  const mouseY  = clientY - rect.top;

  // World coords under cursor before zoom
  const worldX  = (mouseX - _tx) / _zoom;
  const worldY  = (mouseY - _ty) / _zoom;

  _zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, _zoom + delta));

  // Adjust translation so world point stays under cursor
  _tx = mouseX - worldX * _zoom;
  _ty = mouseY - worldY * _zoom;

  _applyTransform();
}

function _setupZoomPan() {
  // Wheel zoom (centered on cursor)
  _canvasEl.addEventListener('wheel', (e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP;
    _zoomAt(e.clientX, e.clientY, delta);
    _viewportChanged();
  }, { passive: false });

  // ── Pinch-to-zoom (mobile two-finger gesture) ──
  let _pinchDist = 0;
  let _pinchCenter = { x: 0, y: 0 };
  let _pinching = false;

  _canvasEl.addEventListener('touchstart', (e) => {
    if (e.touches.length === 2) {
      e.preventDefault();
      _pinching = true;
      _panning = false; // cancel any single-finger pan
      _pinchDist = _getTouchDist(e.touches);
      _pinchCenter = _getTouchCenter(e.touches);
    }
  }, { passive: false });

  _canvasEl.addEventListener('touchmove', (e) => {
    if (e.touches.length === 2 && _pinching) {
      e.preventDefault();
      const dist = _getTouchDist(e.touches);
      const center = _getTouchCenter(e.touches);
      const scale = dist / _pinchDist;
      const delta = (scale - 1) * 0.5;
      _zoomAt(center.x, center.y, delta);
      _pinchDist = dist;
      _pinchCenter = center;
    }
  }, { passive: false });

  _canvasEl.addEventListener('touchend', (e) => {
    if (e.touches.length < 2) {
      _pinching = false;
      _viewportChanged();
    }
  });

  // Left-click drag on canvas background = pan (like a map)
  let _panning    = false;
  let _panStartX  = 0;
  let _panStartY  = 0;
  let _panStartTx = 0;
  let _panStartTy = 0;

  _canvasEl.addEventListener('pointerdown', (e) => {
    // Only pan when clicking directly on canvas-area or canvas-viewport (not on a card)
    const isBackground = e.target === _canvasEl || e.target === _viewport || e.target === _emptyEl;
    if (!isBackground || e.button !== 0) return;

    e.preventDefault();
    _panning    = true;
    _panStartX  = e.clientX;
    _panStartY  = e.clientY;
    _panStartTx = _tx;
    _panStartTy = _ty;
    _canvasEl.setPointerCapture(e.pointerId);
    _canvasEl.style.cursor = 'grabbing';
  });

  _canvasEl.addEventListener('pointermove', (e) => {
    if (!_panning) return;
    _tx = _panStartTx + (e.clientX - _panStartX);
    _ty = _panStartTy + (e.clientY - _panStartY);
    _applyTransform();
  });

  _canvasEl.addEventListener('pointerup', () => {
    if (!_panning) return;
    _panning = false;
    _canvasEl.style.cursor = '';
    _viewportChanged();
  });

  _canvasEl.addEventListener('pointercancel', () => {
    _panning = false;
    _canvasEl.style.cursor = '';
  });
}

function _setupControlButtons() {
  document.getElementById('canvas-zoom-in')?.addEventListener('click', () => {
    const r = _canvasEl.getBoundingClientRect();
    _zoomAt(r.left + r.width / 2, r.top + r.height / 2, ZOOM_STEP);
    _viewportChanged();
  });

  document.getElementById('canvas-zoom-out')?.addEventListener('click', () => {
    const r = _canvasEl.getBoundingClientRect();
    _zoomAt(r.left + r.width / 2, r.top + r.height / 2, -ZOOM_STEP);
    _viewportChanged();
  });

  document.getElementById('canvas-zoom-reset')?.addEventListener('click', () => {
    _zoom = 1; _tx = 0; _ty = 0;
    _applyTransform();
    _viewportChanged();
  });

  document.getElementById('canvas-clear')?.addEventListener('click', _clearCanvas);

  document.getElementById('canvas-project-toggle')?.addEventListener('click', () => {
    if (_draftEditing) return;
    if (_clearing) { _showToast('正在清空画布，请稍候'); return; }
    if (_projectRunning) { _stopProject(); return; }
    // _projectRunning only flips true once the start fetch resolves, so a
    // second click during that async window used to fire a second concurrent
    // /api/config/start-project — two overlapping event streams that stomped
    // each other's modal state.
    const btn = document.getElementById('canvas-project-toggle');
    if (btn?.disabled) return;
    if (btn) btn.disabled = true;
    _startProject().finally(() => { if (btn) btn.disabled = false; });
  });
  _syncProjectBtn();

  // Auto-start toggle
  _initAutoStartToggle();
  _initTeardownChip();
}

// ── Drop zone ─────────────────────────────────────────────────────────────────

function _setupDropZone() {
  _canvasEl.addEventListener('dragover', (e) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
    _canvasEl.classList.add('drag-over');
  });

  _canvasEl.addEventListener('dragleave', (e) => {
    if (!_canvasEl.contains(e.relatedTarget)) {
      _canvasEl.classList.remove('drag-over');
    }
  });

  _canvasEl.addEventListener('drop', async (e) => {
    e.preventDefault();
    _canvasEl.classList.remove('drag-over');

    if (_editsLocked()) {
      _showDropReject(e, _editLockReason());
      return;
    }

    let data;
    try {
      data = JSON.parse(e.dataTransfer.getData('application/x-cap-card'));
    } catch { return; }

    // Prevent unconfigured tools from being added
    if (!_draftEditing && data.hasConfig && !isToolConfigured(data.mcpId, data.toolName)) {
      _showDropReject(e, '请先配置后再使用');
      return;
    }

    // Prevent same tool from being added twice (unless multiInstance)
    if (!data.multiInstance) {
      const existing = _cards.find(c => c.mcpId === data.mcpId && c.toolName === data.toolName);
      if (existing) {
        _showDropReject(e, '不能两次加入同样的组件');
        return;
      }
    }

    // Claim the lock only now, after the drag payload is read and validated —
    // viewing a tool in the sidebar must not take the canvas from anyone.
    if (!(await _ensureEdit())) return;

    // Convert screen coords → world coords
    const rect   = _canvasEl.getBoundingClientRect();
    const screenX = e.clientX - rect.left;
    const screenY = e.clientY - rect.top;
    let x = (screenX - _tx) / _zoom - 110;
    let y = (screenY - _ty) / _zoom - 24;

    // Avoid overlapping existing cards
    ({ x, y } = _findNonOverlappingPos(x, y));

    const id = 'card-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
    _addCard({ id, mcpId: data.mcpId, toolName: data.toolName, driverName: data.driverName, x, y }, true);
  });
}

// ── Drop rejection feedback ──────────────────────────────────────────────────

function _showDropReject(e, reason) {
  const tip = document.createElement('div');
  tip.className = 'canvas-drop-reject';
  tip.textContent = reason;
  tip.style.left = `${e.clientX}px`;
  tip.style.top  = `${e.clientY}px`;
  document.body.appendChild(tip);
  requestAnimationFrame(() => tip.classList.add('show'));
  setTimeout(() => { tip.classList.remove('show'); setTimeout(() => tip.remove(), 200); }, 1800);
}

// ── Overlap avoidance ─────────────────────────────────────────────────────────

const CARD_W = 260, CARD_H = 140, CARD_GAP = 20;

function _findNonOverlappingPos(x, y) {
  const maxAttempts = 50;
  for (let i = 0; i < maxAttempts; i++) {
    const overlaps = _cards.some(c =>
      Math.abs(c.x - x) < CARD_W + CARD_GAP &&
      Math.abs(c.y - y) < CARD_H + CARD_GAP
    );
    if (!overlaps) return { x, y };
    // Shift right, wrap down after 4 attempts in same row
    x += CARD_W + CARD_GAP;
    if ((i + 1) % 4 === 0) {
      x -= 4 * (CARD_W + CARD_GAP);
      y += CARD_H + CARD_GAP;
    }
  }
  return { x, y };
}

// ── Card management ───────────────────────────────────────────────────────────

function _addCard(data, save = true) {
  const { id, mcpId, toolName, x, y, topicOutFrom } = data;
  let { driverName } = data;

  if (!driverName) {
    const mcp = _allMcps.find(m => m.id === mcpId);
    driverName = mcp ? (mcp.server_name || mcp.name || mcp.id) : mcpId;
  }

  const el = _buildCardEl({ id, mcpId, toolName, driverName, x, y, topicIn: data.topicIn, topicOut: data.topicOut, topicOutFrom });
  _viewport.appendChild(el);
  if (_draftEditing && !el.querySelector('.canvas-card-instance-cfg-btn')) {
    const mcp = _allMcps.find(item => item.id === mcpId);
    const tool = (mcp?.tools || []).find(item => item?.name === toolName);
    const header = el.querySelector('.canvas-card-header');
    if (header && tool?.configSchema) {
      const settings = document.createElement('button');
      settings.type = 'button';
      settings.className = 'tool-card-info-btn canvas-card-instance-cfg-btn';
      settings.textContent = '⚙';
      settings.title = '配置草稿卡片';
      settings.setAttribute('aria-label', '配置草稿卡片');
      settings.onclick = event => {
        event.stopPropagation();
        openInstanceConfigModal(mcpId, toolName, id, tool.configSchema, tool.description);
      };
      header.append(settings);
    }
  }

  // Restore or initialize persisted topic data
  let topicInData  = data.topicIn  || [];
  let topicOutData = data.topicOut || [];
  if (!topicInData.length || !topicOutData.length) {
    // Try to initialize from current MCP tool data (for newly dropped cards)
    const _mcp = _allMcps.find(m => m.id === mcpId);
    const _tools = _mcp?.tools || [];
    const _toolObj = _tools.find(t => (typeof t === 'string' ? t : t.name) === toolName);
    if (typeof _toolObj === 'object') {
      if (!topicInData.length  && _toolObj.topic_in)  topicInData  = _toolObj.topic_in;
      if (topicOutFrom === undefined && !topicOutData.length && _toolObj.topic_out) topicOutData = _toolObj.topic_out;
    }
  }

  const cardData = { id, mcpId, toolName, driverName, x, y, el, topicIn: topicInData, topicOut: topicOutData, topicOutFrom };
  _cards.push(cardData);
  _makeDraggable(el, cardData);
  _syncGeometryObservers();

  // Call info(instance_id) to get driver-inferred topics for static tools.
  // For multiInstance processors, topics depend on the connected input_topic — skip here.
  // For multiInstance sensors (ext_mic, ext_camera), the topic is deterministic from instance_id — fetch eagerly.
  const _mcp2 = _allMcps.find(m => m.id === mcpId);
  const _toolObj2 = (_mcp2?.tools || []).find(t => (typeof t === 'string' ? t : t.name) === toolName);
  const _isMultiInstanceSensor = _toolObj2?.multiInstance && _toolObj2?.type === 'sensor';
  if ((!_toolObj2?.multiInstance || _isMultiInstanceSensor) && (_toolObj2?.topic_out?.length || _toolObj2?.topic_in?.length)) {
    _fetchTopicsFromDriver(cardData, []);
  }

  _syncEmptyState();

  if (save) _saveLayout({ draft: true });
}

async function _removeCard(id) {
  if (_refuseEdit()) return;
  if (!(await _ensureEdit())) return;
  const idx = _cards.findIndex(c => c.id === id);
  if (idx === -1) return;
  const removed = _cards[idx];
  // Stop the instance this card owns, before it stops being reachable. Nothing
  // else can: stop-project walks the saved layout, and this card is about to
  // leave it, so its ROS node, subscription and any CUDA context would live
  // until perception exits — publishing to a topic no card accounts for.
  // `stop` is idempotent, so doing this to a card that was never started is fine.
  _triggerAction(removed.mcpId, removed.toolName, 'stop', { instance_id: removed.id });
  removed.el.remove();
  _cards.splice(idx, 1);
  // Trigger stop for connections where this card was the source
  const outgoing = _connections.filter(c => c.fromCardId === id);
  // Clean up topic connections
  _connections = _connections.filter(c => c.fromCardId !== id && c.toCardId !== id);
  // Trigger auto-stop on downstream cards that lost their input
  for (const conn of outgoing) {
    _autoStopOnDisconnect(conn.toCardId, conn.toPortIdx, conn.fromTopic);
  }
  // Clean up executor connections
  _execConnections = _execConnections.filter(c => c.fromCardId !== id && c.toCardId !== id);
  _resolveAllTopics();
  _syncGeometryObservers();
  _scheduleRedraw();
  _syncEmptyState();
  // Cancel any pending debounced save, then save immediately with updated state
  clearTimeout(_saveTimer);
  _saveLayout({ draft: true });
}

async function _clearCanvas() {
  if (!_cards.length || _refuseEdit()) return;
  if (!confirm('确定清空画布上的所有卡片和连线吗？已安装的技能不会被删除。')) return;
  if (_draftEditing) {
    _renderCanvasLayout({});
    _draftEditing = [];
    _saveWorkingDraft();
    return;
  }

  // Flush a pending autosave instead of cancelling it: every abort below
  // returns without saving, so a cancelled save was the user's last edit lost.
  if (_saveTimer) {
    clearTimeout(_saveTimer);
    _saveTimer = null;
    _saveLayout();
  }
  // A reload while we wait (a solution load, another tab's save) means the
  // canvas the user agreed to clear is not the one on screen any more.
  const gen = _layoutGen;
  _clearing = true;
  _syncEmptyState();
  try {
    if (!(await _ensureEdit({ forClear: true }))) return;
    // An earlier autosave must finish before the empty layout is sent, or a
    // delayed write can put the deleted cards back on the server.
    let waitTimer;
    const settled = await Promise.race([
      Promise.all([..._pendingLayoutSaves]).then(() => true),
      new Promise(resolve => { waitTimer = setTimeout(() => resolve(false), 15000); }),
    ]);
    clearTimeout(waitTimer);
    if (!settled) { _showToast('等待画布保存超时，请检查网络后重试'); return; }
    const stateKnown = await Promise.race([
      _syncProjectState(),
      new Promise(resolve => { waitTimer = setTimeout(() => resolve(false), 15000); }),
    ]);
    clearTimeout(waitTimer);
    if (!stateKnown) {
      _showToast('无法确认运行状态，请检查网络后重试');
      return;
    }
    const reason = _projectEditLockReason();
    if (reason) { _showToast(reason); return; }
    if (!_isEditor) { _showToast('编辑权已释放，请重试'); return; }
    if (_layoutGen !== gen) { _showToast('画布刚刚被更新，未清空，请确认后重试'); return; }

    const doomed = _cards;
    if (await _writeLayout([], [], [], { timeout: 15000 })) {
      // Something reloaded the canvas while the write was in flight; show what
      // the server ended up with rather than the empty canvas we assume.
      if (_layoutGen !== gen) await _reloadLayout();
    } else {
      // _writeLayout reconciles the server's editor state on a 403.
      if (!_isEditor) { _showToast('编辑权已被其他会话获取，画布未清空'); return; }
      // The server persists the layout first and only then stops each removed
      // instance, so a slow teardown outlasts the timeout after the clear has
      // in fact happened. Ask the server instead of reporting a failure.
      await _reloadLayout();
      if (_cards.length) {
        _showToast('未能确认画布是否清空，请检查网络后重试');
        return;
      }
    }

    // The server stops the removed instances as part of the layout write.
    // Browser-owned sources live in this tab and have to be stopped here —
    // including when a reload above has already taken their cards off screen.
    for (const card of doomed) {
      if (card.toolName === 'remote_camera') stopCameraStream();
      if (card.toolName === 'remote_mic') stopMicStream();
      card.el.remove();
    }
    if (_cards === doomed) {
      _cards = [];
      _connections = [];
      _execConnections = [];
    }
    _syncGeometryObservers();
    _scheduleRedraw();
    _syncEmptyState();
    if (_isEditor) _saveCanvasDraft();
    _showToast('画布已清空');
  } finally {
    _clearing = false;
    _syncEmptyState();
    // Pans, zooms and topic refreshes that tried to save during the clear.
    if (_saveDeferred) {
      _saveDeferred = false;
      _debouncedSave();
    }
  }
}

// ── Card rendering ────────────────────────────────────────────────────────────

function _buildCardEl({ id, mcpId, toolName, driverName, x, y, topicIn: savedTopicIn, topicOut: savedTopicOut, topicOutFrom }) {
  const el = document.createElement('div');
  el.dataset.cardId = id;
  el.style.left = x + 'px';
  el.style.top  = y + 'px';

  const mcp     = _allMcps.find(m => m.id === mcpId);
  const tools   = mcp?.tools || [];
  const toolObj = tools.find(t => (typeof t === 'string' ? t : t.name) === toolName);
  const schema  = typeof toolObj === 'object' ? toolObj.inputSchema : null;
  const toolType = (typeof toolObj === 'object' ? toolObj.type : '') || '';
  const configSchema = typeof toolObj === 'object' ? toolObj.configSchema : null;
  const hasInstanceFields = configSchema && Object.values(configSchema.properties || {}).some(d => d.scope === 'instance');

  // Priority: card saved topics (driver-inferred, real paths) > static tool definition > MCP fallback
  // Static tool.topic_out may have empty topic paths for multiInstance/dynamic tools,
  // so prefer savedTopicOut when it has real paths.
  const toolTopicIn  = typeof toolObj === 'object' ? toolObj.topic_in  : null;
  const toolTopicOut = typeof toolObj === 'object' ? toolObj.topic_out : null;
  const isBundleMcp = (mcp?.tools || []).length > 1;
  const savedOutHasReal = savedTopicOut?.some(t => t.topic);
  const staticOutHasReal = toolTopicOut?.some(t => t.topic);
  const savedInHasReal = savedTopicIn?.some(t => t.topic);
  const staticInHasReal = toolTopicIn?.some(t => t.topic);
  const topicIn  = (savedInHasReal  ? savedTopicIn  : null) || (staticInHasReal  ? toolTopicIn  : null) || (savedTopicIn?.length  ? savedTopicIn  : null) || (toolTopicIn?.length  ? toolTopicIn  : (toolType || isBundleMcp ? [] : mcp?.topic_in  || []));
  const topicOut = topicOutFrom !== undefined ? (savedTopicOut || []) : (savedOutHasReal ? savedTopicOut : null) || (staticOutHasReal ? toolTopicOut : null) || (savedTopicOut?.length ? savedTopicOut : null) || (toolTopicOut?.length ? toolTopicOut : (toolType || isBundleMcp ? [] : mcp?.topic_out || []));
  const effectiveType = toolType || (topicIn.length && topicOut.length ? 'processor' : topicOut.length ? 'sensor' : topicIn.length ? 'actuator' : '');

  el.className = `canvas-card${effectiveType ? ' ' + effectiveType : ''}`;

  const typeBadge = effectiveType ? `<span class="cap-type-badge ${_esc(effectiveType)}">${_esc(effectiveType)}</span>` : '';

  // Build port HTML
  const inPortsHtml = topicIn.map((t, i) => {
    const fmt = t.format || '';
    const colorCls = _fmtColorClass(fmt);
    return `<div class="canvas-port in ${colorCls}" data-dir="in" data-format="${_esc(fmt)}" data-topic="${_esc(t.topic || '')}" data-idx="${i}"></div>`;
  }).join('');

  const outPortsHtml = topicOut.map((t, i) => {
    const fmt = t.format || '';
    const colorCls = _fmtColorClass(fmt);
    const staticAttr = t.topic ? `data-static-topic="${_esc(t.topic)}"` : '';
    return `<div class="canvas-port out ${colorCls}" data-dir="out" data-format="${_esc(fmt)}" data-topic="${_esc(t.topic || '')}" ${staticAttr} data-idx="${i}"></div>`;
  }).join('');

  if (effectiveType === 'controller') {
    // Controller cards: no fields, no execute button — only start/stop/info via header
    el.innerHTML = `
      <div class="canvas-card-body-wrap">
        <div class="canvas-card-header">
          <div class="canvas-card-info">
            <div class="canvas-card-tool" title="${_esc(toolName)}">${typeBadge} ${_esc(toolName)}</div>
            <div class="canvas-card-driver" title="${_esc(driverName)}">${_esc(driverName)}</div>
          </div>
          <button class="tool-card-info-btn canvas-card-info-btn" title="详情"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg></button>
          <button class="canvas-card-close" title="从画布移除">✕</button>
        </div>
      </div>
      <div class="canvas-port-col left">${inPortsHtml}</div>
      <div class="canvas-port-col right">${outPortsHtml}</div>
      <div class="canvas-port-col bottom"><div class="canvas-port executor" data-dir="executor" data-format="executor" data-tip="连接执行器"></div></div>
    `;

    el.querySelector('.canvas-card-close').addEventListener('click', (e) => {
      e.stopPropagation();
      _removeCard(id);
    });

    el.querySelector('.canvas-card-info-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      const liveMcp = _allMcps.find(m => m.id === mcpId);
      if (liveMcp) {
        const liveTopicIn  = _collectInTopics(id, el);
        const liveCard = _cards.find(c => c.id === id);
        const liveTopicOut = (liveCard?.topicOut?.length ? liveCard.topicOut : null)
          || [...el.querySelectorAll('.canvas-port.out')].map(p => ({ topic: p.dataset.topic, format: p.dataset.format }));
        _fetchInfoAndShow(liveMcp, toolObj || toolName, { topicIn: liveTopicIn, topicOut: liveTopicOut, instanceId: id });
      }
    });
  } else if (effectiveType === 'sensor') {
    // Check if sensor has callable actions beyond start/stop/info/config
    const sensorProps = schema?.properties || {};
    const sensorRequired = schema?.required || [];
    const _SENSOR_SYS_ACTIONS = new Set(['start', 'stop', 'info', 'config']);
    const sensorActionDef = sensorProps.action;
    // Support both enum (plain list) and oneOf [{const, title}] formats
    const _actionVals = def => def?.enum || (def?.oneOf?.map(o => o.const).filter(v => v != null)) || [];
    const hasSensorActions = _actionVals(sensorActionDef).some(a => !_SENSOR_SYS_ACTIONS.has(a));

    // Instance config button (for multiInstance sensors with instance-scope fields)
    const sensorInstanceCfgBtn = hasInstanceFields
      ? `<button class="canvas-card-instance-cfg-btn" title="实例配置"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-1.42 3.42 2 2 0 0 1-1.42-.58l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1.08-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-3.42-1.42 2 2 0 0 1 .58-1.42l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1.08 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 1.42-3.42 2 2 0 0 1 1.42.58l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1.08 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 3.42 1.42 2 2 0 0 1-.58 1.42l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1.08z"/></svg></button>`
      : '';

    let sensorFieldsHtml = '';
    if (hasSensorActions) {
      sensorFieldsHtml = Object.entries(sensorProps).map(([key, def]) => {
        const isReq = sensorRequired.includes(key);
        const label = key + (isReq ? ' *' : '');
        let inputHtml;
        const rawVals = _actionVals(def);
        if (rawVals.length || def.enum || def.oneOf) {
          // Build label map from oneOf titles
          const titleMap = {};
          (def.oneOf || []).forEach(o => { if (o.const != null) titleMap[o.const] = o.title || o.const; });
          const allVals = rawVals.length ? rawVals : (def.enum || []);
          const enumVals = key === 'action' ? allVals.filter(v => !_SENSOR_SYS_ACTIONS.has(v)) : allVals;
          if (!enumVals.length) return '';
          const opts = enumVals.map(v => `<option value="${_esc(v)}">${_esc(titleMap[v] || v)}</option>`).join('');
          inputHtml = `<select class="canvas-field-input" data-key="${_esc(key)}">${opts}</select>`;
        } else if (def.format === 'file') {
          const accept = def.accept || '*/*';
          const uploadDir = def.uploadDir || '';
          const uploadTo = def.uploadTo || '';
          inputHtml = `<div class="canvas-field-file"><input type="hidden" class="canvas-field-input" data-key="${_esc(key)}"><button type="button" class="canvas-file-btn" data-accept="${_esc(accept)}"${uploadDir ? ` data-upload-dir="${_esc(uploadDir)}"` : ''}${uploadTo ? ` data-upload-to="${_esc(uploadTo)}"` : ''}>Choose File</button><span class="canvas-file-name"></span></div>`;
        } else {
          const type = def.type === 'number' || def.type === 'integer' ? 'number' : 'text';
          const desc = def.description || '';
          // The help sits under the input rather than in a 40-char placeholder that
          // disappears once typed into; clamped to two lines, the full text is
          // in the label's tooltip.
          inputHtml = `<input class="canvas-field-input" type="${type}" data-key="${_esc(key)}">`
            + (desc ? `<div class="canvas-field-help">${_esc(desc)}</div>` : '');
        }
        return `
          <div class="canvas-field">
            <label class="canvas-field-label" title="${_esc(def.description || '')}">${_esc(label)}</label>
            ${inputHtml}
          </div>`;
      }).join('');
    }

    el.innerHTML = `
      <div class="canvas-card-body-wrap">
        <div class="canvas-card-header">
          <div class="canvas-card-info">
            <div class="canvas-card-tool" title="${_esc(toolName)}">${typeBadge} ${_esc(toolName)}</div>
            <div class="canvas-card-driver" title="${_esc(driverName)}">${_esc(driverName)}</div>
          </div>
          ${sensorInstanceCfgBtn}
          <button class="tool-card-info-btn canvas-card-info-btn" title="详情"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg></button>
          <button class="canvas-card-close" title="从画布移除">✕</button>
        </div>
        ${sensorFieldsHtml ? `<div class="canvas-card-body">${sensorFieldsHtml}</div>` : ''}
        <div class="canvas-card-footer" style="padding:8px 10px">
          ${hasSensorActions ? `<button class="canvas-exec-btn${_projectRunning ? '' : ' locked'}">▶ 执行</button>` : ''}
          ${hasSensorActions ? '<hr class="canvas-footer-divider">' : ''}
          <button class="canvas-view-btn">📡 查看数据流</button>
        </div>
      </div>
      <div class="canvas-port-col left">${inPortsHtml}</div>
      <div class="canvas-port-col right">${outPortsHtml}</div>
    `;

    el.querySelector('.canvas-card-close').addEventListener('click', (e) => {
      e.stopPropagation();
      _removeCard(id);
    });

    el.querySelector('.canvas-card-info-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      const liveMcp = _allMcps.find(m => m.id === mcpId);
      if (liveMcp) {
        const liveTopicIn  = _collectInTopics(id, el);
        const liveCard = _cards.find(c => c.id === id);
        const liveTopicOut = (liveCard?.topicOut?.length ? liveCard.topicOut : null)
          || [...el.querySelectorAll('.canvas-port.out')].map(p => ({ topic: p.dataset.topic, format: p.dataset.format }));
        _fetchInfoAndShow(liveMcp, toolObj || toolName, { topicIn: liveTopicIn, topicOut: liveTopicOut, instanceId: id });
      }
    });

    // Instance config button (multiInstance sensors with instance-scope fields)
    const sensorInstanceCfgBtnEl = el.querySelector('.canvas-card-instance-cfg-btn');
    if (sensorInstanceCfgBtnEl) {
      sensorInstanceCfgBtnEl.addEventListener('click', (e) => {
        e.stopPropagation();
        // Re-lookup configSchema at click time to avoid stale closure
        const liveMcp2 = _allMcps.find(m => m.id === mcpId);
        const liveToolObj2 = (liveMcp2?.tools || []).find(t => (typeof t === 'string' ? t : t.name) === toolName);
        const liveConfigSchema = typeof liveToolObj2 === 'object' ? liveToolObj2.configSchema : null;
        openInstanceConfigModal(mcpId, toolName, id, liveConfigSchema || configSchema,
          typeof liveToolObj2 === 'object' ? liveToolObj2.description : undefined);
      });
    }

    el.querySelector('.canvas-view-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      _openTopicDetailFor(el, mcpId, topicOut);
    });

    const sensorExecBtn = el.querySelector('.canvas-exec-btn');
    if (sensorExecBtn) {
      sensorExecBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        if (!(await _ensureEdit())) return;
        await _executeCard(el, mcpId, toolName, id);
      });
    }

    // Generic file upload buttons for sensor cards (format: 'file' in schema)
    el.querySelectorAll('.canvas-file-btn').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        e.preventDefault();
        const wrapper = btn.closest('.canvas-field-file');
        const hiddenInput = wrapper.querySelector('.canvas-field-input');
        const nameSpan = wrapper.querySelector('.canvas-file-name');
        const fileInput = document.createElement('input');
        fileInput.type = 'file';
        fileInput.accept = btn.dataset.accept || '*/*';
        // Two destinations, and which is correct depends on who reads the file.
        //
        //   uploadTo: 'mcp'  → POST /api/mcp/<id>/file/upload, which streams the
        //     bytes to the service owning this tool. That service writes them
        //     where it can see them and returns *its own* absolute path. This is
        //     the only thing that works when the tool runs in another container:
        //     agent-core and perception share no filesystem, so a path minted
        //     here is meaningless there.
        //   default → agent-core's own /tmp/uploads, right for a tool that
        //     agent-core serves itself (remote_image, remote_audio).
        const uploadTo = btn.dataset.uploadTo || '';
        const uploadDir = btn.dataset.uploadDir || '/tmp/uploads';
        fileInput.onchange = async () => {
          if (!fileInput.files[0]) return;
          btn.textContent = 'Uploading...';
          const form = new FormData();
          form.append('file', fileInput.files[0]);
          let endpoint = '/api/file/upload';
          if (uploadTo === 'mcp') {
            endpoint = `/api/mcp/${encodeURIComponent(mcpId)}/file/upload`;
          } else {
            form.append('path', uploadDir);
          }
          try {
            if (_draftEditing) return;
            const res = await fetch(endpoint, { method: 'POST', body: form });
            const data = await res.json();
            if (data.code === 200) {
              // The proxy replies with the receiving container's own path; the
              // local endpoint does not, so derive it as before.
              hiddenInput.value = uploadTo === 'mcp'
                ? ((data.data && data.data.path) || '')
                : uploadDir.replace(/\/$/, '') + '/' + fileInput.files[0].name;
              nameSpan.textContent = fileInput.files[0].name;
              btn.textContent = 'Re-select';
            } else {
              // Surface the reason: the proxy distinguishes "the service is not
              // listening" (an image predating the endpoint) from "it refused
              // the file", and a bare "Failed" hides which.
              btn.textContent = 'Failed';
              btn.title = data.message || '';
              console.warn('[canvas] upload failed:', data.message || data);
              setTimeout(() => { btn.textContent = 'Choose File'; }, 2000);
            }
          } catch (err) {
            btn.textContent = 'Error';
            btn.title = String(err);
            setTimeout(() => { btn.textContent = 'Choose File'; }, 2000);
          }
        };
        fileInput.click();
      });
    });
  } else {
    // Actuator/processor/default card
    const props   = schema?.properties || {};
    const required = schema?.required || [];

    const _SYSTEM_ACTIONS = new Set(['start', 'stop', 'info', 'config']);
    const _TOPIC_KEY_RE = /input.*topic|topic.*in|output.*topic|topic.*out/i;
    const fieldsHtml = Object.entries(props).map(([key, def]) => {
      // Hide auto-populated topic fields for processor cards
      if ((effectiveType === 'processor' || effectiveType === 'actuator') && _TOPIC_KEY_RE.test(key)) return '';
      const isReq = required.includes(key);
      const label = key + (isReq ? ' *' : '');
      let inputHtml;
      if (def.enum) {
        // Filter system actions from processor cards
        let enumVals = def.enum;
        if (key === 'action') {
          enumVals = enumVals.filter(v => !_SYSTEM_ACTIONS.has(v));
          // The page owns internal actions; the card exposes its entry and public actions.
          if (schema['x-workbench'] && schema['x-action-params']) {
            enumVals = enumVals.filter(v => v === schema['x-workbench'].entry || v in schema['x-action-params']);
          }
        }
        if (!enumVals.length) return '';  // hide field entirely if no options left
        const titles = Object.fromEntries((def.oneOf || []).map(o => [o.const, o.title || o.const]));
        const opts = enumVals.map(v => `<option value="${_esc(v)}">${_esc(titles[v] || v)}</option>`).join('');
        inputHtml = `<select class="canvas-field-input" data-key="${_esc(key)}">${opts}</select>`;
      } else if (def.format === 'file') {
        const accept = def.accept || '*/*';
        const uploadDir = def.uploadDir || '';
        const uploadTo = def.uploadTo || '';
        inputHtml = `<div class="canvas-field-file"><input type="hidden" class="canvas-field-input" data-key="${_esc(key)}"><button class="canvas-file-btn" data-accept="${_esc(accept)}"${uploadDir ? ` data-upload-dir="${_esc(uploadDir)}"` : ''}${uploadTo ? ` data-upload-to="${_esc(uploadTo)}"` : ''}>选择文件</button><span class="canvas-file-name"></span></div>`;
      } else {
        const type = def.type === 'number' || def.type === 'integer' ? 'number' : 'text';
        const desc = def.description || '';
        // The help sits under the input rather than in a 40-char placeholder that
        // disappears once typed into; clamped to two lines, the full text is
        // in the label's tooltip.
        inputHtml = `<input class="canvas-field-input" type="${type}" data-key="${_esc(key)}">`
          + (desc ? `<div class="canvas-field-help">${_esc(desc)}</div>` : '');
      }
      return `
        <div class="canvas-field">
          <label class="canvas-field-label" title="${_esc(def.description || '')}">${_esc(label)}</label>
          ${inputHtml}
        </div>`;
    }).join('');

    // Controller gets an additional bottom executor port
    const executorPortHtml = effectiveType === 'controller'
      ? `<div class="canvas-port-col bottom"><div class="canvas-port executor" data-dir="executor" data-format="executor" data-tip="连接执行器"></div></div>`
      : '';

    // Determine if there are any usable fields/actions left
    const hasUsableFields = fieldsHtml.replace(/\s/g, '').length > 0;

    // Any card that *produces* a stream gets a "查看数据流" button — the renderer
    // is chosen by the topic's `format`, which does not care about the card's
    // type. Actuators were excluded only because none of them had an output
    // topic until phanthy_music became one; line ~1195 already pairs
    // processor||actuator for the same reason.
    const showViewBtn = (effectiveType === 'processor' || effectiveType === 'actuator')
      && topicOut.length > 0;

    const instanceCfgBtn = hasInstanceFields
      ? `<button class="canvas-card-instance-cfg-btn" title="实例配置"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-1.42 3.42 2 2 0 0 1-1.42-.58l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09a1.65 1.65 0 0 0-1.08-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-3.42-1.42 2 2 0 0 1 .58-1.42l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09a1.65 1.65 0 0 0 1.51-1.08 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 1.42-3.42 2 2 0 0 1 1.42.58l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1.08 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 3.42 1.42 2 2 0 0 1-.58 1.42l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1.08z"/></svg></button>`
      : '';

    el.innerHTML = `
      <div class="canvas-card-body-wrap">
        <div class="canvas-card-header">
          <div class="canvas-card-info">
            <div class="canvas-card-tool" title="${_esc(toolName)}">${typeBadge} ${_esc(toolName)}</div>
            <div class="canvas-card-driver" title="${_esc(driverName)}">${_esc(driverName)}</div>
          </div>
          ${instanceCfgBtn}
          <button class="tool-card-info-btn canvas-card-info-btn" title="详情"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg></button>
          <button class="canvas-card-close" title="从画布移除">✕</button>
        </div>
        ${fieldsHtml ? `<div class="canvas-card-body">${fieldsHtml}</div>` : ''}
        <div class="canvas-card-footer"${!fieldsHtml ? ' style="padding:8px 10px"' : ''}>
          ${hasUsableFields ? `<button class="canvas-exec-btn${_projectRunning ? '' : ' locked'}">▶ 执行</button>` : ''}
          ${hasUsableFields && showViewBtn ? '<hr class="canvas-footer-divider">' : ''}
          ${showViewBtn ? '<button class="canvas-view-btn">📡 查看数据流</button>' : ''}
        </div>
      </div>
      <div class="canvas-port-col left">${inPortsHtml}</div>
      <div class="canvas-port-col right">${outPortsHtml}</div>
      ${executorPortHtml}
    `;

    el.querySelector('.canvas-card-close').addEventListener('click', (e) => {
      e.stopPropagation();
      _removeCard(id);
    });

    // x-action-params: 根据选中的 action 动态显隐参数字段
    const actionParams = schema?.['x-action-params'];
    if (actionParams) {
      const actionSelect = el.querySelector('.canvas-field-input[data-key="action"]');
      if (actionSelect) {
        const _applyActionParams = () => {
          const selected = actionSelect.value;
          const paramKeys = actionParams[selected]?.params || [];
          el.querySelectorAll('.canvas-field').forEach(field => {
            const key = field.querySelector('.canvas-field-input')?.dataset?.key;
            if (!key || key === 'action') return;
            field.style.display = paramKeys.includes(key) ? '' : 'none';
          });
          // Showing/hiding fields changes the card's height, which moves every
          // port on it. The card ResizeObserver (_syncGeometryObservers) now
          // covers this, but ask explicitly too so the behaviour does not
          // depend on ResizeObserver being available.
          _scheduleRedraw();
        };
        actionSelect.addEventListener('change', async () => {
          if (!(await _ensureEdit())) {
            _applyActionParams();  // revert visual to match current state
            return;
          }
          _applyActionParams();
        });
        _applyActionParams();  // 初始应用
      }
    }

    el.querySelector('.canvas-card-info-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      const liveMcp = _allMcps.find(m => m.id === mcpId);
      if (liveMcp) {
        const liveTopicIn  = _collectInTopics(id, el);
        const liveCard = _cards.find(c => c.id === id);
        const liveTopicOut = (liveCard?.topicOut?.length ? liveCard.topicOut : null)
          || [...el.querySelectorAll('.canvas-port.out')].map(p => ({ topic: p.dataset.topic, format: p.dataset.format }));
        _fetchInfoAndShow(liveMcp, toolObj || toolName, { topicIn: liveTopicIn, topicOut: liveTopicOut, instanceId: id });
      }
    });

    // Instance config button (for multiInstance tools with instance-scope fields)
    const instanceCfgBtnEl = el.querySelector('.canvas-card-instance-cfg-btn');
    if (instanceCfgBtnEl) {
      instanceCfgBtnEl.addEventListener('click', (e) => {
        e.stopPropagation();
        // Re-lookup configSchema at click time to avoid stale closure
        const liveMcp2 = _allMcps.find(m => m.id === mcpId);
        const liveToolObj2 = (liveMcp2?.tools || []).find(t => (typeof t === 'string' ? t : t.name) === toolName);
        const liveConfigSchema = typeof liveToolObj2 === 'object' ? liveToolObj2.configSchema : null;
        openInstanceConfigModal(mcpId, toolName, id, liveConfigSchema || configSchema,
          typeof liveToolObj2 === 'object' ? liveToolObj2.description : undefined);
      });
    }

    const execBtn = el.querySelector('.canvas-exec-btn');
    if (execBtn) {
      execBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        if (!(await _ensureEdit())) return;
        await _executeCard(el, mcpId, toolName);
      });
    }

    const viewBtn = el.querySelector('.canvas-view-btn');
    if (viewBtn) {
      viewBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        _openTopicDetailFor(el, mcpId, topicOut);
      });
    }

    // remote_mic 特殊渲染：麦克风录音按钮
    // remote_mic: no manual button — mic auto-starts with project

    // Generic file upload buttons (format: 'file' in schema)
    el.querySelectorAll('.canvas-file-btn').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        e.preventDefault();
        const wrapper = btn.closest('.canvas-field-file');
        const hiddenInput = wrapper.querySelector('.canvas-field-input');
        const nameSpan = wrapper.querySelector('.canvas-file-name');
        const fileInput = document.createElement('input');
        fileInput.type = 'file';
        fileInput.accept = btn.dataset.accept || '*/*';
        // Where the upload lands. Defaults to agent-core's own /tmp/uploads,
        // which is right for a tool served by agent-core itself (remote_image,
        // remote_audio). A tool in *another* container cannot see that path, so
        // its schema declares `uploadDir` pointing at a directory both
        // containers mount — see perception's face_recognition card.
        const uploadDir = btn.dataset.uploadDir || '/tmp/uploads';
        fileInput.onchange = async () => {
          if (!fileInput.files[0]) return;
          btn.textContent = 'Uploading...';
          const form = new FormData();
          form.append('file', fileInput.files[0]);
          form.append('path', uploadDir);
          try {
            if (_draftEditing) return;
            const res = await fetch('/api/file/upload', { method: 'POST', body: form });
            const data = await res.json();
            if (data.code === 200) {
              hiddenInput.value = uploadDir.replace(/\/$/, '') + '/' + fileInput.files[0].name;
              nameSpan.textContent = fileInput.files[0].name;
              btn.textContent = 'Re-select';
            } else {
              btn.textContent = 'Failed';
              setTimeout(() => { btn.textContent = 'Choose File'; }, 2000);
            }
          } catch (err) {
            btn.textContent = 'Error';
            setTimeout(() => { btn.textContent = 'Choose File'; }, 2000);
          }
        };
        fileInput.click();
      });
    });
  }

  return el;
}

function _fmtColorClass(fmt) {
  if (fmt.startsWith('audio')) return 'fmt-audio';
  if (fmt.startsWith('data/json') || fmt.startsWith('text')) return 'fmt-json';
  if (fmt.startsWith('image') || fmt.startsWith('video')) return 'fmt-visual';
  return 'fmt-default';
}

// ── Port hover tooltip ────────────────────────────────────────────────────────
// Replaces the native `title`, whose ~1s delay made it useless for telling apart
// several same-format ports on one card. Text is read from the DOM at hover time
// rather than baked in at render: most topics are resolved later (by
// _resolveAllTopics, by connection propagation, or by an async `info` call), so a
// stored copy would go stale.

let _portTip = null;

function _ensurePortTip() {
  if (_portTip) return _portTip;
  _portTip = document.createElement('div');
  _portTip.className = 'canvas-port-tip';
  _portTip.innerHTML = '<span class="canvas-port-tip-fmt"></span><span class="canvas-port-tip-topic"></span>';
  document.body.appendChild(_portTip);
  return _portTip;
}

function _hidePortTip() {
  if (_portTip) _portTip.classList.remove('visible');
}

function _showPortTip(port) {
  const tip = _ensurePortTip();
  const fmt = port.dataset.tip || port.dataset.format || '?';
  // An out-port with no topic yet is unresolved, not topic-less — say so rather
  // than showing the format alone, which is what made the ports ambiguous.
  const topic = port.dataset.tip ? '' : (port.dataset.topic || (port.dataset.dir === 'out' ? '(未解析)' : ''));

  tip.querySelector('.canvas-port-tip-fmt').textContent = fmt;
  const topicEl = tip.querySelector('.canvas-port-tip-topic');
  topicEl.textContent = topic;
  topicEl.style.display = topic ? '' : 'none';
  tip.classList.toggle('unresolved', topic === '(未解析)');
  tip.classList.add('visible');

  // Ports live inside the zoom/pan viewport, so anchor off the on-screen rect and
  // position fixed — the tooltip then stays a constant size at any zoom level.
  const r = port.getBoundingClientRect();
  const tw = tip.offsetWidth;
  const th = tip.offsetHeight;
  const below = r.top < th + 12;
  let left = r.left + r.width / 2 - tw / 2;
  left = Math.max(8, Math.min(left, window.innerWidth - tw - 8));
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(below ? r.bottom + 8 : r.top - th - 8)}px`;
  tip.classList.toggle('below', below);
}

function _setupPortTooltip() {
  // mouseover fires for every element, so the non-port case doubles as mouseout.
  document.addEventListener('mouseover', (e) => {
    const port = e.target.closest?.('.canvas-port');
    if (port && !_draggingConn) _showPortTip(port);
    else _hidePortTip();
  });
  // Dragging a connection or panning/zooming moves the port out from under it.
  document.addEventListener('pointerdown', _hidePortTip);
  document.addEventListener('wheel', _hidePortTip, { passive: true });
}

// ── Config overlay helpers ─────────────────────────────────────────────────

// ── Port drag-to-connect ──────────────────────────────────────────────────────

function _setupPortDrag() {
  document.addEventListener('pointermove', (e) => {
    if (!_draggingConn) return;
    const vpRect = _viewport.getBoundingClientRect();
    const x2 = (e.clientX - vpRect.left) / _zoom;
    const y2 = (e.clientY - vpRect.top) / _zoom;
    const x1 = parseFloat(_draggingConn.tempPath.dataset.x1);
    const y1 = parseFloat(_draggingConn.tempPath.dataset.y1);

    if (_draggingConn.type === 'executor') {
      // Vertical bezier for executor connections
      const cy = Math.max(Math.abs(y2 - y1) * 0.5, 60);
      _draggingConn.tempPath.setAttribute('d', `M${x1},${y1} C${x1},${y1+cy} ${x2},${y2-cy} ${x2},${y2}`);
    } else {
      const cx = Math.abs(x2 - x1) * 0.5;
      _draggingConn.tempPath.setAttribute('d', `M${x1},${y1} C${x1+cx},${y1} ${x2-cx},${y2} ${x2},${y2}`);
    }

    // Card-level hover detection during drag
    const elUnder = document.elementFromPoint(e.clientX, e.clientY);
    const hoverCard = elUnder?.closest('.canvas-card');
    const prevHover = _draggingConn._hoveredCard;

    if (prevHover && prevHover !== hoverCard) {
      prevHover.classList.remove('conn-hover-match', 'conn-hover-mismatch');
      const oldTip = prevHover.querySelector('.conn-hover-tip');
      if (oldTip) oldTip.remove();
    }

    if (hoverCard && hoverCard.dataset.cardId !== _draggingConn.fromCardId) {
      if (_draggingConn.type === 'executor') {
        hoverCard.classList.remove('conn-hover-mismatch');
        hoverCard.classList.add('conn-hover-match');
      } else {
        const hasMatch = hoverCard.querySelector(`.canvas-port.in[data-format="${_draggingConn.format}"]`);
        const isMatch = !!hasMatch;
        hoverCard.classList.remove('conn-hover-match', 'conn-hover-mismatch');
        hoverCard.classList.add(isMatch ? 'conn-hover-match' : 'conn-hover-mismatch');

        // Show / update tooltip
        let tip = hoverCard.querySelector('.conn-hover-tip');
        if (!tip) {
          tip = document.createElement('div');
          tip.className = 'conn-hover-tip';
          hoverCard.appendChild(tip);
        }
        tip.textContent = isMatch ? '数据类型匹配' : '数据类型不匹配';
        tip.classList.toggle('match', isMatch);
        tip.classList.toggle('mismatch', !isMatch);
      }
      _draggingConn._hoveredCard = hoverCard;
    } else if (!hoverCard || hoverCard.dataset.cardId === _draggingConn.fromCardId) {
      _draggingConn._hoveredCard = null;
    }
  });

  document.addEventListener('pointerup', (e) => {
    if (!_draggingConn) return;

    // Remove highlights
    _viewport.querySelectorAll('.canvas-port.port-compatible').forEach(p => p.classList.remove('port-compatible'));
    _viewport.querySelectorAll('.canvas-card.exec-target').forEach(c => c.classList.remove('exec-target'));
    _viewport.querySelectorAll('.canvas-card.conn-hover-match, .canvas-card.conn-hover-mismatch').forEach(c => {
      c.classList.remove('conn-hover-match', 'conn-hover-mismatch');
      const tip = c.querySelector('.conn-hover-tip');
      if (tip) tip.remove();
    });
    _connSvg.classList.remove('dragging-active');

    const target = document.elementFromPoint(e.clientX, e.clientY);

    if (_draggingConn.type === 'executor') {
      // Executor connection: drop on any card (no format matching)
      const toCard = target?.closest('.canvas-card');
      if (toCard && toCard.dataset.cardId !== _draggingConn.fromCardId) {
        const toCardId = toCard.dataset.cardId;
        // Avoid duplicate executor connections
        const dup = _execConnections.some(c => c.fromCardId === _draggingConn.fromCardId && c.toCardId === toCardId);
        if (!dup) {
          const toCardData = _cards.find(c => c.id === toCardId);
          const connId = 'exec-' + Date.now().toString(36);
          _execConnections.push({
            id: connId,
            fromCardId: _draggingConn.fromCardId,
            toCardId: toCardId,
            toToolName: toCardData?.toolName || '',
            toMcpId: toCardData?.mcpId || '',
          });
          _scheduleRedraw();
          _logActivity('executor', `绑定执行器: ${toCardData?.toolName || toCardId}`);
          _saveLayout({ draft: true });
        }
      }
    } else {
      // Topic connection: drop on compatible in-port (or card-level fallback)
      let inPort = target?.closest('.canvas-port.in');
      let toCard = inPort?.closest('.canvas-card');

      // Fallback: if dropped on card area (not directly on a port), find first matching in-port
      if (!inPort) {
        toCard = target?.closest('.canvas-card');
        if (toCard && toCard.dataset.cardId !== _draggingConn.fromCardId) {
          inPort = toCard.querySelector(`.canvas-port.in[data-format="${_draggingConn.format}"]`);
        }
      }

      if (inPort && inPort.dataset.format === _draggingConn.format && toCard && toCard.dataset.cardId !== _draggingConn.fromCardId) {
        const connId = 'conn-' + Date.now().toString(36);
        _connections.push({
          id: connId,
          fromCardId: _draggingConn.fromCardId,
          fromPortIdx: _draggingConn.fromPortEl.dataset.idx,
          toCardId: toCard.dataset.cardId,
          toPortIdx: inPort.dataset.idx,
          format: _draggingConn.format,
          fromTopic: _draggingConn.topic,
        });

        _resolveAllTopics();
        _scheduleRedraw();
        _saveLayout({ draft: true });

        const toCardData = _cards.find(c => c.id === toCard.dataset.cardId);
        if (!_draftEditing && toCardData && _projectRunning) {
          // Restart on the card's *whole* input set, not just the link that was
          // just drawn. Perception rebuilds a node whose input_topic differs
          // from the one it holds (plugins/tts.py), so naming only the new topic
          // silently unbound whatever the card was already consuming — drawing a
          // second line into a TTS card killed the first one.
          const topics = _inputTopicsFor(toCardData);
          const resolvedInPort = toCard.querySelector(`.canvas-port.in[data-idx="${inPort.dataset.idx}"]`);
          const args = topics.length
            ? inputArgs(topics)
            : { input_topic: resolvedInPort?.dataset.topic || _draggingConn.topic };
          _triggerAction(toCardData.mcpId, toCardData.toolName, 'start',
                         { ...args, instance_id: toCardData.id });
        }
        // The destination's output topic is derived from this new input;
        // _resolveAllTopics above already scheduled that refetch, and doing it
        // here as well raced it — this path passes the dragged topic, which is
        // empty when the source's own topic has not resolved yet, and whichever
        // reply landed last won.
      }
    }

    // Cleanup
    if (_draggingConn.tempPath) _draggingConn.tempPath.remove();
    _draggingConn = null;
  });

  // Delegate pointerdown on out ports and executor ports
  _viewport.addEventListener('pointerdown', async (e) => {
    const outPort = e.target.closest('.canvas-port.out');
    const execPort = !outPort ? e.target.closest('.canvas-port.executor') : null;
    if (!outPort && !execPort) return;
    if (_refuseEdit()) return;
    if (!(await _ensureEdit())) return;
    e.preventDefault();
    e.stopPropagation();

    const port = outPort || execPort;
    const card = port.closest('.canvas-card');
    if (!card) return;

    const portRect = port.getBoundingClientRect();
    const vpRect = _viewport.getBoundingClientRect();
    const x1 = (portRect.left + portRect.width / 2 - vpRect.left) / _zoom;
    const y1 = (portRect.top + portRect.height / 2 - vpRect.top) / _zoom;

    const isExecutor = !!execPort;
    const tempLine = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    tempLine.classList.add('connector-temp');
    if (isExecutor) tempLine.classList.add('executor-temp');
    tempLine.dataset.x1 = x1;
    tempLine.dataset.y1 = y1;
    tempLine.setAttribute('d', `M${x1},${y1} C${x1},${y1} ${x1},${y1} ${x1},${y1}`);
    _connSvg.appendChild(tempLine);

    _draggingConn = {
      fromCardId: card.dataset.cardId,
      fromPortEl: port,
      format: isExecutor ? 'executor' : port.dataset.format,
      topic: isExecutor ? '' : port.dataset.topic,
      tempPath: tempLine,
      type: isExecutor ? 'executor' : 'topic',
      _hoveredCard: null,
    };

    // Elevate SVG so temp line renders above cards
    _connSvg.classList.add('dragging-active');

    if (isExecutor) {
      // Highlight all other cards as valid executor targets
      _viewport.querySelectorAll('.canvas-card').forEach(c => {
        if (c.dataset.cardId !== card.dataset.cardId) c.classList.add('exec-target');
      });
    } else {
      // Highlight compatible in-ports
      _viewport.querySelectorAll('.canvas-port.in').forEach(p => {
        if (p.dataset.format === port.dataset.format && p.closest('.canvas-card') !== card) {
          p.classList.add('port-compatible');
        }
      });
    }
  });
}

/**
 * True when the canvas subtree is actually laid out.
 *
 * Both monitor mode (`#app.monitor-active .canvas-area`) and the mobile
 * settings/account panels (`#app.settings-active .canvas-area`) hide the canvas
 * with `display:none`. getBoundingClientRect() inside a display:none subtree
 * returns all zeros, so a redraw that lands there writes every path as a
 * zero-length segment at the world origin — and because the redraw is purely
 * event-driven, nothing recomputes it when the canvas comes back. That is one
 * of the ways connectors "disappear". The 10s MCP poll and async topic fetches
 * make it easy to hit.
 */
function _canvasVisible() {
  return !!_viewport && _viewport.offsetParent !== null;
}

// ── Redraw scheduling ─────────────────────────────────────────────────────────

let _redrawRaf = null;

/**
 * Coalesce redraws to one per frame. Card drag, the resize observer and the
 * MCP poll can all ask for a redraw within the same frame; each redraw measures
 * every port, so doing it once is both cheaper and visually identical.
 */
function _scheduleRedraw() {
  if (_redrawRaf !== null) return;
  _redrawRaf = requestAnimationFrame(() => {
    _redrawRaf = null;
    _redrawConnections();
  });
}

/**
 * Watches everything whose geometry the connector endpoints depend on.
 *
 * Ports are vertically centred in a full-height column (`.canvas-port-col`,
 * `justify-content:center`), so *any* change in a card's height moves every
 * port on it. Card height changes in a lot of places that have no reason to
 * know about connectors — appending an execution result, a longer driver name
 * wrapping onto a second line, a web font swapping in, a config field being
 * revealed. Each of those used to leave the lines anchored where the ports
 * used to be; observing the cards fixes the whole class at once instead of
 * chasing each call site.
 *
 * `_canvasEl` is observed too: it covers window resizes, and its box going
 * 0 -> non-zero is the signal that the canvas became visible again, which is
 * what flushes the redraw deferred by _canvasVisible().
 */
let _geomObs = null;

function _syncGeometryObservers() {
  if (typeof ResizeObserver === 'undefined') return;
  if (!_geomObs) _geomObs = new ResizeObserver(() => _scheduleRedraw());
  // Cheap to rebuild wholesale (a handful of cards) and avoids leaking
  // observations of card elements that have been replaced or removed.
  _geomObs.disconnect();
  if (_canvasEl) _geomObs.observe(_canvasEl);
  for (const card of _cards) if (card.el) _geomObs.observe(card.el);
}

// ── Connector drawing ─────────────────────────────────────────────────────────

/**
 * Resolve a saved connection endpoint to a live port element.
 *
 * `data-idx` is just the position of the topic in the card's topicIn/topicOut
 * array, and updateCanvasMcps rebuilds a card whenever the driver reports a
 * different topic list — which renumbers the ports. A connection saved against
 * the old numbering then resolves to nothing. Falling back to a unique
 * format match recovers the common case; anything else is reported rather than
 * silently skipped, because the connection stays in _connections and is still
 * persisted, so it can reappear later and looks like a flickering line.
 */
function _findPort(cardEl, dir, idx, format) {
  const ports = Array.from(cardEl.querySelectorAll(`.canvas-port.${dir}`));
  const byIdx = ports.find(p => p.dataset.idx === String(idx));
  if (byIdx) return byIdx;
  if (format) {
    const byFmt = ports.filter(p => p.dataset.format === format);
    if (byFmt.length === 1) return byFmt[0];
  }
  return null;
}

// Connection ids already reported as undrawable. Kept out of the connection
// objects themselves because _saveLayout serializes those verbatim.
const _unresolvedWarned = new Set();

function _warnUnresolved(conn, reason) {
  if (_unresolvedWarned.has(conn.id)) return;  // redraw runs per frame during a drag
  _unresolvedWarned.add(conn.id);
  _logActivity('warn', `连线无法绘制（${reason}），请重新连接: ${conn.id}`);
}

const _ARROW_BY_FMT = {
  'fmt-audio':  'conn-arrow-audio',
  'fmt-json':   'conn-arrow-json',
  'fmt-visual': 'conn-arrow-visual',
};

/**
 * Get the DOM for a connection, creating it (and binding its listeners) once.
 * `onDelete` is invoked by both the × button and the right-click handler.
 */
function _connectorEls(conn, onDelete) {
  let entry = _connEls.get(conn.id);
  if (entry) return entry;

  const hit = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  hit.classList.add('connector-hit');

  const line = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  line.classList.add('connector-line');

  const btn = document.createElement('button');
  btn.className = 'conn-delete-btn';
  btn.textContent = '×';
  btn.dataset.connId = conn.id;

  const showBtn = () => btn.classList.add('visible');
  const hideBtn = () => { if (!btn.matches(':hover')) btn.classList.remove('visible'); };
  hit.addEventListener('mouseenter', showBtn);
  hit.addEventListener('mouseleave', hideBtn);
  line.addEventListener('mouseenter', showBtn);
  line.addEventListener('mouseleave', hideBtn);
  btn.addEventListener('mouseleave', () => btn.classList.remove('visible'));
  btn.addEventListener('click', (e) => { e.stopPropagation(); onDelete(); });
  line.addEventListener('contextmenu', (e) => { e.preventDefault(); onDelete(); });

  _connSvg.appendChild(hit);
  _connSvg.appendChild(line);
  _viewport.appendChild(btn);

  entry = { hit, line, btn };
  _connEls.set(conn.id, entry);
  return entry;
}

function _dropConnector(id) {
  const entry = _connEls.get(id);
  if (!entry) return;
  entry.hit.remove();
  entry.line.remove();
  entry.btn.remove();
  _connEls.delete(id);
}

function _removeTopicConnection(connId) {
  const conn = _connections.find(c => c.id === connId);
  if (!conn) return;
  _connections = _connections.filter(c => c.id !== connId);
  _resolveAllTopics();
  _autoStopOnDisconnect(conn.toCardId, conn.toPortIdx, conn.fromTopic);
  _scheduleRedraw();
  _saveLayout({ draft: true });
}

function _redrawConnections() {
  if (!_connSvg || !_viewport) return;
  // Deferred rather than drawn wrong — see _canvasVisible. The observer on
  // _canvasEl re-schedules this once the canvas has a box again.
  if (!_canvasVisible()) return;

  const alive = new Set();
  const vpRect = _viewport.getBoundingClientRect();
  const toWorldX = v => (v - vpRect.left) / _zoom;
  const toWorldY = v => (v - vpRect.top) / _zoom;

  for (const conn of _connections) {
    const fromCard = _cards.find(c => c.id === conn.fromCardId);
    const toCard = _cards.find(c => c.id === conn.toCardId);
    if (!fromCard || !toCard) continue;

    const fromPort = _findPort(fromCard.el, 'out', conn.fromPortIdx, conn.format);
    const toPort = _findPort(toCard.el, 'in', conn.toPortIdx, conn.format);
    if (!fromPort || !toPort) { _warnUnresolved(conn, '端口已变更'); continue; }
    _unresolvedWarned.delete(conn.id);

    const fromRect = fromPort.getBoundingClientRect();
    const toRect = toPort.getBoundingClientRect();

    const x1 = toWorldX(fromRect.left + fromRect.width / 2);
    const y1 = toWorldY(fromRect.top + fromRect.height / 2);
    const x2 = toWorldX(toRect.left + toRect.width / 2);
    const y2 = toWorldY(toRect.top + toRect.height / 2);
    const cx = Math.max(Math.abs(x2 - x1) * 0.5, 60);
    const d = `M${x1},${y1} C${x1+cx},${y1} ${x2-cx},${y2} ${x2},${y2}`;

    const { hit, line, btn } = _connectorEls(conn, () => {
      if (_refuseEdit()) return;
      _ensureEdit().then(ok => { if (ok) _removeTopicConnection(conn.id); });
    });
    hit.setAttribute('d', d);
    line.setAttribute('d', d);
    const fmtCls = _fmtColorClass(conn.format);
    line.setAttribute('class', `connector-line ${fmtCls}`);
    line.setAttribute('marker-end', `url(#${_ARROW_BY_FMT[fmtCls] || 'conn-arrow'})`);
    btn.style.left = (x1 + x2) / 2 + 'px';
    btn.style.top  = (y1 + y2) / 2 + 'px';
    alive.add(conn.id);
  }

  // ── Executor connections (vertical, dashed emerald) ──
  for (const conn of _execConnections) {
    const fromCard = _cards.find(c => c.id === conn.fromCardId);
    const toCard = _cards.find(c => c.id === conn.toCardId);
    if (!fromCard || !toCard) continue;

    const execPort = fromCard.el.querySelector('.canvas-port.executor');
    if (!execPort) { _warnUnresolved(conn, '执行器端口已消失'); continue; }
    _unresolvedWarned.delete(conn.id);

    const fromRect = execPort.getBoundingClientRect();
    // Target: top center of the destination card
    const toCardRect = toCard.el.getBoundingClientRect();

    const x1 = toWorldX(fromRect.left + fromRect.width / 2);
    const y1 = toWorldY(fromRect.top + fromRect.height / 2);
    const x2 = toWorldX(toCardRect.left + toCardRect.width / 2);
    const y2 = toWorldY(toCardRect.top);
    const cy = Math.max(Math.abs(y2 - y1) * 0.5, 60);
    const d = `M${x1},${y1} C${x1},${y1+cy} ${x2},${y2-cy} ${x2},${y2}`;

    const { hit, line, btn } = _connectorEls(conn, async () => {
      if (!(await _ensureEdit())) return;
      _execConnections = _execConnections.filter(c => c.id !== conn.id);
      _logActivity('executor', `解绑执行器: ${conn.toToolName || conn.toCardId}`);
      _scheduleRedraw();
      _saveLayout({ draft: true });
    });
    hit.setAttribute('d', d);
    line.setAttribute('d', d);
    line.setAttribute('class', 'connector-line executor-conn');
    line.setAttribute('marker-end', 'url(#exec-arrow)');
    btn.style.left = (x1 + x2) / 2 + 'px';
    btn.style.top  = (y1 + y2) / 2 + 'px';
    alive.add(conn.id);
  }

  for (const id of Array.from(_connEls.keys())) {
    if (!alive.has(id)) _dropConnector(id);
  }
}

// ── Topic propagation (deterministic, topological-sort based) ─────────────────

/**
 * Resolve all topic assignments across the canvas graph.
 *
 * Algorithm: BFS from source nodes (cards with no inbound data connections).
 * Static topics (declared by MCP) are preserved; derived topics are computed
 * as parentTopic + '/' + toolName. Updates both DOM port attributes and
 * connection.fromTopic for persistence.
 */
function _resolveAllTopics() {
  // 1. Reset out-ports to static topics (read from _allMcps, not DOM alone)
  for (const card of _cards) {
    // Lookup the authoritative static topics from live MCP data
    const mcp = _allMcps.find(m => m.id === card.mcpId);
    const tools = mcp?.tools || [];
    const toolObj = tools.find(t => (typeof t === 'string' ? t : t.name) === card.toolName);
    const toolTopicOut = typeof toolObj === 'object' ? toolObj.topic_out : null;
    // Priority: card.topicOut (driver-inferred, has real paths) > static tool definition > MCP fallback
    // card.topicOut is populated by _fetchTopicsFromDriver; static tool.topic_out may have empty topic paths
    // for multiInstance tools, so only fall back to it when card has no real topics.
    const isBundleMcp = (mcp?.tools || []).length > 1;
    const toolType = (typeof toolObj === 'object' ? toolObj.type : '') || '';
    const cardHasRealTopic = card.topicOut?.some(t => t.topic);
    const staticHasRealTopic = toolTopicOut?.some(t => t.topic);
    // An explicit info result, including no outputs, outranks static metadata.
    const topicOut = card.topicOutFrom !== undefined ? card.topicOut : (cardHasRealTopic ? card.topicOut : null)
      || (staticHasRealTopic ? toolTopicOut : null)
      || (card.topicOut?.length ? card.topicOut : (toolType || isBundleMcp ? [] : mcp?.topic_out || []));

    const outPorts = [...card.el.querySelectorAll('.canvas-port.out')];
    for (let i = 0; i < outPorts.length; i++) {
      const staticTopic = topicOut[i]?.topic
        || (card.topicOutFrom === undefined ? outPorts[i].dataset.staticTopic || '' : '');
      outPorts[i].dataset.topic = staticTopic;
    }
    for (const port of card.el.querySelectorAll('.canvas-port.in')) {
      port.dataset.topic = '';
    }
  }

  // 2. Build adjacency structures
  const outgoing = {};  // cardId → [connections from this card]
  const inDegree = {};  // cardId → number of inbound connections
  for (const card of _cards) {
    outgoing[card.id] = [];
    inDegree[card.id] = 0;
  }
  for (const conn of _connections) {
    if (outgoing[conn.fromCardId]) outgoing[conn.fromCardId].push(conn);
    inDegree[conn.toCardId] = (inDegree[conn.toCardId] || 0) + 1;
  }

  // 3. BFS from sources (inDegree === 0)
  const queue = _cards.filter(c => inDegree[c.id] === 0).slice();
  const visited = new Set();

  while (queue.length) {
    const card = queue.shift();
    if (visited.has(card.id)) continue;
    visited.add(card.id);

    // Propagate to downstream cards
    for (const conn of outgoing[card.id]) {
      const fromPort = card.el.querySelector(`.canvas-port.out[data-idx="${conn.fromPortIdx}"]`);
      const topic = fromPort?.dataset.topic || '';

      // Sync connection's persisted fromTopic
      conn.fromTopic = topic;

      // Set destination in-port topic
      const toCard = _cards.find(c => c.id === conn.toCardId);
      if (toCard) {
        const toInPort = toCard.el.querySelector(`.canvas-port.in[data-idx="${conn.toPortIdx}"]`);
        if (toInPort) toInPort.dataset.topic = topic;

        inDegree[conn.toCardId]--;
        if (inDegree[conn.toCardId] <= 0 && !visited.has(conn.toCardId)) {
          queue.push(toCard);
        }
      }
    }
  }

  // A derived topic_out is only valid for the input it came from, so the walk
  // ends by checking that and refetching whatever no longer matches.
  _revalidateDerivedTopics();
}

// ── Project lifecycle ─────────────────────────────────────────────────────────

function _autoStopOnDisconnect(cardId, portIdx, topic) {
  // No `if (!_projectRunning) return` here. Every call site already refuses to
  // edit while the project runs, so that check made this function a no-op at all
  // of them — a card left subscribed to a topic the canvas no longer connects,
  // which is how an old TTS node kept speaking on a deleted link. Stopping a
  // stopped instance just returns {"state": "idle"}.
  // Only stop if no other connection still feeds this port
  const stillConnected = _connections.some(c => c.toCardId === cardId && c.toPortIdx === portIdx);
  if (stillConnected) return;
  const card = _cards.find(c => c.id === cardId);
  if (!card) return;
  _triggerAction(card.mcpId, card.toolName, 'stop', topic ? { input_topic: topic, instance_id: card.id } : { instance_id: card.id });
}

async function _startProject() {
  // Save canvas layout first (so backend reads latest topology)
  await _saveLayout();

  // Import motus for event subscription
  const { onMotusEvent, offMotusEvent, whenMotusConnected } = await import('./motus-stream.js');

  // project_start_begin is a fire-and-forget WS push with no server-side
  // buffering — if this tab's /ws/motus socket is still reconnecting (page
  // just loaded, brief network blip) the event that would open the modal is
  // simply lost. Wait for it (briefly) so the listener below is actually
  // live before the backend starts pushing.
  const wsReady = await whenMotusConnected(8000);
  if (!wsReady) {
    _logActivity('warn', '启动进度推送连接未就绪，启动弹窗可能不会显示');
  }

  // Subscribe to startup progress events
  let modal = null;
  let itemIndex = {};  // card_id -> index in modal
  // Cards that accepted start but are still loading a model (perception TTS/OCR
  // fetch and warm one up). The backend settles them with a later ready/error
  // event, so the subscription has to outlive project_start_done — otherwise
  // the modal would sit at "启动中..." forever, or worse, close claiming success.
  const loading = new Set();
  let sequenceDone = false;

  function _finishIfSettled() {
    if (!sequenceDone || loading.size > 0) return;
    if (modal) modal.startCountdown(15);
    offMotusEvent(_onEvent);
  }

  function _onEvent(event) {
    const p = event.payload || {};
    if (event.type === 'project_start_begin') {
      const cards = p.cards || [];
      const items = cards.map(c => ({ card: _cards.find(card => card.id === c.card_id)
        || { id: c.card_id, toolName: c.tool, mcpId: c.mcp_id } }));
      modal = _showStartupModal(items);
      cards.forEach((c, i) => { itemIndex[c.card_id] = i; });
    } else if (event.type === 'project_start_item') {
      const key = p.card_id;
      const idx = itemIndex[key];
      // Anything other than 'loading' is terminal for the wait: ready, error,
      // cancelled, or a status added later.
      if (p.status === 'loading') loading.add(key);
      else loading.delete(key);
      if (modal && idx !== undefined) {
        modal.updateItem(idx, p.status, p.message || '');
      }
      _finishIfSettled();
    } else if (event.type === 'project_start_done') {
      sequenceDone = true;
      if (p.has_error) {
        offMotusEvent(_onEvent);
        return;
      }
      if (modal && loading.size > 0) {
        modal.setWaiting(loading.size);
      }
      _finishIfSettled();
    }
  }

  onMotusEvent(null, _onEvent);

  // 立即启动浏览器麦克风（与 API 调用并行，解决 self-check 时序问题）
  const remoteMicCard = _cards.find(c => c.toolName === 'remote_mic');
  if (remoteMicCard && !isMicActive()) {
    _startCardMic(remoteMicCard)
      .catch(err => _logActivity('warn', err.message));
  }

  // Same trick as the mic: start the browser camera in parallel with the API
  // call, because the card's self-check waits for real frames and the browser
  // cannot be started from the server side.
  //
  // The permission prompt is awaited *first*, though. It is a human clicking a
  // dialog, and it used to sit inside the card's 10 s self-check window: the
  // first start after a page load timed out with "waiting for the browser
  // camera", and every start afterwards worked because the grant was
  // remembered. Warming it here takes the person out of the critical path.
  const remoteCameraCard = _cards.find(c => c.toolName === 'remote_camera');
  if (remoteCameraCard && !isCameraActive()) {
    const { run, ready } = _startCardCamera(remoteCameraCard, { warm: true });
    run.catch(err => _logActivity('warn', err.message));
    await ready;
  }

  // Call unified backend start-project
  try {
    const res = await fetch('/api/config/start-project', { method: 'POST' });
    if (res.ok) {
      _applyProjectState(true);
      _logActivity('project', '智能控制已开启');
    } else {
      const data = await res.json().catch(() => ({}));
      _logActivity('error', `启动失败: ${data.detail || res.status}`);
      offMotusEvent(_onEvent);
      if (modal) {
        _showStartupError(modal);
      } else if (res.status === 409) {
        // A prior start is still settling (e.g. a card mid-warmup) — no
        // project_start_begin ever arrived, so no modal exists to show the
        // error in. Without this the click just looks like it did nothing;
        // the activity log entry above is easy to miss.
        _showToast(data.detail || '启动已在进行中，请稍候');
      }
    }
  } catch (e) {
    _logActivity('error', `启动失败: ${e.message}`);
    offMotusEvent(_onEvent);
    if (modal) modal.close();
  }
}

// ── 设备收尾芯片 ─────────────────────────────────────────────────────────────

let _teardown = null;            // 当前那一轮的状态，见 teardown-chip.js
let _teardownHideTimer = null;

function _teardownEls() {
  return {
    chip: document.getElementById('teardown-chip'),
    icon: document.getElementById('teardown-icon'),
    text: document.getElementById('teardown-text'),
    caret: document.getElementById('teardown-caret'),
    detail: document.getElementById('teardown-detail'),
  };
}

function _renderTeardown() {
  const { chip, icon, text, caret, detail } = _teardownEls();
  if (!chip || !_teardown) return;
  const label = _teardownLabel(_teardown);
  chip.classList.remove('hidden');
  chip.dataset.tone = label.tone;
  icon.textContent = label.icon;
  text.textContent = label.text;
  detail.innerHTML = _teardownDetailHtml(_teardown);
  // 有失败就自动展开。把唯一需要动手的那条信息折起来，等于没报。
  const failed = _teardownFailed(_teardown).length;
  if (_teardown.done && failed > 0) {
    detail.classList.remove('hidden');
    caret.textContent = '⌃';
  }
  if (_teardownHideTimer) { clearTimeout(_teardownHideTimer); _teardownHideTimer = null; }
  const hideAfter = _teardownAutoHide(_teardown);
  if (hideAfter) {
    _teardownHideTimer = setTimeout(() => {
      chip.classList.add('hidden');
      detail.classList.add('hidden');
      caret.textContent = '⌄';
    }, hideAfter);
  }
}

/** 芯片的展开/收起，和失败项的「重试」。两者都用事件代理 —— 列表是重绘出来的。 */
function _initTeardownChip() {
  const summary = document.getElementById('teardown-summary');
  const detail = document.getElementById('teardown-detail');
  const caret = document.getElementById('teardown-caret');
  if (!summary || !detail) return;

  summary.addEventListener('click', () => {
    const open = detail.classList.toggle('hidden');
    caret.textContent = open ? '⌄' : '⌃';
  });

  detail.addEventListener('click', (e) => {
    const btn = e.target.closest('.teardown-retry');
    if (!btn) return;
    e.stopPropagation();
    const { cardId, tool, mcpId } = btn.dataset;
    btn.disabled = true;
    btn.textContent = '重试中';
    // 走和删卡片时相同的那条单卡 stop 路径，不是再来一次整轮 stop-project：
    // 整轮会把已经停好的卡片再停一遍（幂等，但进度会整个重画），而操作者点的是
    // 「这一张」。
    _triggerAction(mcpId, tool, 'stop', { instance_id: cardId });
    _logActivity('project', `重试停止 ${tool}`);
  });
}

async function _stopProject() {
  // **先请求，确认成功了再改状态** —— 和 _startProject 同一个形状。
  //
  // 此前是反过来的：先 _applyProjectState(false)，再做麦克风清理，最后
  // `fetch(...).catch(() => {})`，然后**无条件**记一条「智能控制已停止」。
  // 三处叠在一起，任何一种失败都长成"已经停了"：
  //
  //   * 清理那段抛异常 → fetch 那行根本执行不到，而状态已经翻了；
  //   * `.catch()` 只接网络错误，**非 2xx 不会 reject** —— 后端返回 500 也算成功；
  //   * 日志那行不看结果。
  //
  // 而状态一旦翻成 false，按钮就变回「开启智能控制」，再点走的是**启动**那一支
  // —— 于是连重试的机会都没有。天轶实测 2026-09-21：后端 project_running 一直
  // 是 true，20 分钟的访问日志里**一条 stop-project 都没有**，而界面显示已停止。
  //
  // 麦克风清理挪到请求之后，并且自己吞掉异常：它是收尾动作，不该挡住停止本身。
  // **按下的那一刻就要有反应。** 这个请求以前只是一个裸 await：期间按钮不变、不
  // 禁用、没有任何提示，而它可能挂住几十秒（一张卡片的 MCP 不回应时甚至永远）。
  // 于是操作者只会再点一次 —— 而那会再发一次 POST，因为也没有在飞守卫。
  const btn = document.getElementById('canvas-project-toggle');
  if (btn) {
    if (btn.dataset.stopping === '1') return;   // 在飞守卫
    btn.dataset.stopping = '1';
    btn.disabled = true;
    btn.textContent = '停止中…';
  }

  // 浏览器侧的采集**先停**，而且在请求之前。它以前在请求之后，所以后端挂住的那段
  // 时间里麦克风还在往一个正在停止的系统里灌音频。这一段不碰网络，不会失败到挡住
  // 停止本身。
  try {
    for (const card of _cards) {
      // Unconditional, not "if active": a stream still starting is not
      // active yet, and skipping it let the start finish after the stop and
      // go on sending into a stopped project.
      if (card.toolName === 'remote_camera') stopCameraStream();
      if (card.toolName === 'remote_mic') {
        stopMicStream();
        _syncMicBtn(card, false);
      }
    }
  } catch (err) {
    _logActivity('warn', `麦克风收尾失败: ${err.message}`);
  }

  let ok = false;
  try {
    const res = await fetch('/api/config/stop-project', { method: 'POST' });
    ok = res.ok;
  } catch (err) {
    ok = false;
  }

  if (btn) {
    btn.disabled = false;
    delete btn.dataset.stopping;
  }

  if (!ok) {
    // 不翻状态：按钮留在「停止智能控制」上，操作者能再点一次。谎报已停止是这个
    // 函数此前唯一会做的事。
    _syncProjectBtn();
    _logActivity('warn', '停止智能控制失败 —— 后端仍在运行，请重试');
    return;
  }

  // 这个响应只代表**第 1 段**完成：agent loop 已经停了。设备收尾在后台继续，进度
  // 走 project_stop_item / project_stop_done 到上面那个芯片 —— 所以这里就可以诚实
  // 地翻状态，而不必等一台坏掉的设备。
  _applyProjectState(false);
  _logActivity('project', '智能控制已停止（agent 已停，设备收尾中）');
}

function _syncProjectBtn() {
  const btn = document.getElementById('canvas-project-toggle');
  if (!btn) return;
  // 停止请求在飞的时候按钮写着「停止中…」并且是禁用的。这个函数会被 project_state
  // 的 WS 广播触发（包括第 1 段自己推的那条），不让它在这里改写，否则标签刚变成
  // 「停止中…」就被广播改回去，看起来又是点了没反应。
  if (btn.dataset.stopping === '1') return;
  btn.textContent = _projectRunning ? '停止智能控制' : '开启智能控制';
  btn.title = _projectRunning ? '停止智能控制' : '开启智能控制';
  btn.classList.toggle('running', _projectRunning);
}

function _initAutoStartToggle() {
  const checkbox = document.getElementById('auto-start-checkbox');
  if (!checkbox) return;

  fetch('/api/config/auto-start')
    .then(r => r.json())
    .then(res => { checkbox.checked = res.auto_start ?? false; })
    .catch(() => {});

  checkbox.addEventListener('change', async () => {
    // 开启时警告 token 消耗
    if (checkbox.checked) {
      const confirmed = confirm(
        '开启后，设备启动时将自动开始智能控制，持续消耗 LLM Token。\n\n确认开启开机自启动？'
      );
      if (!confirmed) {
        checkbox.checked = false;
        return;
      }
    }
    try {
      await fetch('/api/config/auto-start', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ auto_start: checkbox.checked }),
      });
    } catch (e) {
      console.error('[auto-start] save failed:', e);
      checkbox.checked = !checkbox.checked;
    }
  });
}

async function _triggerAction(mcpId, toolName, action, extraArgs = {}) {
  if (_draftEditing) return;
  try {
    const res = await fetch(`/api/mcp/${encodeURIComponent(mcpId)}/call`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool: toolName, arguments: { action, ...extraArgs } }),
    });
    return await res.json();
  } catch (err) {
    console.error(`[canvas] ${action} call failed:`, err);
    return null;
  }
}

// ── Startup Modal ──────────────────────────────────────────────────────────────

function _showStartupError(modalWrapper) {
  const modalEl = modalWrapper.modal;
  const cancelBtn = modalEl.querySelector('.startup-cancel-btn');
  if (cancelBtn) {
    cancelBtn.textContent = '关闭';
    cancelBtn.onclick = () => modalWrapper.close();
  }
  // Update modal title to indicate failure
  const title = modalEl.querySelector('.modal-title');
  if (title) title.textContent = '启动失败';
}

function _showStartupModal(items) {
  const overlay = document.createElement('div');
  overlay.className = 'modal-overlay';
  const modal = document.createElement('div');
  modal.className = 'modal';
  modal.style.width = '420px';
  modal.innerHTML = `
    <div class="modal-header">
      <span class="modal-title">启动智能控制</span>
    </div>
    <ul class="startup-modal-list"></ul>
    <div class="startup-modal-footer">
      <button class="startup-cancel-btn">取消启动</button>
    </div>`;
  overlay.appendChild(modal);
  const list = modal.querySelector('.startup-modal-list');
  const dots = [];
  const statuses = [];
  const nameEls = [];
  const topicNames = card => {
    const names = [...new Set((card.topicOut || [])
      .map(t => (t.topic || '').split('/').filter(Boolean).pop()).filter(Boolean))];
    // Prefer the instance part shared by its channels, e.g. left_rgb/left_depth.
    let prefix = names.length > 1 ? names[0] : '';
    for (const name of names.slice(1)) {
      while (!name.startsWith(prefix)) prefix = prefix.slice(0, -1);
    }
    prefix = prefix.replace(/[^_.-]*$/, '').replace(/[_.-]+$/, '');
    return prefix ? [prefix, ...names] : names;
  };
  function refreshNames() {
    const cards = items.map(({ card }) => _cards.find(c => c.id === card.id) || card);
    const names = cards.map(card => {
      const peers = cards.filter(c => c.toolName === card.toolName && c.id !== card.id);
      if (!peers.length) return card.toolName;
      const taken = new Set(peers.flatMap(topicNames));
      const topic = topicNames(card).find(name => !taken.has(name));
      return [card.toolName, topic || card.id].filter(Boolean).join(' · ');
    });
    names.forEach((name, i) => {
      nameEls[i].textContent = names.filter(n => n === name).length > 1
        ? `${name} · ${cards[i].id}` : name;
    });
  }
  items.forEach(() => {
    const li = document.createElement('li');
    li.className = 'startup-modal-item';
    li.innerHTML = '<span class="startup-dot"></span><span class="startup-name"></span><span class="startup-status">等待启动</span>';
    nameEls.push(li.querySelector('.startup-name'));
    list.appendChild(li);
    dots.push(li.querySelector('.startup-dot'));
    statuses.push(li.querySelector('.startup-status'));
  });
  refreshNames();
  document.addEventListener('canvas-topics-updated', refreshNames);
  document.body.appendChild(overlay);

  const STATUS_TEXT = {
    starting: '启动中...', loading: '模型加载中...', ready: '已就绪',
    error: '启动失败', cancelled: '已取消',
  };
  function updateItem(i, state, msg) {
    dots[i].className = 'startup-dot ' + state;
    statuses[i].textContent = msg || STATUS_TEXT[state] || '';
  }
  function close() {
    if (_countdownTimer) clearInterval(_countdownTimer);
    document.removeEventListener('canvas-topics-updated', refreshNames);
    overlay.remove();
  }

  let _countdownTimer = null;
  function setWaiting(count) {
    // Every card was accepted, but some are still fetching or warming a model.
    // Say so instead of auto-closing on a success the operator does not have yet.
    const title = modal.querySelector('.modal-title');
    if (title) title.textContent = `等待模型加载（${count}）`;
  }

  function startCountdown(seconds) {
    const footer = modal.querySelector('.startup-modal-footer');
    const title = modal.querySelector('.modal-title');
    if (title) title.textContent = '启动完成';
    let remaining = seconds;
    footer.innerHTML = `<button class="startup-close-btn">关闭 <span class="startup-countdown">${remaining}s</span></button>`;
    const btn = footer.querySelector('.startup-close-btn');
    const span = footer.querySelector('.startup-countdown');
    btn.addEventListener('click', close);
    _countdownTimer = setInterval(() => {
      remaining--;
      if (remaining <= 0) {
        close();
      } else {
        span.textContent = `${remaining}s`;
      }
    }, 1000);
  }

  const cancelBtn = modal.querySelector('.startup-cancel-btn');
  cancelBtn.addEventListener('click', () => {
    close();
    // Actually stop the project when user cancels during startup
    _stopProject();
  });
  return { modal, updateItem, close, startCountdown, setWaiting };
}

/**
 * Parse the result of a /api/mcp/{id}/call response.
 * The API wraps driver responses as MCP content arrays: {code:200, data:[{type:"text",text:"..."}]}
 * Returns the parsed JSON object, or null on failure.
 */
function _parseMcpCallResult(json) {
  if (!json || json.code !== 200) return null;
  const data = json.data;
  if (Array.isArray(data)) {
    const text = data[0]?.text;
    if (text) { try { return JSON.parse(text); } catch { return null; } }
    return null;
  }
  if (typeof data === 'string') { try { return JSON.parse(data); } catch { return null; } }
  return typeof data === 'object' && data !== null ? data : null;
}

/**
 * Ask the driver to infer topics for a card given the topics feeding it.
 * Used for multiInstance sensors (_addCard) and processors (after wiring).
 * Updates card.topicOut and DOM out-ports if driver returns non-empty topics.
 *
 * Takes the whole set, not one topic: a card can be fed by several connections
 * (decision_core normally is), and asking about one of them produced an answer
 * that depended on which link happened to be first in `_connections` — a
 * different answer after the same links were redrawn in another order, and a
 * different answer from the one api/config.py derives at start.
 */
async function _refreshConfiguredTopics({ mcp_id, tool }) {
  // Instance config may also change shared settings or another device binding.
  const cards = _cards.filter(c => c.mcpId === mcp_id && c.toolName === tool);
  await Promise.all(cards.map(card =>
    _fetchTopicsFromDriver(card, _inputTopicsFor(card), { force: true })));
}

async function _fetchTopicsFromDriver(card, inputTopics, { force = false } = {}) {
  if (_draftEditing) return;
  const topics = Array.isArray(inputTopics) ? inputTopics
                : (inputTopics ? [inputTopics] : []);
  const want = inputKey(topics);
  if (!force && card._topicFetchFor === want) return;   // identical request already in flight
  card._topicFetchFor = want;
  const token = {};
  card._topicFetchToken = token;
  try {
    const resp = await fetch(`/api/mcp/${encodeURIComponent(card.mcpId)}/call`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool: card.toolName,
                             arguments: { action: 'info', instance_id: card.id,
                                          ...inputArgs(topics) } }),
    });
    const data = await resp.json();
    if (_draftEditing || !_cards.includes(card) || card._topicFetchToken !== token) return; // superseded by a newer config/query
    const parsed = _parseMcpCallResult(data);
    if (!parsed) { card._topicFetchFor = null; return; }
    const topicOut = parsed?.topic_out;
    if (!Array.isArray(topicOut)) {
      card._topicFetchFor = null; // unverified output must allow a same-input retry
      return;
    }
    // Remember which input produced this answer. A derived topic is only valid
    // for the input it was derived from, and without this the cache could never
    // be told apart from a still-correct one — see _revalidateDerivedTopics.
    card.topicOutFrom = want;
    const outPorts = [...card.el.querySelectorAll('.canvas-port.out')];
    const shapeChanged = outPorts.length !== topicOut.length || topicOut.some((t, i) =>
      outPorts[i]?.dataset.format !== (t.format || ''));
    card.topicOut = topicOut;
    if (shapeChanged) {
      const newEl = _buildCardEl({ id: card.id, mcpId: card.mcpId, toolName: card.toolName,
        driverName: card.driverName, x: card.x, y: card.y,
        topicIn: card.topicIn, topicOut, topicOutFrom: card.topicOutFrom });
      card.el.replaceWith(newEl);
      card.el = newEl;
      _makeDraggable(newEl, card);
      _syncGeometryObservers();
    } else {
      topicOut.forEach((t, i) => { if (outPorts[i]) outPorts[i].dataset.topic = t.topic || ''; });
    }
    // Propagate the declaration, including removed/unresolved outputs, downstream.
    _resolveAllTopics();
    _scheduleRedraw();
    _debouncedSave();
    document.dispatchEvent(new Event('canvas-topics-updated'));
  } catch (e) {
    if (card._topicFetchToken !== token) return;
    card._topicFetchFor = null;   // let a later resolve retry after a failure
    console.warn('[canvas] info fetch failed:', e);
  }
}

/**
 * The input topic a card is currently fed, per the resolved graph.
 *
 * Read from the in-port dataset, which _resolveAllTopics' BFS has just written.
 * Deliberately *not* falling back to connection.fromTopic: that field holds
 * whatever was known when the link was drawn, so falling back to it would feed a
 * card the leftover topic of a link that has since been deleted — the very thing
 * this revalidation exists to undo. An empty string means "not known yet", which
 * is the honest answer.
 */
/**
 * Open the data-stream detail panel for a card's output topic.
 *
 * Two things this must not do, both of which it used to:
 *
 * 1. Trust the `topicOut` captured when the card was rendered. That closure
 *    goes stale as soon as a connection changes; the out-port dataset is the
 *    live value, kept current by _resolveAllTopics. Same idiom as the topic
 *    reads elsewhere in this file.
 *
 * 2. Accept an entry just because the array is non-empty. The old test was
 *    `topics.length`, and for a multiInstance tool the MCP-level `topic_out` is
 *    format-only by design — mcp_manage deliberately does not back-fill
 *    per-instance topics, since those live on the cards. So `tts` reported
 *    `[{format: 'audio/pcm-16k'}]`, which passed a length check with
 *    `topic === undefined`; showTopicDetail then built `/ws/bus` + undefined,
 *    matching no route (`/ws/bus/{topic:path}`). That is why "查看数据流" on a
 *    TTS card opened a panel that never showed a waveform, and why the server
 *    log filled with `ASGI callable returned without completing handshake`.
 */
async function _openTopicDetailFor(el, mcpId, cachedTopicOut) {
  if (_draftEditing) return;
  // Ask the driver directly first, the same way the info modal does. Every
  // other source here (out-port dataset, the closure captured at render time,
  // the static MCP definition) is _revalidateDerivedTopics' cache, and it has
  // shown a stranded topic from a card's PREVIOUS wiring before a revalidation
  // pass has run to correct it — this button must not wait on that.
  const card = _cards.find(c => c.el === el);
  if (card) {
    try {
      const resp = await fetch(`/api/mcp/${encodeURIComponent(mcpId)}/call`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          tool: card.toolName,
          arguments: { action: 'info', instance_id: card.id,
                       ...inputArgs(_inputTopicsFor(card)) },
        }),
      });
      const parsed = _parseMcpCallResult(await resp.json());
      const liveTopic = parsed?.topic_out?.find(t => t && t.topic);
      if (liveTopic) {
        showTopicDetail(liveTopic.topic, liveTopic.format || '', mcpId);
        return;
      }
    } catch (e) {
      console.warn('[canvas] live topic fetch failed, falling back to cache:', e);
    }
  }
  const livePorts = [...el.querySelectorAll('.canvas-port.out')]
    .map(p => ({ topic: p.dataset.topic, format: p.dataset.format }));
  const liveMcp = _allMcps.find(m => m.id === mcpId);
  const candidate = [...livePorts, ...(cachedTopicOut || []), ...(liveMcp?.topic_out || [])]
    .find(t => t && t.topic);
  if (!candidate) {
    _showToast('该卡片还没有解析出输出 topic —— 先点「开始控制」把它启动起来');
    return;
  }
  showTopicDetail(candidate.topic, candidate.format || '', mcpId);
}

/**
 * Every topic feeding `card`, in the order the connections were drawn.
 *
 * Read from each *source's* out-port, not from this card's in-port. An in-port
 * dataset holds one string, and several connections routinely land on one port
 * — decision_core declares a single `data/json` input and is normally fed by
 * three — so _resolveAllTopics' last writer won and the rest were invisible
 * here. This used to take `_connections.find(...)`, one arbitrary link, which
 * made a card's derived topic depend on the order the links were drawn in and
 * disagree with what api/config.py resolves at start.
 *
 * [] if any source is unresolved: same "wait, don't guess" rule as elsewhere,
 * since deriving from half the inputs yields an answer that must be redone.
 */
function _inputTopicsFor(card) {
  const topics = [];
  for (const conn of _connections.filter(c => c.toCardId === card.id)) {
    const src = _cards.find(c => c.id === conn.fromCardId);
    const outPort = src?.el?.querySelector(`.canvas-port.out[data-idx="${conn.fromPortIdx}"]`);
    const topic = outPort?.dataset.topic || '';
    if (!topic) return [];
    if (!topics.includes(topic)) topics.push(topic);
  }
  return topics;
}

/**
 * Refetch any card whose cached topic_out no longer matches its input.
 *
 * card.topicOut for a multiInstance tool is *derived*: the driver infers it from
 * the connected input topic (`/remote_control/mic` + asr → `/remote_control/mic/asr`).
 * It was cached with no record of which input produced it and given top priority
 * in _resolveAllTopics, so it survived the input changing under it. Connect TTS to
 * remote_message, delete that connection, connect it to ASR instead, and the card
 * kept publishing to `/remote_control/message/tts`: the dashboard panel watched a
 * topic nothing fed, and the audio panel stayed silent.
 *
 * Nothing recomputed it either — the disconnect paths never refetched, and the
 * page-load recovery only looks at cards with an *empty* out-port that also have
 * an outgoing connection, which a stale leaf card like TTS satisfies neither of.
 */
function _revalidateDerivedTopics() {
  if (_draftEditing) return;
  for (const card of _cards) {
    const want = _inputTopicsFor(card);
    const wantKey = inputKey(want);
    const known = card.topicOutFrom;
    const hasReal = card.topicOut?.some(t => t.topic);
    // Nothing verified this card's topics in this page's lifetime. The saved
    // layout is not evidence — a stale derived topic is exactly what gets
    // persisted — so re-derive it whenever the card has an input to derive from.
    // Once per card per page load: _fetchTopicsFromDriver drops a repeat request
    // for the same input.
    // `want` is '' both when nothing feeds this card and when its source has not
    // resolved yet, and those want opposite treatment: the first should be asked
    // now (the driver answers with its default output), the second must wait or
    // it would adopt that default over the topic it is about to derive. Treating
    // them alike is what this function was written to fix but did not: TTS lost
    // its inbound connection, so want was '' with hasReal true, and the guard
    // below skipped it — the card kept '/remote_control/message/tts' while the
    // driver published on '/perception/tts', and the panel stayed empty.
    if (known === undefined || card._topicFetchFor == null) {
      // Nothing has verified this card's topics in this page's lifetime, and
      // the saved layout is not evidence. `want` is '' both when nothing
      // feeds this card (ask now, the driver answers with its default) and
      // when a connected source has not resolved its topic yet (also fine —
      // _fetchTopicsFromDriver stamps topicOutFrom with this `want`, and
      // _resolveAllTopics re-runs this on every resolve, so a later pass
      // re-derives once the source's topic is known). Gating on `want ||
      // inputless || !hasReal` skipped exactly the case a connected-but-
      // stale card lands in: hasReal true (old wiring's cached topic) and
      // want '' (new source not resolved yet) — that combination hit
      // neither condition, so a rewired TTS card kept its previous
      // connection's topic (e.g. an ext_mic/asr chain) forever.
      _fetchTopicsFromDriver(card, want);
      continue;
    }
    if (known !== wantKey) _fetchTopicsFromDriver(card, want);
  }
}

// Collect all inbound topics for a card from connections (handles multi-connection to single port)
function _collectInTopics(cardId, el) {
  const inConns = _connections.filter(c => c.toCardId === cardId);
  if (inConns.length) {
    const topics = inConns.map(conn => {
      const inPort = el.querySelector(`.canvas-port.in[data-idx="${conn.toPortIdx}"]`);
      return { topic: conn.fromTopic || inPort?.dataset.topic || '', format: inPort?.dataset.format || conn.format || '' };
    }).filter(t => t.topic);
    if (topics.length) return topics;
  }
  // Fallback: read from DOM ports directly
  return [...el.querySelectorAll('.canvas-port.in')].map(p => ({ topic: p.dataset.topic, format: p.dataset.format }));
}

async function _fetchInfoAndShow(mcp, toolObj, opts) {
  if (_draftEditing) return;
  const toolName = typeof toolObj === 'string' ? toolObj : toolObj.name;
  try {
    const res = await fetch(`/api/mcp/${encodeURIComponent(mcp.id)}/call`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool: toolName, arguments: { action: 'info', instance_id: opts.instanceId || '' } }),
    });
    const json = await res.json();
    const info = _parseMcpCallResult(json);
    if (info) {
      // Only override with info result if it has non-empty topic paths;
      // otherwise keep the live DOM-resolved topics passed in opts.
      if (info.topic_in && info.topic_in.some(t => t.topic)) opts.topicIn = info.topic_in;
      if (info.topic_out && info.topic_out.some(t => t.topic)) opts.topicOut = info.topic_out;
      if (info.description && typeof toolObj === 'object') toolObj.description = info.description;
    }
  } catch { /* fallback to static data */ }
  showToolDetail(mcp, toolObj, opts);
}

// ── Execute ───────────────────────────────────────────────────────────────────

async function _executeCard(el, mcpId, toolName, instanceId) {
  if (_draftEditing) return;
  const btn = el.querySelector('.canvas-exec-btn');
  btn.disabled = true;
  btn.textContent = '执行中…';

  const args = {};
  el.querySelectorAll('.canvas-field-input').forEach(input => {
    const key = input.dataset.key;
    const val = input.value.trim();
    if (val !== '') {
      if (input.type === 'number') args[key] = Number(val);
      else if (val === 'true') args[key] = true;
      else if (val === 'false') args[key] = false;
      else args[key] = val;
    }
  });

  // Inject instance_id from card identity so multiInstance tools can resolve device_path
  if (instanceId && !args.instance_id) args.instance_id = instanceId;

  // Auto-inject resolved topics from connected ports (based on schema, not DOM fields)
  const inPorts = [...el.querySelectorAll('.canvas-port.in')];
  const outPorts = [...el.querySelectorAll('.canvas-port.out')];
  const _mcp = _allMcps.find(m => m.id === mcpId);
  const _toolObj = _mcp?.tools?.find(t => (typeof t === 'string' ? t : t.name) === toolName);
  const _schemaProps = (typeof _toolObj === 'object' ? _toolObj.inputSchema : null)?.properties || {};
  let inIdx = 0, outIdx = 0;
  for (const key of Object.keys(_schemaProps)) {
    if (args[key]) continue;
    if (/input.*topic|topic.*in/i.test(key) && inPorts[inIdx]) {
      const t = inPorts[inIdx++].dataset.topic;
      if (t) args[key] = t;
    } else if (/output.*topic|topic.*out/i.test(key) && outPorts[outIdx]) {
      const t = outPorts[outIdx++].dataset.topic;
      if (t) args[key] = t;
    }
  }

  _logActivity('mcp_call', `${toolName} @ ${mcpId}`);

  try {
    const res  = await fetch(`/api/mcp/${encodeURIComponent(mcpId)}/call`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ tool: toolName, arguments: args }),
    });
    const json = await res.json();

    if (json.code === 200) {
      const spec = _toolObj?.inputSchema?.['x-workbench'];
      if (spec?.protocol === 'motus.workbench/1' && args.action === spec.entry) {
        const { openWorkbench } = await import('./workbench.js');
        await openWorkbench({mcp: mcpId, tool: toolName, instanceId: instanceId || el.dataset.cardId},
          spec, JSON.parse(_formatCallResult(json.data)));
        return;
      }
      const resultText = _formatCallResult(json.data);
      _showResult(el, resultText, false);
      // The panel can afford a 144-entry list; one log line cannot.
      _logActivity('mcp_result', `${toolName} → ${_truncate(resultText, 400)}`);
    } else {
      const errText = json.message || '执行失败';
      _showResult(el, errText, true);
      _logActivity('mcp_error', `${toolName} 失败: ${errText}`);
    }
  } catch (err) {
    _showResult(el, String(err), true);
    _logActivity('mcp_error', `${toolName} error: ${err}`);
  } finally {
    btn.disabled = false;
    btn.textContent = '▶ 执行';
  }
}

function _truncate(text, limit) {
  return text.length <= limit ? text : `${text.slice(0, limit)}… (${text.length} chars)`;
}

/**
 * Render an MCP call result as something a human can read.
 *
 * `data` arrives as the MCP content envelope — `[{type:"text", text:"..."}]` —
 * whose single text part is itself usually a JSON *string*. Stringifying the
 * envelope therefore showed the wrapper plus an escaped payload: `\"ok\": true`
 * and every non-ASCII character as `\uXXXX`, so a Chinese OCR result was
 * unreadable in the one place it matters.
 *
 * Unwrap, then parse if it parses. JSON.stringify does not escape non-ASCII, so
 * pretty-printing the parsed object is also what makes the text legible again.
 * Anything that is not JSON is shown as the plain string it is, which is still
 * better than the envelope around it.
 */
function _formatCallResult(data) {
  let payload = data;

  if (Array.isArray(payload)) {
    const parts = payload
      .map(part => (typeof part === 'string' ? part : part?.text))
      .filter(part => typeof part === 'string');
    // Several parts is rare but legal; keep them all rather than silently
    // showing only the first.
    if (parts.length) payload = parts.join('\n');
  }

  if (typeof payload === 'string') {
    const trimmed = payload.trim();
    // Only attempt a parse on something that could be JSON — otherwise a bare
    // number or the word "true" would be reformatted into something the
    // service never said.
    if (/^[[{]/.test(trimmed)) {
      try { return JSON.stringify(JSON.parse(trimmed), null, 2); } catch { /* not JSON */ }
    }
    return payload;
  }

  return payload === undefined ? '' : JSON.stringify(payload, null, 2);
}

function _showResult(el, text, isError) {
  const existing = el.querySelector('.canvas-result');
  if (existing) existing.remove();
  const wrapper = document.createElement('div');
  wrapper.className = 'canvas-result';
  const pre = document.createElement('pre');
  pre.className = 'canvas-result-pre' + (isError ? ' error' : '');
  pre.textContent = text;
  // Focusable so Ctrl/Cmd+A can be scoped to this box. A <pre> is not focusable
  // by default, so select-all fell through to the document and selected the
  // whole canvas — every card's text — instead of the result the user was
  // trying to copy.
  pre.tabIndex = 0;
  pre.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'a') {
      event.preventDefault();
      event.stopPropagation();
      _selectElementText(pre);
    }
  });
  wrapper.appendChild(pre);
  el.appendChild(wrapper);
}

function _selectElementText(node) {
  const selection = window.getSelection();
  if (!selection) return;
  const range = document.createRange();
  range.selectNodeContents(node);
  selection.removeAllRanges();
  selection.addRange(range);
}

function _flashStartError(msg) {
  const btn = document.getElementById('canvas-project-toggle');
  if (btn) {
    btn.classList.add('error-flash');
    setTimeout(() => btn.classList.remove('error-flash'), 2000);
  }
  // Show a toast near the button
  const ctrl = document.getElementById('canvas-top-control');
  if (!ctrl) return;
  let toast = ctrl.querySelector('.start-error-toast');
  if (toast) toast.remove();
  toast = document.createElement('div');
  toast.className = 'start-error-toast';
  toast.textContent = msg;
  ctrl.appendChild(toast);
  setTimeout(() => toast.remove(), 5000);
}

function _logActivity(type, msg) {
  const logEl = document.getElementById('activity-log');
  if (!logEl) return;

  const now  = new Date();
  const time = now.toTimeString().slice(0, 8);
  const entry = document.createElement('div');
  entry.className = 'log-entry';
  entry.innerHTML = `
    <span class="log-time">${_esc(time)}</span>
    <span class="log-type ${_esc(type)}">${_esc(type.replace('_', ' '))}</span>
    <span class="log-msg">${_esc(msg)}</span>
  `;
  logEl.appendChild(entry);
  logEl.scrollTop = logEl.scrollHeight;
}

// ── Card drag (world-space pointer capture) ───────────────────────────────────

function _makeDraggable(el, cardData) {
  const header = el.querySelector('.canvas-card-header');
  if (!header) return;

  let startClientX, startClientY, startWorldX, startWorldY, isDragging = false;

  header.addEventListener('pointerdown', async (e) => {
    if (e.target.closest('.canvas-card-close')) return;
    if (e.target.closest('.canvas-card-info-btn')) return;
    if (e.target.closest('.canvas-card-instance-cfg-btn')) return;
    if (_editsLocked()) return;
    if (!(await _ensureEdit())) return;
    e.preventDefault();
    e.stopPropagation();

    isDragging   = true;
    _draggingCardId = cardData.id;
    startClientX = e.clientX;
    startClientY = e.clientY;
    startWorldX  = cardData.x;
    startWorldY  = cardData.y;

    header.setPointerCapture(e.pointerId);
    el.classList.add('dragging');
  });

  header.addEventListener('pointermove', (e) => {
    if (!isDragging) return;

    // Convert client delta to world delta
    const dx = (e.clientX - startClientX) / _zoom;
    const dy = (e.clientY - startClientY) / _zoom;

    cardData.x = startWorldX + dx;
    cardData.y = startWorldY + dy;

    el.style.left = cardData.x + 'px';
    el.style.top  = cardData.y + 'px';
    _scheduleRedraw();
  });

  const endDrag = (save) => {
    if (!isDragging) return;
    isDragging = false;
    _draggingCardId = null;
    el.classList.remove('dragging');
    if (save) _debouncedSave({ draft: true });
    // Card rebuilds were held off for the duration of the drag; catch up now.
    if (_mcpsPendingRefresh) {
      _mcpsPendingRefresh = false;
      updateCanvasMcps(_allMcps);
    }
  };

  header.addEventListener('pointerup', () => endDrag(true));
  // Without this a lost capture (alt-tab, touch interruption, the element being
  // replaced) would leave _draggingCardId set forever, which silently freezes
  // every card rebuild from then on.
  header.addEventListener('pointercancel', () => endDrag(true));
  header.addEventListener('lostpointercapture', () => endDrag(true));
}

// ── Layout persistence ────────────────────────────────────────────────────────

let _saveTimer = null;
let _saveDeferred = false;  // a save was skipped during a clear; replay it after
const _pendingLayoutSaves = new Set();
function _debouncedSave({ draft = false } = {}) {
  if (_draftEditing) { _saveWorkingDraft(); return; }
  if (draft && _isEditor) _saveCanvasDraft();
  clearTimeout(_saveTimer);
  _saveTimer = setTimeout(() => { _saveTimer = null; _saveLayout(); }, 400);
}

function _saveLayout({ draft = false, ...options } = {}) {
  if (_draftEditing) return Promise.resolve(_saveWorkingDraft());
  // System-triggered saves must not auto-claim.
  if (!_isEditor) return Promise.resolve(false);
  // Nor race the clear's empty write — but remember them, or an aborted clear
  // leaves the server on a layout older than what this editor shows.
  if (_clearing) {
    _saveDeferred = true;
    return Promise.resolve(false);
  }
  const cards = _layoutCards();
  if (draft) _saveCanvasDraft(_layoutSnapshot(cards));
  return _writeLayout(cards, _connections, _execConnections, options);
}

function _layoutCards() {
  return _cards.map(c => ({
    id:         c.id,
    mcpId:      c.mcpId,
    toolName:   c.toolName,
    driverName: c.driverName,
    x:          c.x,
    y:          c.y,
    topicIn:    c.topicIn  || [],
    topicOut:   c.topicOut || [],
    topicOutFrom: c.topicOutFrom,
  }));
}

function _layoutSnapshot(cards = _layoutCards(), connections = _connections, execConnections = _execConnections) {
  return { cards, connections, execConnections, transform: { zoom: _zoom, tx: _tx, ty: _ty } };
}

function _layoutPayload(cards, connections, execConnections) {
  return { ..._layoutSnapshot(cards, connections, execConnections), ..._editorLease() };
}

function _writeLayout(cards, connections, execConnections, { timeout = 0 } = {}) {
  const layout = _layoutPayload(cards, connections, execConnections);
  const pending = (async () => {
    const controller = timeout ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeout) : null;
    try {
      const resp = await fetch('/api/canvas/layout', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify(layout),
        signal: controller?.signal,
      });
      if (resp.status === 403) {
        const state = await resp.json();
        if ('editor' in state) _applyEditorState(state);
      }
      return resp.ok;
    } catch { return false; }
    finally { if (timer) clearTimeout(timer); }
  })();
  _pendingLayoutSaves.add(pending);
  pending.then(() => _pendingLayoutSaves.delete(pending));
  return pending;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function _syncEmptyState() {
  if (_emptyEl) _emptyEl.style.display = _cards.length === 0 ? '' : 'none';
  // Disabled wherever a click could only end in a refusal: running or unknown
  // project state, or another session holding the edit lock. On a phone this is
  // a floating red action over the canvas — it must not invite a tap it refuses.
  const clearBtn = document.getElementById('canvas-clear');
  if (clearBtn) {
    clearBtn.disabled = _cards.length === 0 || _clearing || _editsLocked()
      || _canvasBusy() || (!_draftEditing && !_isEditor && !!_currentEditor);
  }
}

// Quotes too: descriptions land in placeholder="..." / title="...", and a driver
// whose description carried a JSON example used to cut the attribute short.
function _esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

// ── Editor Lock UI ───────────────────────────────────────────────────────────

const _SVG_PEN = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 3a2.85 2.85 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/><path d="m15 5 4 4"/></svg>';
const _SVG_LOCK = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="11" x="3" y="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>';

function _createEditorBar() {
  const bar = document.createElement('div');
  bar.id = 'canvas-editor-bar';
  bar.className = 'canvas-editor-bar';
  _canvasEl.appendChild(bar);
  return bar;
}

function _updateEditorUI() {
  let bar = document.getElementById('canvas-editor-bar');
  if (!bar) bar = _createEditorBar();
  bar.classList.toggle('canvas-editor-bar--locked', !_draftEditing && !_isEditor && !!_currentEditor);

  const variant = _draftEditing ? 'draft' : _editorSyncing ? 'syncing' : _isEditor ? 'editor' : _currentEditor ? 'reader' : 'free';
  const ownsShared = _currentEditor === _sessionId;
  const waitingForTakeover = _takeover?.requester === _sessionId;
  const sharedStatus = ownsShared ? '你持有编辑权' : _currentEditor ? '他人编辑中' : '空闲';
  const applyHint = _draftEditing && (_projectEditLockReason()
    || (_takeover && !waitingForTakeover && !ownsShared ? '请先处理接管申请' : ''));
  const applyBlocked = _draftEditing && (applyHint || _takeover);
  const busy = _canvasBusy();
  const template = JSON.stringify([variant, _takeover?.id, busy, _editorInstance, applyHint,
    _draftEditing && sharedStatus]);
  if (bar.dataset.state !== template) {
    bar.dataset.state = template;
    const countdown = '<span class="editor-countdown" aria-hidden="true"></span>';
    if (_draftEditing) {
      let access = `<span class="editor-label" role="status">共享画布 · ${sharedStatus}</span>`;
      if (waitingForTakeover) {
        const source = _takeover.layout_source === 'personal' ? ' · 应用草稿' : '';
        access = `<span class="editor-label" role="status">等待接管${source} ${countdown}</span>
          <button class="editor-btn" id="canvas-cancel-takeover">取消申请</button>`;
      } else if (ownsShared || (_currentEditor && !_takeover && _editorInstance)) {
        let status = `共享画布 · ${sharedStatus}`;
        let options = '<option value="takeover">接管他人画布</option>';
        let requestCountdown = '';
        if (ownsShared && _takeover) {
          status = _takeover.layout_source === 'personal' ? '对方申请使用自己的草稿' : '共享画布 · 收到接管申请';
          options = '<option value="approve">交接画布</option><option value="deny">拒绝</option>';
          requestCountdown = `<span class="editor-label">${countdown}</span>`;
        } else if (ownsShared) {
          options = '<option value="release">释放共享编辑权</option>';
        }
        access = `<select class="editor-btn" id="canvas-draft-shared-actions" aria-label="共享画布操作">
          <option value="" selected disabled>${status}</option>${options}
        </select>${requestCountdown}`;
      }
      bar.innerHTML = `<button class="editor-btn" id="canvas-back-shared">返回共享画布</button>
        <span class="editor-label editor-label--active" aria-current="true">我的草稿</span>
        <button class="editor-btn editor-btn--claim" id="canvas-apply-draft">应用到共享画布</button>
        ${access}
        ${applyHint ? `<span class="editor-label">${applyHint}</span>` : ''}`;
      bar.querySelector('#canvas-back-shared').onclick = async () => {
        if (!(await _leaveDraftCanvas())) _showToast('暂时无法返回共享画布，请检查网络');
      };
      const actions = bar.querySelector('#canvas-draft-shared-actions');
      if (actions) actions.onchange = () => {
        const action = actions.value;
        actions.value = '';
        if (action === 'takeover') void _requestTakeover();
        else if (action === 'release') void _releaseEdit();
        else if (action === 'approve' || action === 'deny') void _respondTakeover(action);
      };
      bar.querySelector('#canvas-apply-draft').onclick = _applyWorkingDraft;
    } else if (_editorSyncing) {
      bar.innerHTML = _SVG_PEN + '<span class="editor-label" role="status">正在加载已保存的画布…</span>';
    } else if (_isEditor && _takeover) {
      const personal = _takeover.layout_source === 'personal';
      const request = personal ? '对方申请使用自己的草稿' : '对方申请接手共享画布';
      bar.innerHTML = `${_SVG_PEN}<span class="editor-label" role="status">${request} ${countdown}</span>
        <button class="editor-btn editor-btn--claim" id="canvas-approve-takeover">交接画布</button>
        <button class="editor-btn" id="canvas-deny-takeover">拒绝</button>`;
      bar.querySelector('#canvas-approve-takeover').onclick = () => _respondTakeover('approve');
      bar.querySelector('#canvas-deny-takeover').onclick = () => _respondTakeover('deny');
    } else if (_isEditor) {
      bar.innerHTML = `${_SVG_PEN}<span class="editor-label editor-label--active">编辑中</span>
        <button class="editor-btn" id="canvas-release-btn">释放</button>`;
      bar.querySelector('#canvas-release-btn').onclick = _releaseEdit;
    } else if (waitingForTakeover) {
      const source = _takeover.layout_source === 'personal' ? '使用我的草稿' : '继续当前画布';
      bar.innerHTML = `${_SVG_LOCK}<span class="editor-label" role="status">等待接管 · ${source} ${countdown}</span>
        <button class="editor-btn" id="canvas-cancel-takeover">取消申请</button>`;
    } else if (_currentEditor) {
      bar.innerHTML = _SVG_LOCK + '<span class="editor-label editor-label--locked">其他人编辑中</span>';
      if (_takeover) {
        bar.insertAdjacentHTML('beforeend', '<span class="editor-label">已有接管申请</span>');
      } else if (_editorInstance) {
        bar.insertAdjacentHTML('beforeend', '<button class="editor-btn editor-btn--claim" id="canvas-request-takeover">接管当前画布</button>');
        bar.querySelector('#canvas-request-takeover').onclick = () => _requestTakeover();
      }
    } else {
      bar.innerHTML = _SVG_PEN + '<button class="editor-btn editor-btn--claim" id="canvas-claim-btn">编辑</button>';
      bar.querySelector('#canvas-claim-btn').onclick = _ensureEdit;
    }
    if (!_draftEditing) {
      bar.insertAdjacentHTML('beforeend', '<button class="editor-btn" id="canvas-drafts-btn">我的草稿</button>');
      bar.querySelector('#canvas-drafts-btn').onclick = _showCanvasDrafts;
    }
    const cancelTakeover = bar.querySelector('#canvas-cancel-takeover');
    if (cancelTakeover) cancelTakeover.onclick = () => _respondTakeover('cancel');
    for (const control of bar.querySelectorAll('button, select')) control.disabled = busy;
    const apply = bar.querySelector('#canvas-apply-draft');
    if (apply && applyBlocked) apply.disabled = true;
  }
  _updateTakeoverCountdown();
  _setCanvasReadonly((!_draftEditing && !_isEditor) || busy);
  _syncEmptyState();
}

function _updateTakeoverCountdown() {
  if (!_takeover) return;
  const remaining = Math.max(0, Math.ceil((_takeoverDeadline - Date.now()) / 1000));
  const label = document.querySelector('#canvas-editor-bar .editor-countdown');
  if (label) label.textContent = remaining ? '（' + remaining + ' 秒后自动交接）' : '（正在确认）';
  if (!remaining && !_takeoverChecked) {
    _takeoverChecked = true;
    void _checkEditStatus();
  }
}

function _editorLease() {
  return { session_id: _sessionCredential, editor_generation: _editorGeneration, editor_instance: _editorInstance };
}

async function _editorPost(path, fields) {
  const response = await fetch('/api/canvas/' + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: _sessionCredential, ...fields }),
  });
  const data = await response.json();
  if ('editor' in data) _applyEditorState(data);
  if (response.status === 503) throw new Error('画布存储繁忙，请稍后重试', { cause: response.status });
  return response.ok;
}

function _activeDraftId() {
  return `${_sessionId}:${_editorInstance}:${_editorGeneration}`;
}

async function _loadDraftStore() {
  try {
    const response = await fetch('/api/peer/identity');
    if (!response.ok) throw new Error(`Robot identity HTTP ${response.status}`);
    const { peer_id: peerId } = await response.json();
    if (!peerId) throw new Error('Missing robot identity');
    _draftStore = canvasDrafts(localStorage, peerId);
    for (const [id, draft] of _queuedDrafts) {
      _draftStore.save(id, draft.layout, draft.initial);
      _queuedDrafts.delete(id);
    }
  } catch (error) {
    console.warn('Could not initialize canvas drafts', error);
    if (_queuedDrafts.size) _showToast('草稿暂未写入，请检查浏览器存储');
  }
}

function _saveCanvasDraft(layout = _layoutSnapshot(), { initial = false } = {}) {
  const id = _activeDraftId();
  try {
    if (_draftStore) {
      _draftStore.save(id, layout, initial);
      _draftWriteFailed = false;
    } else {
      if (!initial || !_queuedDrafts.has(id)) _queuedDrafts.set(id, { layout: structuredClone(layout), initial });
    }
    return true;
  } catch (error) {
    console.warn('Could not save canvas draft', error);
    if (!_draftWriteFailed) _showToast('草稿未保存，请检查浏览器存储空间');
    _draftWriteFailed = true;
    return false;
  }
}

function _saveWorkingDraft() {
  try {
    _draftStore.save('working', { ..._layoutSnapshot(), draft_configs: _draftEditing });
    return true;
  } catch (error) {
    console.warn('Could not save working draft', error);
    _showToast('草稿未保存，请检查浏览器存储空间');
    return false;
  }
}

async function _showCanvasDrafts() {
  if (_canvasBusy() || _draftEditing || _clearing || _draggingCardId || _draggingConn) return;
  _switchingCanvas = true;
  _updateEditorUI();
  try {
    if (!_draftStore) await _loadDraftStore();
    if (!_draftStore) {
      _showToast('草稿存储暂不可用，请稍后重试');
      return;
    }
    const drafts = _draftStore.list();
    const draft = structuredClone(drafts.find(item => item.id === 'working')?.layout || drafts[0]?.layout || _layoutSnapshot());
    if (_saveTimer) {
      clearTimeout(_saveTimer);
      _saveTimer = null;
      void _saveLayout();
    }
    _draftEditing = draft.draft_configs || [];
    _canvasEl.classList.add('canvas-mode-draft');
    _renderCanvasLayout(draft);
    _setCanvasTransform(draft.transform);
    _revealHandoffCards();
    _saveWorkingDraft();
  } catch (error) {
    console.warn('Could not open working draft', error);
    _showToast('无法读取草稿，请检查浏览器存储');
  } finally {
    _switchingCanvas = false;
    _updateEditorUI();
  }
}

async function _leaveDraftCanvas({ applied = false, reveal = applied } = {}) {
  if (_switchingCanvas || !_draftEditing || _draggingCardId || _draggingConn) return false;
  if (!applied && !_saveWorkingDraft()) return false;
  _switchingCanvas = true;
  _updateEditorUI();
  try {
    const response = await fetch('/api/canvas/layout');
    if (!response.ok) return false;
    const data = await response.json();
    if (_staleEditorState(data)) return false;
    _draftEditing = null;
    _canvasEl.classList.remove('canvas-mode-draft');
    _renderCanvasLayout(data.data || {});
    _setCanvasTransform((!applied && _loadViewport()) || data.data?.transform);
    if (reveal) {
      _revealHandoffCards();
      _saveViewport();
    }
    _applyEditorState(data, { layoutLoaded: true });
    void refreshToolConfigs();
    if (_projectRunning) _rearmBrowserSources();
    return true;
  } catch (error) {
    console.warn('Could not return to the shared canvas', error);
    return false;
  } finally {
    _switchingCanvas = false;
    _updateEditorUI();
  }
}

async function _openTakenOverCanvas({ applied = false } = {}) {
  if (_switchingCanvas) return;
  const configuringCard = document.querySelector('#tool-config-overlay:not(.hidden)');
  if (!configuringCard && await _leaveDraftCanvas({ applied, reveal: true })) {
    if (_isEditor) _showToast(applied ? '草稿已应用到共享画布' : '已接管共享画布');
  } else if (_currentEditor === _sessionId) {
    _showToast(applied ? '草稿已应用，可以返回共享画布' : '已获得共享编辑权，可以返回共享画布');
  }
}

async function _applyWorkingDraft() {
  if (!_draftEditing || _projectEditLockReason() || _draggingCardId || _draggingConn) return;
  await _requestTakeover({ applyDraft: true });
}

function _setCanvasTransform(view = {}) {
  _zoom = Number.isFinite(view.zoom) ? Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, view.zoom)) : 1;
  _tx = view.tx ?? 0;
  _ty = view.ty ?? 0;
  _applyTransform();
}

async function _requestTakeover({ applyDraft = false } = {}) {
  if (_canvasBusy() || _takeover) return;
  const fromDraft = !!_draftEditing;
  if (fromDraft && !_saveWorkingDraft()) return;
  _takeoverBusy = true;
  _updateEditorUI();
  try {
    const fields = applyDraft ? {
      layout: { ..._layoutSnapshot(), ..._editorLease(), draft_configs: _draftEditing },
    } : undefined;
    if (!(await _editorPost('request-takeover', fields))) {
      _showToast(applyDraft ? '未能应用草稿，请检查卡片设置和共享画布状态' : '暂时无法申请接管，请刷新状态后重试');
    } else if (!applyDraft && fromDraft && _draftEditing && _currentEditor === _sessionId && !_editorSyncing) {
      await _openTakenOverCanvas();
    }
  } catch (error) {
    _showToast(error.cause === 503 ? error.message : '申请发送失败，请检查网络');
  } finally {
    _takeoverBusy = false;
    _updateEditorUI();
  }
}

async function _flushBeforeRelease(lease) {
  const fromDraft = !!_draftEditing;
  const ownsEdit = () => _currentEditor === _sessionId
    && _editorGeneration === lease.editor_generation && _editorInstance === lease.editor_instance
    && (fromDraft || _isEditor);
  if (!ownsEdit() || _clearing) return false;
  clearTimeout(_saveTimer);
  _saveTimer = null;
  let timer;
  const settled = await Promise.race([
    Promise.allSettled([..._pendingLayoutSaves]).then(results =>
      !fromDraft || results.every(result => result.status === 'fulfilled' && result.value)),
    new Promise(resolve => { timer = setTimeout(() => resolve(false), EDITOR_SAVE_TIMEOUT_MS); }),
  ]);
  clearTimeout(timer);
  return settled && ownsEdit() && (fromDraft || await _saveLayout({ timeout: EDITOR_SAVE_TIMEOUT_MS }));
}

async function _respondTakeover(action) {
  if (_canvasBusy() || !_takeover) return;
  const requestId = _takeover.id;
  const fromDraft = !!_draftEditing;
  _takeoverBusy = true;
  _updateEditorUI();
  try {
    const response = { request_id: requestId, action };
    if (action === 'approve' && fromDraft) {
      // Only the shared saves started before entering the draft belong to this handoff.
      if (!(await _flushBeforeRelease(_editorLease()))) {
        if (_takeover?.id === requestId && _currentEditor === _sessionId) {
          _showToast('共享画布尚未保存，请重试');
        }
        return;
      }
      if (_takeover?.id !== requestId) return;
    } else if (action === 'approve') {
      if (!_isEditor || _clearing) {
        _showToast('画布当前无法保存，请重试');
        return;
      }
      const snapshot = _layoutSnapshot();
      if (!_saveCanvasDraft(snapshot) && _takeover.layout_source === 'personal') return;
      response.layout = { ...snapshot, ..._editorLease() };
    }
    const responded = await _editorPost('respond-takeover', response);
    if (!responded && _takeover?.id === requestId) {
      _showToast('未能交接画布，请检查状态后重试');
    } else if (responded && fromDraft && action === 'approve') {
      _showToast('已交接共享画布');
    }
  } catch (error) {
    _showToast(error.cause === 503 ? error.message : '回应未确认，请检查网络');
  } finally {
    _takeoverBusy = false;
    _updateEditorUI();
  }
}

function _setCanvasReadonly(readonly) {
  // Don't use pointer-events: none — it blocks all interaction including toast triggers.
  // Instead, each action handler calls _ensureEdit() individually.
  document.querySelectorAll('.sidebar-tool-item').forEach(el => {
    el.draggable = !readonly;
  });
}

async function _releaseEdit() {
  const fromDraft = !!_draftEditing;
  if (!(fromDraft ? _currentEditor === _sessionId : _isEditor) || _canvasBusy()) return;
  const lease = _editorLease();
  _takeoverBusy = true;
  _updateEditorUI();
  try {
    if (!(await _flushBeforeRelease(lease))) {
      if (_currentEditor === _sessionId) _showToast('共享画布尚未保存，请重试');
      return;
    }
    const released = await _editorPost('release-edit', lease);
    if (fromDraft && released) _showToast('已释放共享编辑权');
  } catch (error) {
    _showToast(error.cause === 503 ? error.message : '释放未送达，请检查网络');
  } finally {
    _takeoverBusy = false;
    _updateEditorUI();
  }
}

function _staleEditorState(data) {
  return _pastEditorInstances.has(data.editor_instance)
    || (data.editor_instance === _editorInstance && data.editor_revision < _editorRevision);
}

function _applyEditorState(data, { layoutLoaded = false, announce = true } = {}) {
  if (_staleEditorState(data)) return;
  const previousInstance = _editorInstance;
  const previousGeneration = _editorGeneration;
  if (data.editor_instance && data.editor_instance !== _editorInstance) {
    if (_editorInstance) _pastEditorInstances.add(_editorInstance);
    _editorInstance = data.editor_instance;
    _editorRevision = -1;
  }
  if (typeof data.editor_revision === 'number') _editorRevision = data.editor_revision;
  if (typeof data.editor_generation === 'number') _editorGeneration = data.editor_generation;
  const editor = data.editor || null;
  const reason = data.reason || '';
  const previousEditor = _currentEditor;
  const oldRequest = _takeover;
  if ('takeover' in data) {
    _takeover = data.takeover;
    if (_takeover) {
      const deadline = Date.now() + _takeover.remaining_seconds * 1000;
      _takeoverDeadline = oldRequest?.id === _takeover.id ? Math.min(_takeoverDeadline, deadline) : deadline;
      if (oldRequest?.id !== _takeover.id) _takeoverChecked = false;
    }
  }
  const wasEditor = _isEditor;
  const acquired = editor === _sessionId && editor !== previousEditor;
  const takeover = reason.startsWith('takeover_') || oldRequest?.requester === _sessionId;
  const renewedLease = editor === _sessionId && previousEditor === _sessionId
    && (previousGeneration !== _editorGeneration || previousInstance !== _editorInstance);
  _currentEditor = editor;
  _editorSyncing = editor === _sessionId && !layoutLoaded && (_editorSyncing || renewedLease || (acquired && takeover));
  _isEditor = editor === _sessionId && !_editorSyncing;
  if (!_draftEditing && _isEditor && !wasEditor) _saveCanvasDraft(_layoutSnapshot(), { initial: true });
  _updateEditorUI();

  if (wasEditor && !_isEditor) {
    clearTimeout(_saveTimer);
    clearTimeout(_pingTimer);
    _saveTimer = _pingTimer = null;
    _saveDeferred = false;
    if (!layoutLoaded && !_editorSyncing) _scheduleReload(true);
    if (announce && !_editorSyncing && !_draftEditing) _showToast(reason === 'idle' ? '超过 1 分钟无操作，编辑权已自动释放'
      : takeover ? '编辑权已交接，画布转为只读' : '编辑权已释放，画布转为只读');
  } else if (!editor && previousEditor && !layoutLoaded) {
    _scheduleReload(true);
  }
  const result = data.takeover_result;
  if (result?.requester === _sessionId && result.id !== _handledTakeover) {
    _handledTakeover = result.id;
    if (announce && result.outcome === 'takeover_denied') _showToast('当前编辑者拒绝了接管申请');
    if (announce && result.outcome === 'takeover_layout_locked') {
      _showToast('智能控制正在运行或切换，停止后可以重新申请使用草稿');
    }
    if (announce && result.outcome === 'takeover_save_failed') {
      _showToast('画布存储繁忙，请重新申请接管');
    }
    if (announce && result.outcome === 'takeover_invalid_draft') {
      _showToast('草稿设置无效，请更新卡片设置后重新申请');
    }
  }
  const appliedDraft = reason === 'takeover_personal'
    || (result?.requester === _sessionId && result.layout_source === 'personal' && result.outcome === reason);
  if (_draftEditing && !layoutLoaded && (acquired || renewedLease)
      && takeover && (appliedDraft || result?.layout_source === 'shared')) {
    void _openTakenOverCanvas({ applied: appliedDraft });
  } else if (!_draftEditing && _editorSyncing && !_handoffLoad) {
    clearTimeout(_reloadTimer);
    const generation = _editorGeneration;
    _handoffLoad = _reloadLayout().then(() => {
      if (_isEditor && generation === _editorGeneration) {
        const personal = reason === 'takeover_personal' || result?.layout_source === 'personal';
        _showToast(reason === 'draft_restored' ? '已恢复草稿，可以继续编辑'
          : reason === 'solution_applied' ? '已加载方案画布'
          : personal ? '已接管画布，正在使用我的草稿' : '已接管画布，可以开始编辑');
      }
    }).finally(() => { _handoffLoad = null; });
  }
}

// Reload debounce: an editor dragging cards autosaves repeatedly, and readers
// should not refetch on every one of those.
let _reloadTimer = null;
let _lastReloadToast = 0;

function _scheduleReload(silent = false) {
  clearTimeout(_reloadTimer);
  _reloadTimer = setTimeout(async () => {
    if (!(await _reloadLayout())) return;
    // Throttled, and skipped when the caller already explained what happened —
    // otherwise the reload toast would immediately replace that message.
    if (!silent && Date.now() - _lastReloadToast > 5000) {
      _lastReloadToast = Date.now();
      _showToast('画布已更新');
    }
  }, 800);
}

async function _checkEditStatus() {
  try {
    const resp = await fetch('/api/canvas/edit-status');
    const data = await resp.json();
    if (resp.ok) _applyEditorState(data);
  } catch { /* silent */ }
}

// ── Activity heartbeat ───────────────────────────────────────────────────────
// Renews the 60s idle TTL from real input only. Bound on document in the capture
// phase so it also covers the sidebar and the tool-config modals — someone filling
// in a config form for two minutes is editing, and must not be timed out.
//
// 15s is well under the TTL so a dropped ping costs nothing. Panning and zooming
// renew twice over: they also hit the debounced layout save, which the server
// counts as activity too.
//
// Throttling is trailing-edge, not drop-on-the-floor. Discarding a throttled ping
// would measure the 60s from the last *ping* instead of the last *action*: act at
// t=0 and again at t=14, and the lock would die at t=60 — 46s after you last
// touched it. The trailing timer guarantees a renewal lands within 15s of any
// action, so every action really does buy a full minute.
const _KEEP_ALIVE_MS = 15000;
let _lastPingAt = 0;
let _pingTimer = null;

function _pingEdit() {
  if (_draftEditing || !_isEditor) return;
  const wait = _KEEP_ALIVE_MS - (Date.now() - _lastPingAt);
  if (wait <= 0) { _sendPing(); return; }
  if (!_pingTimer) {
    _pingTimer = setTimeout(() => { _pingTimer = null; _sendPing(); }, wait);
  }
}

async function _sendPing() {
  if (_draftEditing || !_isEditor) return;
  _lastPingAt = Date.now();
  try {
    await _editorPost('keep-edit', _editorLease());
  } catch { /* the status poll retries reconciliation */ }
}

['pointerdown', 'keydown', 'wheel'].forEach(ev =>
  document.addEventListener(ev, _pingEdit, { capture: true, passive: true }));

async function _reloadLayout() {
  if (_draftEditing) return false;
  try {
    const layoutRes = await fetch('/api/canvas/layout');
    const layoutJson = await layoutRes.json();
    if (!layoutRes.ok || _draftEditing || _staleEditorState(layoutJson)) return false;
    _renderCanvasLayout(layoutJson.data || {});
    if (_editorSyncing && layoutJson.editor === _sessionId) _revealHandoffCards();
    _applyEditorState(layoutJson, { layoutLoaded: true });
    return true;
  } catch { return false; }
}

function _renderCanvasLayout(layout) {
  _layoutGen++;
  for (const card of _cards) card.el.remove();
  _cards = [];
  _connections = [];
  _execConnections = [];
  for (const card of layout.cards || []) _addCard(card, false);
  const ids = new Set(_cards.map(card => card.id));
  const valid = link => ids.has(link.fromCardId) && ids.has(link.toCardId);
  _connections = (layout.connections || []).filter(valid);
  _execConnections = (layout.execConnections || []).filter(valid);
  _resolveAllTopics();
  _scheduleRedraw();
  _syncEmptyState();
}

function _revealHandoffCards() {
  const cards = _cards.filter(({ el }) => !el.hidden);
  if (!cards.length) return;
  const viewport = _canvasEl.getBoundingClientRect();
  if (!viewport.width || !viewport.height) return;
  const visible = cards.some(({ el }) => {
    const card = el.getBoundingClientRect();
    return card.left < viewport.right && card.right > viewport.left
      && card.top < viewport.bottom && card.bottom > viewport.top;
  });
  if (!visible) {
    _fitToViewport();
    _saveViewport();
  }
}

// Release on page close — a fast path only: correctness comes from the backend
// dropping the lock when this tab's /ws/motus connection closes, since these
// events never fire on a killed process or a reclaimed mobile tab.
//
// The beacon has to carry an application/json Blob (a plain string is sent as
// text/plain, which FastAPI refuses to JSON-decode) and its own ?token= (it
// bypasses the fetch patch in auth.js that injects the Authorization header).
function _releaseBeacon() {
  if (!_isEditor) return;
  const token = getToken();
  const url = '/api/canvas/release-edit' + (token ? `?token=${encodeURIComponent(token)}` : '');
  const blob = new Blob([JSON.stringify(_editorLease())], { type: 'application/json' });
  navigator.sendBeacon(url, blob);
}
window.addEventListener('pagehide', _releaseBeacon);
window.addEventListener('beforeunload', _releaseBeacon);
// Restored from the back/forward cache: the beacon already released our lock, so
// re-read the real state instead of trusting the stale in-memory flag.
window.addEventListener('pageshow', (e) => { if (e.persisted) _checkEditStatus(); });

// Periodically re-read the lock state. Purely a read: it must not renew the idle
// TTL (the server no longer lets it), or an open tab would never time out.
setInterval(_checkEditStatus, 10000);
setInterval(_updateTakeoverCountdown, 1000);
