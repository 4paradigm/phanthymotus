/**
 * remote-screen.js — Fullscreen interactive stage controller for `remote_screen`.
 *
 * Vanilla ES module (zero CDN dependencies, zero innerHTML).
 * Connects to `/ws/screen` and renders standby QR + interactive stage scenes:
 *   ready | dice | rps | draw | text | media
 */

import { qrSvg } from '/js/qrcode.js';

const STORAGE_KEY = 'motus_remote_screen_v1';
const ALLOWED_THEMES = new Set(['dark', 'gold', 'emerald', 'crimson', 'ocean']);
const SVG_NS = 'http://www.w3.org/2000/svg';

// ── DOM References ────────────────────────────────────────────────────────────

const dom = {
  body: document.body,
  confettiCanvas: document.getElementById('confetti-canvas'),
  connectFx: document.getElementById('connect-fx'),
  connectBannerText: document.getElementById('connect-banner-text'),

  wsIndicator: document.getElementById('ws-indicator'),
  topbarName: document.getElementById('topbar-name'),
  topbarId: document.getElementById('topbar-id'),
  wakelockBadge: document.getElementById('wakelock-badge'),
  topbarSetupLink: document.getElementById('topbar-setup-link'),
  btnFullscreen: document.getElementById('btn-fullscreen'),

  viewStandby: document.getElementById('view-standby'),
  standbyStatusText: document.getElementById('standby-status-text'),
  standbyNameRow: document.getElementById('standby-name-row'),
  standbyNameTrigger: document.getElementById('standby-name-trigger'),
  standbyDisplayName: document.getElementById('standby-display-name'),
  standbyScreenId: document.getElementById('standby-screen-id'),
  renameForm: document.getElementById('rename-form'),
  renameInput: document.getElementById('rename-input'),
  renameCancel: document.getElementById('rename-cancel'),
  standbyQr: document.getElementById('standby-qr'),
  standbyQrPayload: document.getElementById('standby-qr-payload'),

  viewStage: document.getElementById('view-stage'),
  stageContent: document.getElementById('stage-content'),

  viewClosing: document.getElementById('view-closing'),

  overlayPair: document.getElementById('overlay-pair'),
  pairForm: document.getElementById('pair-form'),
  pairCodeInput: document.getElementById('pair-code-input'),
  pairError: document.getElementById('pair-error'),

  wsToast: document.getElementById('ws-toast'),
};

// ── State ─────────────────────────────────────────────────────────────────────

const urlParams = new URLSearchParams(window.location.search);
const isAutoclose = ['1', 'true', 'yes'].includes((urlParams.get('autoclose') || '').toLowerCase());

function loadStoredIdentity() {
  if (isAutoclose) return {};
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function saveStoredIdentity() {
  if (isAutoclose) return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
      screen_id: state.screenId,
      name: state.name,
      display_token: state.displayToken,
      code: state.pairCode,
    }));
  } catch {
    // Ignore storage quota or private-mode errors.
  }
}

const stored = loadStoredIdentity();

const state = {
  screenId: (urlParams.get('screen_id') || stored.screen_id || '').trim(),
  name: (urlParams.get('name') || stored.name || '').trim(),
  displayToken: (urlParams.get('token') || stored.display_token || '').trim(),
  pairCode: (urlParams.get('code') || stored.code || '').trim(),
  qrPayload: '',
  mode: isAutoclose ? 'pc_agent' : 'web',
  viewState: 'standby', // 'standby' | 'connected' | 'closing'
  closing: false,
  pairPromptActive: false,
  pairCodeSubmitted: false,

  ws: null,
  reconnectDelayMs: 1000,
  reconnectTimer: null,
  pingTimer: null,
  toastTimer: null,
  connectFxTimer: null,
  wakeLock: null,

  sceneRunId: 0,
  sceneCleanups: [],
};

// ── Safe DOM Helpers (Zero innerHTML) ─────────────────────────────────────────

function el(tag, className = '', text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  return node;
}

function renderQrInto(container, text, options = {}) {
  const content = String(text || '').trim();
  if (!content) {
    container.replaceChildren(el('div', 'qr-placeholder', '暂无二维码内容'));
    return false;
  }
  try {
    const svgString = qrSvg(content, {
      margin: options.margin ?? 2,
      color: options.color ?? '#0f172a',
      background: options.background ?? '#ffffff',
    });
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgString, 'image/svg+xml');
    const root = doc.documentElement;
    if (!root || root.tagName.toLowerCase() !== 'svg') {
      throw new Error('Invalid SVG output');
    }
    container.replaceChildren(document.importNode(root, true));
    return true;
  } catch {
    container.replaceChildren(el('div', 'media-qr-fallback', content));
    return false;
  }
}

function isSafeImageUrl(url) {
  if (typeof url !== 'string') return false;
  const trimmed = url.trim();
  return (
    trimmed.startsWith('/screen/media/') ||
    trimmed.startsWith('http://') ||
    trimmed.startsWith('https://')
  );
}

function setTheme(theme) {
  const normalized = ALLOWED_THEMES.has(theme) ? theme : 'dark';
  for (const t of ALLOWED_THEMES) {
    dom.body.classList.remove(`theme-${t}`);
  }
  dom.body.classList.add(`theme-${normalized}`);
}

function showToast(message, durationMs = 2600) {
  if (state.toastTimer) clearTimeout(state.toastTimer);
  if (!message) {
    dom.wsToast.classList.add('hidden');
    return;
  }
  dom.wsToast.textContent = message;
  dom.wsToast.classList.remove('hidden');
  if (durationMs > 0) {
    state.toastTimer = setTimeout(() => {
      dom.wsToast.classList.add('hidden');
    }, durationMs);
  }
}

// ── Scene Lifecycle & Cleanup ─────────────────────────────────────────────────

function registerSceneCleanup(fn) {
  state.sceneCleanups.push(fn);
}

function stopActiveScene() {
  state.sceneRunId += 1;
  while (state.sceneCleanups.length > 0) {
    const fn = state.sceneCleanups.pop();
    try {
      fn();
    } catch {
      // Best-effort cleanup.
    }
  }
  stopConfetti();
}

// ── View Switching ────────────────────────────────────────────────────────────

function updateIdentityUI() {
  const displayName = state.name || state.screenId || '网页大屏';
  dom.topbarName.textContent = displayName;
  if (state.screenId) {
    dom.topbarId.textContent = state.screenId;
    dom.topbarId.classList.remove('hidden');
    dom.standbyScreenId.textContent = state.screenId;
  } else {
    dom.topbarId.classList.add('hidden');
    dom.standbyScreenId.textContent = '---';
  }

  dom.standbyDisplayName.textContent = displayName;
  if (document.activeElement !== dom.renameInput) {
    dom.renameInput.value = state.name || '';
  }

  const payload = state.qrPayload || (state.screenId ? `motus-screen:${state.screenId}` : '');
  dom.standbyQrPayload.textContent = payload || 'motus-screen:---';
  if (payload) {
    renderQrInto(dom.standbyQr, payload, { margin: 2, color: '#0f172a', background: '#ffffff' });
  }
}

function showStandbyView() {
  stopActiveScene();
  setTheme('dark');
  state.viewState = 'standby';
  dom.body.setAttribute('data-view', 'standby');
  dom.viewStandby.classList.remove('hidden');
  dom.viewStage.classList.add('hidden');
  dom.viewClosing.classList.add('hidden');
  updateIdentityUI();
}

function showStageView() {
  state.viewState = 'connected';
  dom.body.setAttribute('data-view', 'stage');
  dom.viewStandby.classList.add('hidden');
  dom.viewStage.classList.remove('hidden');
  dom.viewClosing.classList.add('hidden');
}

function showClosingView() {
  stopActiveScene();
  setTheme('dark');
  state.viewState = 'closing';
  state.closing = true;
  dom.body.setAttribute('data-view', 'closing');
  dom.viewStandby.classList.add('hidden');
  dom.viewStage.classList.add('hidden');
  dom.viewClosing.classList.remove('hidden');
  dom.overlayPair.classList.add('hidden');
}

function playConnectionBanner(name) {
  if (state.connectFxTimer) clearTimeout(state.connectFxTimer);
  const label = name ? `已连接 · ${name}` : '已连接 · 机器人已接管大屏';
  dom.connectBannerText.textContent = label;
  // Reset animations by toggling class cleanly.
  dom.connectFx.classList.add('hidden');
  void dom.connectFx.offsetWidth;
  dom.connectFx.classList.remove('hidden');
  state.connectFxTimer = setTimeout(() => {
    dom.connectFx.classList.add('hidden');
  }, 1550);
}

// ── Confetti Engine (HTML5 Canvas) ────────────────────────────────────────────

const confetti = {
  rafId: null,
  particles: [],
  running: false,
};

function resizeConfettiCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  dom.confettiCanvas.width = Math.floor(window.innerWidth * dpr);
  dom.confettiCanvas.height = Math.floor(window.innerHeight * dpr);
  const ctx = dom.confettiCanvas.getContext('2d');
  if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function stopConfetti() {
  if (confetti.rafId) {
    cancelAnimationFrame(confetti.rafId);
    confetti.rafId = null;
  }
  confetti.particles = [];
  confetti.running = false;
  const ctx = dom.confettiCanvas.getContext('2d');
  if (ctx) ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
}

function triggerConfettiBurst() {
  resizeConfettiCanvas();
  const colors = ['#fbbf24', '#38bdf8', '#34d399', '#fb7185', '#f8fafc', '#a78bfa'];
  const w = window.innerWidth;
  const h = window.innerHeight;
  const count = 110;
  const origins = [
    { x: w * 0.25, y: h * 0.42 },
    { x: w * 0.75, y: h * 0.42 },
    { x: w * 0.50, y: h * 0.30 },
  ];

  confetti.particles = [];
  for (let i = 0; i < count; i++) {
    const origin = origins[i % origins.length];
    const angle = -Math.PI / 2 + (Math.random() - 0.5) * Math.PI * 1.15;
    const speed = 5 + Math.random() * 11;
    confetti.particles.push({
      x: origin.x + (Math.random() - 0.5) * 40,
      y: origin.y + (Math.random() - 0.5) * 20,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed - 2.5,
      size: 6 + Math.random() * 7,
      aspect: 0.45 + Math.random() * 0.55,
      color: colors[i % colors.length],
      rot: Math.random() * Math.PI * 2,
      vrot: (Math.random() - 0.5) * 0.24,
      opacity: 1,
    });
  }

  if (confetti.running) return;
  confetti.running = true;
  const ctx = dom.confettiCanvas.getContext('2d');
  if (!ctx) return;

  const step = () => {
    const cw = window.innerWidth;
    const ch = window.innerHeight;
    ctx.clearRect(0, 0, cw, ch);

    let alive = 0;
    for (const p of confetti.particles) {
      p.x += p.vx;
      p.y += p.vy;
      p.vy += 0.24; // gravity
      p.vx *= 0.992; // air drag
      p.rot += p.vrot;
      if (p.y > ch * 0.78) {
        p.opacity = Math.max(0, p.opacity - 0.025);
      }
      if (p.y < ch + 30 && p.opacity > 0.01) {
        alive += 1;
        ctx.save();
        ctx.globalAlpha = p.opacity;
        ctx.translate(p.x, p.y);
        ctx.rotate(p.rot);
        ctx.fillStyle = p.color;
        ctx.fillRect(-p.size / 2, (-p.size * p.aspect) / 2, p.size, p.size * p.aspect);
        ctx.restore();
      }
    }

    if (alive > 0 && confetti.running) {
      confetti.rafId = requestAnimationFrame(step);
    } else {
      stopConfetti();
    }
  };

  confetti.rafId = requestAnimationFrame(step);
}

// ── Scene Renderers ───────────────────────────────────────────────────────────

function renderScene(scene) {
  stopActiveScene();
  showStageView();

  const data = scene && typeof scene === 'object' ? scene : { kind: 'ready' };
  const kind = String(data.kind || 'ready');

  if (kind !== 'text') {
    setTheme('dark');
  }

  const runId = state.sceneRunId;

  switch (kind) {
    case 'dice':
      renderDiceScene(data, runId);
      break;
    case 'rps':
      renderRpsScene(data, runId);
      break;
    case 'draw':
      renderDrawScene(data, runId);
      break;
    case 'text':
      renderTextScene(data, runId);
      break;
    case 'media':
      renderMediaScene(data);
      break;
    case 'ready':
    default:
      renderReadyScene(data);
      break;
  }
}

// 1) READY SCENE
function renderReadyScene(scene) {
  const wrap = el('section', 'scene-ready');

  const badge = el('div', 'status-pill is-connected');
  badge.append(el('span', 'status-dot'), el('span', '', '机器人已连接'));

  const orb = el('div', 'ready-orb');
  orb.setAttribute('aria-hidden', 'true');
  orb.append(
    el('span', 'ready-orb-ring'),
    el('span', 'ready-orb-ring'),
    el('span', 'ready-orb-core'),
  );

  const screenTitle = state.name || scene.title || state.screenId || '大屏已就绪';
  const heading = el('h1', 'ready-screen-name', screenTitle);
  const sub = el('p', 'ready-subtitle', '已连接 · 等待展示指令');

  wrap.append(orb, badge, heading, sub);
  dom.stageContent.replaceChildren(wrap);
}

// 2) DICE SCENE
const D6_PIP_LAYOUTS = {
  1: [[2, 2]],
  2: [[1, 3], [3, 1]],
  3: [[1, 3], [2, 2], [3, 1]],
  4: [[1, 1], [1, 3], [3, 1], [3, 3]],
  5: [[1, 1], [1, 3], [2, 2], [3, 1], [3, 3]],
  6: [[1, 1], [1, 3], [2, 1], [2, 3], [3, 1], [3, 3]],
};

// Exact cube rotations that align each face (1..6) dead-center toward viewer (+Z).
const D6_LAND_ROTATIONS = {
  1: { x: 0, y: 0 },
  2: { x: -90, y: 0 },
  3: { x: 0, y: -90 },
  4: { x: 0, y: 90 },
  5: { x: 90, y: 0 },
  6: { x: 0, y: 180 },
};

function buildD6Cube() {
  const cube = el('div', 'die-cube');
  for (let faceVal = 1; faceVal <= 6; faceVal++) {
    const face = el('div', `die-face die-face-${faceVal}`);
    for (const [row, col] of D6_PIP_LAYOUTS[faceVal]) {
      const pip = el('span', faceVal === 1 ? 'pip is-red' : 'pip');
      pip.style.gridRow = String(row);
      pip.style.gridColumn = String(col);
      face.append(pip);
    }
    cube.append(face);
  }
  return cube;
}

function renderDiceScene(scene, runId) {
  const values = Array.isArray(scene.values) && scene.values.length > 0
    ? scene.values.map((v) => Math.max(1, Number(v) || 1))
    : [1];
  const sides = Math.max(2, Number(scene.sides) || 6);
  const total = Number.isFinite(Number(scene.total))
    ? Number(scene.total)
    : values.reduce((acc, v) => acc + v, 0);
  const durationMs = Math.max(600, Math.min(Number(scene.duration_ms) || 2200, 6000));
  const title = scene.title || '掷骰子';

  const wrap = el('section', 'scene-dice');

  const header = el('div', 'scene-header');
  header.append(
    el('span', 'scene-kicker', `${values.length} × D${sides}`),
    el('h1', 'scene-title', title),
  );

  const arena = el('div', `dice-arena count-${Math.min(values.length, 6)}`);
  const slots = [];

  values.forEach((finalVal, idx) => {
    const slot = el('div', 'die-slot');
    if (sides === 6) {
      const stage = el('div', 'die-stage');
      const cube = buildD6Cube();
      stage.append(cube);
      const shadow = el('div', 'die-shadow');
      slot.append(stage, shadow);
      slots.push({ slot, cube, shadow, finalVal, idx, isD6: true });
    } else {
      const poly = el('div', 'poly-die');
      const sidesTag = el('span', 'poly-die-sides', `D${sides}`);
      const valEl = el('span', 'poly-die-value', String(1 + Math.floor(Math.random() * sides)));
      poly.append(sidesTag, valEl);
      const shadow = el('div', 'die-shadow');
      slot.append(poly, shadow);
      slots.push({ slot, poly, valEl, shadow, finalVal, idx, isD6: false });
    }
    arena.append(slot);
  });

  const summary = el('div', 'dice-summary');
  const totalBadge = el('div', 'dice-total-badge');
  totalBadge.append(
    el('span', 'dice-total-label', values.length > 1 ? '总计点数' : '掷出点数'),
    el('span', 'dice-total-num', String(total)),
  );
  summary.append(totalBadge);
  if (values.length > 1) {
    summary.append(el('div', 'dice-breakdown', `${values.join(' + ')} = ${total}`));
  }

  wrap.append(header, arena, summary);
  dom.stageContent.replaceChildren(wrap);

  // Animate each die over durationMs with staggered ease-out landing.
  const startTime = performance.now();
  const animConfigs = slots.map((item, i) => {
    const dieDuration = Math.max(550, durationMs - (slots.length - 1 - i) * 140);
    if (item.isD6) {
      const clampedVal = Math.min(6, Math.max(1, item.finalVal));
      const target = D6_LAND_ROTATIONS[clampedVal] || D6_LAND_ROTATIONS[1];
      const spinsX = 3 + (i % 2) + Math.floor(Math.random() * 2);
      const spinsY = 3 + ((i + 1) % 2) + Math.floor(Math.random() * 2);
      const dirX = i % 2 === 0 ? 1 : -1;
      const dirY = i % 2 === 0 ? 1 : -1;
      return {
        ...item,
        dieDuration,
        targetX: target.x,
        targetY: target.y,
        startX: target.x + dirX * spinsX * 360,
        startY: target.y + dirY * spinsY * 360,
        landed: false,
      };
    }
    return {
      ...item,
      dieDuration,
      lastSwapAt: 0,
      landed: false,
    };
  });

  let rafId = null;
  registerSceneCleanup(() => {
    if (rafId) cancelAnimationFrame(rafId);
  });

  const tick = (now) => {
    if (state.sceneRunId !== runId) return;
    const elapsed = now - startTime;
    let allLanded = true;

    for (const cfg of animConfigs) {
      const p = Math.min(1, elapsed / cfg.dieDuration);
      const easeOut = 1 - Math.pow(1 - p, 3);

      if (cfg.isD6) {
        const curX = cfg.startX + (cfg.targetX - cfg.startX) * easeOut;
        const curY = cfg.startY + (cfg.targetY - cfg.startY) * easeOut;
        const bounce = p < 1 ? Math.abs(Math.sin(p * Math.PI * 2.5)) * (1 - p) * 28 : 0;
        const tiltZ = p < 1 ? Math.sin(p * Math.PI * 5) * (1 - p) * 14 : 0;
        cfg.cube.style.transform =
          `translateY(${-bounce.toFixed(1)}px) rotateZ(${tiltZ.toFixed(1)}deg) ` +
          `rotateX(${curX.toFixed(2)}deg) rotateY(${curY.toFixed(2)}deg)`;
        const shadowScale = 1 - Math.min(0.35, bounce / 70);
        cfg.shadow.style.transform = `scale(${shadowScale.toFixed(3)})`;
      } else {
        if (p < 1) {
          const swapInterval = 40 + easeOut * 190;
          if (now - cfg.lastSwapAt >= swapInterval) {
            cfg.lastSwapAt = now;
            cfg.valEl.textContent = String(1 + Math.floor(Math.random() * sides));
          }
          const wobble = Math.sin(p * Math.PI * 10) * (1 - p) * 18;
          const lift = Math.abs(Math.sin(p * Math.PI * 3)) * (1 - p) * 22;
          cfg.poly.style.transform = `translateY(${-lift.toFixed(1)}px) rotate(${wobble.toFixed(1)}deg)`;
        } else {
          cfg.valEl.textContent = String(cfg.finalVal);
          cfg.poly.style.transform = 'translateY(0) rotate(0deg)';
        }
      }

      if (p >= 1) {
        if (!cfg.landed) {
          cfg.landed = true;
          cfg.slot.classList.add('is-landed');
        }
      } else {
        allLanded = false;
      }
    }

    if (!allLanded) {
      rafId = requestAnimationFrame(tick);
    } else {
      summary.classList.add('is-visible');
    }
  };

  rafId = requestAnimationFrame(tick);
}

// 3) RPS SCENE (Custom Crisp Inline SVG Hands — Zero System Emojis)
function buildRpsHandSvg(move, accentColor = '#38bdf8') {
  const svg = svgEl('svg', {
    viewBox: '0 0 120 120',
    class: 'rps-hand-svg',
    role: 'img',
    'aria-label': move,
  });

  const strokeAttrs = {
    fill: 'rgba(248, 250, 252, 0.10)',
    stroke: accentColor,
    'stroke-width': '4.5',
    'stroke-linecap': 'round',
    'stroke-linejoin': 'round',
  };

  if (move === 'rock') {
    // Clenched fist with 4 distinct curled knuckles + wrapped thumb
    const fistBody = svgEl('path', {
      ...strokeAttrs,
      d: 'M32 54 C28 54 25 58 25 63 L25 75 C25 92 38 102 58 102 L68 102 C86 102 96 90 96 72 L96 52 C96 46 92 42 86 42 L84 42',
    });
    const f1 = svgEl('rect', { ...strokeAttrs, x: 30, y: 34, width: 16, height: 26, rx: 8 });
    const f2 = svgEl('rect', { ...strokeAttrs, x: 46, y: 29, width: 16, height: 29, rx: 8 });
    const f3 = svgEl('rect', { ...strokeAttrs, x: 62, y: 32, width: 16, height: 27, rx: 8 });
    const f4 = svgEl('rect', { ...strokeAttrs, x: 78, y: 38, width: 15, height: 24, rx: 7.5 });
    const thumb = svgEl('path', {
      ...strokeAttrs,
      fill: 'rgba(15, 23, 42, 0.92)',
      d: 'M30 66 C30 58 37 54 46 54 L63 54 C70 54 74 59 74 65 C74 71 69 75 62 75 L42 75 C35 75 30 71 30 66 Z',
    });
    svg.append(fistBody, f1, f2, f3, f4, thumb);
  } else if (move === 'paper') {
    // Open five-finger hand silhouette
    const palm = svgEl('path', {
      ...strokeAttrs,
      d: 'M36 62 L36 32 C36 27 40 23 44 23 C48 23 51 27 51 32 L51 52 ' +
         'L51 23 C51 18 55 14 59 14 C63 14 67 18 67 23 L67 52 ' +
         'L67 26 C67 21 71 17 75 17 C79 17 82 21 82 26 L82 55 ' +
         'L82 37 C82 33 85 29 89 29 C93 29 96 33 96 37 L96 72 ' +
         'C96 92 82 104 62 104 C44 104 33 93 26 78 L18 64 ' +
         'C15 59 17 53 22 50 C26 48 31 50 34 55 L36 62 Z',
    });
    const crease = svgEl('path', {
      fill: 'none',
      stroke: accentColor,
      'stroke-width': '3',
      'stroke-linecap': 'round',
      opacity: '0.55',
      d: 'M46 72 C55 68 68 69 78 75',
    });
    svg.append(palm, crease);
  } else {
    // Scissors (V-sign: index & middle fingers raised, ring & pinky curled, thumb across)
    const palm = svgEl('path', {
      ...strokeAttrs,
      d: 'M38 62 L27 25 C25 20 28 15 33 14 C38 12 43 15 44 20 L55 54 ' +
         'L64 19 C65 14 70 11 75 12 C80 14 83 19 81 24 L70 58 ' +
         'L88 60 C93 61 96 66 95 72 L93 81 C90 96 77 105 60 105 ' +
         'C42 105 29 93 29 76 L29 66 C29 62 33 59 38 62 Z',
    });
    const curled1 = svgEl('rect', {
      ...strokeAttrs,
      fill: 'rgba(15, 23, 42, 0.90)',
      x: 64,
      y: 56,
      width: 15,
      height: 22,
      rx: 7.5,
    });
    const curled2 = svgEl('rect', {
      ...strokeAttrs,
      fill: 'rgba(15, 23, 42, 0.90)',
      x: 78,
      y: 60,
      width: 14,
      height: 20,
      rx: 7,
    });
    const thumb = svgEl('path', {
      ...strokeAttrs,
      fill: 'rgba(15, 23, 42, 0.94)',
      d: 'M34 73 C34 66 40 62 48 62 L63 62 C69 62 73 66 73 72 C73 77 69 81 63 81 L45 81 C39 81 34 78 34 73 Z',
    });
    svg.append(palm, curled1, curled2, thumb);
  }

  return svg;
}

function renderRpsScene(scene, runId) {
  const title = scene.title || '石头剪刀布';
  const move = scene.move || 'rock';
  const moveZh = scene.move_zh || { rock: '石头', paper: '布', scissors: '剪刀' }[move] || move;
  const playerMove = scene.player_move || null;
  const playerMoveZh = scene.player_move_zh || (playerMove ? ({ rock: '石头', paper: '布', scissors: '剪刀' }[playerMove] || playerMove) : null);
  const outcome = scene.outcome || null;
  const score = scene.score && typeof scene.score === 'object' ? scene.score : null;
  const countdownMs = Math.max(0, Math.min(Number(scene.countdown_ms) || 0, 5000));

  const wrap = el('section', 'scene-rps');

  const header = el('div', 'scene-header');
  header.append(
    el('span', 'scene-kicker', 'ROCK · PAPER · SCISSORS'),
    el('h1', 'scene-title', title),
  );

  const bodySlot = el('div', 'rps-body-slot');
  wrap.append(header, bodySlot);
  dom.stageContent.replaceChildren(wrap);

  const showReveal = () => {
    if (state.sceneRunId !== runId) return;
    const reveal = el('div', 'rps-reveal');
    const arena = el('div', 'rps-arena');

    if (playerMove) {
      const robotCard = el('div', 'rps-card');
      const playerCard = el('div', 'rps-card');

      let robotColor = '#38bdf8';
      let playerColor = '#a78bfa';

      if (outcome === 'robot_win') {
        robotCard.classList.add('is-winner');
        playerCard.classList.add('is-loser');
        robotColor = '#fbbf24';
      } else if (outcome === 'player_win') {
        playerCard.classList.add('is-player-winner');
        robotCard.classList.add('is-loser');
        playerColor = '#34d399';
      }

      const robotIconWrap = el('div', 'rps-icon-wrap');
      robotIconWrap.append(buildRpsHandSvg(move, robotColor));
      robotCard.append(
        el('div', 'rps-role', '机器人'),
        robotIconWrap,
        el('div', 'rps-move-label', moveZh),
      );

      const playerIconWrap = el('div', 'rps-icon-wrap');
      playerIconWrap.append(buildRpsHandSvg(playerMove, playerColor));
      playerCard.append(
        el('div', 'rps-role', '玩家'),
        playerIconWrap,
        el('div', 'rps-move-label', playerMoveZh),
      );

      arena.append(robotCard, el('div', 'rps-vs', 'VS'), playerCard);
      reveal.append(arena);

      if (outcome) {
        const outcomeText = {
          robot_win: '机器人获胜！',
          player_win: '你赢了！',
          draw: '势均力敌 · 平局！',
        }[outcome] || '';
        if (outcomeText) {
          reveal.append(el('div', `rps-outcome-banner is-${outcome}`, outcomeText));
        }
      }
    } else {
      const heroCard = el('div', 'rps-card is-hero');
      const iconWrap = el('div', 'rps-icon-wrap');
      iconWrap.append(buildRpsHandSvg(move, '#38bdf8'));
      heroCard.append(
        el('div', 'rps-role', '机器人出招'),
        iconWrap,
        el('div', 'rps-move-label', moveZh),
      );
      arena.append(heroCard);
      reveal.append(arena);
    }

    const hasScore = score && (playerMove || (Number(score.robot) + Number(score.player) + Number(score.draw) > 0));
    if (hasScore) {
      const board = el('div', 'rps-scoreboard');
      const itemRobot = el('div', 'score-item');
      itemRobot.append(el('span', 'score-label', '机器人'), el('span', 'score-val', String(score.robot ?? 0)));
      const itemPlayer = el('div', 'score-item');
      itemPlayer.append(el('span', 'score-label', '玩家'), el('span', 'score-val', String(score.player ?? 0)));
      const itemDraw = el('div', 'score-item');
      itemDraw.append(el('span', 'score-label', '平局'), el('span', 'score-val', String(score.draw ?? 0)));
      board.append(itemRobot, el('span', 'score-divider'), itemPlayer, el('span', 'score-divider'), itemDraw);
      reveal.append(board);
    }

    bodySlot.replaceChildren(reveal);
  };

  if (countdownMs <= 0) {
    showReveal();
    return;
  }

  // Dramatic 3 -> 2 -> 1 countdown pulse over countdownMs
  const stepMs = Math.max(150, Math.floor(countdownMs / 3));
  const timers = [];
  registerSceneCleanup(() => {
    for (const id of timers) clearTimeout(id);
  });

  const renderCount = (num) => {
    if (state.sceneRunId !== runId) return;
    const box = el('div', 'rps-countdown');
    const ring = el('div', 'rps-count-ring');
    ring.style.animationDuration = `${stepMs}ms`;
    const numEl = el('div', 'rps-count-num', String(num));
    box.append(ring, numEl);
    bodySlot.replaceChildren(box);
  };

  renderCount(3);
  timers.push(setTimeout(() => renderCount(2), stepMs));
  timers.push(setTimeout(() => renderCount(1), stepMs * 2));
  timers.push(setTimeout(() => showReveal(), countdownMs));
}

// 4) DRAW SCENE (Slot-Machine Reel + Spotlight Lock-in + Confetti)
function renderDrawScene(scene, runId) {
  const title = scene.title || '幸运抽取';
  const winners = Array.isArray(scene.winners) && scene.winners.length > 0
    ? scene.winners.map((w) => String(w))
    : ['---'];
  const reelSamples = Array.isArray(scene.reel_samples) && scene.reel_samples.length > 0
    ? scene.reel_samples.map((s) => String(s))
    : winners;
  const durationMs = Math.max(800, Math.min(Number(scene.duration_ms) || 3000, 8000));
  const remaining = scene.remaining;
  const mode = scene.mode === 'items' ? '名单抽奖' : '随机抽号';

  const wrap = el('section', 'scene-draw');

  const header = el('div', 'scene-header');
  header.append(
    el('span', 'scene-kicker', `${mode} · 抽取 ${winners.length} 项`),
    el('h1', 'scene-title', title),
  );

  let tier = 'tier-compact';
  if (winners.length === 1) tier = 'tier-hero';
  else if (winners.length <= 3) tier = 'tier-large';
  else if (winners.length <= 6) tier = 'tier-medium';

  const grid = el('div', `draw-grid ${tier}`);
  const slotMeta = winners.map((winner, idx) => {
    const card = el('div', 'draw-slot is-spinning');
    if (winners.length > 1) {
      card.append(el('span', 'draw-slot-index', `#${idx + 1}`));
    }
    const valNode = el('div', 'draw-slot-value', reelSamples[idx % reelSamples.length]);
    card.append(valNode);
    grid.append(card);

    // Stagger lock-in across the last 30% of durationMs when drawing multiple winners
    const lockAt = winners.length === 1
      ? durationMs
      : Math.round(durationMs * 0.68 + (durationMs * 0.32 * idx) / Math.max(1, winners.length - 1));

    return {
      card,
      valNode,
      winner,
      lockAt,
      locked: false,
      lastTickAt: 0,
      sampleCursor: (idx * 7) % reelSamples.length,
    };
  });

  wrap.append(header, grid);

  if (remaining !== null && remaining !== undefined) {
    wrap.append(el('div', 'draw-meta-footer', `奖池剩余 ${remaining} 项`));
  }

  dom.stageContent.replaceChildren(wrap);

  const startTime = performance.now();
  let rafId = null;
  registerSceneCleanup(() => {
    if (rafId) cancelAnimationFrame(rafId);
  });

  const tick = (now) => {
    if (state.sceneRunId !== runId) return;
    const elapsed = now - startTime;
    let allLocked = true;

    for (const item of slotMeta) {
      if (item.locked) continue;

      if (elapsed >= item.lockAt) {
        item.locked = true;
        item.valNode.textContent = item.winner;
        item.valNode.style.transform = 'translateY(0)';
        item.card.classList.remove('is-spinning');
        item.card.classList.add('is-locked');
      } else {
        allLocked = false;
        const p = Math.min(1, elapsed / item.lockAt);
        // Smooth deceleration: fast 42ms cycles early, slowing to 240ms near lock-in
        const intervalMs = 42 + Math.pow(p, 3) * 210;
        if (now - item.lastTickAt >= intervalMs) {
          item.lastTickAt = now;
          item.sampleCursor = (item.sampleCursor + 1 + Math.floor(Math.random() * 3)) % reelSamples.length;
          item.valNode.textContent = reelSamples[item.sampleCursor];
          const jitter = (1 - p) * 5;
          item.valNode.style.transform = `translateY(${((Math.random() - 0.5) * jitter).toFixed(1)}px)`;
        }
      }
    }

    if (!allLocked) {
      rafId = requestAnimationFrame(tick);
    } else {
      triggerConfettiBurst();
    }
  };

  rafId = requestAnimationFrame(tick);
}

// 5) TEXT SCENE (Announcement + Optional Live Ticking Countdown)
function formatClock(totalSeconds) {
  const clamped = Math.max(0, Math.ceil(totalSeconds));
  const hrs = Math.floor(clamped / 3600);
  const mins = Math.floor((clamped % 3600) / 60);
  const secs = clamped % 60;
  const pad = (n) => String(n).padStart(2, '0');
  return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

function renderTextScene(scene, runId) {
  const theme = ALLOWED_THEMES.has(scene.theme) ? scene.theme : 'dark';
  setTheme(theme);

  const title = scene.title || '';
  const subtitle = scene.subtitle || '';
  const countdownS = Math.max(0, Number(scene.countdown_s) || 0);
  const countdownEndMs = Number(scene.countdown_end_ms) || 0;

  const card = el('section', 'scene-text');

  if (title) {
    const titleEl = el('h1', title.length > 26 ? 'text-title is-long' : 'text-title', title);
    card.append(titleEl);
  }

  if (subtitle) {
    card.append(el('p', 'text-subtitle', subtitle));
  }

  let clockEl = null;
  let progressBar = null;
  let doneBadge = null;

  if (countdownEndMs > 0) {
    const box = el('div', 'countdown-box');
    clockEl = el('div', 'countdown-clock', formatClock(countdownS));
    const track = el('div', 'countdown-progress-track');
    progressBar = el('div', 'countdown-progress-bar');
    track.append(progressBar);
    doneBadge = el('div', 'countdown-done-badge hidden', '倒计时结束');
    box.append(clockEl, track, doneBadge);
    card.append(box);
  }

  dom.stageContent.replaceChildren(card);

  if (countdownEndMs > 0 && clockEl && progressBar) {
    const totalMs = Math.max(1000, countdownS * 1000);
    // Compensate if viewer clock is skewed > 5s from robot clock while preserving live end time.
    const serverTsMs = Number(scene.ts) ? Number(scene.ts) * 1000 : Date.now();
    const skewMs = Math.abs(Date.now() - serverTsMs) > 5000 ? (Date.now() - serverTsMs) : 0;
    const adjustedEndMs = countdownEndMs + skewMs;

    const updateCountdown = () => {
      if (state.sceneRunId !== runId) return;
      const remMs = Math.max(0, adjustedEndMs - Date.now());
      clockEl.textContent = formatClock(remMs / 1000);
      const frac = Math.max(0, Math.min(1, remMs / totalMs));
      progressBar.style.width = `${(frac * 100).toFixed(2)}%`;

      if (remMs <= 0) {
        doneBadge.classList.remove('hidden');
        clearInterval(timerId);
      }
    };

    const timerId = setInterval(updateCountdown, 200);
    registerSceneCleanup(() => clearInterval(timerId));
    updateCountdown();
  }
}

// 6) MEDIA SCENE (Image, Video, and/or Large Scannable QR Code)
function renderMediaScene(scene) {
  const title = scene.title || '';
  const caption = scene.caption || '';
  const rawVideo = scene.video_url || (scene.media_type === 'video' ? scene.media_url : '');
  const videoUrl = isSafeImageUrl(rawVideo) ? rawVideo.trim() : '';
  const rawImage = !videoUrl
    ? (scene.image_url || (scene.media_type === 'image' ? scene.media_url : ''))
    : '';
  const imageUrl = isSafeImageUrl(rawImage) ? rawImage.trim() : '';
  const qrText = scene.qr_text ? String(scene.qr_text).trim() : '';

  const wrap = el('section', 'scene-media');

  if (title) {
    const header = el('div', 'scene-header');
    header.append(el('h1', 'scene-title', title));
    wrap.append(header);
  }

  const hasVisual = Boolean(videoUrl || imageUrl);
  const body = el('div', hasVisual && qrText ? 'media-body has-both' : 'media-body');

  if (videoUrl) {
    const videoCard = el('div', 'media-video-card');
    const video = el('video', 'media-video');
    video.src = videoUrl;
    video.autoplay = true;
    video.loop = true;
    video.playsInline = true;
    video.controls = true;
    video.preload = 'metadata';
    video.addEventListener('error', () => {
      videoCard.replaceChildren(el('div', 'media-img-fallback', '视频加载失败，请检查网络或视频格式'));
    });

    registerSceneCleanup(() => {
      try {
        video.pause();
        video.removeAttribute('src');
        video.load();
      } catch {
        // Ignore teardown errors.
      }
    });

    videoCard.append(video);
    body.append(videoCard);

    const playPromise = video.play();
    if (playPromise && typeof playPromise.catch === 'function') {
      playPromise.catch(() => {
        video.muted = true;
        const retry = video.play();
        if (retry && typeof retry.catch === 'function') {
          retry.catch(() => {});
        }
      });
    }
  } else if (imageUrl) {
    const imgCard = el('div', 'media-image-card');
    const img = el('img', 'media-img');
    img.alt = title || caption || '展示图片';
    img.decoding = 'async';
    img.src = imageUrl;
    img.addEventListener('error', () => {
      imgCard.replaceChildren(el('div', 'media-img-fallback', '图片加载失败，请检查网络或图片地址'));
    });
    imgCard.append(img);
    body.append(imgCard);
  }

  if (qrText) {
    const qrCard = el('div', 'media-qr-card');
    qrCard.setAttribute('role', 'img');
    qrCard.setAttribute('aria-label', '展示二维码');
    renderQrInto(qrCard, qrText, { margin: 3, color: '#0f172a', background: '#ffffff' });
    body.append(qrCard);
  }

  wrap.append(body);

  if (caption) {
    wrap.append(el('p', 'media-caption', caption));
  }

  dom.stageContent.replaceChildren(wrap);
}

// ── Pairing Code Modal (WS 4401) ──────────────────────────────────────────────

function openPairCodeOverlay(errorMessage = '') {
  state.pairPromptActive = true;
  dom.overlayPair.classList.remove('hidden');
  dom.pairCodeInput.value = state.pairCode || '';
  if (errorMessage) {
    dom.pairError.textContent = errorMessage;
    dom.pairError.classList.remove('hidden');
  } else {
    dom.pairError.classList.add('hidden');
  }
  dom.pairCodeInput.focus();
  dom.pairCodeInput.select();
}

function closePairCodeOverlay() {
  state.pairPromptActive = false;
  dom.overlayPair.classList.add('hidden');
  dom.pairError.classList.add('hidden');
}

// ── WebSocket Connection & Exponential Backoff ────────────────────────────────

function setWsStatusDot(mode) {
  dom.wsIndicator.classList.remove('is-online', 'is-offline', 'is-connecting');
  dom.wsIndicator.classList.add(mode);
}

function buildWsUrl() {
  const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const params = new URLSearchParams();
  if (state.screenId) params.set('screen_id', state.screenId);
  if (state.name) params.set('name', state.name);
  if (state.displayToken) params.set('token', state.displayToken);
  if (state.pairCode) params.set('code', state.pairCode);
  const qs = params.toString();
  return `${wsProto}//${window.location.host}/ws/screen${qs ? `?${qs}` : ''}`;
}

function startPingLoop() {
  stopPingLoop();
  state.pingTimer = setInterval(() => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      try {
        state.ws.send(JSON.stringify({ type: 'ping' }));
      } catch {
        // Reconnect handler will take over on close.
      }
    }
  }, 20000);
}

function stopPingLoop() {
  if (state.pingTimer) {
    clearInterval(state.pingTimer);
    state.pingTimer = null;
  }
}

function scheduleReconnect() {
  if (state.closing || state.pairPromptActive) return;
  if (state.reconnectTimer) clearTimeout(state.reconnectTimer);
  const delay = state.reconnectDelayMs;
  state.reconnectDelayMs = Math.min(15000, Math.round(state.reconnectDelayMs * 1.8));
  showToast(`连接已断开，${(delay / 1000).toFixed(1)} 秒后自动重连…`, delay + 400);
  state.reconnectTimer = setTimeout(() => {
    state.reconnectTimer = null;
    connectWs();
  }, delay);
}

function connectWs() {
  if (state.closing) return;
  if (state.reconnectTimer) {
    clearTimeout(state.reconnectTimer);
    state.reconnectTimer = null;
  }
  if (state.ws) {
    try {
      state.ws.onclose = null;
      state.ws.close();
    } catch {
      // Ignore.
    }
    state.ws = null;
  }

  setWsStatusDot('is-connecting');
  const ws = new WebSocket(buildWsUrl());
  state.ws = ws;

  ws.onopen = () => {
    state.reconnectDelayMs = 1000;
    state.pairCodeSubmitted = false;
    setWsStatusDot('is-online');
    closePairCodeOverlay();
    showToast('', 0);
    startPingLoop();
  };

  ws.onmessage = (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    handleServerMessage(msg);
  };

  ws.onerror = () => {
    // onclose handles reconnect / 4401.
  };

  ws.onclose = (event) => {
    stopPingLoop();
    if (state.ws === ws) state.ws = null;
    setWsStatusDot('is-offline');

    if (state.closing) return;

    if (event.code === 4401) {
      // Invalid or missing display pair code: clear stale token and prompt user.
      state.displayToken = '';
      saveStoredIdentity();
      const errText = state.pairCodeSubmitted || state.pairCode
        ? '配对码不正确或已过期，请核对后重新输入。'
        : '';
      openPairCodeOverlay(errText);
      return;
    }

    scheduleReconnect();
  };
}

function handleServerMessage(msg) {
  if (!msg || typeof msg !== 'object') return;

  switch (msg.type) {
    case 'pong':
      return;

    case 'hello': {
      if (msg.screen_id) state.screenId = String(msg.screen_id);
      if (msg.name) state.name = String(msg.name);
      if (msg.mode) state.mode = String(msg.mode);
      if (msg.display_token) state.displayToken = String(msg.display_token);
      if (msg.qr_payload) state.qrPayload = String(msg.qr_payload);
      saveStoredIdentity();
      updateIdentityUI();

      if (msg.state === 'connected') {
        renderScene(msg.scene || { kind: 'ready', title: state.name });
      } else {
        showStandbyView();
      }
      return;
    }

    case 'meta': {
      if (msg.screen_id) state.screenId = String(msg.screen_id);
      if (msg.name) state.name = String(msg.name);
      saveStoredIdentity();
      updateIdentityUI();
      showToast(`屏幕名称已更新为「${state.name}」`, 2000);
      return;
    }

    case 'connected': {
      if (msg.screen_id) state.screenId = String(msg.screen_id);
      if (msg.name) state.name = String(msg.name);
      updateIdentityUI();
      playConnectionBanner(state.name);
      renderScene(msg.scene || { kind: 'ready', title: state.name });
      return;
    }

    case 'disconnected': {
      const shouldClose = Boolean(msg.autoclose) || isAutoclose;
      if (shouldClose) {
        showClosingView();
        stopPingLoop();
        if (state.ws) {
          try {
            state.ws.close(1000, 'disconnected');
          } catch {
            // Ignore.
          }
        }
        try {
          window.close();
        } catch {
          // Ignore.
        }
        setTimeout(() => {
          try {
            window.close();
          } catch {
            // Ignore.
          }
        }, 300);
      } else {
        showStandbyView();
        showToast('机器人已断开连接，已回到待机状态', 2800);
      }
      return;
    }

    case 'scene': {
      renderScene(msg.scene);
      return;
    }

    default:
      return;
  }
}

// ── Screen Wake Lock & Fullscreen ─────────────────────────────────────────────

async function requestWakeLock() {
  if (!('wakeLock' in navigator) || document.visibilityState !== 'visible') return;
  try {
    state.wakeLock = await navigator.wakeLock.request('screen');
    dom.wakelockBadge.classList.remove('hidden');
    state.wakeLock.addEventListener('release', () => {
      dom.wakelockBadge.classList.add('hidden');
      state.wakeLock = null;
    });
  } catch {
    dom.wakelockBadge.classList.add('hidden');
  }
}

function updateFullscreenButton() {
  const isFs = Boolean(document.fullscreenElement);
  dom.btnFullscreen.textContent = isFs ? '退出全屏' : '全屏';
}

async function toggleFullscreen() {
  try {
    if (!document.fullscreenElement) {
      await document.documentElement.requestFullscreen();
    } else {
      await document.exitFullscreen();
    }
  } catch {
    showToast('当前浏览器不支持自动切换全屏，可按 F11', 2600);
  }
}

// ── Event Wiring ──────────────────────────────────────────────────────────────

function openInlineRename() {
  dom.renameInput.value = state.name || '';
  dom.standbyNameRow.classList.add('hidden');
  dom.renameForm.classList.remove('hidden');
  dom.renameInput.focus();
  dom.renameInput.select();
}

function closeInlineRename() {
  dom.renameForm.classList.add('hidden');
  dom.standbyNameRow.classList.remove('hidden');
}

function initUI() {
  if (isAutoclose) {
    dom.topbarSetupLink.classList.add('hidden');
  }

  dom.btnFullscreen.addEventListener('click', () => {
    toggleFullscreen();
  });

  document.addEventListener('fullscreenchange', updateFullscreenButton);
  updateFullscreenButton();

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      requestWakeLock();
    }
  });

  window.addEventListener('resize', () => {
    if (confetti.running) resizeConfettiCanvas();
  });

  dom.standbyNameTrigger.addEventListener('click', openInlineRename);
  dom.renameCancel.addEventListener('click', closeInlineRename);
  dom.renameInput.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      closeInlineRename();
    }
  });

  dom.renameForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const nextName = dom.renameInput.value.trim().slice(0, 60);
    closeInlineRename();
    if (!nextName) return;
    state.name = nextName;
    saveStoredIdentity();
    updateIdentityUI();
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: 'rename', name: nextName }));
    }
  });

  dom.pairForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const entered = dom.pairCodeInput.value.trim();
    if (!entered) {
      dom.pairError.textContent = '请输入屏幕配对码。';
      dom.pairError.classList.remove('hidden');
      return;
    }
    state.pairCode = entered;
    state.pairCodeSubmitted = true;
    saveStoredIdentity();
    closePairCodeOverlay();
    state.reconnectDelayMs = 1000;
    connectWs();
  });

  // Attempt Wake Lock on load and on first user interaction (in case browser gates it)
  requestWakeLock();
  window.addEventListener('pointerdown', () => {
    if (!state.wakeLock) requestWakeLock();
  }, { passive: true });
}

// ── Boot ──────────────────────────────────────────────────────────────────────

initUI();
updateIdentityUI();
connectWs();
