/**
 * rsi.js — PhanthyMotus Native RSI Evolution Console.
 * Wires /api/rsi/* (status, scorecards, episodes, keyframes, solvers, clear-pause).
 */

const MODE_LABELS = {
  l3_solver: 'L3 求解器',
  vla: 'L4 VLA',
  rua: 'RUA',
  deterministic_card: '确定性卡片',
};

export function esc(val) {
  return String(val ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function formatPct(v) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  return `${(v * 100).toFixed(1)}%`;
}

export function formatSec(v) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  return `${v.toFixed(1)} s`;
}

export function formatVersion(ver) {
  if (!ver || typeof ver !== 'object') return 'default';
  const entries = Object.entries(ver).filter(([, v]) => v != null && v !== '');
  if (!entries.length) return 'default';
  return entries.map(([k, v]) => `${k}:${v}`).join(' · ');
}

export function guardrailState(status) {
  if (!status) return { cls: 'rsi-pill--muted', text: '护栏状态未知', alert: null };
  if (status.hard_latch === true) {
    return {
      cls: 'rsi-pill--red',
      text: '护栏已锁止 HARD LATCH',
      alert: {
        title: '安全护栏处于硬锁止状态 (Hard Latch)',
        desc: '检测到运动状态未确认或需人工卸载手持物。请先在物理现场确认安全并卸载水瓶，再显式解除锁止。',
      },
    };
  }
  if (status.operator_paused) {
    return {
      cls: 'rsi-pill--yellow',
      text: '护栏正常 · 操作员暂停',
      alert: {
        title: 'RSI 演化环处于操作员暂停态',
        desc: '可能因水瓶倾倒/越界或连续安全中止触发保护暂停。现场复位后可显式确认恢复。',
      },
    };
  }
  if (!status.safety_guard) {
    return { cls: 'rsi-pill--muted', text: '护栏未连接 (离线/观察模式)', alert: null };
  }
  if (status.hard_latch === null) {
    return { cls: 'rsi-pill--yellow', text: '护栏状态待确认', alert: null };
  }
  return {
    cls: 'rsi-pill--green',
    text: status.running ? '护栏在线 · 演化运行中' : '护栏在线 · 就绪',
    alert: null,
  };
}

export function scorecardDelta(card, cards) {
  if (!card || card.mode !== 'l3_solver') return null;
  const peers = (cards || []).filter(
    (c) => c.task_id === card.task_id && c.env === card.env && c.mode === 'l3_solver' && c !== card,
  );
  if (!peers.length) return null;
  const baseline = peers.reduce((min, cur) => (cur.sr < min.sr ? cur : min), peers[0]);
  const diff = card.sr - baseline.sr;
  if (diff <= 0.005) return null;
  return `+${(diff * 100).toFixed(1)} pp vs 基线`;
}

export function classifyDiffLine(line) {
  if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('diff --git')) return 'diff-hunk';
  if (line.startsWith('@@')) return 'diff-hunk';
  if (line.startsWith('+')) return 'diff-add';
  if (line.startsWith('-')) return 'diff-del';
  return 'diff-ctx';
}

export function readAuthToken(ls, ss) {
  try {
    return (
      ls?.getItem('phanthy_access_token')
      || ss?.getItem('phanthy_access_token')
      || ls?.getItem('phanthy_token')
      || ss?.getItem('phanthy_token')
      || ''
    );
  } catch {
    return '';
  }
}

const FRONTDESK_MODE_LABELS = {
  single: '单次取放',
  deliver_all: '清桌值守',
  rsi_evolve: 'RSI 演化',
};

export function canStartFrontdesk({ status, dryRun, confirmOperator }) {
  if (!status) return { ok: false, reason: '等待状态同步' };
  if (status.running) return { ok: false, reason: '值守运行进行中' };
  if (status.hard_latch === true) return { ok: false, reason: '护栏处于硬锁止，请先现场解除' };
  if (status.operator_paused) return { ok: false, reason: '操作员暂停中，请先确认恢复' };
  if (!status.safety_guard) return { ok: false, reason: '安全护栏离线' };
  const sr = status.solver_runner || {};
  if (!sr.control || !sr.perception) return { ok: false, reason: '求解器沙箱未全部在线' };
  if (!dryRun && !confirmOperator) return { ok: false, reason: '实机运行须勾选现场值守确认' };
  return { ok: true, reason: '' };
}

export function formatRunBadge(activeRun, lastRun) {
  if (activeRun) {
    const m = FRONTDESK_MODE_LABELS[activeRun.mode] || activeRun.mode;
    if (activeRun.stop_requested) return { cls: 'rsi-pill--yellow', text: `正在安全收停 · ${m}` };
    return activeRun.dry_run
      ? { cls: 'rsi-pill--blue', text: `演练预检中 · ${m}` }
      : { cls: 'rsi-pill--green', text: `实机值守中 · ${m}` };
  }
  if (lastRun) {
    if (lastRun.last_error) return { cls: 'rsi-pill--red', text: `上次结束: ${lastRun.current_stage || 'failed'}` };
    return { cls: 'rsi-pill--muted', text: `上次完成: ${lastRun.current_stage || 'idle'}` };
  }
  return { cls: 'rsi-pill--muted', text: '空闲待命' };
}

// ── Browser Runtime (skipped under Node unit tests) ──────────────────────────
if (typeof document !== 'undefined') {
  const state = {
    status: null,
    scorecards: [],
    episodes: [],
    solvers: [],
    selectedEpisodeId: null,
    lastDiffText: '',
    kfObjectUrls: [],
    pollTimer: null,
    fdBusy: false,
    filters: { taskId: '', env: '', mode: '', outcome: '' },
  };

  function consumeUrlToken() {
    try {
      const url = new URL(location.href);
      let token = url.searchParams.get('token');
      if (!token && url.hash.startsWith('#token=')) {
        token = decodeURIComponent(url.hash.slice('#token='.length));
      }
      if (!token) return;
      localStorage.setItem('phanthy_access_token', token);
      url.searchParams.delete('token');
      if (url.hash.startsWith('#token=')) url.hash = '';
      history.replaceState(null, '', url.pathname + url.search + url.hash);
    } catch { /* ignore */ }
  }

  function getAuthToken() {
    return readAuthToken(typeof localStorage !== 'undefined' ? localStorage : null,
      typeof sessionStorage !== 'undefined' ? sessionStorage : null);
  }

  function revokeKeyframeUrls() {
    for (const u of state.kfObjectUrls) {
      try { URL.revokeObjectURL(u); } catch { /* ignore */ }
    }
    state.kfObjectUrls = [];
  }

  async function api(path, opts = {}) {
    const token = getAuthToken();
    const headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
    if (token) headers.Authorization = `Bearer ${token}`;
    const res = await fetch(path, { ...opts, headers });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch { /* ignore */ }
      throw new Error(typeof detail === 'string' ? detail : res.statusText);
    }
    return res.json();
  }

  let _toastTimer = null;
  function toast(msg) {
    const el = document.getElementById('rsi-toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.remove('hidden');
    clearTimeout(_toastTimer);
    _toastTimer = setTimeout(() => el.classList.add('hidden'), 3200);
  }

  function renderStatus() {
    const st = state.status;
    const g = guardrailState(st);
    const guardPill = document.getElementById('pill-guard');
    guardPill.className = `rsi-pill ${g.cls}`;
    guardPill.textContent = g.text;

    const sr = (st && st.solver_runner) || {};
    const ctrlPill = document.getElementById('pill-control');
    ctrlPill.className = `rsi-pill ${sr.control ? 'rsi-pill--green' : 'rsi-pill--muted'}`;
    ctrlPill.textContent = sr.control ? 'ActuCore 沙箱在线' : 'ActuCore 离线';

    const percPill = document.getElementById('pill-perception');
    percPill.className = `rsi-pill ${sr.perception ? 'rsi-pill--green' : 'rsi-pill--muted'}`;
    percPill.textContent = sr.perception ? 'Perception 沙箱在线' : 'Perception 离线';

    const banner = document.getElementById('rsi-alert-banner');
    if (g.alert) {
      document.getElementById('rsi-alert-title').textContent = g.alert.title;
      document.getElementById('rsi-alert-desc').textContent = g.alert.desc;
      banner.classList.remove('hidden');
    } else {
      banner.classList.add('hidden');
    }

    const b = (st && st.budgets) || {};
    const wallMin = typeof b.max_wall_clock_s === 'number' ? `${Math.round(b.max_wall_clock_s / 60)} min` : '—';
    document.getElementById('rsi-budget-chips').innerHTML = [
      `<span class="rsi-chip">最大迭代 <b>${esc(b.max_iterations ?? '—')}</b></span>`,
      `<span class="rsi-chip">墙钟上限 <b>${esc(wallMin)}</b></span>`,
      `<span class="rsi-chip">连续安全中止 <b>${esc(b.max_consecutive_safety_aborts ?? '—')}</b></span>`,
      `<span class="rsi-chip">连续无增益 <b>${esc(b.max_consecutive_no_gain ?? '—')}</b></span>`,
    ].join('');

    const now = new Date();
    document.getElementById('rsi-last-updated').textContent = `同步于 ${now.toLocaleTimeString('zh-CN', { hour12: false })}`;
    renderFrontdesk();
    syncPolling();
  }

  function syncPolling() {
    const active = Boolean(state.status && state.status.running);
    if (active && !state.pollTimer) {
      state.pollTimer = setInterval(() => { refreshAll(); }, 2500);
    } else if (!active && state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function renderFrontdesk() {
    const st = state.status;
    const active = st?.active_run || null;
    const last = st?.last_run || null;
    const modeEl = document.getElementById('fd-mode');
    const maxEl = document.getElementById('fd-max-episodes');
    const dryEl = document.getElementById('fd-dry-run');
    const confirmEl = document.getElementById('fd-confirm-operator');
    const confirmWrap = document.getElementById('fd-confirm-wrap');
    const startBtn = document.getElementById('btn-fd-start');
    const stopBtn = document.getElementById('btn-fd-stop');
    const pill = document.getElementById('fd-run-pill');
    const tel = document.getElementById('fd-telemetry');
    if (!modeEl || !startBtn || !stopBtn) return;

    const badge = formatRunBadge(active, last);
    pill.className = `rsi-pill ${badge.cls}`;
    pill.textContent = badge.text;

    const dryRun = dryEl.checked;
    const isSingle = modeEl.value === 'single';
    maxEl.disabled = Boolean(active) || dryRun || isSingle;
    if (dryRun || isSingle) maxEl.value = '1';
    modeEl.disabled = Boolean(active);
    dryEl.disabled = Boolean(active);
    confirmEl.disabled = Boolean(active);

    confirmWrap.classList.remove('fd-confirm--live', 'fd-confirm--armed');
    if (!dryRun) {
      confirmWrap.classList.add(confirmEl.checked ? 'fd-confirm--armed' : 'fd-confirm--live');
    }

    const gate = canStartFrontdesk({ status: st, dryRun, confirmOperator: confirmEl.checked });
    startBtn.disabled = state.fdBusy || !gate.ok;
    startBtn.title = gate.reason || '';
    startBtn.className = dryRun ? 'rsi-btn rsi-btn--primary' : 'rsi-btn rsi-btn--danger-solid';
    startBtn.textContent = dryRun ? '启动预检 (Dry-Run)' : '启动真机值守';

    stopBtn.disabled = state.fdBusy || !active || Boolean(active.stop_requested);

    const run = active || last;
    if (!run) {
      tel.innerHTML = `<span class="fd-meta">${esc(gate.ok ? '护栏与双沙箱就绪，可先执行演练预检或实机值守。' : `当前不可启动：${gate.reason}`)}</span>`;
      return;
    }
    const modeName = FRONTDESK_MODE_LABELS[run.mode] || run.mode;
    const epBtn = run.last_episode_id
      ? `<button class="fd-ep-link" type="button" data-open-ep="${esc(run.last_episode_id)}">${esc(run.last_episode_id)}</button>`
      : '<b>—</b>';
    tel.innerHTML = [
      `<span class="rsi-chip">${active ? '进行中' : '上次'} <b>${esc(modeName)}</b> (${run.dry_run ? 'DRY-RUN' : 'LIVE'})</span>`,
      `<span class="rsi-chip">当前阶段 <b>${esc(run.current_stage || '—')}</b></span>`,
      `<span class="rsi-chip">完成回合 <b>${esc(run.episodes_completed ?? 0)}</b></span>`,
      `<span>最近回合: ${epBtn}</span>`,
      run.last_error ? `<span class="fd-err">异常: ${esc(run.last_error)}</span>` : '',
    ].filter(Boolean).join('');

    const link = tel.querySelector('button[data-open-ep]');
    if (link) link.addEventListener('click', () => openEpisodeDetail(link.dataset.openEp));
  }

  async function startFrontdeskLoop() {
    const mode = document.getElementById('fd-mode').value;
    const dryRun = document.getElementById('fd-dry-run').checked;
    const confirmOp = document.getElementById('fd-confirm-operator').checked;
    const rawMax = Number.parseInt(document.getElementById('fd-max-episodes').value, 10);
    const maxEpisodes = (dryRun || mode === 'single') ? 1 : Math.max(1, Math.min(20, Number.isFinite(rawMax) ? rawMax : 1));
    state.fdBusy = true;
    renderFrontdesk();
    try {
      await api('/api/rsi/loop/start', {
        method: 'POST',
        body: JSON.stringify({
          mode,
          dry_run: dryRun,
          confirm_operator_present: confirmOp,
          max_episodes: maxEpisodes,
        }),
      });
      toast(dryRun ? '已启动前台演练预检（零运动）' : '已启动上海前台真机值守');
      await refreshAll();
    } catch (err) {
      toast(`启动失败: ${err.message}`);
    } finally {
      state.fdBusy = false;
      renderFrontdesk();
    }
  }

  async function stopFrontdeskLoop() {
    state.fdBusy = true;
    renderFrontdesk();
    try {
      await api('/api/rsi/loop/stop', { method: 'POST' });
      toast('已发送安全收停请求（将在当前受控步完成后停止）');
      await refreshAll();
    } catch (err) {
      toast(`停止请求失败: ${err.message}`);
    } finally {
      state.fdBusy = false;
      renderFrontdesk();
    }
  }

  function syncTaskDropdown() {
    const select = document.getElementById('filter-task');
    const current = state.filters.taskId;
    const tasks = [...new Set([
      ...state.scorecards.map((s) => s.task_id),
      ...state.episodes.map((e) => e.task_id),
    ])].sort();
    select.innerHTML = `<option value="">全部任务 (${tasks.length})</option>` +
      tasks.map((t) => `<option value="${esc(t)}"${t === current ? ' selected' : ''}>${esc(t)}</option>`).join('');
  }

  function renderScorecards() {
    const wrap = document.getElementById('rsi-scorecards');
    const filtered = state.scorecards.filter((c) => {
      if (state.filters.taskId && c.task_id !== state.filters.taskId) return false;
      if (state.filters.env && c.env !== state.filters.env) return false;
      return true;
    }).sort((a, b) => (b.sr - a.sr) || (b.total_episodes - a.total_episodes));

    if (!filtered.length) {
      wrap.innerHTML = '<div class="rsi-empty">当前筛选条件下暂无记分板数据。执行任务或导入 RUA 日志后将自动汇总。</div>';
      return;
    }

    wrap.innerHTML = filtered.map((card) => {
      const delta = scorecardDelta(card, filtered);
      const barCls = card.sr >= 0.8 ? 'sc-bar-fill--high' : card.sr < 0.5 ? 'sc-bar-fill--low' : '';
      const modeLabel = MODE_LABELS[card.mode] || card.mode;
      const verStr = formatVersion(card.candidate_version);
      return `
        <article class="sc-card ${delta ? 'sc-card--promoted' : ''}">
          <div class="sc-head">
            <div class="sc-badges">
              <span class="sc-mode sc-mode--${esc(card.mode)}">${esc(modeLabel)}</span>
              <span class="sc-env">${esc(card.env.toUpperCase())}</span>
            </div>
            ${delta ? `<span class="sc-delta">${esc(delta)}</span>` : ''}
          </div>
          <div>
            <div class="sc-version">${esc(verStr)}</div>
            <div class="sc-task">${esc(card.task_id)}</div>
          </div>
          <div>
            <div class="sc-primary">
              <span class="sc-sr-value">${formatPct(card.sr)}</span>
              <span class="sc-sample-n">n = ${esc(card.total_episodes)}</span>
            </div>
            <div class="sc-bar-track">
              <div class="sc-bar-fill ${barCls}" style="width:${Math.max(0, Math.min(100, card.sr * 100)).toFixed(1)}%"></div>
            </div>
          </div>
          <div class="sc-metrics">
            <div class="sc-metric">
              <span class="sc-metric-label">OOD 成功率</span>
              <span class="sc-metric-val">${formatPct(card.ood_sr)}</span>
            </div>
            <div class="sc-metric">
              <span class="sc-metric-label">成功平均节拍</span>
              <span class="sc-metric-val">${formatSec(card.mean_cycle_time_s)}</span>
            </div>
            <div class="sc-metric">
              <span class="sc-metric-label">护栏拦截率</span>
              <span class="sc-metric-val">${formatPct(card.safety_abort_rate)}</span>
            </div>
            <div class="sc-metric">
              <span class="sc-metric-label">自动恢复率</span>
              <span class="sc-metric-val">${formatPct(card.recovery_rate)}</span>
            </div>
          </div>
        </article>`;
    }).join('');
  }

  function renderEpisodes() {
    const body = document.getElementById('rsi-episodes-body');
    const filtered = state.episodes.filter((ep) => {
      if (state.filters.taskId && ep.task_id !== state.filters.taskId) return false;
      if (state.filters.env && ep.env !== state.filters.env) return false;
      if (state.filters.mode && ep.mode !== state.filters.mode) return false;
      if (state.filters.outcome === 'pass' && !ep.success) return false;
      if (state.filters.outcome === 'fail' && ep.success) return false;
      if (state.filters.outcome === 'abort' && ep.safety_abort_count <= 0) return false;
      return true;
    });

    if (!filtered.length) {
      body.innerHTML = '<tr><td colspan="6" class="rsi-empty">没有符合当前筛选条件的执行回合。</td></tr>';
      return;
    }

    body.innerHTML = filtered.map((ep) => {
      let vCls = 'ep-verdict--pass';
      let vText = 'PASS';
      if (ep.safety_abort_count > 0) {
        vCls = 'ep-verdict--abort';
        vText = `护栏拦截 · ${ep.failure_tag || 'safety_abort'}`;
      } else if (!ep.success) {
        vCls = 'ep-verdict--fail';
        vText = `FAIL · ${ep.failure_tag || 'failed'}`;
      }
      const selected = ep.episode_id === state.selectedEpisodeId ? 'selected' : '';
      return `
        <tr data-ep-id="${esc(ep.episode_id)}" class="${selected}">
          <td>
            <div class="ep-id">${esc(ep.episode_id)}</div>
            <div class="ep-sub">${esc(ep.task_id)} · ${esc(ep.env)}</div>
          </td>
          <td>
            <span class="sc-mode sc-mode--${esc(ep.mode)}">${esc(MODE_LABELS[ep.mode] || ep.mode)}</span>
            <div class="ep-sub"><code>${esc(formatVersion(ep.candidate_version))}</code></div>
          </td>
          <td>
            <span class="ep-verdict ${vCls}">${esc(vText)}</span>
            <div class="ep-sub">阶段: ${esc(ep.stage_reached || '—')}</div>
          </td>
          <td class="num">${formatSec(ep.cycle_time_s)}</td>
          <td class="num">${ep.safety_abort_count > 0 ? `<b style="color:var(--yellow)">${ep.safety_abort_count}</b>` : '0'}</td>
          <td class="num">${esc((ep.keyframes || []).length)} 张</td>
        </tr>`;
    }).join('');

    body.querySelectorAll('tr[data-ep-id]').forEach((row) => {
      row.addEventListener('click', () => openEpisodeDetail(row.dataset.epId));
    });
  }

  function renderSolvers() {
    const wrap = document.getElementById('rsi-solvers-list');
    if (!state.solvers.length) {
      wrap.innerHTML = '<div class="rsi-empty">求解器目录暂无已暂存版本。L3 求解器通过 <code>stage_l3_solver</code> 发布后将显示于此。</div>';
      return;
    }

    wrap.innerHTML = state.solvers.map((s) => {
      const vers = (s.versions || []).map((v) => {
        const isActive = s.active === v;
        return `
          <div class="solver-ver-row">
            <div class="solver-ver-tag">
              <span>${esc(v)}</span>
              ${isActive ? '<span class="solver-active-dot">已激活</span>' : ''}
            </div>
            <div class="solver-actions">
              ${!isActive ? `<button class="rsi-btn rsi-btn--sm rsi-btn--primary" data-act="activate" data-kind="${esc(s.kind)}" data-name="${esc(s.solver_name)}" data-ver="${esc(v)}" type="button">激活</button>` : ''}
              <button class="rsi-btn rsi-btn--sm rsi-btn--ghost" data-act="diff" data-kind="${esc(s.kind)}" data-name="${esc(s.solver_name)}" data-ver="${esc(v)}" type="button">导出 Diff</button>
            </div>
          </div>`;
      }).join('');

      return `
        <article class="solver-card">
          <div class="solver-head">
            <span class="solver-name">${esc(s.solver_name)}</span>
            <span class="solver-kind solver-kind--${esc(s.kind)}">${esc(s.kind)}</span>
          </div>
          <div class="solver-pointers">
            <span>当前: <b>${esc(s.active || '无')}</b></span>
            <span>上一版本: <b>${esc(s.previous || '无')}</b></span>
            ${s.previous ? `<button class="rsi-btn rsi-btn--sm rsi-btn--danger" data-act="rollback" data-kind="${esc(s.kind)}" data-name="${esc(s.solver_name)}" type="button">回滚至 ${esc(s.previous)}</button>` : ''}
          </div>
          <div class="solver-versions">${vers}</div>
        </article>`;
    }).join('');

    wrap.querySelectorAll('button[data-act]').forEach((btn) => {
      btn.addEventListener('click', () => handleSolverAction(btn.dataset));
    });
  }

  async function handleSolverAction({ act, kind, name, ver }) {
    try {
      if (act === 'diff') {
        const res = await api(`/api/rsi/solvers/${encodeURIComponent(kind)}/${encodeURIComponent(name)}/${encodeURIComponent(ver)}/export-diff`);
        openDiffModal(`${kind} / ${name} @ ${ver}`, res);
        return;
      }
      if (act === 'activate') {
        await api(`/api/rsi/solvers/${encodeURIComponent(kind)}/${encodeURIComponent(name)}/activate`, {
          method: 'POST',
          body: JSON.stringify({ version: ver }),
        });
        toast(`已激活 ${name}@${ver}`);
      } else if (act === 'rollback') {
        await api(`/api/rsi/solvers/${encodeURIComponent(kind)}/${encodeURIComponent(name)}/rollback`, {
          method: 'POST',
        });
        toast(`已回滚 ${name}`);
      }
      await refreshAll();
    } catch (err) {
      toast(`操作失败: ${err.message}`);
    }
  }

  async function openEpisodeDetail(episodeId) {
    state.selectedEpisodeId = episodeId;
    renderEpisodes();
    const backdrop = document.getElementById('rsi-drawer-backdrop');
    const body = document.getElementById('rsi-drawer-body');
    document.getElementById('drawer-title').textContent = episodeId;
    body.innerHTML = '<div class="rsi-empty">加载回合详情…</div>';
    backdrop.classList.remove('hidden');

    try {
      const ep = await api(`/api/rsi/episodes/${encodeURIComponent(episodeId)}`);
      document.getElementById('drawer-eyebrow').textContent = `${(MODE_LABELS[ep.mode] || ep.mode).toUpperCase()} · ${ep.env.toUpperCase()} · ${ep.ood ? 'OOD' : 'ID'}`;

      revokeKeyframeUrls();
      const kfLabels = Object.keys(ep.keyframes || {});
      const token = getAuthToken();
      const kfEntries = await Promise.all(kfLabels.map(async (label) => {
        const rawUrl = `/api/rsi/episodes/${encodeURIComponent(episodeId)}/keyframe/${encodeURIComponent(label)}`;
        if (!token) return { label, src: rawUrl };
        try {
          const resp = await fetch(rawUrl, { headers: { Authorization: `Bearer ${token}` } });
          if (!resp.ok) return { label, src: rawUrl };
          const objUrl = URL.createObjectURL(await resp.blob());
          state.kfObjectUrls.push(objUrl);
          return { label, src: objUrl };
        } catch {
          return { label, src: rawUrl };
        }
      }));
      const kfHtml = kfEntries.length
        ? `<div class="kf-grid">${kfEntries.map(({ label, src }) => `<figure class="kf-card" data-kf-url="${esc(src)}" data-kf-label="${esc(label)}">
              <img src="${esc(src)}" alt="${esc(label)}" loading="lazy">
              <figcaption class="kf-label">${esc(label)}</figcaption>
            </figure>`).join('')}</div>`
        : '<div class="rsi-empty">此回合未保存关键帧。</div>';

      const aborts = ep.safety_aborts || [];
      const abortHtml = aborts.length
        ? `<div class="abort-box">
            <strong>Driver 安全护栏拦截 (${aborts.length} 次 · 已执行安全回撤)</strong>
            ${aborts.map((a) => `<div class="abort-row">${esc(a.kind)} · 碰撞对 ${esc(Array.isArray(a.closest_pair) ? a.closest_pair.join(' ↔ ') : a.closest_pair)} · 最小间隙 ${esc(a.min_clearance_m)} m</div>`).join('')}
          </div>`
        : '';

      const tel = ep.telemetry_summary || {};
      const ev = (ep.verdict && ep.verdict.judge_evidence) || {};
      const kvs = [
        ['判定结果', ep.verdict?.success ? 'PASS (成功)' : `FAIL (${ep.verdict?.failure_tag || 'failed'})`],
        ['到达阶段', ep.verdict?.stage_reached || '—'],
        ['候选版本', formatVersion(ep.candidate_version)],
        ['执行节拍', formatSec(ep.verdict?.cycle_time_s)],
        ['视觉定位误差', tel.loc_err_mm != null ? `${tel.loc_err_mm} mm` : '—'],
        ['透明瓶深度空洞', tel.depth_hole === true ? '是 (depth hole)' : tel.depth_hole === false ? '否' : '—'],
        ['物理桌面/台沿碰撞', `${tel.table_collision_count ?? 0} / ${tel.overhang_collision_count ?? 0}`],
        ['混合复位回传', tel.hybrid_reset_return_ok === true ? '通过 (已自动摆回低桌)' : tel.hybrid_reset_return_ok === false ? '失败' : '未触发'],
        ['目标正立在高台', ev.cup_on_upper === true && ev.cup_upright === true ? '是 (直立稳放)' : ev.cup_on_upper != null ? '否' : '—'],
        ['水瓶初始坐标 (m)', Array.isArray(tel.cup_xy_gt) ? tel.cup_xy_gt.join(', ') : '—'],
      ];

      const trace = ep.trace || [];
      const traceHtml = trace.length
        ? `<div class="trace-list">${trace.map((t) => `
            <div class="trace-item ${t.error ? 'trace-item--err' : ''}">
              <div>
                <div class="trace-name">${esc(t.name)}</div>
                ${t.error ? `<div class="trace-err">${esc(t.error)}</div>` : ''}
              </div>
              <span class="trace-ms">${t.latency_ms != null ? `${Number(t.latency_ms).toFixed(1)} ms` : '—'}</span>
            </div>`).join('')}</div>`
        : '<div class="rsi-empty">无工具调用记录。</div>';

      body.innerHTML = `
        ${abortHtml}
        <section>
          <div class="drawer-section-title">多视角关键帧 (点击放大)</div>
          ${kfHtml}
        </section>
        <section>
          <div class="drawer-section-title">判定与遥测证据</div>
          <div class="kv-grid">${kvs.map(([k, v]) => `<div class="kv-item"><div class="kv-key">${esc(k)}</div><div class="kv-val">${esc(v)}</div></div>`).join('')}</div>
        </section>
        <section>
          <div class="drawer-section-title">工具与决策轨迹 (${trace.length})</div>
          ${traceHtml}
        </section>`;

      body.querySelectorAll('.kf-card').forEach((card) => {
        card.addEventListener('click', () => {
          document.getElementById('lightbox-img').src = card.dataset.kfUrl;
          document.getElementById('lightbox-caption').textContent = `${episodeId} · ${card.dataset.kfLabel}`;
          document.getElementById('rsi-lightbox').classList.remove('hidden');
        });
      });
    } catch (err) {
      body.innerHTML = `<div class="rsi-modal-error">加载失败: ${esc(err.message)}</div>`;
    }
  }

  function openDiffModal(title, payload) {
    state.lastDiffText = payload.diff || '';
    const suffix = payload.base_version ? ` (vs ${payload.base_version})` : '';
    document.getElementById('diff-modal-title').textContent = `PR Diff · ${title}${suffix}`;
    const files = Object.keys(payload.files || {});
    document.getElementById('diff-files-list').innerHTML = files.map((f) => `<span class="rsi-chip"><b>${esc(f)}</b></span>`).join('');
    document.getElementById('diff-code').innerHTML = (payload.diff || '(empty diff)')
      .split('\n')
      .map((line) => `<span class="${classifyDiffLine(line)}">${esc(line)}</span>`)
      .join('');
    document.getElementById('rsi-diff-modal').classList.remove('hidden');
  }

  function openClearModal() {
    const cb = document.getElementById('clear-confirm-checkbox');
    const submit = document.getElementById('btn-clear-submit');
    const err = document.getElementById('clear-modal-error');
    cb.checked = false;
    submit.disabled = true;
    err.classList.add('hidden');
    document.getElementById('rsi-clear-modal').classList.remove('hidden');
  }

  async function submitClearLatch() {
    const submit = document.getElementById('btn-clear-submit');
    const err = document.getElementById('clear-modal-error');
    submit.disabled = true;
    err.classList.add('hidden');
    try {
      const res = await api('/api/rsi/clear-pause', {
        method: 'POST',
        body: JSON.stringify({ confirm_scene_safe: true }),
      });
      document.getElementById('rsi-clear-modal').classList.add('hidden');
      toast(res.driver_cleared ? '已确认现场安全并解除驱动锁止' : '已解除操作员暂停态');
      await refreshAll();
    } catch (e) {
      err.textContent = `解除失败: ${e.message}`;
      err.classList.remove('hidden');
      submit.disabled = false;
    }
  }

  async function refreshAll() {
    try {
      const [status, scorecards, episodes, solvers] = await Promise.all([
        api('/api/rsi/status'),
        api('/api/rsi/scorecards'),
        api('/api/rsi/episodes?limit=200'),
        api('/api/rsi/solvers'),
      ]);
      state.status = status;
      state.scorecards = scorecards.scorecards || [];
      state.episodes = episodes.episodes || [];
      state.solvers = solvers.solvers || [];
      renderStatus();
      syncTaskDropdown();
      renderScorecards();
      renderEpisodes();
      renderSolvers();
    } catch (err) {
      toast(`数据同步失败: ${err.message}`);
    }
  }

  function bindEvents() {
    document.getElementById('btn-refresh').addEventListener('click', refreshAll);
    document.getElementById('btn-open-clear').addEventListener('click', openClearModal);
    document.getElementById('btn-banner-clear').addEventListener('click', openClearModal);
    document.getElementById('fd-mode').addEventListener('change', renderFrontdesk);
    document.getElementById('fd-dry-run').addEventListener('change', renderFrontdesk);
    document.getElementById('fd-confirm-operator').addEventListener('change', renderFrontdesk);
    document.getElementById('btn-fd-start').addEventListener('click', startFrontdeskLoop);
    document.getElementById('btn-fd-stop').addEventListener('click', stopFrontdeskLoop);

    document.getElementById('filter-task').addEventListener('change', (e) => {
      state.filters.taskId = e.target.value;
      renderScorecards();
      renderEpisodes();
    });
    document.getElementById('filter-mode').addEventListener('change', (e) => {
      state.filters.mode = e.target.value;
      renderEpisodes();
    });
    document.getElementById('filter-outcome').addEventListener('change', (e) => {
      state.filters.outcome = e.target.value;
      renderEpisodes();
    });
    document.querySelectorAll('#filter-env .rsi-seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#filter-env .rsi-seg-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.filters.env = btn.dataset.env;
        renderScorecards();
        renderEpisodes();
      });
    });

    const closeDrawer = () => {
      revokeKeyframeUrls();
      document.getElementById('rsi-drawer-backdrop').classList.add('hidden');
    };
    document.getElementById('btn-drawer-close').addEventListener('click', closeDrawer);
    document.getElementById('rsi-drawer-backdrop').addEventListener('click', (e) => {
      if (e.target.id === 'rsi-drawer-backdrop') closeDrawer();
    });

    const closeLightbox = () => document.getElementById('rsi-lightbox').classList.add('hidden');
    document.getElementById('btn-lightbox-close').addEventListener('click', closeLightbox);
    document.getElementById('rsi-lightbox').addEventListener('click', (e) => {
      if (e.target.id === 'rsi-lightbox') closeLightbox();
    });

    const closeClear = () => document.getElementById('rsi-clear-modal').classList.add('hidden');
    document.getElementById('btn-clear-close').addEventListener('click', closeClear);
    document.getElementById('btn-clear-cancel').addEventListener('click', closeClear);
    document.getElementById('clear-confirm-checkbox').addEventListener('change', (e) => {
      document.getElementById('btn-clear-submit').disabled = !e.target.checked;
    });
    document.getElementById('btn-clear-submit').addEventListener('click', submitClearLatch);

    const closeDiff = () => document.getElementById('rsi-diff-modal').classList.add('hidden');
    document.getElementById('btn-diff-close').addEventListener('click', closeDiff);
    document.getElementById('btn-diff-copy').addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(state.lastDiffText);
        toast('已复制 Unified Diff');
      } catch {
        toast('复制失败，请手动选中复制');
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeLightbox();
        closeClear();
        closeDiff();
        closeDrawer();
      }
    });
  }

  consumeUrlToken();
  bindEvents();
  refreshAll();
}
