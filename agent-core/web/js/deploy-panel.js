/**
 * deploy-panel.js — 部署服务 modal
 *
 * 双 Tab 设计：
 *   Tab 1 「我的服务」— 管理已安装的服务（升级/停止/启动/卸载）
 *   Tab 2 「驱动市场」— 浏览和安装新驱动（flat grid + filter chips）
 */

import { startDeploy } from './deploy-progress.js';

let _overlay  = null;
let _polling  = null;

let _catalog  = { core: [], perception: [], actucore: [], modelhub: [], driver: [] };

// Fallback descriptions, used when resource-center didn't supply one
const _CAT_DESC = {
  // Keep in step with the `description` that deploy/build_perception.sh
  // registers — this is only the fallback for an image registered before that
  // field existed, and the two saying different things is worse than either.
  perception: '感知套件 — 语音：ASR 语音识别 + TTS 语音合成 + VAD 静音检测 + 唤醒词检测；视觉：物体检测 + 单目深度 + OCR 文字识别 + 人脸识别',
  actucore:   '执行模型层 — VLA 策略 / 导航 / 抓取 / locomotion / 全身控制',
  modelhub:   '本机大模型服务 — LLM（vLLM），OpenAI 兼容接口 :15741',
};
let _statuses = {};   // driver_id → { running, status, running_image, image, last_deploy }

// 本机架构 facet，由 /api/registry/catalog 返回；resource-center 据此过滤掉跑不了的镜像。
// _filter.applied 为 false 说明服务端不认识这两个参数（老版本），此时目录未经过滤。
let _facets = null;   // { acc_arch, cpu_arch }
let _filter = { applied: false, hidden_tags: 0, hidden_images: 0 };

let _logPolls = {};   // driver_id → intervalId
let _currentChannel = 'ga'; // mirrors config.core.update_channel; kept in sync by _loadChannel/_onChannelChange

// { driverId → { image } }
let _pending = {};

let _activeTab = 'my-services';
let _activeFilter = null; // null = all providers

export function initDeployPanel() {
  _overlay = document.getElementById('deploy-overlay');

  document.getElementById('btn-deploy').addEventListener('click', _open);
  document.getElementById('deploy-close').addEventListener('click', _close);
  document.getElementById('deploy-modal-confirm').addEventListener('click', _confirmAll);

  // Tab switching
  _overlay.querySelectorAll('.deploy-tab').forEach(tab => {
    tab.addEventListener('click', () => _switchTab(tab.dataset.tab));
  });

  // Marketplace search
  document.getElementById('marketplace-search').addEventListener('input', _renderMarketplace);

  // Channel selector
  const channelSelect = document.getElementById('deploy-channel-select');
  channelSelect.addEventListener('change', _onChannelChange);
  _loadChannel();

  // Driver env / connection config modal
  _initDriverEnvModal();
}

// ── Channel management ────────────────────────────────────────────────────

async function _loadChannel() {
  try {
    const res = await fetch('/api/config/update-channel');
    const json = await res.json();
    const channel = json.data?.channel || 'ga';
    document.getElementById('deploy-channel-select').value = channel;
    _currentChannel = channel;
  } catch { /* keep default */ }
}

async function _onChannelChange(e) {
  const channel = e.target.value;
  const warnings = {
    preview: '预览版可能不稳定，仅建议用于测试环境。确定切换？',
    release: '正式版已通过基础测试，但未经长期稳定性验证。确定切换？',
  };
  if (warnings[channel] && !confirm(warnings[channel])) {
    await _loadChannel();
    return;
  }
  try {
    await fetch('/api/config/update-channel', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ channel }),
    });
    _currentChannel = channel;
    // manifest.image 是按渠道解析出来的，换了渠道就得重新 sync；否则它仍指向上个
    // 渠道的标签，顶栏（读 manifest.image）会继续报一个当前渠道里并不存在的版本。
    try { await fetch('/api/drivers/sync', { method: 'POST' }); } catch { /* ignore */ }
    await Promise.all([_loadCatalog(true), _loadStatuses()]);
    _render();
  } catch { /* ignore */ }
}

// Versions visible per channel, most-stable last: each channel shows its own
// tags plus every more-stable channel's tags (preview -> +release -> +ga), so
// picking a less-stable channel never hides a build you could already see on
// a more-stable one. Anything not in this map's active list is hidden, not
// merely re-labelled — resource-center's own channel param already narrows
// what it returns, this is the client's independent guarantee that the
// version list never shows a build outside the selected channel's reach.
const _CHANNEL_TAGS = {
  ga:      ['ga'],
  release: ['release', 'ga'],
  preview: ['preview', 'release', 'ga'],
};

function _channelTags(item) {
  const allowed = _CHANNEL_TAGS[_currentChannel] || _CHANNEL_TAGS.ga;
  return (item.tags || []).filter(t => allowed.includes(t.channel));
}

// ── Tab switching ─────────────────────────────────────────────────────────

function _switchTab(tabId) {
  _activeTab = tabId;
  _overlay.querySelectorAll('.deploy-tab').forEach(t => {
    t.classList.toggle('active', t.dataset.tab === tabId);
  });
  _overlay.querySelectorAll('.deploy-tab-pane').forEach(p => {
    p.classList.toggle('active', p.id === `pane-${tabId}`);
  });
  _render();
}

// ── Open / Close ──────────────────────────────────────────────────────────

function _open() {
  _pending = {};
  _overlay.classList.remove('hidden');
  _load();
  _polling = setInterval(_loadStatuses, 5000);
}

/**
 * 从别处直接打开部署面板的某一页 —— 决策核心选「本机」而这台机器没装 ModelHub 时，
 * 提示里的「去安装」按钮用它把人带到驱动市场，并预先搜好。
 */
export function openDeployPanel({ tab = 'my-services', query = '' } = {}) {
  const search = document.getElementById('marketplace-search');
  if (search) search.value = query;
  _activeFilter = null;
  _open();
  _switchTab(tab);
}

function _close() {
  _overlay.classList.add('hidden');
  clearInterval(_polling);
  _polling = null;
}

// ── Data loading ──────────────────────────────────────────────────────────

async function _load() {
  try {
    await fetch('/api/drivers/sync', { method: 'POST' });
  } catch { /* ignore */ }
  await Promise.all([_loadCatalog(true), _loadStatuses()]);
  _render();
}

async function _loadCatalog(refresh = false) {
  try {
    const url  = refresh ? '/api/registry/catalog?refresh=true' : '/api/registry/catalog';
    const res  = await fetch(url);
    const json = await res.json();
    if (json.data) _catalog = json.data;
    if (json.facets) _facets = json.facets;
    // Only applied=true when resource-center actually understands the arch params — an
    // older one returns everything, and we must not claim the list was filtered.
    if (json.filter) _filter = json.filter;
  } catch { /* keep existing */ }
}

async function _loadStatuses() {
  try {
    const res  = await fetch('/api/drivers');
    const json = await res.json();
    _statuses = {};
    for (const d of (json.data || [])) {
      _statuses[d.id] = {
        running:            d.running,
        status:             d.status,
        logs:               d.logs || '',
        running_image:      d.running_image || '',
        image:              d.image || '',
        last_deploy:        d.last_deploy || null,
        name:               d.name || '',
        category:           d.category || 'driver',
        has_env_config:     !!d.has_env_config,
        custom_env_count:   d.custom_env_count || 0,
        custom_env_summary: d.custom_env_summary || '',
      };
    }
  } catch { /* keep existing */ }
  // Update dots if visible
  _updateStatusDots();
  _rerenderIfServicesChanged();
}

// 版本号和「升级」按钮是渲染那一刻的快照，而 5 秒一次的轮询以前只更新状态圆点。
// 升级成功后那一行因此还挂着「升级」，再点一次得到的是后端的「已经在运行相同版本，
// 跳过部署」—— 看起来像升级没生效。这里在服务集合真的变了时重渲染一次。
let _lastServiceSig = '';

function _rerenderIfServicesChanged() {
  const sig = Object.entries(_statuses).sort(([a], [b]) => a < b ? -1 : 1)
    .map(([id, s]) => `${id}|${s.running ? 1 : 0}|${s.status}|${s.running_image}|${s.image}|${s.has_env_config ? 1 : 0}|${s.custom_env_count}|${s.custom_env_summary}`)
    .join('\n');
  if (sig === _lastServiceSig) return;
  if (!_lastServiceSig) {
    _lastServiceSig = sig;
    return;  // 首次加载由 _load() 自己渲染
  }

  // 重渲染会重建整个列表，正开着的版本下拉和展开的日志会被一起换掉 —— 那比版本号
  // 晚几秒更新更烦人，所以这两种情况让给用户，下一次轮询再说。
  if (document.querySelector('.svc-ver-dropdown:not(.hidden)')) return;
  if (document.querySelector('.deploy-log:not(.hidden)')) return;
  _lastServiceSig = sig;
  _render();
}

// ── Rendering ─────────────────────────────────────────────────────────────

function _render() {
  if (_activeTab === 'my-services') {
    _renderMyServices();
  } else {
    _renderMarketplace();
  }
  _syncFooter();
}

// ══════════════════════════════════════════════════════════════════════════
//  TAB 1: 我的服务
// ══════════════════════════════════════════════════════════════════════════

function _renderMyServices() {
  const container = document.getElementById('pane-my-services');

  // Collect all items from catalog that have a status (i.e., deployed)
  const allItems = [
    ...(_catalog.core || []).map(it => ({ ...it, _cat: 'core' })),
    ...(_catalog.perception || []).map(it => ({ ...it, _cat: 'perception' })),
    ...(_catalog.actucore || []).map(it => ({ ...it, _cat: 'actucore' })),
    ...(_catalog.modelhub || []).map(it => ({ ...it, _cat: 'modelhub' })),
    ...(_catalog.driver || []).map(it => ({ ...it, _cat: 'driver' })),
  ];

  // Only show items that have actually been deployed (not just synced from catalog)
  const deployed = allItems.filter(item => {
    const id = _driverIdForItem(item, item._cat);
    const s = _statuses[id];
    if (!s) return false;
    return s.running || s.last_deploy || item._cat === 'core';
  });

  // Orphan guard: the catalog is arch-filtered by resource-center, so a service that
  // was installed with a wrong-arch image (e.g. a jp5 perception on a JetPack 6 robot,
  // installed before that filtering existed) has no catalog entry any more. Without
  // this it would vanish from 我的服务 entirely — no way to stop, uninstall, or read
  // its logs. The manifest and GET /api/drivers still know about it, so rebuild a
  // minimal item from the status. tags: [] makes _svcRowHTML drop the version switcher
  // while keeping 启动 / 停止 / 卸载 / 日志.
  const seenIds = new Set(deployed.map(it => _driverIdForItem(it, it._cat)));
  for (const [id, s] of Object.entries(_statuses)) {
    if (seenIds.has(id) || !(s.running || s.last_deploy)) continue;
    const friendly = s.name || id;
    deployed.push({
      _cat:      s.category || 'driver',
      _id:       id,
      _orphan:   true,
      // _svcRowHTML 取 model（driver）或 name（其余），两个都给，否则会退化成裸镜像地址
      name:      friendly,
      model:     friendly,
      image:     id,
      full_repo: (s.image || s.running_image || '').split(':')[0],
      tags:      [],
    });
  }

  if (deployed.length === 0) {
    container.innerHTML = `<div class="svc-empty">
      <div class="svc-empty-title">暂无已安装服务</div>
      <div class="svc-empty-hint">前往「驱动市场」安装驱动</div>
    </div>`;
    return;
  }

  // Split into groups: updatable, running, stopped
  const updatable = [];
  const running   = [];
  const stopped   = [];

  for (const item of deployed) {
    const id = _driverIdForItem(item, item._cat);
    const s  = _statuses[id] || {};
    const tags = _channelTags(item);
    const latestTag = tags.length > 0 ? tags[0].tag : null;
    const currentTag = s.running_image?.includes(':') ? s.running_image.split(':').pop() : null;
    // 容器不在时 running_image 是空的（停止、部署失败、或被删掉），此时仍要拿
    // last_deploy 里记的镜像来比对。否则 hasUpdate 静默变 false，版本行退回去显示
    // 上次部署的 tag，看起来就像「装的这个已经是最新」——而它可能落后好几个版本。
    const installedTag = currentTag
      || (s.last_deploy?.image?.includes(':') ? s.last_deploy.image.split(':').pop() : null);
    const hasUpdate = latestTag && installedTag && latestTag !== installedTag;

    const entry = { item, id, s, latestTag, currentTag, installedTag, hasUpdate };

    if ((s.running || item._cat === 'core') && hasUpdate) {
      updatable.push(entry);
    } else if (s.running || item._cat === 'core') {
      running.push(entry);
    } else {
      stopped.push(entry);
    }
  }

  let html = '';

  if (updatable.length) {
    html += _svcGroupHTML('可更新', updatable.length, 'updatable');
    html += updatable.map(e => _svcRowHTML(e)).join('');
    html += '</div>';
  }
  if (running.length) {
    html += _svcGroupHTML('运行中', running.length, 'running');
    html += running.map(e => _svcRowHTML(e)).join('');
    html += '</div>';
  }
  if (stopped.length) {
    html += _svcGroupHTML('已停止', stopped.length, 'stopped');
    html += stopped.map(e => _svcRowHTML(e)).join('');
    html += '</div>';
  }

  container.innerHTML = html;

  // Bind actions
  container.querySelectorAll('[data-action="upgrade"]').forEach(btn => {
    btn.addEventListener('click', () => _showUpgradeConfirm(btn.dataset));
  });
  container.querySelectorAll('[data-action="stop"]').forEach(btn => {
    btn.addEventListener('click', () => _stopDriver(btn.dataset.driverId, btn));
  });
  container.querySelectorAll('[data-action="start"]').forEach(btn => {
    btn.addEventListener('click', () => _startDriver(btn.dataset.driverId, btn.dataset.image, btn));
  });
  container.querySelectorAll('[data-action="remove"]').forEach(btn => {
    btn.addEventListener('click', () => _removeDriver(btn.dataset.driverId, btn));
  });
  container.querySelectorAll('[data-action="log"]').forEach(btn => {
    btn.addEventListener('click', () => _toggleLog(btn.dataset.driverId));
  });
  container.querySelectorAll('[data-action="env-config"]').forEach(btn => {
    btn.addEventListener('click', () => _openDriverEnvModal(btn.dataset.driverId, btn.dataset.label));
  });
  // Version switcher dropdowns
  container.querySelectorAll('[data-action="switch-version"]').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const wrap = btn.closest('.svc-ver-wrap');
      const dd = wrap.querySelector('.svc-ver-dropdown');

      if (window.innerWidth <= 768) {
        // Mobile: show bottom action sheet
        _showVersionSheet(dd.innerHTML, wrap.dataset.driverId || '');
        return;
      }

      // Desktop: position fixed dropdown
      const wasHidden = dd.classList.contains('hidden');
      document.querySelectorAll('.svc-ver-dropdown').forEach(d => d.classList.add('hidden'));
      if (wasHidden) {
        const rect = btn.getBoundingClientRect();
        dd.classList.remove('hidden');
        const ddHeight = dd.offsetHeight;
        const spaceBelow = window.innerHeight - rect.bottom;
        if (spaceBelow < ddHeight + 10) {
          dd.style.top = (rect.top - ddHeight - 4) + 'px';
        } else {
          dd.style.top = (rect.bottom + 4) + 'px';
        }
        dd.style.right = (window.innerWidth - rect.right) + 'px';
        dd.style.left = '';
      }
    });
  });
  container.querySelectorAll('.svc-ver-opt').forEach(opt => {
    opt.addEventListener('click', () => {
      if (opt.classList.contains('current')) return;
      const { driverId, fullImage, tag, label, channel } = opt.dataset;
      opt.closest('.svc-ver-dropdown').classList.add('hidden');
      showDeployConfirmModal(
        [{ label, currentTag: '—', newTag: tag, channel: channel || '' }],
        () => _executeDeploys([[driverId, { image: fullImage }]])
      );
    });
  });
}

function _svcGroupHTML(title, count, cls) {
  return `<div class="svc-group ${cls}">
    <div class="svc-group-header">
      <span class="svc-group-title">${title}</span>
      <span class="svc-group-count">${count}</span>
    </div>`;
}

function _svcRowHTML({ item, id: driverId, s, latestTag, currentTag, installedTag, hasUpdate }) {
  const id = _escAttr(driverId);
  const label = _escAttr(item._cat === 'driver' ? (item.model || item.image) : (item.name || item.image));
  const isRunning = s.running || item._cat === 'core';
  const statusDot = isRunning ? 'running' : s.status === 'error' ? 'error' : 'stopped';
  const imageBase = item.full_repo || item.image;
  const tags = _channelTags(item);

  let actions = '';
  // Version switcher (dropdown)
  if (tags.length > 1) {
    const versionOpts = tags.map(t => {
      const fullImg = t.imageRef || (imageBase + ':' + t.tag);
      const isCurrent = currentTag && t.tag === currentTag;
      const ch = _channelLabel(t.channel);
      return `<div class="svc-ver-opt${isCurrent ? ' current' : ''}" data-driver-id="${id}" data-full-image="${_escAttr(fullImg)}" data-tag="${_escAttr(t.tag)}" data-label="${label}" data-channel="${_escAttr(t.channel)}">
        <span class="svc-ver-tag">${_escHTML(t.tag)}</span>
        ${ch ? `<span class="svc-ver-channel">${ch}</span>` : ''}
        ${isCurrent ? '<span class="svc-ver-badge">当前</span>' : ''}
      </div>`;
    }).join('');
    actions += `<div class="svc-ver-wrap">
      <button class="svc-btn svc-btn-ver" data-action="switch-version">切换版本 ▾</button>
      <div class="svc-ver-dropdown hidden">${versionOpts}</div>
    </div>`;
  }
  if (hasUpdate) {
    const latestImage = tags[0]?.imageRef || (imageBase + ':' + latestTag);
    actions += `<button class="svc-btn svc-btn-upgrade" data-action="upgrade" data-driver-id="${id}" data-current-tag="${_escAttr(installedTag)}" data-latest-tag="${_escAttr(latestTag)}" data-latest-image="${_escAttr(latestImage)}" data-label="${label}">升级</button>`;
  }
  if (item._cat === 'core') {
    // Core cannot stop itself — no stop button
  } else if (isRunning) {
    actions += `<button class="svc-btn svc-btn-stop" data-action="stop" data-driver-id="${id}">停止</button>`;
  } else {
    // Stopped: show start + remove
    const lastImage = s.running_image || s.last_deploy?.image || s.image || '';
    if (lastImage) {
      actions += `<button class="svc-btn svc-btn-start" data-action="start" data-driver-id="${id}" data-image="${_escAttr(lastImage)}">启动</button>`;
    }
    actions += `<button class="svc-btn svc-btn-remove" data-action="remove" data-driver-id="${id}">卸载</button>`;
  }

  if (s.has_env_config) {
    const customCls = s.custom_env_count > 0 ? ' is-custom' : '';
    const customDot = s.custom_env_count > 0 ? '<span class="svc-env-dot"></span>' : '';
    actions += `<button class="svc-btn svc-btn-env${customCls}" data-action="env-config" data-driver-id="${id}" data-label="${label}">连接配置${customDot}</button>`;
  }

  // Log button (always available)
  actions += `<button class="svc-btn svc-btn-log" data-action="log" data-driver-id="${id}">日志</button>`;

  // 孤儿服务没有 catalog 条目，停止时 running_image 也是空的 —— 退回到 manifest 里记录的
  // 镜像，否则用户看到的只有一个「—」，没法知道自己装的到底是哪个版本。
  const versionText = installedTag
    || (item._orphan ? (s.image || '').split(':').pop() : '')
    || '—';
  const customEnvBadge = s.custom_env_count > 0
    ? `<span class="svc-env-badge" title="${_escAttr('已自定义：' + (s.custom_env_summary || `${s.custom_env_count} 项`))}">自定义连接</span>`
    : '';

  return `
    <div class="svc-row" id="card-${id}">
      <div class="svc-row-dot ${statusDot}" id="dot-${id}"></div>
      <div class="svc-row-info">
        <span class="svc-row-name">${label}</span>
        <div class="svc-row-version-line">
          <span class="svc-row-version">${_escHTML(versionText)}</span>
          ${customEnvBadge}
          ${item._orphan ? '<span class="svc-ver-channel" title="该镜像与本机架构不匹配，或已从资源中心下架">架构不匹配</span>' : ''}
          ${hasUpdate ? `<span class="svc-row-update"><span class="svc-row-arrow">→</span><span class="svc-row-new-version">${_escHTML(latestTag)}</span></span>` : ''}
        </div>
      </div>
      <div class="svc-row-actions">${actions}</div>
    </div>
    <div class="deploy-log hidden" id="log-${id}"></div>`;
}

// ══════════════════════════════════════════════════════════════════════════
//  TAB 2: 驱动市场
// ══════════════════════════════════════════════════════════════════════════

function _renderMarketplace() {
  const q = (document.getElementById('marketplace-search')?.value || '').trim().toLowerCase();

  // Merge perception + actucore + driver for marketplace (core is managed in My Services only)
  const allItems = [
    ...(_catalog.perception || []).map(it => ({ ...it, _cat: 'perception' })),
    ...(_catalog.actucore || []).map(it => ({ ...it, _cat: 'actucore' })),
    ...(_catalog.modelhub || []).map(it => ({ ...it, _cat: 'modelhub' })),
    ...(_catalog.driver || []).map(it => ({ ...it, _cat: 'driver' })),
  ];

  // Build provider list for filter chips
  const providers = [...new Set(allItems.map(it => it.provider || it.name || 'Other').filter(Boolean))];

  // Render filter chips
  const filtersEl = document.getElementById('marketplace-filters');
  filtersEl.innerHTML = `
    <button class="mp-chip${_activeFilter === null ? ' active' : ''}" data-filter="">全部</button>
    ${providers.map(p => `<button class="mp-chip${_activeFilter === p ? ' active' : ''}" data-filter="${p}">${p}</button>`).join('')}
  `;
  filtersEl.querySelectorAll('.mp-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      _activeFilter = chip.dataset.filter || null;
      _renderMarketplace();
    });
  });

  // Filter items
  let filtered = allItems;
  if (_activeFilter) {
    filtered = filtered.filter(it => (it.provider || it.name || 'Other') === _activeFilter);
  }
  if (q) {
    filtered = filtered.filter(it => {
      const model = (it.model || '').toLowerCase();
      const provider = (it.provider || '').toLowerCase();
      const name = (it.name || '').toLowerCase();
      // 类别也算：搜 modelhub / perception 能找到那一类，不管镜像起的是什么名字
      return model.includes(q) || provider.includes(q) || name.includes(q) || it._cat === q;
    });
  }

  // Render grid
  const gridEl = document.getElementById('marketplace-grid');
  const hintEl = document.getElementById('marketplace-host-hint');
  if (hintEl) hintEl.innerHTML = _hostHintHTML();
  if (filtered.length === 0) {
    gridEl.innerHTML = `<div class="svc-empty">
      <div class="svc-empty-title">未找到驱动</div>
      <div class="svc-empty-hint">尝试其他搜索词或切换更新通道</div>
    </div>`;
    return;
  }

  gridEl.innerHTML = filtered.map(item => _mpCardHTML(item)).join('');

  // Bind install buttons
  gridEl.querySelectorAll('.mp-install-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      _toggleInstallDropdown(btn);
    });
  });

  // Bind card click → detail
  gridEl.querySelectorAll('.mp-card').forEach(card => {
    card.addEventListener('click', (e) => {
      // Don't open detail if clicking install button or version dropdown
      if (e.target.closest('.mp-install-btn') || e.target.closest('.mp-versions') || e.target.closest('.mp-installed-badge')) return;
      _showDriverDetail(card);
    });
  });

  // Bind version options
  gridEl.querySelectorAll('.mp-version-opt').forEach(opt => {
    opt.addEventListener('click', (e) => {
      e.stopPropagation();
      const driverId = opt.dataset.driverId;
      const image = opt.dataset.fullImage;
      const label = opt.dataset.label;
      const tag = opt.dataset.tag;
      const channel = opt.dataset.channel || '';
      opt.closest('.mp-card').querySelector('.mp-versions').classList.add('hidden');
      showDeployConfirmModal(
        [{ label, currentTag: '—', newTag: tag, channel }],
        () => _executeDeploys([[driverId, { image }]])
      );
    });
  });
}

function _mpCardHTML(item) {
  const cat = item._cat;
  const label = cat === 'driver' ? (item.model || item.image) : (item.name || item.image);
  const provider = item.provider || '';
  const driverId = _driverIdForItem(item, cat);
  const s = _statuses[driverId];
  const isInstalled = s && (s.running || s.last_deploy);
  const tags = _channelTags(item);
  const imageBase = item.full_repo || item.image;
  const desc = item.description || _CAT_DESC[cat] || '';
  const fullName = item.name || label;

  const versionOpts = tags.map(t => {
    const fullImg = t.imageRef || (imageBase + ':' + t.tag);
    const ch = _channelLabel(t.channel);
    return `<div class="mp-version-opt" data-driver-id="${driverId}" data-full-image="${fullImg}" data-tag="${t.tag}" data-label="${label}" data-channel="${t.channel || ''}">
      <span class="mp-version-tag">${t.tag}</span>
      ${ch ? `<span class="svc-ver-channel">${ch}</span>` : ''}
      ${_archBadgeHTML(t)}
      ${t.created ? `<span class="mp-version-date">${t.created.replace(/\s+\d{2}:\d{2}$/, '')}</span>` : ''}
    </div>`;
  }).join('');

  const installBtn = isInstalled
    ? `<span class="mp-action-btn mp-installed-badge">已安装</span>`
    : tags.length > 0
      ? `<button class="mp-action-btn mp-install-btn">安装 ▾</button>`
      : `<span class="mp-action-btn mp-no-version">暂无版本</span>`;

  return `
    <div class="mp-card" data-driver-id="${driverId}" data-name="${_escAttr(fullName)}" data-desc="${_escAttr(desc)}" data-provider="${_escAttr(provider)}">
      <div class="mp-card-header">
        <span class="mp-card-name">${label}</span>
        ${provider ? `<span class="mp-card-provider">${provider}</span>` : ''}
      </div>
      ${desc ? `<div class="mp-card-desc">${_escHTML(desc)}</div>` : ''}
      <div class="mp-card-action">${installBtn}</div>
      <div class="mp-versions hidden">${versionOpts}</div>
      <div class="mp-card-log hidden" id="mp-log-${driverId}"></div>
    </div>`;
}

function _escAttr(s) { return _escHTML(s).replace(/"/g, '&quot;'); }
function _escHTML(s) { return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

function _toggleInstallDropdown(btn) {
  const card = btn.closest('.mp-card');
  const dropdown = card.querySelector('.mp-versions');

  if (window.innerWidth <= 768) {
    // Mobile: use bottom action sheet
    const label = card.querySelector('.mp-card-name')?.textContent || '';
    _showInstallSheet(dropdown.innerHTML, label);
    return;
  }

  // Desktop: position fixed dropdown
  const wasHidden = dropdown.classList.contains('hidden');
  document.querySelectorAll('.mp-versions').forEach(d => d.classList.add('hidden'));
  if (wasHidden) {
    const rect = btn.getBoundingClientRect();
    dropdown.classList.remove('hidden');
    dropdown.style.position = 'fixed';
    dropdown.style.left = '';
    dropdown.style.transform = '';
    const ddHeight = dropdown.offsetHeight;
    const spaceBelow = window.innerHeight - rect.bottom;
    if (spaceBelow < ddHeight + 10) {
      dropdown.style.top = (rect.top - ddHeight - 4) + 'px';
    } else {
      dropdown.style.top = (rect.bottom + 4) + 'px';
    }
    dropdown.style.right = (window.innerWidth - rect.right) + 'px';
  }
}

function _showInstallSheet(optionsHTML, title) {
  document.getElementById('ver-sheet-overlay')?.remove();

  const overlay = document.createElement('div');
  overlay.id = 'ver-sheet-overlay';
  overlay.className = 'ver-sheet-overlay';
  overlay.innerHTML = `
    <div class="ver-sheet">
      <div class="ver-sheet-header">
        <span class="ver-sheet-title">${title || '选择版本'}</span>
        <button class="ver-sheet-close">✕</button>
      </div>
      <div class="ver-sheet-body">${optionsHTML}</div>
    </div>
  `;
  document.body.appendChild(overlay);
  requestAnimationFrame(() => overlay.classList.add('active'));

  const close = () => {
    overlay.classList.remove('active');
    setTimeout(() => overlay.remove(), 200);
  };

  overlay.querySelector('.ver-sheet-close').addEventListener('click', close);
  overlay.addEventListener('click', (e) => { if (e.target === overlay) close(); });

  overlay.querySelectorAll('.mp-version-opt').forEach(opt => {
    opt.addEventListener('click', () => {
      const { driverId, fullImage, tag, label, channel } = opt.dataset;
      close();
      showDeployConfirmModal(
        [{ label, currentTag: '—', newTag: tag, channel: channel || '' }],
        () => _executeDeploys([[driverId, { image: fullImage }]])
      );
    });
  });
}

// Close marketplace dropdowns when clicking outside
document.addEventListener('click', (e) => {
  if (!e.target.closest('.mp-card')) {
    document.querySelectorAll('.mp-versions').forEach(d => d.classList.add('hidden'));
  }
  if (!e.target.closest('.svc-ver-wrap')) {
    document.querySelectorAll('.svc-ver-dropdown').forEach(d => d.classList.add('hidden'));
  }
});

// ── Driver detail (in-modal view) ────────────────────────────────────────

function _showDriverDetail(card) {
  const name = card.dataset.name || '';
  const desc = card.dataset.desc || '';
  const provider = card.dataset.provider || '';
  const driverId = card.dataset.driverId || '';
  const s = _statuses[driverId];
  const isInstalled = s && (s.running || s.last_deploy);

  // Get tags from the card's versions dropdown
  const versions = [...card.querySelectorAll('.mp-version-opt')].map(opt => ({
    tag: opt.dataset.tag,
    fullImage: opt.dataset.fullImage,
    label: opt.dataset.label,
    channel: opt.dataset.channel || '',
  }));

  const pane = document.getElementById('pane-marketplace');
  // Save current content for back navigation
  const savedHTML = pane.innerHTML;

  const versionsHTML = versions.map(v => {
    const ch = _channelLabel(v.channel);
    return `
    <div class="detail-ver-row" data-full-image="${v.fullImage}" data-tag="${v.tag}" data-label="${v.label}" data-driver-id="${driverId}" data-channel="${v.channel}">
      <span class="detail-ver-tag">${v.tag}</span>
      ${ch ? `<span class="svc-ver-channel">${ch}</span>` : ''}
      <button class="svc-btn svc-btn-upgrade">部署此版本</button>
    </div>`;
  }).join('');

  pane.innerHTML = `
    <div class="mp-detail">
      <button class="mp-detail-back">← 返回</button>
      <div class="mp-detail-header">
        <div class="mp-detail-title">${name}</div>
        ${provider ? `<div class="mp-detail-provider">${provider}</div>` : ''}
        ${isInstalled ? '<span class="mp-installed-badge" style="margin-top:8px;display:inline-block">已安装</span>' : ''}
      </div>
      ${desc ? `<div class="mp-detail-desc">${desc}</div>` : '<div class="mp-detail-desc" style="color:var(--text-dim)">暂无描述</div>'}
      <div class="deploy-log hidden" id="mp-log-${driverId}"></div>
      <div class="mp-detail-versions">
        <div class="mp-detail-section-title">可用版本</div>
        ${versionsHTML || '<div style="color:var(--text-dim);font-size:12px">暂无版本</div>'}
      </div>
    </div>
  `;

  // Bind back
  pane.querySelector('.mp-detail-back').addEventListener('click', () => {
    pane.innerHTML = savedHTML;
    _renderMarketplace();
  });

  // Bind deploy buttons
  pane.querySelectorAll('.detail-ver-row .svc-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const row = btn.closest('.detail-ver-row');
      showDeployConfirmModal(
        [{ label: row.dataset.label, currentTag: '—', newTag: row.dataset.tag, channel: row.dataset.channel || '' }],
        () => _executeDeploys([[row.dataset.driverId, { image: row.dataset.fullImage }]])
      );
    });
  });

  // Always fetch and show deploy logs on detail page
  const logEl = document.getElementById(`mp-log-${driverId}`);
  if (logEl) {
    fetch(`/api/drivers/${driverId}/status`).then(r => r.json()).then(json => {
      const logs = (json.data || {}).logs || '';
      if (logs.trim()) {
        const lines = logs.trim().split('\n');
        logEl.innerHTML = `<div class="deploy-log-title">上次部署日志</div><pre class="log-output">${lines.join('\n')}</pre>`;
        logEl.scrollTop = logEl.scrollHeight;
        logEl.classList.remove('hidden');
      }
    }).catch(() => {});
  }
}

// ══════════════════════════════════════════════════════════════════════════
//  SHARED UTILITIES
// ══════════════════════════════════════════════════════════════════════════

// ── Mobile: bottom action sheet for version selection ─────────────────────

function _showVersionSheet(optionsHTML) {
  // Remove existing sheet if any
  document.getElementById('ver-sheet-overlay')?.remove();

  const overlay = document.createElement('div');
  overlay.id = 'ver-sheet-overlay';
  overlay.className = 'ver-sheet-overlay';
  overlay.innerHTML = `
    <div class="ver-sheet">
      <div class="ver-sheet-header">
        <span class="ver-sheet-title">选择版本</span>
        <button class="ver-sheet-close">✕</button>
      </div>
      <div class="ver-sheet-body">${optionsHTML}</div>
    </div>
  `;
  document.body.appendChild(overlay);

  // Animate in
  requestAnimationFrame(() => overlay.classList.add('active'));

  const close = () => {
    overlay.classList.remove('active');
    setTimeout(() => overlay.remove(), 200);
  };

  overlay.querySelector('.ver-sheet-close').addEventListener('click', close);
  overlay.addEventListener('click', (e) => { if (e.target === overlay) close(); });

  // Bind version option clicks
  overlay.querySelectorAll('.svc-ver-opt').forEach(opt => {
    opt.addEventListener('click', () => {
      if (opt.classList.contains('current')) return;
      const { driverId, fullImage, tag, label, channel } = opt.dataset;
      close();
      showDeployConfirmModal(
        [{ label, currentTag: '—', newTag: tag, channel: channel || '' }],
        () => _executeDeploys([[driverId, { image: fullImage }]])
      );
    });
  });
}

function _driverIdForItem(item, category) {
  // Orphan items (rebuilt from _statuses, not from the catalog) carry their id directly
  if (item._id) return item._id;
  if (category === 'driver') return `${item.provider}-${item.model}`;
  return item.image;
}

function _channelLabel(channel) {
  if (channel === 'ga') return 'Stable';
  if (channel === 'release') return 'Release';
  if (channel === 'preview') return 'Preview';
  return '';
}

// ── 架构展示 ──────────────────────────────────────────────────────────────

const _ACC_LABEL = {
  'jetson-jp4': 'JetPack 4',
  'jetson-jp5': 'JetPack 5',
  'jetson-jp6': 'JetPack 6',
  'jetson-jp7': 'JetPack 7',
  'jetson-jp7.1': 'JetPack 7.1',
  'jetson-jp7.2': 'JetPack 7.2',
  'driveos-7':  'DRIVE OS 7',
  'agnostic':   '通用',
  'none':       '无 NVIDIA 加速器',
};

function _accLabel(v) {
  return _ACC_LABEL[v] || v || '未知';
}

/**
 * 单个版本的架构徽标。只在版本确实绑定了某种加速器时显示 —— agnostic / 未知不显示，
 * 免得给每个 driver 都挂一个没信息量的「通用」。
 */
function _archBadgeHTML(t) {
  const acc = t.acc_arch;
  if (!acc || acc === 'agnostic') return '';
  return `<span class="mp-version-arch">${_accLabel(acc)}</span>`;
}

/**
 * 本机架构提示条。
 *
 * 存在的理由：市场里的列表是按本机架构过滤过的，跟官网 motus.phanthy.com 看到的**不一样**。
 * 用户如果不知道这件事，只会以为某个组件消失了。所以把本机架构和被隐藏的数量都摊开讲清楚。
 */
function _hostHintHTML() {
  if (!_facets) return '';

  const arch = `${_accLabel(_facets.acc_arch)} · ${_facets.cpu_arch || '未知'}`;

  if (!_filter.applied) {
    // 老 resource-center 忽略了架构参数 —— 不能谎称已过滤，但要提醒用户自己看清版本后缀
    return `<div class="mp-host-hint mp-host-hint-warn">
      <span class="mp-host-hint-label">本机架构</span>
      <span class="mp-host-hint-arch">${arch}</span>
      <span class="mp-host-hint-note">资源中心版本较旧，未按架构过滤 —— 安装前请自行核对版本后缀</span>
    </div>`;
  }

  const hidden = _filter.hidden_tags > 0
    ? `已为你隐藏 ${_filter.hidden_tags} 个跑不了的版本${_filter.hidden_images > 0 ? `（含 ${_filter.hidden_images} 个组件）` : ''}，因此这里比官网少`
    : '当前所有版本都能在本机运行';

  return `<div class="mp-host-hint">
    <span class="mp-host-hint-label">本机架构</span>
    <span class="mp-host-hint-arch">${arch}</span>
    <span class="mp-host-hint-note">${hidden}</span>
  </div>`;
}

function _updateStatusDots() {
  for (const [id, s] of Object.entries(_statuses)) {
    const dot = document.getElementById(`dot-${id}`);
    if (dot) {
      const isRunning = s.running || s.category === 'core';
      dot.className = 'svc-row-dot ' + (isRunning ? 'running' : s.status === 'error' ? 'error' : 'stopped');
    }
  }
}

function _syncFooter() {
  const footer = document.getElementById('deploy-modal-footer');
  const hint   = document.getElementById('deploy-footer-hint');
  const count  = Object.keys(_pending).length;
  if (count > 0) {
    footer.style.display = '';
    hint.textContent = `已选 ${count} 个驱动`;
  } else {
    footer.style.display = 'none';
  }
}

// ── Deploy confirm modal (shared) ─────────────────────────────────────────

/**
 * Show the unified deploy-confirm modal.
 * @param {Array<{label: string, currentTag: string, newTag: string}>} items
 * @param {Function} onConfirm - called when user clicks confirm
 */
export function showDeployConfirmModal(items, onConfirm) {
  const overlay = document.getElementById('deploy-confirm-overlay');
  const body    = document.getElementById('deploy-confirm-body');

  body.innerHTML = items.map(it => {
    const ch = it.channel ? _channelLabel(it.channel) : '';
    return `
    <div class="deploy-confirm-item">
      <div class="deploy-confirm-item-name">${_escHTML(it.label)}</div>
      <div class="deploy-confirm-item-versions">
        <span class="deploy-confirm-tag current">${_escHTML(it.currentTag || '—')}</span>
        <span class="deploy-confirm-arrow">→</span>
        <span class="deploy-confirm-tag latest">${_escHTML(it.newTag)}</span>
        ${ch ? `<span class="svc-ver-channel">${ch}</span>` : ''}
      </div>
    </div>`;
  }).join('');

  overlay.classList.remove('hidden');

  const btnOk     = document.getElementById('deploy-confirm-ok');
  const btnCancel = document.getElementById('deploy-confirm-cancel');

  const cleanup = () => {
    btnOk.removeEventListener('click', doConfirm);
    btnCancel.removeEventListener('click', doCancel);
  };
  const doConfirm = () => { overlay.classList.add('hidden'); cleanup(); onConfirm(); };
  const doCancel  = () => { overlay.classList.add('hidden'); cleanup(); };

  btnOk.addEventListener('click', doConfirm);
  btnCancel.addEventListener('click', doCancel);
}

// ── Upgrade confirm ───────────────────────────────────────────────────────

function _showUpgradeConfirm({ driverId, currentTag, latestTag, latestImage, label }) {
  showDeployConfirmModal(
    [{ label, currentTag, newTag: latestTag }],
    () => _executeDeploys([[driverId, { image: latestImage }]])
  );
}

// ── Stop / Start / Remove ─────────────────────────────────────────────────

async function _stopDriver(driverId, btn) {
  btn.disabled    = true;
  btn.textContent = '停止中…';
  try {
    await fetch(`/api/drivers/${driverId}/stop`, { method: 'POST' });
  } catch (e) {
    console.error('[deploy] stop', e);
  }
  setTimeout(async () => { await _loadStatuses(); _render(); }, 1500);
}

async function _startDriver(driverId, image, btn) {
  if (!image) return;
  btn.disabled    = true;
  btn.textContent = '启动中…';
  // Starting a stopped service is a deployment of the image it last ran, so it
  // goes through the same window as every other deployment. It used to be the
  // one path on the old /deploy endpoint, reporting into a single inline log
  // line with no preflight checks and no pull progress.
  _showDeployLogAny(driverId, '启动中…（查看进度窗口）');
  const name = (_statuses[driverId] || {}).name || driverId;
  const { ok } = await startDeploy({ driverId, driverName: name, image });
  if (!ok) {
    btn.disabled = false;
    btn.textContent = '启动';
    return;
  }
  _startLogPolling(driverId);
}

async function _removeDriver(driverId, btn) {
  if (!confirm('确定卸载此服务？将移除容器并释放空间。')) return;
  btn.disabled = true;
  btn.textContent = '卸载中…';
  try {
    await fetch(`/api/drivers/${driverId}/remove`, { method: 'POST' });
  } catch (e) {
    console.error('[deploy] remove', e);
  }
  setTimeout(async () => { await _loadStatuses(); _render(); }, 1500);
}

// ── Confirm all pending deploys ───────────────────────────────────────────

async function _confirmAll() {
  const entries = Object.entries(_pending);
  if (!entries.length) return;

  const items = entries.map(([id, { image }]) => {
    const s = _statuses[id] || {};
    const currentTag = s.running_image?.includes(':') ? s.running_image.split(':').pop() : '—';
    const newTag = image.split(':').pop();
    return { label: s.name || id, currentTag, newTag };
  });

  showDeployConfirmModal(items, () => _executeDeploys(entries));
}

async function _executeDeploys(entries) {
  const confirmBtn = document.getElementById('deploy-modal-confirm');
  if (confirmBtn) confirmBtn.disabled = true;

  for (const [driverId, { image }] of entries) {
    const isCoreDriver = (_catalog.core || []).some(item => _driverIdForItem(item, 'core') === driverId);
    const name = (_statuses[driverId] || {}).name || driverId;

    // core and drivers differ only in which endpoint startDeploy posts to —
    // both render through the same window. The inline row log stays as a
    // pointer to it, not as a second, differently-worded account of the deploy.
    _showDeployLogAny(driverId, '部署中…（查看进度窗口）');
    const { ok, ui } = await startDeploy({
      driverId,
      driverName: name,
      image,
      kind: isCoreDriver ? 'core' : 'driver',
    });
    // 部署完（或窗口被关掉）再回来刷新这一行。否则版本号和「升级」按钮仍是打开面板
    // 那一刻的快照，用户会对着一个已经升级好的服务再点一次「升级」。
    if (ok) ui.settled.then(async () => {
      _getLogEl(driverId)?.classList.add('hidden');
      await _loadStatuses();
      _render();
    });
  }

  _pending = {};
  _syncFooter();
  if (confirmBtn) confirmBtn.disabled = false;
}

// ── Deploy log (inline) ───────────────────────────────────────────────────

function _ensureLogElement(driverId) {
  if (document.getElementById(`log-${driverId}`)) return;
  // Create a temporary card + log area for new installs
  const container = document.getElementById('pane-my-services');
  if (!container) return;
  const html = `
    <div class="svc-row" id="card-${driverId}">
      <div class="svc-row-dot deploying" id="dot-${driverId}"></div>
      <div class="svc-row-info">
        <span class="svc-row-name">${driverId}</span>
        <div class="svc-row-version-line"><span class="svc-row-version">部署中…</span></div>
      </div>
    </div>
    <div class="deploy-log" id="log-${driverId}"></div>`;
  container.insertAdjacentHTML('afterbegin', html);
}

async function _toggleLog(driverId) {
  const el = document.getElementById(`log-${driverId}`);
  if (!el) return;

  if (!el.classList.contains('hidden')) {
    el.classList.add('hidden');
    return;
  }

  el.innerHTML = `<div class="deploy-log-line" style="color:var(--text-dim)">加载中…</div>`;
  el.classList.remove('hidden');

  try {
    const res = await fetch(`/api/drivers/${driverId}/status`);
    const json = await res.json();
    const data = json.data || {};
    const logs = data.logs || '';

    if (logs.trim()) {
      const lines = logs.trim().split('\n').slice(-20);
      el.innerHTML = `<pre class="log-output">${lines.join('\n')}</pre>`;
    } else {
      el.innerHTML = `<div class="deploy-log-line" style="color:var(--text-dim)">暂无日志</div>`;
    }
  } catch {
    el.innerHTML = `<div class="deploy-log-line error">获取日志失败</div>`;
  }
}

// _showDeployLog / _appendLog (my-services rows only) are gone: every deploy
// now reports in the progress window, and the row log is written through the
// `*Any` variants below, which also find a marketplace card's log element.
function _getLogEl(driverId) {
  return document.getElementById(`mp-log-${driverId}`) || document.getElementById(`log-${driverId}`);
}

function _isCardLog(el) {
  return el && el.classList.contains('mp-card-log');
}

function _showDeployLogAny(driverId, msg) {
  const el = _getLogEl(driverId);
  if (!el) return;
  el.textContent = msg;
  el.classList.remove('hidden');
}

function _appendLogAny(driverId, msg, type = '') {
  const el = _getLogEl(driverId);
  if (!el) return;
  if (_isCardLog(el)) {
    // Single-line overwrite on card
    el.textContent = msg;
    if (type === 'error') { el.style.color = 'var(--red)'; }
    else if (type === 'success') { el.style.color = 'var(--green)'; }
    else { el.style.color = ''; }
    el.classList.remove('hidden');
  } else {
    // Multi-line append on detail/my-services
    const line = document.createElement('div');
    line.className = 'deploy-log-line' + (type ? ` ${type}` : '');
    line.textContent = msg;
    el.appendChild(line);
    el.scrollTop = el.scrollHeight;
  }
}

function _startLogPolling(driverId) {
  if (_logPolls[driverId]) clearInterval(_logPolls[driverId]);

  let attempts = 0;
  _logPolls[driverId] = setInterval(async () => {
    attempts++;
    try {
      const res  = await fetch(`/api/drivers/${driverId}/status`);
      const json = await res.json();
      const data = json.data || {};
      const status = data.status || '';
      const logs   = data.logs   || '';

      const el = _getLogEl(driverId);
      if (el && logs) {
        if (_isCardLog(el)) {
          // Single-line: show last meaningful line
          const lastLine = logs.trim().split('\n').filter(Boolean).pop() || '';
          el.textContent = lastLine;
          el.style.color = '';
        } else {
          // Multi-line: show full log
          const lines = logs.trim().split('\n').slice(-30);
          el.querySelectorAll('.log-output').forEach(e => e.remove());
          const pre = document.createElement('pre');
          pre.className = 'log-output';
          pre.textContent = lines.join('\n');
          el.appendChild(pre);
          el.scrollTop = el.scrollHeight;
        }
      }

      if (status === 'running') {
        _stopLogPolling(driverId);
        _appendLogAny(driverId, '✓ 运行中', 'success');
        setTimeout(() => {
          const logEl = _getLogEl(driverId);
          if (logEl) logEl.classList.add('hidden');
        }, 5000);
        await _loadStatuses();
        _render();
      } else if (status === 'error' || attempts > 30) {
        _stopLogPolling(driverId);
        _appendLogAny(driverId, `✗ ${status === 'error' ? (data.error || '启动失败') : '部署超时'}`, 'error');
      }
    } catch {
      // ignore
    }
  }, 2000);
}

function _stopLogPolling(driverId) {
  if (_logPolls[driverId]) {
    clearInterval(_logPolls[driverId]);
    delete _logPolls[driverId];
  }
}

// ══════════════════════════════════════════════════════════════════════════
//  DRIVER ENV / CONNECTION CONFIG MODAL
// ══════════════════════════════════════════════════════════════════════════

// Each opening owns its requests, including when the same driver is reopened.
let _envState = null;

function _initDriverEnvModal() {
  const overlay = document.getElementById('driver-env-overlay');
  if (!overlay) return;
  document.getElementById('driver-env-close')?.addEventListener('click', _closeDriverEnvModal);
  document.getElementById('driver-env-cancel')?.addEventListener('click', _closeDriverEnvModal);
  overlay.addEventListener('click', (e) => { if (e.target === overlay) _closeDriverEnvModal(); });
  document.getElementById('driver-env-reset-all')?.addEventListener('click', _resetAllDriverEnv);
  document.getElementById('driver-env-save')?.addEventListener('click', _saveDriverEnv);
}

function _closeDriverEnvModal() {
  document.getElementById('driver-env-overlay')?.classList.add('hidden');
  document.getElementById('driver-env-body').innerHTML = '';
  if (_envState) _envState.drafts = {};
  _envState = null;
  _setEnvFeedback('', '');
}

function _setEnvFeedback(msg, kind = '') {
  const el = document.getElementById('driver-env-feedback');
  if (!el) return;
  if (!msg) {
    el.textContent = '';
    el.className = 'driver-env-feedback hidden';
    return;
  }
  el.textContent = msg;
  el.className = `driver-env-feedback${kind ? ' ' + kind : ''}`;
}

async function _openDriverEnvModal(driverId, label) {
  const overlay = document.getElementById('driver-env-overlay');
  const titleEl = document.getElementById('driver-env-title');
  const bodyEl  = document.getElementById('driver-env-body');
  if (!overlay || !bodyEl) return;

  const state = {
    driverId,
    running: false,
    saving: false,
    fields: [],
    drafts: Object.create(null),  // For secrets, '' means keep and null means explicitly reset.
    candidates: Object.create(null),
    detecting: Object.create(null),
  };
  _envState = state;

  if (titleEl) titleEl.textContent = `${label || driverId} · 连接配置`;
  bodyEl.innerHTML = '<div class="env-loading">加载配置中…</div>';
  _updateEnvModalFooter();
  _setEnvFeedback('', '');
  overlay.classList.remove('hidden');

  try {
    const res = await fetch(`/api/drivers/${encodeURIComponent(driverId)}/env`);
    const json = await res.json();
    if (state !== _envState) return;
    if (!res.ok || json.code !== 200) {
      throw new Error(json.detail || json.message || `HTTP ${res.status}`);
    }
    const data = json.data || {};
    state.running = !!data.running;
    state.fields = data.fields || [];
    for (const f of state.fields) {
      state.drafts[f.env_var] = f.kind === 'secret' ? '' : (f.override ?? '');
    }
    _renderDriverEnvBody();
    // Auto-detect reachable endpoints for URL fields on open
    const urlFields = state.fields.filter(f => f.kind === 'url');
    for (const f of urlFields) {
      _detectDriverEnvField(f.env_var);
    }
  } catch (err) {
    if (state !== _envState) return;
    bodyEl.innerHTML = `<div class="env-empty-err">无法读取配置：${_escHTML(String(err.message || err))}</div>`;
  }
}

function _isFieldCustomized(field) {
  const raw = _envState.drafts[field.env_var];
  if (field.kind === 'secret') return raw === '' ? !!field.is_custom : raw !== null;
  const draft = field.kind === 'text' ? raw : raw.trim();
  return !!draft && draft !== (field.default || '');
}

function _updateEnvModalFooter() {
  const { running, saving, fields } = _envState;
  document.getElementById('driver-env-body').inert = saving;
  const saveBtn = document.getElementById('driver-env-save');
  const resetAllBtn = document.getElementById('driver-env-reset-all');
  if (saveBtn) {
    saveBtn.textContent = saving ? (running ? '保存并重启中…' : '保存中…') : (running ? '保存并应用' : '保存配置');
    saveBtn.disabled = saving || !fields.length;
  }
  if (resetAllBtn) {
    resetAllBtn.disabled = saving || !fields.some(_isFieldCustomized);
  }
}

function _formatCandidateDetail(detail) {
  if (!detail) return '';
  if (typeof detail === 'string') return detail;
  if (typeof detail === 'object') {
    return [
      detail.sn || detail.serial || detail.accid,
      detail.model || detail.robot_type || detail.configuration,
      detail.simulation ? '仿真' : '',
    ].filter(Boolean).join(' · ');
  }
  return '';
}

function _renderCandidateListHTML(field) {
  const envVar = field.env_var;
  const detecting = !!_envState.detecting[envVar];
  const cands = _envState.candidates[envVar] || [];
  const draft = (_envState.drafts[envVar] ?? '').trim();
  const effective = draft || field.default || '';

  if (detecting && cands.length === 0) {
    return '<div class="env-cand-loading">正在检测可用地址…</div>';
  }
  if (cands.length === 0) {
    return '<div class="env-cand-empty">点击「检测地址」扫描本机与局域网可用端点</div>';
  }
  return cands.map(c => {
    const selected = effective === c.url;
    const statusCls = c.reachable ? 'online' : 'offline';
    const detailText = _formatCandidateDetail(c.detail);
    const latency = c.reachable && c.latency_ms != null ? `${c.latency_ms} ms` : (c.reachable ? '在线' : '未检测到');
    return `
      <button type="button" class="env-cand-card${selected ? ' selected' : ''}${c.reachable ? ' reachable' : ''}"
              data-env-var="${_escAttr(envVar)}"
              data-url="${_escAttr(c.url)}"
              data-is-default="${c.is_default ? '1' : '0'}">
        <span class="env-cand-dot ${statusCls}"></span>
        <div class="env-cand-main">
          <div class="env-cand-top">
            <span class="env-cand-url">${_escHTML(c.url)}</span>
            <span class="env-cand-tag${c.is_default ? ' default' : ''}">${_escHTML(c.label || c.source || '')}</span>
            ${c.verified ? '<span class="env-cand-verified">已验证</span>' : ''}
          </div>
          ${detailText ? `<div class="env-cand-detail">${_escHTML(detailText)}</div>` : ''}
        </div>
        <span class="env-cand-latency ${statusCls}">${_escHTML(latency)}</span>
      </button>`;
  }).join('');
}

function _renderDriverEnvBody() {
  const bodyEl = document.getElementById('driver-env-body');
  if (!bodyEl) return;

  if (!_envState.fields.length) {
    bodyEl.innerHTML = '<div class="env-empty-err">该驱动未声明可配置的连接环境变量。</div>';
    _updateEnvModalFooter();
    return;
  }

  bodyEl.innerHTML = _envState.fields.map(f => {
    const isCustom = _isFieldCustomized(f);
    const isSecret = f.kind === 'secret';
    const canDetect = f.kind === 'url' || f.kind === 'host';
    const draftVal = isSecret ? '' : _envState.drafts[f.env_var];
    const placeholder = isSecret
      ? (f.override_set && _envState.drafts[f.env_var] !== null ? '已设置自定义密钥（留空保持不变）' : '留空使用默认')
      : (f.default || '未设置默认值');
    const detecting = !!_envState.detecting[f.env_var];

    return `
      <div class="env-field" data-env-field="${_escAttr(f.env_var)}">
        <div class="env-field-header">
          <div class="env-field-title-wrap">
            <span class="env-field-label">${_escHTML(f.label || f.env_var)}</span>
            <code class="env-field-var">${_escHTML(f.env_var)}</code>
          </div>
          <span class="env-field-pill ${isCustom ? 'custom' : 'default'}" id="env-pill-${_escAttr(f.env_var)}">${isCustom ? '已自定义' : '官方默认'}</span>
        </div>
        ${canDetect ? `
          <div class="env-detect-section">
            <div class="env-detect-bar">
              <span class="env-detect-title">可选地址（点击直接选用）</span>
              <button type="button" class="svc-btn env-detect-btn" data-action="detect-env" data-env-var="${_escAttr(f.env_var)}" ${detecting ? 'disabled' : ''}>${detecting ? '检测中…' : '重新检测'}</button>
            </div>
            <div class="env-cand-list" id="env-cands-${_escAttr(f.env_var)}">${_renderCandidateListHTML(f)}</div>
          </div>
        ` : ''}
        <div class="env-input-row">
          <input type="${isSecret ? 'password' : 'text'}"
                 class="env-input"
                 data-env-input="${_escAttr(f.env_var)}"
                 value="${_escAttr(draftVal)}"
                 placeholder="${_escAttr(placeholder)}"
                 autocomplete="off"
                 spellcheck="false">
          ${canDetect ? `<button type="button" class="svc-btn" data-action="probe-input" data-env-var="${_escAttr(f.env_var)}" ${detecting ? 'disabled' : ''}>检测</button>` : ''}
          <button type="button" class="svc-btn" data-action="reset-field" data-env-var="${_escAttr(f.env_var)}" ${isCustom ? '' : 'disabled'}>恢复默认</button>
        </div>
        ${!isSecret && f.default ? `<div class="env-default-hint">官方默认：<code>${_escHTML(f.default)}</code></div>` : ''}
      </div>`;
  }).join('');

  // Bind input changes
  bodyEl.querySelectorAll('.env-input').forEach(input => {
    input.addEventListener('input', () => {
      const envVar = input.dataset.envInput;
      const field = _envState.fields.find(f => f.env_var === envVar);
      if (!field) return;
      _envState.drafts[envVar] = input.value;
      _refreshFieldVisualState(field);
    });
  });

  // Bind candidate card clicks
  bodyEl.querySelectorAll('.env-cand-list').forEach(list => {
    list.addEventListener('click', e => {
      const card = e.target.closest('.env-cand-card');
      if (!card) return;
      const envVar = card.dataset.envVar;
      const url = card.dataset.url || '';
      const isDefault = card.dataset.isDefault === '1';
      const field = _envState.fields.find(f => f.env_var === envVar);
      if (!field) return;
      _envState.drafts[envVar] = isDefault ? '' : url;
      const input = bodyEl.querySelector(`.env-input[data-env-input="${CSS.escape(envVar)}"]`);
      if (input) input.value = _envState.drafts[envVar];
      _refreshFieldVisualState(field);
    });
  });

  // Bind detect buttons
  bodyEl.querySelectorAll('[data-action="detect-env"]').forEach(btn => {
    btn.addEventListener('click', () => _detectDriverEnvField(btn.dataset.envVar));
  });
  bodyEl.querySelectorAll('[data-action="probe-input"]').forEach(btn => {
    btn.addEventListener('click', () => {
      const envVar = btn.dataset.envVar;
      const val = (_envState.drafts[envVar] || '').trim();
      _detectDriverEnvField(envVar, val ? [val] : []);
    });
  });
  bodyEl.querySelectorAll('[data-action="reset-field"]').forEach(btn => {
    btn.addEventListener('click', () => {
      const envVar = btn.dataset.envVar;
      const field = _envState.fields.find(f => f.env_var === envVar);
      if (!field) return;
      _envState.drafts[envVar] = field.kind === 'secret' ? null : '';
      const input = bodyEl.querySelector(`.env-input[data-env-input="${CSS.escape(envVar)}"]`);
      if (input) input.value = '';
      if (input && field.kind === 'secret') input.placeholder = '留空使用默认';
      _refreshFieldVisualState(field);
    });
  });

  _updateEnvModalFooter();
}

function _refreshFieldVisualState(field) {
  const envVar = field.env_var;
  const isCustom = _isFieldCustomized(field);
  const pill = document.getElementById(`env-pill-${envVar}`);
  if (pill) {
    pill.textContent = isCustom ? '已自定义' : '官方默认';
    pill.className = `env-field-pill ${isCustom ? 'custom' : 'default'}`;
  }
  const resetBtn = document.querySelector(`[data-action="reset-field"][data-env-var="${CSS.escape(envVar)}"]`);
  if (resetBtn) resetBtn.disabled = !isCustom;

  const candsEl = document.getElementById(`env-cands-${envVar}`);
  if (candsEl) {
    const draft = (_envState.drafts[envVar] ?? '').trim();
    const effective = draft || field.default || '';
    candsEl.querySelectorAll('.env-cand-card').forEach(card => {
      card.classList.toggle('selected', card.dataset.url === effective);
    });
  }
  _updateEnvModalFooter();
}

async function _detectDriverEnvField(envVar, extraUrls = []) {
  const state = _envState;
  if (!state || state.saving || state.detecting[envVar]) return;
  const field = state.fields.find(f => f.env_var === envVar);
  // Update only the list so detection doesn't replace the input being edited.
  function showResults(detecting) {
    state.detecting[envVar] = detecting;
    const list = document.getElementById(`env-cands-${envVar}`);
    list.innerHTML = _renderCandidateListHTML(field);
    document.querySelectorAll(`[data-env-var="${CSS.escape(envVar)}"][data-action]`).forEach(btn => {
      if (btn.dataset.action === 'reset-field') return;
      btn.disabled = detecting;
      if (btn.dataset.action === 'detect-env') btn.textContent = detecting ? '检测中…' : '重新检测';
    });
  }
  showResults(true);
  try {
    const res = await fetch(`/api/drivers/${encodeURIComponent(state.driverId)}/env/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ env_var: envVar, extra_urls: extraUrls }),
    });
    const json = await res.json();
    if (!res.ok || json.code !== 200) {
      throw new Error(json.detail || json.message || `HTTP ${res.status}`);
    }
    state.candidates[envVar] = json.data?.candidates || [];
  } catch (err) {
    if (state === _envState && !state.saving) _setEnvFeedback(`地址检测失败：${err.message || err}`, 'error');
  } finally {
    if (state === _envState) showResults(false);
  }
}

function _resetAllDriverEnv() {
  for (const f of _envState.fields) {
    _envState.drafts[f.env_var] = f.kind === 'secret' ? null : '';
  }
  _renderDriverEnvBody();
}

async function _saveDriverEnv() {
  const state = _envState;
  if (!state?.fields.length || state.saving) return;
  const values = Object.create(null);
  for (const f of state.fields) {
    const draft = state.drafts[f.env_var];
    if (f.kind === 'secret') {
      if (draft !== '' && (draft !== null || f.override_set)) values[f.env_var] = draft;
    } else {
      if (draft === (f.override ?? '')) continue;
      const raw = f.kind === 'text' ? draft : draft.trim();
      const value = !raw || raw === f.default ? null : raw;
      if (value !== f.override) values[f.env_var] = value;
    }
  }
  if (Object.keys(values).length === 0) {
    _closeDriverEnvModal();
    return;
  }

  state.saving = true;
  _updateEnvModalFooter();
  _setEnvFeedback('', '');

  try {
    const res = await fetch(`/api/drivers/${encodeURIComponent(state.driverId)}/env`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ values, apply: state.running }),
    });
    const json = await res.json();
    if (state !== _envState) return;
    if (!res.ok || json.code !== 200) {
      throw new Error(json.detail || json.message || `HTTP ${res.status}`);
    }
    const data = json.data || {};
    _setEnvFeedback(data.restarted ? '配置已保存并重启生效' : '配置已保存（下次启动时生效）', 'success');
    setTimeout(() => { if (state === _envState) _closeDriverEnvModal(); }, 700);
  } catch (err) {
    if (state !== _envState) return;
    state.saving = false;
    _updateEnvModalFooter();
    _setEnvFeedback(`配置操作未完成：${err.message || err}`, 'error');
  } finally {
    // A failed recreation can still have saved the settings.
    await _loadStatuses();
  }
}
