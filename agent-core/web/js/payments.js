/**
 * payments.js — Unified global Payment Management modal (Settings → 支付管理).
 *
 * Three tabs in one entry:
 *   1. 支付通道 (Providers CRUD, dynamic per-platform fields, write-only secrets, health test)
 *   2. 商品与定价 (Unified Core pricebook, catalog sync, policy guardrails, OMS SKU mapping)
 *   3. 订单与售后退款 (Live orders via /ws/motus, SVG QR preview, Mock simulator, manual refund, circuit breaker)
 */

import { qrSvg } from './qrcode.js';
import { onMotusEvent } from './motus-stream.js';

let _overlay = null;
let _activeTab = 'providers';
let _schemas = {};
let _mockAllowed = false;
let _providers = [];
let _pricingData = null;
let _ordersData = { orders: [], paused_breakers: [] };
let _orderFilter = '';
let _editingProvider = null;

export function escapeHtml(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

export function formatYuan(fen) {
  if (fen == null || fen === '' || Number.isNaN(Number(fen))) return '未定价';
  return `¥${(Number(fen) / 100).toFixed(2)}`;
}

export function formatTimestamp(ts) {
  if (!ts) return '-';
  try {
    return new Date(ts * 1000).toLocaleString('zh-CN', { hour12: false });
  } catch { return '-'; }
}

export function statusBadgeClass(status) {
  if (['FULFILLED', 'PAID_QUEUED'].includes(status)) return 'ok';
  if (['AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM', 'DISPATCHING', 'FULFILLING'].includes(status)) return 'warn';
  if (['REFUND_MANUAL', 'MANUAL_REVIEW', 'LATE_PAID'].includes(status)) return 'err';
  return 'muted';
}

export function canManualRefundOrder(order) {
  return Number(order?.paid_fen || 0) > Number(order?.refunded_fen || 0);
}

export function isOrderReconcilable(status) {
  return ['NEEDS_RECONCILIATION', 'DISPATCHING', 'CLOSING', 'FULFILLING', 'REFUNDING', 'PARTIAL_REFUNDING'].includes(status);
}

export function isOrderQrVisible(status) {
  return ['AWAITING_PAYMENT', 'PENDING_CHANGE_CONFIRM'].includes(status);
}

const _esc = escapeHtml;
const _yuan = formatYuan;
const _fmtTime = formatTimestamp;
const _statusBadgeClass = statusBadgeClass;

async function _apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = data.detail;
    const msg = typeof detail === 'string'
      ? detail
      : (detail?.message || data.message || `HTTP ${resp.status}`);
    const err = new Error(msg);
    err.status = resp.status;
    err.detail = detail;
    throw err;
  }
  return data;
}

export function initPayments() {
  _overlay = document.getElementById('payment-overlay');
  if (!_overlay) return;

  const openBtn = document.getElementById('btn-payments');
  const closeBtn = document.getElementById('payment-close');
  openBtn?.addEventListener('click', () => _open('providers'));
  closeBtn?.addEventListener('click', _close);
  _overlay.addEventListener('click', (e) => { if (e.target === _overlay) _close(); });

  _overlay.querySelectorAll('.payment-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => _switchTab(btn.dataset.tab));
  });

  // Live updates over /ws/motus
  onMotusEvent(null, (ev) => {
    if (!_overlay || _overlay.classList.contains('hidden')) return;
    if (ev?.type === 'order_updated' || ev?.type === 'payment_alert') {
      if (_activeTab === 'orders') _loadOrders();
    }
  });
}

function _open(tab = 'providers') {
  _overlay.classList.remove('hidden');
  _switchTab(tab);
}

function _close() {
  _editingProvider = null;
  _overlay.classList.add('hidden');
}

function _switchTab(tab) {
  _activeTab = tab;
  _overlay.querySelectorAll('.payment-tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === tab);
  });
  _overlay.querySelectorAll('.payment-tab-panel').forEach(p => {
    p.classList.toggle('hidden', p.dataset.panel !== tab);
  });
  if (tab === 'providers') _loadProviders();
  else if (tab === 'pricing') _loadPricing();
  else if (tab === 'orders') _loadOrders();
}

// ── Tab 1: Payment Providers ─────────────────────────────────────────────────

async function _loadProviders() {
  const host = document.getElementById('payment-providers-panel');
  if (!host) return;
  host.innerHTML = '<div class="channel-empty">加载支付通道中…</div>';
  try {
    const [schemaRes, listRes] = await Promise.all([
      _apiJson('/api/payment/providers/schemas'),
      _apiJson('/api/payment/providers'),
    ]);
    _schemas = schemaRes.schemas || {};
    _mockAllowed = !!schemaRes.mock_allowed;
    _providers = listRes.providers || [];
    _renderProviders(host);
  } catch (e) {
    host.innerHTML = `<div class="channel-empty">加载失败：${_esc(e.message)}</div>`;
  }
}

function _renderProviders(host) {
  const toolbar = `
    <div class="payment-toolbar">
      <button class="btn-primary btn-sm" id="pay-add-provider-btn">+ 添加支付通道</button>
      <span class="payment-hint">私钥与密钥仅存隔离 0600 文件，只写不回显；修改配置需已启用 ACCESS_TOKEN。</span>
    </div>
    <div id="pay-provider-form-slot"></div>
  `;

  if (!_providers.length) {
    host.innerHTML = toolbar + `
      <div class="channel-empty">
        <p>暂未配置支付通道</p>
        <p style="font-size:12px;color:var(--text-dim);margin-top:4px">
          添加通道后，在画布拖入 <code>payment_cashier</code> 卡片并点击卡片右上角 ⚙ 绑定通道即可收款
        </p>
      </div>`;
  } else {
    const cards = _providers.map(p => {
      const schemaLabel = _schemas[p.provider_type]?.label || p.provider_type;
      const healthBadge = p.last_health_ok === true
        ? `<span class="pay-badge ok" title="${_esc(p.last_health_message)}">已连通</span>`
        : p.last_health_ok === false
          ? `<span class="pay-badge err" title="${_esc(p.last_health_message)}">探活失败</span>`
          : '<span class="pay-badge muted">未测试</span>';
      const limits = p.risk_limits || {};
      return `
        <div class="payment-provider-card" data-provider-id="${_esc(p.id)}">
          <div class="payment-provider-head">
            <div class="payment-provider-title">
              <strong>${_esc(p.display_name)}</strong>
              <code class="pay-id">${_esc(p.id)}</code>
              ${p.is_default ? '<span class="pay-badge primary">默认</span>' : ''}
              ${p.is_mock ? '<span class="pay-badge warn">MOCK 联调</span>' : ''}
              <span class="pay-badge ${p.enabled ? 'ok' : 'muted'}">${p.enabled ? '已启用' : '已停用'}</span>
              ${healthBadge}
            </div>
            <div class="payment-provider-meta">
              <span>类型：${_esc(schemaLabel)}</span>
              <span>大屏展示商户名：${_esc(p.merchant_display_name)}</span>
              <span>自动退款上限：单笔 ${_yuan(limits.max_single_auto_refund_fen ?? 20000)} / 窗口 ${limits.max_window_auto_refunds ?? 5} 笔 / 单日 ${_yuan(limits.max_daily_auto_refund_fen ?? 100000)}</span>
            </div>
          </div>
          ${p.last_health_message ? `<div class="payment-health-note ${p.last_health_ok === false ? 'error' : ''}">${_esc(p.last_health_message)}</div>` : ''}
          <div class="payment-provider-actions">
            <button class="btn-ghost btn-sm" data-act="test">测试连通</button>
            <button class="btn-ghost btn-sm" data-act="toggle">${p.enabled ? '停用' : '启用'}</button>
            ${!p.is_default ? '<button class="btn-ghost btn-sm" data-act="default">设为默认</button>' : ''}
            <button class="btn-ghost btn-sm" data-act="edit">编辑</button>
            <button class="btn-ghost btn-sm btn-danger" data-act="delete">删除</button>
          </div>
        </div>`;
    }).join('');
    host.innerHTML = toolbar + `<div class="payment-provider-list">${cards}</div>`;
  }

  host.querySelector('#pay-add-provider-btn')?.addEventListener('click', () => {
    _editingProvider = null;
    _renderProviderForm(host.querySelector('#pay-provider-form-slot'));
  });

  host.querySelectorAll('.payment-provider-card').forEach(card => {
    const pid = card.dataset.providerId;
    card.addEventListener('click', async (e) => {
      const btn = e.target.closest('button[data-act]');
      if (!btn) return;
      const act = btn.dataset.act;
      const prov = _providers.find(x => x.id === pid);
      if (!prov) return;
      btn.disabled = true;
      try {
        if (act === 'test') {
          const res = await _apiJson(`/api/payment/providers/${encodeURIComponent(pid)}/test`, { method: 'POST' });
          alert(res.ok ? `连通测试通过：${res.message}` : `连通测试失败：${res.message}`);
          await _loadProviders();
        } else if (act === 'toggle') {
          await _apiJson(`/api/payment/providers/${encodeURIComponent(pid)}/toggle`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: !prov.enabled }),
          });
          await _loadProviders();
        } else if (act === 'default') {
          await _apiJson(`/api/payment/providers/${encodeURIComponent(pid)}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ is_default: true }),
          });
          await _loadProviders();
        } else if (act === 'edit') {
          _editingProvider = prov;
          _renderProviderForm(host.querySelector('#pay-provider-form-slot'), prov);
          btn.disabled = false;
        } else if (act === 'delete') {
          if (!confirm(`确定删除支付通道「${prov.display_name}」吗？若存在未终态订单将被拒绝。`)) {
            btn.disabled = false;
            return;
          }
          await _apiJson(`/api/payment/providers/${encodeURIComponent(pid)}`, { method: 'DELETE' });
          await _loadProviders();
        }
      } catch (err) {
        alert(`操作失败：${err.message}`);
        btn.disabled = false;
      }
    });
  });
}

function _renderProviderForm(slot, existing = null) {
  if (!slot) return;
  const types = Object.entries(_schemas);
  const initialType = existing?.provider_type || (types[0]?.[0] || 'cloud_cashier');
  const limits = existing?.risk_limits || {};

  slot.innerHTML = `
    <div class="payment-form-card">
      <div class="payment-form-title">${existing ? `编辑支付通道：${_esc(existing.id)}` : '添加支付通道'}</div>
      <div class="payment-form-grid">
        <label class="payment-field">
          <span>通道类型</span>
          <select id="pf-type" ${existing ? 'disabled' : ''}>
            ${types.map(([k, s]) => `<option value="${_esc(k)}" ${k === initialType ? 'selected' : ''}>${_esc(s.label)}</option>`).join('')}
          </select>
        </label>
        <label class="payment-field">
          <span>通道唯一 ID</span>
          <input id="pf-id" type="text" placeholder="如 cashier_main" value="${_esc(existing?.id || '')}" ${existing ? 'disabled' : ''} />
        </label>
        <label class="payment-field">
          <span>显示名称</span>
          <input id="pf-display-name" type="text" placeholder="如 门店聚合收银台" value="${_esc(existing?.display_name || '')}" />
        </label>
        <label class="payment-field">
          <span>大屏展示商户全称（供顾客核对防掉包）</span>
          <input id="pf-merchant-name" type="text" placeholder="如 Phanthy 智能咖啡吧" value="${_esc(existing?.merchant_display_name || '')}" />
        </label>
      </div>
      <div id="pf-type-desc" class="payment-hint" style="margin:6px 0 10px"></div>
      <div id="pf-dynamic-fields" class="payment-form-grid"></div>
      <details class="payment-risk-details">
        <summary>自动退款风控与熔断护栏（高级）</summary>
        <div class="payment-form-grid" style="margin-top:8px">
          <label class="payment-field">
            <span>允许安全自动退款</span>
            <select id="pf-auto-refund">
              <option value="true" ${limits.auto_refund_enabled !== false ? 'selected' : ''}>开启（仅 4 类机器可证异常）</option>
              <option value="false" ${limits.auto_refund_enabled === false ? 'selected' : ''}>关闭（全部异常转人工审核）</option>
            </select>
          </label>
          <label class="payment-field">
            <span>单笔自动退款上限（元）</span>
            <input id="pf-max-single" type="number" step="0.01" min="1" value="${((limits.max_single_auto_refund_fen ?? 20000) / 100).toFixed(2)}" />
          </label>
          <label class="payment-field">
            <span>10 分钟熔断笔数上限</span>
            <input id="pf-max-window" type="number" min="1" max="100" value="${limits.max_window_auto_refunds ?? 5}" />
          </label>
          <label class="payment-field">
            <span>24 小时自动退款总额上限（元）</span>
            <input id="pf-max-daily" type="number" step="0.01" min="1" value="${((limits.max_daily_auto_refund_fen ?? 100000) / 100).toFixed(2)}" />
          </label>
        </div>
      </details>
      <div class="payment-form-checks">
        <label><input type="checkbox" id="pf-enabled" ${existing ? (existing.enabled ? 'checked' : '') : 'checked'} /> 立即启用</label>
        <label><input type="checkbox" id="pf-default" ${existing?.is_default ? 'checked' : ''} /> 设为默认通道</label>
      </div>
      <div class="payment-form-actions">
        <button class="btn-primary btn-sm" id="pf-submit">${existing ? '保存修改' : '保存通道'}</button>
        <button class="btn-ghost btn-sm" id="pf-cancel">取消</button>
      </div>
    </div>
  `;

  const typeSel = slot.querySelector('#pf-type');
  const dynBox = slot.querySelector('#pf-dynamic-fields');
  const descEl = slot.querySelector('#pf-type-desc');

  function renderDynamic() {
    const ptype = typeSel.value;
    const schema = _schemas[ptype] || { fields: [], description: '' };
    descEl.textContent = schema.description || '';
    const savedCfg = existing?.config || {};
    const secFlags = existing?.secret_configured || {};

    dynBox.innerHTML = (schema.fields || []).map(f => {
      const val = f.secret ? '' : (savedCfg[f.key] ?? f.default ?? '');
      const ph = f.secret && secFlags[f.key]
        ? '已配置密钥（留空保持不变）'
        : (f.placeholder || '');
      const reqMark = f.required && !(f.secret && secFlags[f.key]) ? ' *' : '';
      const showWhenAttr = f.show_when ? `data-show-when='${_esc(JSON.stringify(f.show_when))}'` : '';
      let ctrl = '';
      if (f.type === 'select') {
        ctrl = `<select data-field-key="${_esc(f.key)}" data-secret="${f.secret ? '1' : '0'}">
          ${(f.options || []).map(o => `<option value="${_esc(o.value)}" ${String(val) === String(o.value) ? 'selected' : ''}>${_esc(o.label)}</option>`).join('')}
        </select>`;
      } else if (f.type === 'boolean') {
        ctrl = `<select data-field-key="${_esc(f.key)}" data-secret="0" data-bool="1">
          <option value="false" ${!val ? 'selected' : ''}>否</option>
          <option value="true" ${val ? 'selected' : ''}>是</option>
        </select>`;
      } else if (f.type === 'textarea') {
        ctrl = `<textarea rows="3" data-field-key="${_esc(f.key)}" data-secret="${f.secret ? '1' : '0'}" placeholder="${_esc(ph)}">${_esc(val)}</textarea>`;
      } else {
        const itype = f.type === 'password' ? 'password' : f.type === 'number' ? 'number' : 'text';
        ctrl = `<input type="${itype}" data-field-key="${_esc(f.key)}" data-secret="${f.secret ? '1' : '0'}" placeholder="${_esc(ph)}" value="${_esc(val)}" />`;
      }
      return `<label class="payment-field ${f.type === 'textarea' ? 'span-2' : ''}" ${showWhenAttr}>
        <span>${_esc(f.label)}${reqMark}</span>
        ${ctrl}
      </label>`;
    }).join('');

    function applyShowWhen() {
      const current = {};
      dynBox.querySelectorAll('[data-field-key]').forEach(el => { current[el.dataset.fieldKey] = el.value; });
      dynBox.querySelectorAll('.payment-field[data-show-when]').forEach(wrap => {
        const cond = JSON.parse(wrap.dataset.showWhen);
        const visible = Object.entries(cond).every(([k, v]) => String(current[k] ?? '') === String(v));
        wrap.style.display = visible ? '' : 'none';
      });
    }
    dynBox.querySelectorAll('select[data-field-key]').forEach(s => s.addEventListener('change', applyShowWhen));
    applyShowWhen();
  }

  typeSel.addEventListener('change', renderDynamic);
  renderDynamic();

  slot.querySelector('#pf-cancel').addEventListener('click', () => {
    slot.innerHTML = '';
    _editingProvider = null;
  });

  slot.querySelector('#pf-submit').addEventListener('click', async () => {
    const config = {};
    const secrets = {};
    dynBox.querySelectorAll('[data-field-key]').forEach(el => {
      if (el.closest('.payment-field')?.style.display === 'none') return;
      const key = el.dataset.fieldKey;
      let val = el.value;
      if (el.dataset.bool === '1') val = val === 'true';
      if (el.dataset.secret === '1') {
        if (String(val).trim()) secrets[key] = String(val).trim();
      } else {
        config[key] = val;
      }
    });
    const risk_limits = {
      auto_refund_enabled: slot.querySelector('#pf-auto-refund').value === 'true',
      max_single_auto_refund_fen: Math.round(Number(slot.querySelector('#pf-max-single').value || 200) * 100),
      max_window_auto_refunds: parseInt(slot.querySelector('#pf-max-window').value || '5', 10),
      max_daily_auto_refund_fen: Math.round(Number(slot.querySelector('#pf-max-daily').value || 1000) * 100),
    };
    const payload = {
      display_name: slot.querySelector('#pf-display-name').value.trim(),
      merchant_display_name: slot.querySelector('#pf-merchant-name').value.trim(),
      config,
      secrets,
      risk_limits,
      enabled: slot.querySelector('#pf-enabled').checked,
      is_default: slot.querySelector('#pf-default').checked,
    };
    try {
      if (existing) {
        await _apiJson(`/api/payment/providers/${encodeURIComponent(existing.id)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
      } else {
        await _apiJson('/api/payment/providers', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            id: slot.querySelector('#pf-id').value.trim(),
            provider_type: typeSel.value,
            ...payload,
          }),
        });
      }
      _editingProvider = null;
      await _loadProviders();
    } catch (err) {
      alert(`保存失败：${err.message}`);
    }
  });
}

// ── Tab 2: Unified Pricing ───────────────────────────────────────────────────

async function _loadPricing() {
  const host = document.getElementById('payment-pricing-panel');
  if (!host) return;
  host.innerHTML = '<div class="channel-empty">加载统一价目表中…</div>';
  try {
    _pricingData = await _apiJson('/api/payment/prices');
    _renderPricing(host);
  } catch (e) {
    host.innerHTML = `<div class="channel-empty">加载失败：${_esc(e.message)}</div>`;
  }
}

function _renderPricing(host) {
  const prices = _pricingData?.prices || [];
  const payableTools = _pricingData?.payable_tools || [];
  const audit = _pricingData?.audit || [];

  // Group prices by mcp_id + tool_name
  const groups = new Map();
  for (const pt of payableTools) {
    const key = `${pt.mcp_id}::${pt.tool_name}`;
    groups.set(key, { ...pt, items: [] });
  }
  for (const row of prices) {
    const key = `${row.mcp_id}::${row.tool_name}`;
    if (!groups.has(key)) {
      groups.set(key, {
        mcp_id: row.mcp_id,
        mcp_name: row.mcp_id,
        tool_name: row.tool_name,
        policy: { payment_mode: 'required', min_unit_price_fen: 100, max_unit_price_fen: 50000, max_order_total_fen: 100000 },
        items: [],
      });
    }
    groups.get(key).items.push(row);
  }

  let html = `
    <div class="payment-toolbar">
      <button class="btn-primary btn-sm" id="pay-sync-catalog-btn">↻ 同步已连接驱动目录</button>
      <span class="payment-hint">统一定价唯一真源：菜单询价、下单锁价、大屏展示三价一致；未定价 SKU 默认拒绝下单（Fail-Closed）。</span>
    </div>
  `;

  if (!groups.size) {
    html += '<div class="channel-empty">尚未发现声明 <code>x-payable</code> 的商业设备卡片（请先启动对应驱动并点击同步）</div>';
  } else {
    for (const grp of groups.values()) {
      const pol = grp.policy || {};
      html += `
        <div class="payment-price-group" data-mcp-id="${_esc(grp.mcp_id)}" data-tool-name="${_esc(grp.tool_name)}">
          <div class="payment-price-group-head">
            <div>
              <strong>${_esc(grp.tool_name)}</strong>
              <span class="payment-hint">(${_esc(grp.mcp_name || grp.mcp_id)})</span>
            </div>
            <div class="payment-policy-controls">
              <label>收费模式
                <select class="pp-mode">
                  <option value="required" ${pol.payment_mode !== 'disabled' ? 'selected' : ''}>强制收费 (required)</option>
                  <option value="disabled" ${pol.payment_mode === 'disabled' ? 'selected' : ''}>免费试饮/展厅模式 (disabled)</option>
                </select>
              </label>
              <label>底价(元) <input class="pp-min" type="number" step="0.01" value="${((pol.min_unit_price_fen ?? 100) / 100).toFixed(2)}" /></label>
              <label>顶价(元) <input class="pp-max" type="number" step="0.01" value="${((pol.max_unit_price_fen ?? 50000) / 100).toFixed(2)}" /></label>
              <button class="btn-ghost btn-sm pp-save-policy">保存护栏</button>
            </div>
          </div>
          <table class="payment-table">
            <thead>
              <tr><th>SKU</th><th>商品名称</th><th>驱动参考价</th><th>Core 售价</th><th>状态</th><th>操作</th></tr>
            </thead>
            <tbody>
              ${grp.items.length ? grp.items.map(it => `
                <tr data-sku-id="${_esc(it.sku_id)}" data-name="${_esc(it.display_name)}" data-fen="${it.unit_price_fen ?? ''}">
                  <td><code>${_esc(it.sku_id)}</code></td>
                  <td>${_esc(it.display_name)}</td>
                  <td>${it.ref_price_fen != null ? _yuan(it.ref_price_fen) : '-'}</td>
                  <td><strong class="${it.unit_price_fen == null ? 'pay-unpriced' : ''}">${_yuan(it.unit_price_fen)}</strong></td>
                  <td>${it.available ? '<span class="pay-badge ok">在售</span>' : '<span class="pay-badge muted">下架</span>'}</td>
                  <td><button class="btn-ghost btn-sm pp-edit-price">改价</button></td>
                </tr>
              `).join('') : '<tr><td colspan="6" style="text-align:center;color:var(--text-dim)">暂无 SKU，点击上方「同步已连接驱动目录」拉取</td></tr>'}
            </tbody>
          </table>
        </div>
      `;
    }
  }

  if (audit.length) {
    html += `
      <details class="payment-risk-details" style="margin-top:12px">
        <summary>最近改价审计日志（${audit.length} 条）</summary>
        <table class="payment-table" style="margin-top:8px">
          <thead><tr><th>时间</th><th>工具/SKU</th><th>旧价 → 新价</th><th>操作者</th><th>备注</th></tr></thead>
          <tbody>
            ${audit.slice(0, 15).map(a => `
              <tr>
                <td>${_fmtTime(a.ts)}</td>
                <td>${_esc(a.tool_name)} / <code>${_esc(a.sku_id)}</code></td>
                <td>${_yuan(a.old_price_fen)} → <strong>${_yuan(a.new_price_fen)}</strong></td>
                <td>${_esc(a.actor)}</td>
                <td>${_esc(a.reason || '-')}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </details>
    `;
  }

  host.innerHTML = html;

  host.querySelector('#pay-sync-catalog-btn')?.addEventListener('click', async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    try {
      const res = await _apiJson('/api/payment/prices/sync', { method: 'POST' });
      const count = (res.synced || []).reduce((acc, s) => acc + (s.count || 0), 0);
      await _loadPricing();
      if (!count) alert('已执行同步（未发现新增 SKU，请确保驱动在线）。');
    } catch (err) {
      alert(`同步失败：${err.message}`);
      btn.disabled = false;
    }
  });

  host.querySelectorAll('.payment-price-group').forEach(grpEl => {
    const mcpId = grpEl.dataset.mcpId;
    const toolName = grpEl.dataset.toolName;

    grpEl.querySelector('.pp-save-policy')?.addEventListener('click', async () => {
      try {
        await _apiJson(`/api/payment/prices/policy/${encodeURIComponent(mcpId)}/${encodeURIComponent(toolName)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            payment_mode: grpEl.querySelector('.pp-mode').value,
            min_unit_price_fen: Math.round(Number(grpEl.querySelector('.pp-min').value || 1) * 100),
            max_unit_price_fen: Math.round(Number(grpEl.querySelector('.pp-max').value || 500) * 100),
            max_order_total_fen: 100000,
          }),
        });
        await _loadPricing();
      } catch (err) {
        alert(`保存护栏失败：${err.message}`);
      }
    });

    grpEl.querySelectorAll('.pp-edit-price').forEach(btn => {
      btn.addEventListener('click', async () => {
        const tr = btn.closest('tr');
        const skuId = tr.dataset.skuId;
        const name = tr.dataset.name;
        const curYuan = tr.dataset.fen ? (Number(tr.dataset.fen) / 100).toFixed(2) : '';
        const input = prompt(`设置「${name}」(SKU:${skuId}) 售价（单位：元，精确到分）：`, curYuan);
        if (input === null) return;
        const num = Number(input);
        if (!Number.isFinite(num) || num <= 0) { alert('请输入大于 0 的有效金额'); return; }
        const fen = Math.round(num * 100);
        const submit = async (confirmLargeDrop) => _apiJson(
          `/api/payment/prices/${encodeURIComponent(mcpId)}/${encodeURIComponent(toolName)}/${encodeURIComponent(skuId)}`,
          {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              unit_price_fen: fen,
              display_name: name,
              reason: 'dashboard_edit',
              confirm_large_drop: confirmLargeDrop,
            }),
          },
        );
        try {
          await submit(false);
          await _loadPricing();
        } catch (err) {
          if (err.status === 409 && err.detail?.code === 'confirm_large_drop_required') {
            if (confirm(`降价超过 50%（${_yuan(err.detail.old_price_fen)} → ${_yuan(err.detail.new_price_fen)}），确定继续？`)) {
              try {
                await submit(true);
                await _loadPricing();
              } catch (err2) { alert(`改价失败：${err2.message}`); }
            }
          } else {
            alert(`改价失败：${err.message}`);
          }
        }
      });
    });
  });
}

// ── Tab 3: Orders & After-Sales Refunds ──────────────────────────────────────

async function _loadOrders() {
  const host = document.getElementById('payment-orders-panel');
  if (!host) return;
  try {
    const q = _orderFilter ? `?status=${encodeURIComponent(_orderFilter)}` : '';
    _ordersData = await _apiJson(`/api/orders${q}`);
    _renderOrders(host);
  } catch (e) {
    host.innerHTML = `<div class="channel-empty">加载订单失败：${_esc(e.message)}</div>`;
  }
}

function _renderOrders(host) {
  const orders = _ordersData.orders || [];
  const breakers = _ordersData.paused_breakers || [];
  const screenBadge = _ordersData.avatar_screen_connected
    ? '<span class="pay-badge ok" title="付款码与改单确认遮罩将自动推送至已配对的 avatar_screen 大屏">📺 大屏已联动 avatar_screen</span>'
    : '<span class="pay-badge muted" title="在画布启动 phanthy/office 的 avatar_screen 卡片并配对电视后，付款码会自动投屏">📺 未连接 avatar_screen</span>';

  const breakerHtml = breakers.map(b => `
    <div class="payment-alert-banner">
      <span>⚠️ 退款风控熔断：<strong>${_esc(b.tool_name)}</strong> 已暂停接单 — ${_esc(b.reason)}</span>
      <button class="btn-ghost btn-sm pay-reset-breaker" data-mcp="${_esc(b.mcp_id)}" data-tool="${_esc(b.tool_name)}">解除熔断恢复接单</button>
    </div>
  `).join('');

  const toolbar = `
    ${breakerHtml}
    <div class="payment-toolbar">
      <select id="pay-order-filter" style="width:auto">
        <option value="" ${_orderFilter === '' ? 'selected' : ''}>全部状态</option>
        <option value="AWAITING_PAYMENT" ${_orderFilter === 'AWAITING_PAYMENT' ? 'selected' : ''}>待付款</option>
        <option value="PENDING_CHANGE_CONFIRM" ${_orderFilter === 'PENDING_CHANGE_CONFIRM' ? 'selected' : ''}>改单/取消待确认</option>
        <option value="FULFILLING" ${_orderFilter === 'FULFILLING' ? 'selected' : ''}>制作中</option>
        <option value="FULFILLED" ${_orderFilter === 'FULFILLED' ? 'selected' : ''}>已完成</option>
        <option value="NEEDS_RECONCILIATION" ${_orderFilter === 'NEEDS_RECONCILIATION' ? 'selected' : ''}>待对账</option>
        <option value="REFUND_MANUAL" ${_orderFilter === 'REFUND_MANUAL' ? 'selected' : ''}>待人工退款</option>
        <option value="PARTIAL_REFUNDED" ${_orderFilter === 'PARTIAL_REFUNDED' ? 'selected' : ''}>已部分退款</option>
        <option value="REFUNDED" ${_orderFilter === 'REFUNDED' ? 'selected' : ''}>已全额退款</option>
      </select>
      <button class="btn-ghost btn-sm" id="pay-orders-refresh">↻ 刷新</button>
      ${screenBadge}
      <span class="payment-hint">共 ${orders.length} 笔订单；已出杯订单永久锁死禁自动退，仅店长可走人工售后。</span>
    </div>
  `;

  if (!orders.length) {
    host.innerHTML = toolbar + '<div class="channel-empty">暂无订单记录</div>';
  } else {
    const provMap = Object.fromEntries(_providers.map(p => [p.id, p]));
    const rows = orders.map(o => {
      const att = o.active_attempt;
      const isMock = provMap[o.provider_id]?.is_mock || (att?.qr_code_url || '').startsWith('mockpay://');
      let qrHtml = '';
      if (att?.qr_code_url && isOrderQrVisible(o.status)) {
        try {
          if (att.qr_render_mode === 'image_url' && /^https:\/\//i.test(att.qr_code_url)) {
            qrHtml = `<div class="pay-order-qr"><img src="${_esc(att.qr_code_url)}" alt="付款二维码" referrerpolicy="no-referrer" style="width:100%;height:100%;object-fit:contain;" /></div>`;
          } else {
            qrHtml = `<div class="pay-order-qr">${qrSvg(att.qr_code_url, { margin: 1 })}</div>`;
          }
        } catch { qrHtml = ''; }
      }
      const itemsHtml = (o.items || []).map(it => `
        <span class="pay-item-chip">
          ${_esc(it.name)} ×${it.qty} (${_yuan(it.subtotal_fen)})
          <small>[${_esc(it.fulfill_status)}${it.refund_status !== 'NONE' ? '/' + _esc(it.refund_status) : ''}]</small>
        </span>
      `).join('');
      const canManualRefund = canManualRefundOrder(o);
      const manualRetryBtns = (o.refunds || [])
        .filter(r => r.status === 'NEEDS_MANUAL' && r.out_refund_no)
        .map(r => `<button class="btn-ghost btn-sm btn-danger" data-oact="retry-manual-refund" data-out-refund-no="${_esc(r.out_refund_no)}">重试退款(${_esc(r.out_refund_no.slice(-6))})</button>`)
        .join('');
      return `
        <div class="payment-order-card" data-order-id="${_esc(o.id)}" data-provider-id="${_esc(o.provider_id)}" data-out-trade="${_esc(att?.out_trade_no || '')}">
          <div class="payment-order-main">
            <div class="payment-order-head">
              <strong>${_esc(o.display_code || o.id.slice(-4))}</strong>
              <code class="pay-id">${_esc(o.id)}</code>
              <span class="pay-badge ${_statusBadgeClass(o.status)}">${_esc(o.status)}</span>
              ${isMock ? '<span class="pay-badge warn">MOCK</span>' : ''}
              <span class="payment-hint">${_fmtTime(o.created_at)}</span>
            </div>
            <div class="payment-order-items">${itemsHtml}</div>
            <div class="payment-order-money">
              <span>应收：<strong>${_yuan(o.total_fen)}</strong></span>
              <span>实付：<strong>${_yuan(o.paid_fen)}</strong></span>
              <span>已退：<strong>${_yuan(o.refunded_fen)}</strong></span>
              <span>设备：${_esc(o.tool_name)}</span>
              <span>来源：${_esc(o.origin_channel)}</span>
            </div>
            ${o.pending_change ? `<div class="payment-health-note">待语音确认：${_esc(o.pending_change.summary_text)}</div>` : ''}
            <div class="payment-provider-actions">
              ${isMock && att && isOrderQrVisible(o.status)
                ? '<button class="btn-primary btn-sm" data-oact="mock-pay">模拟付款</button><button class="btn-ghost btn-sm" data-oact="mock-expire">模拟超时</button>'
                : ''}
              ${isOrderReconcilable(o.status)
                ? '<button class="btn-ghost btn-sm" data-oact="reconcile">立即对账</button>' : ''}
              ${manualRetryBtns}
              ${canManualRefund
                ? '<button class="btn-ghost btn-sm btn-danger" data-oact="manual-refund">人工退款</button>' : ''}
            </div>
          </div>
          ${qrHtml}
        </div>
      `;
    }).join('');
    host.innerHTML = toolbar + `<div class="payment-order-list">${rows}</div>`;
  }

  host.querySelector('#pay-order-filter')?.addEventListener('change', (e) => {
    _orderFilter = e.target.value;
    _loadOrders();
  });
  host.querySelector('#pay-orders-refresh')?.addEventListener('click', _loadOrders);

  host.querySelectorAll('.pay-reset-breaker').forEach(btn => {
    btn.addEventListener('click', async () => {
      try {
        await _apiJson(
          `/api/orders/circuit-breaker/${encodeURIComponent(btn.dataset.mcp)}/${encodeURIComponent(btn.dataset.tool)}/reset`,
          { method: 'POST' },
        );
        await _loadOrders();
      } catch (err) { alert(`解除熔断失败：${err.message}`); }
    });
  });

  host.querySelectorAll('.payment-order-card').forEach(card => {
    const orderId = card.dataset.orderId;
    const providerId = card.dataset.providerId;
    const outTrade = card.dataset.outTrade;
    card.addEventListener('click', async (e) => {
      const btn = e.target.closest('button[data-oact]');
      if (!btn) return;
      const act = btn.dataset.oact;
      btn.disabled = true;
      try {
        if (act === 'mock-pay') {
          await _apiJson(`/api/payment/mock/${encodeURIComponent(providerId)}/orders/${encodeURIComponent(outTrade)}/pay`, { method: 'POST' });
        } else if (act === 'mock-expire') {
          await _apiJson(`/api/payment/mock/${encodeURIComponent(providerId)}/orders/${encodeURIComponent(outTrade)}/expire`, { method: 'POST' });
        } else if (act === 'reconcile') {
          await _apiJson(`/api/orders/${encodeURIComponent(orderId)}/reconcile`, { method: 'POST' });
        } else if (act === 'retry-manual-refund') {
          const outRefundNo = btn.dataset.outRefundNo || '';
          const reason = prompt(`请输入重试人工退款（${outRefundNo}）的原因（必填，将记入审计日志）：`);
          if (!reason || !reason.trim()) { btn.disabled = false; return; }
          await _apiJson(`/api/orders/${encodeURIComponent(orderId)}/manual-refund`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ reason: reason.trim(), out_refund_no: outRefundNo }),
          });
        } else if (act === 'manual-refund') {
          const reason = prompt('请输入人工售后退款原因（必填，将记入审计日志）：');
          if (!reason || !reason.trim()) { btn.disabled = false; return; }
          await _apiJson(`/api/orders/${encodeURIComponent(orderId)}/manual-refund`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ reason: reason.trim() }),
          });
        }
        await _loadOrders();
      } catch (err) {
        alert(`操作失败：${err.message}`);
        btn.disabled = false;
      }
    });
  });
}
