/**
 * activity-log.js — Activity log strip at the bottom.
 * Subscribes to /ws/motus, classifies and filters events, and renders entries.
 */

import { onMotusEvent } from './motus-stream.js';
import {
  ACTIVITY_CATEGORIES,
  ALL_ACTIVITY_SUBTYPES,
  DEFAULT_ACTIVITY_SUBTYPES,
  buildActivityEntry,
  categorySelectionState,
  escapeHtml,
  formatEventDetail,
  isHiddenActivityEvent,
  loadFilterState,
  matchesActivityFilter,
  needsActivityDivider,
  serializeFilterState,
  subtypeKey,
  subtypesForCategory,
} from './activity-summary.js';
import { toggleLog } from './mobile.js';

const _MAX_ENTRIES = 1000;
const _FILTER_STORAGE_KEY = 'activity-filter-v1';

// Kept in step with `.activity-strip`'s own min-height / max-height, so a drag
// cannot leave the element at a size the stylesheet then clamps back.
const _MIN_H = 110;
function _maxH() { return Math.round(window.innerHeight * 0.6); }

let _entries = [];
let _counts = _emptyCategoryCounts();
let _subtypeCounts = _emptySubtypeCounts();
let _filter = { subtypes: new Set(DEFAULT_ACTIVITY_SUBTYPES), query: '' };
let _visibleCount = 0;
let _lastVisibleEntry = null;
let _openPopoverCat = null;
let _popoverEl = null;

function _emptyCategoryCounts() {
  const counts = {};
  for (const cat of ACTIVITY_CATEGORIES) counts[cat.id] = 0;
  return counts;
}

function _emptySubtypeCounts() {
  const counts = {};
  for (const key of ALL_ACTIVITY_SUBTYPES) counts[key] = 0;
  return counts;
}

export function initActivityLog() {
  _filter = loadFilterState(localStorage.getItem(_FILTER_STORAGE_KEY));
  _initToolbar();
  _initCollapse();
  _initResize();
  _syncToolbarUI();
  _renderEmptyState();
  onMotusEvent(null, _append);
}

/**
 * Append a locally generated UI/canvas activity event through the same
 * classification, filtering, and escaping pipeline as /ws/motus events.
 */
export function appendLocalActivity(type, text, extra = {}) {
  _append({
    type,
    ts: Date.now() / 1000,
    mcp_id: extra.mcp_id || '',
    payload: { text, ...extra },
  });
}

function _saveFilter() {
  try {
    localStorage.setItem(_FILTER_STORAGE_KEY, serializeFilterState(_filter));
  } catch { /* storage unavailable */ }
}

function _ensurePopover() {
  if (_popoverEl) return _popoverEl;
  const el = document.createElement('div');
  el.className = 'activity-sub-popover hidden';
  el.id = 'activity-sub-popover';
  el.setAttribute('role', 'menu');
  document.body.appendChild(el);

  el.addEventListener('click', (e) => {
    const bulkBtn = e.target.closest('[data-bulk]');
    if (bulkBtn && _openPopoverCat) {
      const keys = subtypesForCategory(_openPopoverCat);
      if (bulkBtn.dataset.bulk === 'all') {
        for (const k of keys) _filter.subtypes.add(k);
      } else {
        for (const k of keys) _filter.subtypes.delete(k);
      }
      _saveFilter();
      _syncToolbarUI();
      _renderPopoverContent(_openPopoverCat);
      _renderAll();
      return;
    }

    const item = e.target.closest('.activity-sub-item');
    if (!item) return;
    const key = item.dataset.sub;
    if (!key) return;
    if (_filter.subtypes.has(key)) _filter.subtypes.delete(key);
    else _filter.subtypes.add(key);
    _saveFilter();
    _syncToolbarUI();
    if (_openPopoverCat) _renderPopoverContent(_openPopoverCat);
    _renderAll();
  });

  document.addEventListener('pointerdown', (e) => {
    if (!_openPopoverCat) return;
    if (el.contains(e.target)) return;
    if (e.target.closest('.activity-cat-caret')) return;
    _closePopover();
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && _openPopoverCat) _closePopover();
  });

  window.addEventListener('resize', () => {
    if (_openPopoverCat) _closePopover();
  });

  _popoverEl = el;
  return el;
}

function _closePopover() {
  if (!_openPopoverCat) return;
  _openPopoverCat = null;
  if (_popoverEl) _popoverEl.classList.add('hidden');
  document.querySelectorAll('#activity-cat-chips .activity-cat-caret').forEach((b) => {
    b.classList.remove('open');
    b.setAttribute('aria-expanded', 'false');
  });
}

function _renderPopoverContent(catId) {
  const cat = ACTIVITY_CATEGORIES.find((c) => c.id === catId);
  if (!cat || !_popoverEl) return;
  const state = categorySelectionState(catId, _filter.subtypes);
  const bulkAction = state === 'all' ? 'none' : 'all';
  const bulkLabel = state === 'all' ? 'Clear' : 'All';

  const itemsHtml = cat.subtypes.map((sub) => {
    const key = subtypeKey(catId, sub.id);
    const checked = _filter.subtypes.has(key);
    const count = _subtypeCounts[key] || 0;
    return `
      <button type="button" class="activity-sub-item${checked ? ' checked' : ''}" data-sub="${escapeHtml(key)}" role="menuitemcheckbox" aria-checked="${checked ? 'true' : 'false'}" title="${escapeHtml(sub.desc)}">
        <span class="activity-sub-check" aria-hidden="true">${checked ? '✓' : ''}</span>
        <span class="log-type ${escapeHtml(sub.badgeCls)}">${escapeHtml(sub.label)}</span>
        <span class="activity-sub-desc">${escapeHtml(sub.desc)}</span>
        <span class="activity-sub-count" data-sub-count="${escapeHtml(key)}">${count}</span>
      </button>
    `;
  }).join('');

  _popoverEl.dataset.cat = catId;
  _popoverEl.innerHTML = `
    <div class="activity-sub-header">
      <span class="activity-sub-title">
        <span class="activity-cat-dot cat-${escapeHtml(catId)}" aria-hidden="true"></span>
        ${escapeHtml(cat.label)}
      </span>
      <button type="button" class="activity-sub-bulk" data-bulk="${bulkAction}">${bulkLabel}</button>
    </div>
    <div class="activity-sub-list">${itemsHtml}</div>
  `;
}

function _openPopover(catId, anchorBtn) {
  const el = _ensurePopover();
  if (_openPopoverCat === catId) {
    _closePopover();
    return;
  }
  _closePopover();
  _openPopoverCat = catId;
  anchorBtn.classList.add('open');
  anchorBtn.setAttribute('aria-expanded', 'true');

  _renderPopoverContent(catId);
  el.classList.remove('hidden');

  const groupEl = anchorBtn.closest('.activity-cat-group') || anchorBtn;
  const rect = groupEl.getBoundingClientRect();
  const popRect = el.getBoundingClientRect();
  const margin = 8;

  // Prefer opening above the bottom Activity bar; fall back below if near top.
  let top = rect.top - popRect.height - 6;
  if (top < margin) top = Math.min(window.innerHeight - popRect.height - margin, rect.bottom + 6);
  let left = rect.left;
  if (left + popRect.width > window.innerWidth - margin) {
    left = Math.max(margin, window.innerWidth - popRect.width - margin);
  }
  el.style.top = `${Math.round(top)}px`;
  el.style.left = `${Math.round(left)}px`;
}

function _initToolbar() {
  const toolbar = document.getElementById('activity-toolbar');
  if (!toolbar) return;

  // Render split category controls once: left toggles the whole category,
  // right chevron opens its sub-type multi-select dropdown.
  const chipsWrap = document.getElementById('activity-cat-chips');
  if (chipsWrap) {
    chipsWrap.innerHTML = ACTIVITY_CATEGORIES.map((cat) => `
      <div class="activity-cat-group cat-${cat.id}" data-cat="${cat.id}">
        <button type="button" class="activity-cat-chip" data-cat="${cat.id}" title="${escapeHtml(cat.desc)}" aria-pressed="false">
          <span class="activity-cat-dot cat-${cat.id}" aria-hidden="true"></span>
          <span class="activity-cat-label">${escapeHtml(cat.label)}</span>
          <span class="activity-cat-count" data-count-for="${cat.id}">0</span>
        </button>
        <button type="button" class="activity-cat-caret" data-cat="${cat.id}" title="筛选 ${escapeHtml(cat.label)} 子类型" aria-haspopup="menu" aria-expanded="false">
          <svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 4.5 6 7.5 9 4.5"/></svg>
        </button>
      </div>
    `).join('');

    chipsWrap.addEventListener('click', (e) => {
      const caret = e.target.closest('.activity-cat-caret');
      if (caret) {
        const catId = caret.dataset.cat;
        if (catId) _openPopover(catId, caret);
        return;
      }

      const btn = e.target.closest('.activity-cat-chip');
      if (!btn) return;
      const catId = btn.dataset.cat;
      if (!catId) return;
      const keys = subtypesForCategory(catId);
      const state = categorySelectionState(catId, _filter.subtypes);
      if (state === 'none') {
        for (const k of keys) _filter.subtypes.add(k);
      } else {
        for (const k of keys) _filter.subtypes.delete(k);
      }
      _saveFilter();
      _syncToolbarUI();
      if (_openPopoverCat === catId) _renderPopoverContent(catId);
      _renderAll();
    });
  }

  const search = document.getElementById('activity-search');
  const searchClear = document.getElementById('activity-search-clear');
  if (search) {
    search.addEventListener('input', () => {
      _filter.query = search.value;
      if (searchClear) searchClear.classList.toggle('hidden', !search.value);
      _renderAll();
    });
  }
  if (searchClear && search) {
    searchClear.addEventListener('click', () => {
      search.value = '';
      _filter.query = '';
      searchClear.classList.add('hidden');
      _renderAll();
      search.focus();
    });
  }

  const clearBtn = document.getElementById('activity-clear-btn');
  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      _entries = [];
      _counts = _emptyCategoryCounts();
      _subtypeCounts = _emptySubtypeCounts();
      _visibleCount = 0;
      _lastVisibleEntry = null;
      _syncToolbarUI();
      if (_openPopoverCat) _renderPopoverContent(_openPopoverCat);
      _renderAll();
      _updateLatestFromBuffer();
    });
  }

  // Clicking the alert badge in the collapsed ledge jumps straight to Alert
  // (or opens the strip if collapsed).
  const headerErr = document.getElementById('activity-header-err');
  if (headerErr) {
    headerErr.addEventListener('click', (e) => {
      e.stopPropagation();
      const strip = document.getElementById('activity-strip');
      if (strip?.classList.contains('collapsed')) toggleLog();
      if (categorySelectionState('error', _filter.subtypes) !== 'all') {
        for (const k of subtypesForCategory('error')) _filter.subtypes.add(k);
        _saveFilter();
        _syncToolbarUI();
        if (_openPopoverCat === 'error') _renderPopoverContent('error');
        _renderAll();
      }
    });
  }

  // Delegate row click to toggle inline payload detail + empty-state reset.
  const log = document.getElementById('activity-log');
  if (log) {
    log.addEventListener('click', (e) => {
      const showAllBtn = e.target.closest('[data-action="show-all"]');
      if (showAllBtn) {
        _filter.subtypes = new Set(ALL_ACTIVITY_SUBTYPES);
        _filter.query = '';
        if (search) search.value = '';
        if (searchClear) searchClear.classList.add('hidden');
        _saveFilter();
        _syncToolbarUI();
        if (_openPopoverCat) _renderPopoverContent(_openPopoverCat);
        _renderAll();
        return;
      }
      // Don't collapse when the user is selecting text inside the detail block.
      if (e.target.closest('.log-detail')) return;
      const row = e.target.closest('.log-entry.has-detail');
      if (!row) return;
      row.classList.toggle('expanded');
    });
  }
}

function _syncToolbarUI() {
  document.querySelectorAll('#activity-cat-chips .activity-cat-group').forEach((group) => {
    const catId = group.dataset.cat;
    const state = categorySelectionState(catId, _filter.subtypes);
    const n = _counts[catId] || 0;
    group.classList.toggle('active', state === 'all');
    group.classList.toggle('partial', state === 'partial');
    group.classList.toggle('has-items', n > 0);

    const chip = group.querySelector('.activity-cat-chip');
    if (chip) {
      chip.setAttribute('aria-pressed', state === 'all' ? 'true' : (state === 'partial' ? 'mixed' : 'false'));
    }
    const countEl = group.querySelector('.activity-cat-count');
    if (countEl) countEl.textContent = String(n);
  });

  _syncSummaryCounters();
}

function _syncSummaryCounters() {
  const errCount = _counts.error || 0;
  const headerErr = document.getElementById('activity-header-err');
  if (headerErr) {
    headerErr.classList.toggle('hidden', errCount === 0);
    if (errCount > 0) headerErr.textContent = `Alert ${errCount}`;
  }

  const countEl = document.getElementById('activity-count');
  if (countEl) {
    const total = _entries.length;
    if (total === 0) {
      countEl.textContent = '';
    } else if (_visibleCount === total) {
      countEl.textContent = `${total} 条`;
    } else {
      countEl.textContent = `${_visibleCount}/${total}`;
    }
  }
}

function _updateSingleCount(catId, subKey) {
  const countEl = document.querySelector(`#activity-cat-chips [data-count-for="${catId}"]`);
  const n = _counts[catId] || 0;
  if (countEl) {
    countEl.textContent = String(n);
    countEl.closest('.activity-cat-group')?.classList.toggle('has-items', n > 0);
  }
  if (subKey && _openPopoverCat === catId && _popoverEl) {
    const subCountEl = _popoverEl.querySelector(`[data-sub-count="${subKey}"]`);
    if (subCountEl) subCountEl.textContent = String(_subtypeCounts[subKey] || 0);
  }
  _syncSummaryCounters();
}

/**
 * Drag the strip's top edge to set its height.
 *
 * This replaces CSS `resize: vertical`, whose handle is mouse-only — on a
 * tablet the log was stuck at whichever of collapsed/expanded it was in, with
 * no way to see more of it. Pointer events cover mouse, pen and touch through
 * one path, and unlike the native handle the chosen height can be persisted.
 */
function _initResize() {
  const strip = document.getElementById('activity-strip');
  const handle = document.getElementById('activity-resize-handle');
  if (!strip || !handle) return;

  const saved = parseInt(localStorage.getItem('activity-height') || '', 10);
  if (Number.isFinite(saved)) {
    strip.style.height = `${Math.min(Math.max(saved, _MIN_H), _maxH())}px`;
  }

  let startY = 0;
  let startH = 0;

  handle.addEventListener('pointerdown', (e) => {
    if (strip.classList.contains('collapsed')) return;
    _closePopover();
    startY = e.clientY;
    startH = strip.getBoundingClientRect().height;
    // Mark the drag as live before anything that can throw: setPointerCapture
    // is redundant for touch, which captures implicitly, and raises on some
    // pointer ids. Letting it abort here would leave the strip without the
    // 'resizing' class, and every later move would bail on that check.
    strip.classList.add('resizing');
    try { handle.setPointerCapture(e.pointerId); } catch { /* implicit capture */ }
    e.preventDefault();
  });

  handle.addEventListener('pointermove', (e) => {
    if (!strip.classList.contains('resizing')) return;
    const dy = startY - e.clientY;      // drag up = taller
    strip.style.height = `${Math.min(Math.max(startH + dy, _MIN_H), _maxH())}px`;
  });

  const end = () => {
    if (!strip.classList.contains('resizing')) return;
    strip.classList.remove('resizing');
    localStorage.setItem('activity-height', String(Math.round(strip.getBoundingClientRect().height)));
  };
  handle.addEventListener('pointerup', end);
  handle.addEventListener('pointercancel', end);

  // The grip lives inside the header, and the header is the collapse toggle, so
  // both the click ending a drag and a stray tap on the grip would otherwise
  // bubble up and toggle the bar.
  handle.addEventListener('click', (e) => e.stopPropagation());
}

function _initCollapse() {
  const strip = document.getElementById('activity-strip');
  const toggle = document.getElementById('activity-toggle');
  if (!strip || !toggle) return;

  // Restore the bar's persisted state, but only where a bar is what gets shown.
  // Below 768px the log is a drawer and `collapsed` has no styling behind it, so
  // carrying the flag in only left the class on the element misrepresenting a
  // state the user could not see or change.
  if (localStorage.getItem('activity-collapsed') === '1' &&
      !window.matchMedia('(max-width: 768px)').matches) {
    strip.classList.add('collapsed');
  }

  // Delegated to the shared toggle so the header, the floating button and the
  // monitor-header button all mean the same thing — see mobile.js toggleLog.
  toggle.addEventListener('click', () => {
    _closePopover();
    toggleLog();
  });
}

function _formatTime(ts) {
  const ms = Number.isFinite(ts) ? ts * 1000 : Date.now();
  return new Date(ms).toLocaleTimeString();
}

function _createRowEl(entry) {
  const { event, badge, summary, category } = entry;
  const row = document.createElement('div');
  const detailText = formatEventDetail(event);
  row.className = `log-entry cat-${category}${detailText ? ' has-detail' : ''}`;

  const t = _formatTime(event.ts);
  const mcpTag = event.mcp_id
    ? `<span class="log-mcp">[${escapeHtml(event.mcp_id)}]</span>`
    : '';
  const typeTitle = escapeHtml(event.type || '');

  row.innerHTML = `
    <div class="log-row-main">
      <span class="log-time">${escapeHtml(t)}</span>
      <span class="log-type ${escapeHtml(badge.cls)}" title="${typeTitle}">${escapeHtml(badge.label)}</span>
      <span class="log-msg">${mcpTag}${escapeHtml(summary)}</span>
    </div>
    ${detailText ? `<pre class="log-detail"><code>${escapeHtml(detailText)}</code></pre>` : ''}
  `;
  return row;
}

function _setLatest(entry) {
  const latest = document.getElementById('activity-latest');
  const strip = document.getElementById('activity-strip');
  if (!latest) return;
  if (!entry) {
    latest.innerHTML = '';
    strip?.classList.remove('has-latest');
    return;
  }
  const t = _formatTime(entry.event.ts);
  const mcpTag = entry.event.mcp_id
    ? `<span class="log-mcp">[${escapeHtml(entry.event.mcp_id)}]</span>`
    : '';
  latest.innerHTML = `<span class="log-time">${escapeHtml(t)}</span><span>${mcpTag}${escapeHtml(entry.summary)}</span>`;
  strip?.classList.add('has-latest');
}

function _updateLatestFromBuffer() {
  for (let i = _entries.length - 1; i >= 0; i--) {
    if (matchesActivityFilter(_entries[i], _filter)) {
      _setLatest(_entries[i]);
      return;
    }
  }
  _setLatest(null);
}

function _renderEmptyState() {
  const log = document.getElementById('activity-log');
  if (!log) return;
  if (_visibleCount > 0) {
    log.querySelector('.activity-empty')?.remove();
    return;
  }
  let el = log.querySelector('.activity-empty');
  if (!el) {
    el = document.createElement('div');
    el.className = 'activity-empty';
    log.appendChild(el);
  }
  const total = _entries.length;
  if (total === 0) {
    el.innerHTML = '暂无活动记录';
  } else {
    el.innerHTML = `当前筛选下暂无记录（已隐藏 ${total} 条）`
      + `<button type="button" class="activity-empty-reset" data-action="show-all">显示全部</button>`;
  }
}

function _createDividerEl() {
  const sep = document.createElement('div');
  sep.className = 'log-divider';
  sep.setAttribute('aria-hidden', 'true');
  return sep;
}

function _renderAll() {
  const log = document.getElementById('activity-log');
  if (!log) return;
  const frag = document.createDocumentFragment();
  let visible = 0;
  let prev = null;
  for (const entry of _entries) {
    if (!matchesActivityFilter(entry, _filter)) continue;
    if (needsActivityDivider(prev, entry)) {
      frag.appendChild(_createDividerEl());
    }
    frag.appendChild(_createRowEl(entry));
    prev = entry;
    visible++;
  }
  log.innerHTML = '';
  log.appendChild(frag);
  _visibleCount = visible;
  _lastVisibleEntry = prev;
  _syncSummaryCounters();
  _renderEmptyState();
  _updateLatestFromBuffer();
  log.scrollTop = log.scrollHeight;
}

function _evictOldestVisibleRow(log) {
  const firstRow = log.querySelector('.log-entry');
  if (firstRow) {
    firstRow.remove();
    _visibleCount = Math.max(0, _visibleCount - 1);
  }
  while (log.firstElementChild?.classList.contains('log-divider')) {
    log.firstElementChild.remove();
  }
  if (_visibleCount === 0) _lastVisibleEntry = null;
}

function _append(event) {
  if (isHiddenActivityEvent(event)) return;

  const log = document.getElementById('activity-log');
  if (!log) return;

  const atBottom = log.scrollHeight - log.scrollTop <= log.clientHeight + 40;
  const entry = buildActivityEntry(event);

  _entries.push(entry);
  _counts[entry.category] = (_counts[entry.category] || 0) + 1;
  _subtypeCounts[entry.subtype] = (_subtypeCounts[entry.subtype] || 0) + 1;

  // Evict oldest buffered entry if over cap.
  let evictedWasVisible = false;
  if (_entries.length > _MAX_ENTRIES) {
    const oldest = _entries.shift();
    if (oldest) {
      _counts[oldest.category] = Math.max(0, (_counts[oldest.category] || 1) - 1);
      _subtypeCounts[oldest.subtype] = Math.max(0, (_subtypeCounts[oldest.subtype] || 1) - 1);
      if (oldest.category !== entry.category || oldest.subtype !== entry.subtype) {
        _updateSingleCount(oldest.category, oldest.subtype);
      }
      evictedWasVisible = matchesActivityFilter(oldest, _filter);
    }
  }

  const matches = matchesActivityFilter(entry, _filter);
  if (matches) {
    if (_visibleCount === 0) log.querySelector('.activity-empty')?.remove();
    if (needsActivityDivider(_lastVisibleEntry, entry)) {
      log.appendChild(_createDividerEl());
    }
    log.appendChild(_createRowEl(entry));
    _visibleCount++;
    _lastVisibleEntry = entry;
    if (evictedWasVisible) _evictOldestVisibleRow(log);
    _setLatest(entry);
    if (atBottom) log.scrollTop = log.scrollHeight;
  } else {
    if (evictedWasVisible) _evictOldestVisibleRow(log);
    // Always surface errors on the collapsed ledge even if filtered out.
    if (entry.category === 'error') _setLatest(entry);
    if (_visibleCount === 0) _renderEmptyState();
  }

  _updateSingleCount(entry.category, entry.subtype);
}
