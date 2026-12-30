/**
 * channels.js — Channel management panel (Telegram/Slack configuration + user management).
 */

import { openQQOnboarding } from './qr-onboarding.js';
import { openWecomOnboarding } from './wecom-onboarding.js';

let _overlay, _channelList, _addBtn;
let _closeQQ, _closeWecom;
let _channels = [];
let _usersList;

const FANSHI_FIELDS = [
  ['robot_account', '机器人账号', 'text'],
  ['group_id', '范式+ 群 ID', 'text'],
  ['webhook_url', '群机器人 Webhook URL', 'password'],
  ['callback_key', '回调路径密钥', 'password'],
  ['encoding_aes_key', 'EncodingAESKey', 'password'],
];

function _fanshiConfig() {
  return Object.fromEntries(FANSHI_FIELDS.map(([field]) => [
    field, document.getElementById('channel-form-fanshi-' + field).value.trim(),
  ]));
}

export function initChannels() {
  _overlay = document.getElementById('channel-overlay');
  if (!_overlay) return;

  _channelList = document.getElementById('channel-list');
  _addBtn = document.getElementById('channel-add-btn');
  _usersList = document.getElementById('channel-users-list');

  document.getElementById('btn-channels').addEventListener('click', _open);
  document.getElementById('channel-close').addEventListener('click', _close);
  _overlay.addEventListener('click', (e) => { if (e.target === _overlay) _close(); });
  _addBtn.addEventListener('click', _showAddForm);
  _channelList.addEventListener('click', _handleChannelAction);
  _usersList.addEventListener('click', _handleUserAction);
  _usersList.addEventListener('change', _handleUserRoleChange);
  document.getElementById('channel-user-form-add').addEventListener('click', _submitUser);
}

function _open() {
  _overlay.classList.remove('hidden');
  _loadChannels();
  _loadUsers();
}

function _close() {
  _closeQQ?.();
  _closeWecom?.();
  _overlay.classList.add('hidden');
}

// ── Load channels ─────────────────────────────────────────────────────────────

async function _loadChannels() {
  try {
    const res = await fetch('/api/channel/list');
    const json = await res.json();
    const channels = json.channels || [];
    _renderChannels(channels);
  } catch (e) {
    _channelList.innerHTML = '<div class="channel-empty">Failed to load channels</div>';
  }
}

function _statusHint(ch) {
  const fields = Object.values(ch.detail || {})
    .filter(({ value }) => value != null && value !== '')
    .map(({ label, value }) => _esc(label) + '：' + _esc(String(value)));
  return fields.length ? `<div class="channel-users-hint">${fields.join(' · ')}</div>` : '';
}

function _renderChannels(channels) {
  _channels = channels;
  if (!channels.length) {
    _channelList.innerHTML = `
      <div class="channel-empty">
        <p>No channels configured</p>
        <p style="font-size:12px;color:var(--text-dim);margin-top:4px">Add a bot to receive and reply to messages</p>
      </div>`;
    return;
  }

  _channelList.innerHTML = channels.map((ch, index) => `
    <div class="channel-item" data-channel-index="${index}">
      <div class="channel-item-header">
        <span class="channel-item-icon">${_platformIcon(ch.platform)}</span>
        <span class="channel-item-name">${_esc(ch.id)}</span>
        <span class="channel-item-platform">${_esc(ch.platform_label || ch.platform)}</span>
        <span class="channel-item-status ${ch.status === 'connected' ? 'online' : 'offline'}"
              title="${_escAttr(ch.health_error || '')}">${_esc(ch.status)}</span>
      </div>
      ${_statusHint(ch)}
      ${ch.health_error ? `<div class="channel-item-error">${_esc(ch.health_error)}</div>` : ''}
      <div class="channel-item-actions">
        ${ch.platform === 'feishu' ? `
          <button class="btn-ghost btn-sm" data-channel-action="bot-to-bot">
            Bot @ Bot: ${ch.bot_to_bot_enabled ? 'On' : 'Off'}
          </button>
          <button class="btn-ghost btn-sm" data-channel-action="trusted-bots">
            Trusted Bots: ${(ch.trusted_bots || []).length}
          </button>
          <button class="btn-ghost btn-sm" data-channel-action="read-context-images">
            群聊读图：${ch.read_context_images !== false ? '开启' : '关闭'}
          </button>
          <button class="btn-ghost btn-sm" data-channel-action="context-limit">
            图片上限：${Number(ch.context_message_limit) || 15} 张
          </button>` : ''}
        ${ch.platform === 'qq' ? `
          <button class="btn-ghost btn-sm" data-channel-action="qq-group">
            群聊 @：${ch.group_enabled ? '已开启' : '已关闭'}
          </button>
          <span class="channel-users-hint">${ch.canvas_ready ? 'Canvas 已就绪' : 'Canvas 待就绪'}</span>` : ''}
        <button class="btn-ghost btn-sm" data-channel-action="stop">Stop</button>
        <button class="btn-ghost btn-sm" data-channel-action="restart">Restart</button>
        <button class="btn-ghost btn-sm btn-danger" data-channel-action="delete">Delete</button>
      </div>
    </div>
  `).join('');
}

// ── Add channel form ──────────────────────────────────────────────────────────

function _showAddForm() {
  if (document.getElementById('channel-add-form')) return;
  const formHtml = `
    <div class="channel-add-form" id="channel-add-form">
      <div class="channel-form-row">
        <label>Platform</label>
        <select id="channel-form-platform">
          <option value="telegram">Telegram</option>
          <option value="slack">Slack</option>
          <option value="feishu">Feishu (飞书)</option>
          <option value="lan">LAN (机器人之间)</option>
          <option value="wecom">WeCom (企业微信)</option>
          <option value="qq">QQ</option>
          <option value="fanshi">范式+</option>
        </select>
      </div>
      <div class="channel-form-row">
        <label>ID</label>
        <input type="text" id="channel-form-id" placeholder="e.g. telegram_main" />
      </div>
      <div class="channel-form-row" id="channel-form-token-row">
        <label>Bot Token</label>
        <input type="password" id="channel-form-token" placeholder="Bot token" />
      </div>
      <div class="channel-form-row hidden" id="channel-form-app-token-row">
        <label>App Token</label>
        <input type="password" id="channel-form-app-token" placeholder="Slack App Token (xapp-...)" />
      </div>
      <div class="channel-form-row hidden" id="channel-form-app-id-row">
        <label>App ID</label>
        <input type="text" id="channel-form-app-id" placeholder="App ID" />
      </div>
      <div class="channel-form-row hidden" id="channel-form-app-secret-row">
        <label>App Secret</label>
        <input type="password" id="channel-form-app-secret" placeholder="App Secret" />
      </div>
      <div class="channel-form-row hidden" id="channel-form-wecom-qr-row">
        <button class="btn-ghost btn-sm" type="button" id="channel-form-wecom-qr">企业微信扫码授权</button>
        <span class="channel-users-hint">先填写渠道 ID，再扫码授权；也可手动填写已有机器人凭据</span>
      </div>
      <div class="channel-form-row hidden" id="channel-form-bot-id-row">
        <label>Bot ID</label>
        <input type="text" id="channel-form-bot-id" placeholder="API 模式长连接 Bot ID" />
      </div>
      <div class="channel-form-row hidden" id="channel-form-wecom-secret-row">
        <label>Secret</label>
        <input type="password" id="channel-form-wecom-secret" placeholder="长连接专用 Secret" />
      </div>
      <div class="hidden" id="channel-form-fanshi-fields">
        ${FANSHI_FIELDS.map(([field, label, type]) => `
          <div class="channel-form-row">
            <label for="channel-form-fanshi-${field}">${label}</label>
            <input type="${type}" id="channel-form-fanshi-${field}" autocomplete="off" spellcheck="false" />
          </div>`).join('')}
        <div class="channel-form-row">
          <button class="btn-ghost btn-sm" type="button" id="channel-form-fanshi-generate">生成回调密钥</button>
          <button class="btn-ghost btn-sm" type="button" id="channel-form-fanshi-copy">复制回调路径</button>
          <span class="channel-users-hint">每个渠道对应一个群。将回调路径拼到范式+可访问的回调入口。</span>
        </div>
      </div>
      <div class="channel-form-row hidden" id="channel-form-lan-hint">
        <label>说明</label>
        <span class="channel-users-hint">不需要凭据：peer 的信任来自「多机协同」里的配对（钉住公钥），
          每个请求都带 Ed25519 签名。建一个就够 —— 所有已配对的机器人共用它收发消息。</span>
      </div>
      <div class="channel-form-row hidden" id="channel-form-bot-to-bot-row">
        <label title="Accept explicit @ messages from any bot in any group this app joins">
          <input type="checkbox" id="channel-form-bot-to-bot" /> Allow group Bot @ Bot
        </label>
      </div>
      <div class="channel-form-row hidden" id="channel-form-images-row">
        <label><input type="checkbox" id="channel-form-read-context-images" checked /> 群聊读图</label>
        <label for="channel-form-context-limit">每次最多读取（张）</label>
        <input type="number" id="channel-form-context-limit" value="15" min="1" max="50" />
      </div>
      <div class="channel-form-row">
        <label><input type="checkbox" id="channel-form-enabled" checked /> Enable immediately</label>
      </div>
      <div class="channel-form-actions">
        <button class="btn-primary" id="channel-form-submit">Add</button>
        <button class="btn-ghost" id="channel-form-cancel">Cancel</button>
      </div>
    </div>`;

  _channelList.insertAdjacentHTML('beforebegin', formHtml);
  const form = document.getElementById('channel-add-form');
  const platformSel = document.getElementById('channel-form-platform');

  function updateFormFields() {
    const p = platformSel.value;
    const isSlack = p === 'slack';
    const isFeishu = p === 'feishu';
    const isWecom = p === 'wecom';
    const isFanshi = p === 'fanshi';
    document.getElementById('channel-form-fanshi-fields').classList.toggle('hidden', !isFanshi);
    // lan needs no credentials at all: a peer is trusted because it is in the
    // peers table with a pinned public key (Settings → 多机协同), and every
    // request carries an Ed25519 signature. So every field below is hidden and
    // the hint says where trust actually comes from — an empty form with no
    // explanation reads like something failed to load.
    const isLan = p === 'lan';
    document.getElementById('channel-form-lan-hint').classList.toggle('hidden', !isLan);

    document.getElementById('channel-form-app-token-row').classList.toggle('hidden', !isSlack);
    document.getElementById('channel-form-app-id-row').classList.toggle('hidden', !isFeishu);
    document.getElementById('channel-form-app-secret-row').classList.toggle('hidden', !isFeishu);
    document.getElementById('channel-form-bot-id-row').classList.toggle('hidden', !isWecom);
    document.getElementById('channel-form-wecom-qr-row').classList.toggle('hidden', !isWecom);
    document.getElementById('channel-form-wecom-secret-row').classList.toggle('hidden', !isWecom);
    document.getElementById('channel-form-bot-to-bot-row').classList.toggle('hidden', !isFeishu);
    document.getElementById('channel-form-images-row').classList.toggle('hidden', !isFeishu);
    document.getElementById('channel-form-token-row').querySelector('label').textContent =
      isSlack ? 'Bot Token (xoxb-...)' : 'Bot Token';
    document.getElementById('channel-form-token-row').classList.toggle('hidden', isFeishu || isLan || isWecom || isFanshi);
  }

  platformSel.addEventListener('change', () => {
    if (platformSel.value !== 'qq') {
      updateFormFields();
      return;
    }
    form.replaceChildren();
    _addBtn.disabled = true;
    _closeQQ = openQQOnboarding(form, () => {
      _closeQQ = null;
      _addBtn.disabled = false;
      form.remove();
      _loadChannels();
    });
  });
  updateFormFields();

  document.getElementById('channel-form-wecom-qr').addEventListener('click', () => {
    const id = document.getElementById('channel-form-id').value.trim();
    if (!id) { alert('请先填写渠道 ID。'); return; }
    if (_channels.some(ch => ch.id === id)) { alert('该渠道 ID 已存在，请使用其他 ID。'); return; }
    form.replaceChildren();
    _addBtn.disabled = true;
    _closeWecom = openWecomOnboarding(form, id, () => {
      _closeWecom = null;
      _addBtn.disabled = false;
      form.remove();
      _loadChannels();
    });
  });
  document.getElementById('channel-form-fanshi-generate').addEventListener('click', () => {
    const bytes = crypto.getRandomValues(new Uint8Array(24));
    document.getElementById('channel-form-fanshi-callback_key').value =
      Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
  });
  document.getElementById('channel-form-fanshi-copy').addEventListener('click', async () => {
    const id = document.getElementById('channel-form-id').value.trim();
    const { robot_account: account, callback_key: key } = _fanshiConfig();
    const validId = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
    if (!validId.test(id) || !validId.test(account) || !/^[A-Za-z0-9_-]{32,128}$/.test(key)) {
      alert('请先填写有效的渠道 ID、机器人账号和回调路径密钥。');
      return;
    }
    const path = `/api/channel/webhook/fanshi/${id}/${account}/${key}`;
    try {
      await navigator.clipboard.writeText(path);
      alert('已复制回调路径。');
    } catch {
      window.prompt('复制回调路径', path);
    }
  });
  document.getElementById('channel-form-submit').addEventListener('click', () => _submitAdd(form));
  document.getElementById('channel-form-cancel').addEventListener('click', () => form.remove());
}

function _imageLimit(value) {
  const limit = Number(value);
  if (Number.isInteger(limit) && limit >= 1 && limit <= 50) return limit;
  alert('图片上限需为 1 到 50 的整数。');
  return null;
}

async function _submitAdd(formEl) {
  const submitBtn = document.getElementById('channel-form-submit');
  if (submitBtn.disabled) return;  // 防止重复提交

  const platform = document.getElementById('channel-form-platform').value;
  const id = document.getElementById('channel-form-id').value.trim();
  const token = document.getElementById('channel-form-token').value.trim();
  const appToken = document.getElementById('channel-form-app-token')?.value.trim() || '';
  const appId = document.getElementById('channel-form-app-id')?.value.trim() || '';
  const appSecret = document.getElementById('channel-form-app-secret')?.value.trim() || '';
  const botId = document.getElementById('channel-form-bot-id')?.value.trim() || '';
  const wecomSecret = document.getElementById('channel-form-wecom-secret')?.value.trim() || '';
  const enabled = document.getElementById('channel-form-enabled').checked;
  const botToBotEnabled = platform === 'feishu'
    && document.getElementById('channel-form-bot-to-bot').checked;

  if (!id) { alert('ID is required'); return; }

  const config = {};

  if (platform === 'telegram') {
    if (!token) { alert('Bot Token is required'); return; }
    config.bot_token = token;
  } else if (platform === 'slack') {
    if (!token) { alert('Bot Token is required'); return; }
    config.bot_token = token;
    if (appToken) config.app_token = appToken;
  } else if (platform === 'feishu') {
    if (!appId || !appSecret) { alert('App ID and App Secret are required'); return; }
    config.app_id = appId;
    config.app_secret = appSecret;
    config.context_message_limit = _imageLimit(document.getElementById('channel-form-context-limit').value);
    if (config.context_message_limit === null) return;
    config.read_context_images = document.getElementById('channel-form-read-context-images').checked;
  } else if (platform === 'wecom') {
    if (!botId || !wecomSecret) { alert('Bot ID and Secret are required'); return; }
    config.bot_id = botId;
    config.secret = wecomSecret;
  } else if (platform === 'fanshi') {
    const fanshi = _fanshiConfig();
    if (Object.values(fanshi).some(value => !value)) {
      alert('请填完范式+群配置。');
      return;
    }
    Object.assign(config, fanshi);
  }

  // 进入 loading 状态
  submitBtn.disabled = true;
  submitBtn.classList.add('btn-loading');
  const originalText = submitBtn.textContent;
  submitBtn.textContent = '验证中…';

  try {
    const res = await fetch('/api/channel/add', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id,
        platform,
        config,
        enabled,
        bot_to_bot_enabled: botToBotEnabled,
      }),
    });
    const json = await res.json();
    if (!res.ok) {
      alert(json.detail || 'Failed to add channel');
      return;
    }
    formEl.remove();
    _loadChannels();
  } catch (e) {
    alert('Error: ' + e.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.classList.remove('btn-loading');
    submitBtn.textContent = originalText;
  }
}

// ── Actions ───────────────────────────────────────────────────────────────────

function _handleChannelAction(e) {
  const btn = e.target.closest?.('button[data-channel-action]');
  if (!btn || !_channelList.contains(btn)) return;
  const item = btn.closest('.channel-item');
  const channel = _channels[Number(item?.dataset.channelIndex)];
  if (!channel) return;

  switch (btn.dataset.channelAction) {
    case 'qq-group': _setQQGroup(channel, btn); break;
    case 'bot-to-bot': _channelSetBotToBot(channel.id, !channel.bot_to_bot_enabled, btn); break;
    case 'trusted-bots': _showTrustedBots(channel, item); break;
    case 'read-context-images':
      return _updateFeishu(channel.id, btn, { config: { read_context_images: channel.read_context_images === false } });
    case 'context-limit': {
      const value = prompt('每次最多读取多少张图片？（1–50）', String(channel.context_message_limit ?? 15));
      if (value === null) return;
      const limit = _imageLimit(value);
      if (limit !== null) return _updateFeishu(channel.id, btn, { config: { context_message_limit: limit } });
      break;
    }
    case 'stop':       _channelStop(channel.id, btn); break;
    case 'restart':    _channelRestart(channel.id, btn); break;
    case 'delete':     _confirmChannelDelete(channel, item, btn); break;
  }
}

async function _setQQGroup(channel, btn) {
  btn.disabled = true;
  try {
    const response = await fetch('/api/channel/qq/' + encodeURIComponent(channel.id) + '/group', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ group_enabled: !channel.group_enabled }),
    });
    if (!response.ok) throw new Error();
    await _loadChannels();
  } catch {
    alert('QQ 群聊设置未能更新，请稍后重试。');
  } finally {
    btn.disabled = false;
  }
}

function _channelSetBotToBot(id, enabled, btn) {
  if (enabled && !confirm(
    'Enable Bot @ Bot for this Feishu channel?\n\n'
    + 'Any bot in a shared group can explicitly @mention this Agent, but only Bots listed '
    + 'under Trusted Bots can activate Skills or invoke bound tools.'
  )) return;
  return _updateFeishu(id, btn, { bot_to_bot_enabled: enabled });
}

async function _updateFeishu(id, btn, updates) {
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Saving…';
  try {
    const res = await fetch(`/api/channel/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updates),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Update failed (${res.status})`);
    }
    await _loadChannels();
  } catch (e) {
    alert('Update failed: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}

function _trustedBotRowHtml(bot = {}) {
  return `
    <div class="trusted-bot-card" data-trusted-bot-row>
      <button class="trusted-bot-remove" type="button" data-trusted-bot-remove title="Remove this Bot">×</button>
      <div class="trusted-bot-fields">
        <label class="tb-field">
          <span>Name</span>
          <input type="text" data-field="name" placeholder="Peer Bot" value="${_escAttr(bot.name || '')}" />
        </label>
        <label class="tb-field">
          <span>ID</span>
          <input type="text" data-field="id" placeholder="peer" value="${_escAttr(bot.id || '')}" />
        </label>
        <label class="tb-field tb-field-wide">
          <span>Group chat_id</span>
          <input type="text" class="mono" data-field="chat_id" placeholder="oc_..." value="${_escAttr(bot.chat_id || '')}" />
        </label>
        <label class="tb-field tb-field-wide">
          <span>Bot open_id</span>
          <input type="text" class="mono" data-field="open_id" placeholder="ou_..." value="${_escAttr(bot.open_id || '')}" />
        </label>
      </div>
    </div>`;
}

function _showTrustedBots(channel, item) {
  document.querySelectorAll('.channel-trusted-form').forEach((el) => el.remove());
  const bots = channel.trusted_bots || [];
  item.insertAdjacentHTML('beforeend', `
    <div class="channel-add-form channel-trusted-form">
      <div class="channel-form-row">
        <label>Trusted Bots</label>
        <div data-trusted-bots-rows>${bots.map(_trustedBotRowHtml).join('') || _trustedBotRowHtml()}</div>
        <button class="btn-ghost btn-sm" type="button" data-trusted-bots-add>+ Add Bot</button>
      </div>
      <div class="channel-item-error">Trusted Bots have full access to Skills and every Canvas-bound tool. Configure only exact Bot open_id + group chat_id pairs — find them in the group's Activity log after the peer bot first @s you, or in Feishu's own bot info API.</div>
      <div class="channel-form-actions">
        <button class="btn-primary" data-trusted-bots-save>Save</button>
        <button class="btn-ghost" data-trusted-bots-cancel>Cancel</button>
      </div>
    </div>`);
  const form = item.querySelector('.channel-trusted-form');
  const rows = form.querySelector('[data-trusted-bots-rows]');
  rows.addEventListener('click', (e) => {
    if (e.target.closest('[data-trusted-bot-remove]')) {
      e.target.closest('[data-trusted-bot-row]').remove();
    }
  });
  form.querySelector('[data-trusted-bots-add]').addEventListener('click', () => {
    rows.insertAdjacentHTML('beforeend', _trustedBotRowHtml());
    rows.lastElementChild.querySelector('[data-field="name"]').focus();
  });
  form.querySelector('[data-trusted-bots-save]').addEventListener('click', (e) => {
    _saveTrustedBots(channel.id, form, e.currentTarget);
  });
  form.querySelector('[data-trusted-bots-cancel]').addEventListener('click', () => form.remove());
}

function _readTrustedBotRows(form) {
  const rows = [...form.querySelectorAll('[data-trusted-bot-row]')];
  const bots = [];
  for (const row of rows) {
    const get = (field) => row.querySelector(`[data-field="${field}"]`).value.trim();
    const bot = { name: get('name'), id: get('id'), chat_id: get('chat_id'), open_id: get('open_id') };
    // 空行（用户加了但没填）直接跳过，不当成一条无效配置去校验
    if (!bot.id && !bot.chat_id && !bot.open_id && !bot.name) continue;
    if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(bot.id)) {
      throw new Error(`"${bot.id || '(empty)'}" 不是合法的 ID（1-64 位字母/数字/_/-，且首字符不能是 - 或 _）`);
    }
    if (!/^oc_[A-Za-z0-9]+$/.test(bot.chat_id)) {
      throw new Error(`Bot "${bot.id}" 的 chat_id 必须是飞书 oc_... 格式的群 ID`);
    }
    if (!/^ou_[A-Za-z0-9]+$/.test(bot.open_id)) {
      throw new Error(`Bot "${bot.id}" 的 open_id 必须是飞书 ou_... 格式的机器人 ID`);
    }
    bots.push(bot);
  }
  return bots;
}

async function _saveTrustedBots(id, form, btn) {
  let trustedBots;
  try {
    trustedBots = _readTrustedBotRows(form);
  } catch (e) {
    alert(e.message);
    return;
  }
  if (trustedBots.length && !confirm(
    'Trust these Bots with full Agent execution access?\n\nOnly exact open_id + group chat_id pairs will match.'
  )) return;

  btn.disabled = true;
  btn.textContent = 'Saving…';
  try {
    const res = await fetch(`/api/channel/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trusted_bots: trustedBots }),
    });
    if (!res.ok) {
      const json = await res.json().catch(() => ({}));
      throw new Error(json.detail || `Update failed (${res.status})`);
    }
    _loadChannels();
  } catch (e) {
    alert('Update failed: ' + e.message);
    btn.disabled = false;
    btn.textContent = 'Save';
  }
}

async function _channelStop(id, btn) {
  btn.disabled = true;
  btn.textContent = 'Stopping…';
  try {
    const res = await fetch(`/api/channel/${encodeURIComponent(id)}/stop`, { method: 'POST' });
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      alert(j.detail || `Stop failed (${res.status})`);
    }
  } catch (e) {
    alert('Stop failed: ' + e.message);
  } finally {
    setTimeout(_loadChannels, 300);
  }
}

async function _channelRestart(id, btn) {
  btn.disabled = true;
  btn.textContent = 'Restarting…';
  try {
    const res = await fetch(`/api/channel/${encodeURIComponent(id)}/restart`, { method: 'POST' });
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      alert(j.detail || `Restart failed (${res.status})`);
    }
  } catch (e) {
    alert('Restart failed: ' + e.message);
  } finally {
    setTimeout(_loadChannels, 500);
  }
}

function _confirmChannelDelete(channel, item, trigger) {
  item.insertAdjacentHTML('beforeend', `
    <div class="channel-delete-confirm">
      <p>${channel.platform === 'qq' ? '删除此渠道及本地连接凭证？' : '删除此渠道？'}</p>
      <p class="channel-item-error" role="alert" hidden></p>
      <div class="channel-form-actions">
        <button class="btn-ghost btn-sm" type="button" data-delete-cancel>取消</button>
        <button class="btn-danger btn-sm" type="button" data-delete-confirm>确认删除</button>
      </div>
    </div>`);
  const panel = item.lastElementChild;
  const cancel = panel.querySelector('[data-delete-cancel]');
  const confirm = panel.querySelector('[data-delete-confirm]');
  const error = panel.querySelector('[role=alert]');
  trigger.disabled = true;
  cancel.focus();
  cancel.onclick = () => {
    panel.remove();
    trigger.disabled = false;
    trigger.focus();
  };
  confirm.onclick = async () => {
    cancel.disabled = confirm.disabled = true;
    error.hidden = true;
    try {
      const res = await fetch(`/api/channel/${encodeURIComponent(channel.id)}`, { method: 'DELETE' });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(typeof data.detail === 'string' ? data.detail : `删除失败（${res.status}）`);
      }
      await _loadChannels();
    } catch (e) {
      error.textContent = e.message;
      error.hidden = false;
    } finally {
      cancel.disabled = confirm.disabled = false;
    }
  };
}

// ── Users (ACL role management) ─────────────────────────────────────────────
//
// Channel messages get auto-registered with channel_settings.default_role
// (viewer by default). Viewer-triggered turns are now hard-restricted to
// sensor/resource tools + channel_reply/finish (see event/llm.py
// _viewer_channel_restricted) — this panel is the only place to promote a
// specific user to operator/owner, since the backend never did more than
// carry the role as text before that enforcement existed.

const _ROLE_ORDER = ['owner', 'operator', 'viewer', 'blocked'];

async function _loadUsers() {
  _usersList.innerHTML = '<div class="channel-empty">Loading...</div>';
  try {
    const res = await fetch('/api/channel/users');
    const json = await res.json();
    _renderUsers(json.users || []);
  } catch (e) {
    _usersList.innerHTML = '<div class="channel-empty">Failed to load users</div>';
  }
}

function _renderUsers(users) {
  if (!users.length) {
    _usersList.innerHTML = '<div class="channel-empty">No users yet — they auto-register on first message, or add one below.</div>';
    return;
  }
  _usersList.innerHTML = users.map((u) => {
    const hasName = u.display_name && u.display_name !== u.user_id;
    const identity = hasName
      ? `<span class="user-name">${_esc(u.display_name)}</span><span class="user-id">${_esc(u.user_id)}</span>`
      : `<span class="user-name mono">${_esc(u.user_id)}</span>`;
    return `
      <div class="user-row" data-user-platform="${_escAttr(u.platform)}" data-user-id="${_escAttr(u.user_id)}" data-user-name="${_escAttr(u.display_name || '')}">
        <span class="user-role-dot" data-role="${_escAttr(u.role)}" title="${_escAttr(u.role)}"></span>
        <span class="user-platform-badge">${_esc(u.platform)}</span>
        <span class="user-identity" title="${_escAttr(u.user_id)}">${identity}</span>
        <select class="user-role-select" data-user-role>
          ${_ROLE_ORDER.map((r) => `<option value="${r}" ${r === u.role ? 'selected' : ''}>${r[0].toUpperCase()}${r.slice(1)}</option>`).join('')}
        </select>
        <button class="user-remove" data-user-delete title="Remove user">×</button>
      </div>`;
  }).join('');
}

async function _handleUserRoleChange(e) {
  const select = e.target.closest('[data-user-role]');
  if (!select) return;
  const row = select.closest('[data-user-platform]');
  const platform = row.dataset.userPlatform;
  const userId = row.dataset.userId;
  const displayName = row.dataset.userName || '';
  select.disabled = true;
  try {
    const res = await fetch('/api/channel/users', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ platform, user_id: userId, display_name: displayName, role: select.value }),
    });
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      alert(j.detail || `Update failed (${res.status})`);
      _loadUsers();
      return;
    }
  } catch (err) {
    alert('Update failed: ' + err.message);
    _loadUsers();
    return;
  } finally {
    select.disabled = false;
  }
}

async function _handleUserAction(e) {
  const btn = e.target.closest?.('[data-user-delete]');
  if (!btn) return;
  const row = btn.closest('[data-user-platform]');
  const platform = row.dataset.userPlatform;
  const userId = row.dataset.userId;
  if (!confirm(`Remove user "${userId}" (${platform})? They will auto-register again with the default role on their next message.`)) return;
  try {
    const res = await fetch('/api/channel/users', {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ platform, user_id: userId }),
    });
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      alert(j.detail || `Delete failed (${res.status})`);
    }
  } catch (err) {
    alert('Delete failed: ' + err.message);
  } finally {
    _loadUsers();
  }
}

async function _submitUser() {
  const platform = document.getElementById('channel-user-form-platform').value;
  const userId = document.getElementById('channel-user-form-id').value.trim();
  const displayName = document.getElementById('channel-user-form-name').value.trim();
  const role = document.getElementById('channel-user-form-role').value;
  if (!userId) { alert('User ID is required'); return; }

  const btn = document.getElementById('channel-user-form-add');
  btn.disabled = true;
  try {
    const res = await fetch('/api/channel/users', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ platform, user_id: userId, display_name: displayName, role }),
    });
    if (!res.ok) {
      const j = await res.json().catch(() => ({}));
      alert(j.detail || `Failed to add user (${res.status})`);
      return;
    }
    document.getElementById('channel-user-form-id').value = '';
    document.getElementById('channel-user-form-name').value = '';
    _loadUsers();
  } catch (e) {
    alert('Error: ' + e.message);
  } finally {
    btn.disabled = false;
  }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function _platformIcon(platform) {
  switch (platform) {
    case 'telegram': return '✈';
    case 'slack':    return '◆';
    case 'feishu':   return '飞';
    case 'lan':      return '⇄';
    case 'wecom':    return '企';
    case 'fanshi':   return '范';
    case 'whatsapp': return '◉';
    default:         return '◇';
  }
}

function _esc(s) {
  const d = document.createElement('div');
  d.textContent = s || '';
  return d.innerHTML;
}

function _escAttr(s) {
  return _esc(s).replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
