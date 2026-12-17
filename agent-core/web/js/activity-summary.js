/**
 * activity-summary.js — activity event summarization, classification, and filtering.
 *
 * Split out of activity-log.js, which cannot be imported under `node --test`:
 * it pulls in mobile.js and from there the whole renderer tree (three.js). This
 * file imports nothing, so every row type and filter rule can be covered by a
 * test — which is the point, because a wrong branch here is invisible in review
 * and shows up as a row of raw JSON on a robot.
 */

export const ACTIVITY_CATEGORIES = [
  {
    id: 'dialog',
    label: 'Dialog',
    desc: '用户输入、语音识别、思考与机器人回复',
    subtypes: [
      { id: 'input',   label: 'INPUT',   badgeCls: 'trigger',       desc: '用户输入与语音识别触发' },
      { id: 'reply',   label: 'REPLY',   badgeCls: 'agent_reply',   desc: '机器人已送达的语音或消息回复' },
      { id: 'narrate', label: 'NARRATE', badgeCls: 'narration',     desc: '长时间沉默时的主动进度播报' },
      { id: 'thought', label: 'THOUGHT', badgeCls: 'agent_thought', desc: '模型内部推理与思考过程' },
    ],
  },
  {
    id: 'action',
    label: 'Action',
    desc: '工具调用、子代理与多机协作',
    subtypes: [
      { id: 'tool',     label: 'ACTION',   badgeCls: 'mcp_call', desc: '设备工具与执行器调用' },
      { id: 'subagent', label: 'SUBAGENT', badgeCls: 'subagent', desc: '子代理启动与完成' },
      { id: 'peer',     label: 'PEER',     badgeCls: 'peer',     desc: '多机协作工具调用与结果' },
    ],
  },
  {
    id: 'error',
    label: 'Alert',
    desc: '错误、失败与警告提示',
    subtypes: [
      { id: 'error', label: 'ERROR', badgeCls: 'mcp_error', desc: '运行错误、工具或协作失败' },
      { id: 'warn',  label: 'WARN',  badgeCls: 'warn',      desc: '非致命告警与提示' },
    ],
  },
  {
    id: 'system',
    label: 'System',
    desc: '旁听语音、忙时判定、启停进度、连接与配对',
    subtypes: [
      { id: 'bg_asr',    label: 'BG ASR', badgeCls: 'asr_background', desc: '旁听到的环境背景语音' },
      { id: 'judge',     label: 'JUDGE',  badgeCls: 'steer_judge',    desc: '忙时打断/改道/排队/忽略判定' },
      { id: 'lifecycle', label: 'SYSTEM', badgeCls: 'status',         desc: '服务启停与项目生命周期' },
      { id: 'status',    label: 'STATUS', badgeCls: 'status',         desc: '连接状态与设备上下线' },
      { id: 'pair',      label: 'PAIR',   badgeCls: 'pair',           desc: '多机配对与解绑事件' },
    ],
  },
  {
    id: 'debug',
    label: 'Debug',
    desc: '模型请求、Token 用量、原始返回与内部事件',
    subtypes: [
      { id: 'result', label: 'RESULT', badgeCls: 'mcp_result', desc: '工具调用的原始返回载荷' },
      { id: 'llm',    label: 'LLM',    badgeCls: 'debug',      desc: '模型请求、Token 用量、重试与轮次控制' },
      { id: 'other',  label: 'OTHER',  badgeCls: 'render',     desc: '渲染器、回复调用尝试及其他内部事件' },
    ],
  },
];

export function subtypeKey(catId, subId) {
  return `${catId}.${subId}`;
}

const _CATEGORY_BY_ID = Object.fromEntries(ACTIVITY_CATEGORIES.map((c) => [c.id, c]));

export const ALL_ACTIVITY_CATEGORIES = ACTIVITY_CATEGORIES.map((c) => c.id);
export const DEFAULT_ACTIVITY_CATEGORIES = ['dialog', 'action', 'error'];

export const ALL_ACTIVITY_SUBTYPES = ACTIVITY_CATEGORIES.flatMap(
  (c) => c.subtypes.map((s) => subtypeKey(c.id, s.id)),
);
export const DEFAULT_ACTIVITY_SUBTYPES = DEFAULT_ACTIVITY_CATEGORIES.flatMap(
  (catId) => (_CATEGORY_BY_ID[catId]?.subtypes || []).map((s) => subtypeKey(catId, s.id)),
);

export function subtypesForCategory(catId) {
  return (_CATEGORY_BY_ID[catId]?.subtypes || []).map((s) => subtypeKey(catId, s.id));
}

export function categorySelectionState(catId, selectedSubtypes) {
  const keys = subtypesForCategory(catId);
  if (!keys.length) return 'none';
  let hits = 0;
  for (const k of keys) {
    if (selectedSubtypes?.has(k)) hits++;
  }
  if (hits === 0) return 'none';
  if (hits === keys.length) return 'all';
  return 'partial';
}

// Pure UI/editor state-sync events on /ws/motus that carry no user-facing
// activity information — keep them out of the Activity strip just like `ping`.
const _HIDDEN_TYPES = new Set([
  'ping',
  'canvas_editor',
  'canvas_layout',
  'tool_config_updated',
  'project_state',
]);

export function isHiddenActivityEvent(event) {
  return !event || _HIDDEN_TYPES.has(event.type);
}

/**
 * True only for events that represent a reply confirmed delivered to the user
 * (emitted post-dispatch as `agent_reply` by agent-core). Pre-dispatch
 * `mcp_call` attempts are intentionally not treated as delivered replies.
 */
export function isUserFacingReply(event) {
  return !!event && event.type === 'agent_reply';
}

function _isErrorMcpResult(payload) {
  if (payload?.is_error === true) return true;
  const r = payload?.result;
  if (r && typeof r === 'object') {
    if (r.ok === false || r.error || r.isError === true) return true;
    if (r.status === 'error' || r.status === 'failed') return true;
    return false;
  }
  if (typeof r !== 'string') return false;
  const trimmed = r.trim();
  if (/^(Error\b|错误[:：]|未知工具[:：]|\[错误\]|参数校验失败[:：]|工具名格式错误[:：]|\[[^\]]+\]\s*(?:尚未配置|配置无效|MCP\s*调用超时|调用失败))/.test(trimmed)) {
    return true;
  }
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    try {
      const obj = JSON.parse(trimmed);
      if (obj && typeof obj === 'object') {
        if (obj.ok === false || obj.error || obj.isError === true) return true;
        if (obj.status === 'error' || obj.status === 'failed') return true;
      }
    } catch { /* not JSON */ }
  }
  return false;
}

export function classifyEventDetail(event) {
  const type = event?.type || '';
  const p = event?.payload || {};

  if (type === 'warn') return { category: 'error', subtype: 'warn' };
  if (type === 'error' || type === 'mcp_error') return { category: 'error', subtype: 'error' };
  if (type === 'peer_tool_result' && p.ok === false) return { category: 'error', subtype: 'error' };
  if (type === 'project_stop_item' && p.status && p.status !== 'stopped') return { category: 'error', subtype: 'error' };
  if (type === 'project_stop_done' && Array.isArray(p.failed) && p.failed.length > 0) return { category: 'error', subtype: 'error' };
  if (type === 'project_start_item' && (p.status === 'error' || p.status === 'failed')) return { category: 'error', subtype: 'error' };
  if (type === 'project_start_done' && p.has_error) return { category: 'error', subtype: 'error' };
  if (type === 'mcp_result' && _isErrorMcpResult(p)) return { category: 'error', subtype: 'error' };

  if (type === 'trigger' || type === 'asr_result') return { category: 'dialog', subtype: 'input' };
  if (type === 'agent_reply') return { category: 'dialog', subtype: 'reply' };
  if (type === 'narration') return { category: 'dialog', subtype: 'narrate' };
  if (type === 'agent_thought') return { category: 'dialog', subtype: 'thought' };

  if (type === 'mcp_call') {
    // Pre-dispatch reply attempts stay under Debug until dispatch confirms
    // delivery via `agent_reply` (or reports failure via error `mcp_result`).
    if (p.reply_attempt === true) return { category: 'debug', subtype: 'other' };
    return { category: 'action', subtype: 'tool' };
  }
  if (type === 'mcp_result') {
    return p.manual
      ? { category: 'action', subtype: 'tool' }
      : { category: 'debug', subtype: 'result' };
  }
  if (type === 'executor') return { category: 'action', subtype: 'tool' };
  if (type === 'subagent_spawn' || type === 'subagent_complete') return { category: 'action', subtype: 'subagent' };
  if (type === 'peer_tool_call' || type === 'peer_tool_result') return { category: 'action', subtype: 'peer' };

  if (type === 'asr_background') return { category: 'system', subtype: 'bg_asr' };
  if (type === 'steer_judge') return { category: 'system', subtype: 'judge' };
  if (type === 'status') return { category: 'system', subtype: 'status' };
  if (type === 'peer_pair_request' || type === 'peer_unpaired') return { category: 'system', subtype: 'pair' };
  if (type === 'project'
      || type === 'project_start_begin' || type === 'project_start_item' || type === 'project_start_done'
      || type === 'project_stop_begin' || type === 'project_stop_item' || type === 'project_stop_done') {
    return { category: 'system', subtype: 'lifecycle' };
  }

  if (type === 'llm_request' || type === 'llm_usage' || type === 'llm_retry'
      || type === 'turn_end' || type === 'turn_cancelled' || type === 'turn_truncated' || type === 'turn_steered') {
    return { category: 'debug', subtype: 'llm' };
  }
  return { category: 'debug', subtype: 'other' };
}

export function classifyEvent(event) {
  return classifyEventDetail(event).category;
}

export function eventSubtype(event) {
  const { category, subtype } = classifyEventDetail(event);
  return subtypeKey(category, subtype);
}

export function eventBadge(event) {
  const type = event?.type || '';
  const p = event?.payload || {};
  switch (type) {
    case 'trigger':            return { label: 'INPUT', cls: 'trigger' };
    case 'asr_result':         return { label: 'ASR', cls: 'asr_result' };
    case 'asr_background':     return { label: 'BG ASR', cls: 'asr_background' };
    case 'steer_judge':        return { label: 'JUDGE', cls: 'steer_judge' };
    case 'agent_reply':        return { label: 'REPLY', cls: 'agent_reply' };
    case 'agent_thought':      return { label: 'THOUGHT', cls: 'agent_thought' };
    case 'narration':          return { label: 'NARRATE', cls: 'narration' };
    case 'mcp_call':           return p.reply_attempt === true
                                 ? { label: 'CALL', cls: 'debug' }
                                 : { label: 'ACTION', cls: 'mcp_call' };
    case 'mcp_result':
      if (_isErrorMcpResult(p)) return { label: 'ERROR', cls: 'mcp_error' };
      return p.manual
        ? { label: 'ACTION', cls: 'mcp_call' }
        : { label: 'RESULT', cls: 'mcp_result' };
    case 'error':
    case 'mcp_error':          return { label: 'ERROR', cls: 'mcp_error' };
    case 'warn':               return { label: 'WARN', cls: 'warn' };
    case 'subagent_spawn':
    case 'subagent_complete':  return { label: 'SUBAGENT', cls: 'subagent' };
    case 'peer_tool_call':     return { label: 'PEER', cls: 'peer' };
    case 'peer_tool_result':   return p.ok === false
                                 ? { label: 'PEER ERR', cls: 'mcp_error' }
                                 : { label: 'PEER', cls: 'peer' };
    case 'peer_pair_request':
    case 'peer_unpaired':      return { label: 'PAIR', cls: 'pair' };
    case 'executor':           return { label: 'EXECUTOR', cls: 'executor' };
    case 'project':
    case 'project_start_begin':
    case 'project_stop_begin': return { label: 'SYSTEM', cls: 'status' };
    case 'project_start_item': return (p.status === 'error' || p.status === 'failed')
                                 ? { label: 'ERROR', cls: 'mcp_error' }
                                 : { label: 'SYSTEM', cls: 'status' };
    case 'project_start_done': return p.has_error
                                 ? { label: 'ERROR', cls: 'mcp_error' }
                                 : { label: 'SYSTEM', cls: 'status' };
    case 'project_stop_item':  return (p.status && p.status !== 'stopped')
                                 ? { label: 'ERROR', cls: 'mcp_error' }
                                 : { label: 'SYSTEM', cls: 'status' };
    case 'project_stop_done':  return (Array.isArray(p.failed) && p.failed.length > 0)
                                 ? { label: 'ERROR', cls: 'mcp_error' }
                                 : { label: 'SYSTEM', cls: 'status' };
    case 'status':             return { label: 'STATUS', cls: 'status' };
    case 'render':             return { label: 'RENDER', cls: 'render' };
    case 'llm_request':
    case 'llm_usage':
    case 'llm_retry':
    case 'turn_end':
    case 'turn_cancelled':
    case 'turn_truncated':
    case 'turn_steered':       return { label: 'LLM', cls: 'debug' };
    default:                   return { label: (type || 'EVENT').toUpperCase(), cls: 'debug' };
  }
}

function _extractReplyText(args) {
  if (!args || typeof args !== 'object') return '';
  for (const key of ['text', 'message', 'content', 'speech']) {
    if (typeof args[key] === 'string' && args[key].trim()) {
      return args[key].trim();
    }
  }
  return '';
}

function _shortToolName(tool, mcpId) {
  if (!tool) return '';
  if (mcpId && tool.startsWith(`mcp__${mcpId}__`)) {
    return tool.slice(`mcp__${mcpId}__`.length);
  }
  if (tool.startsWith('mcp__')) {
    const parts = tool.split('__');
    if (parts.length >= 3) return parts.slice(2).join('.');
  }
  return tool;
}

const _JUDGE_LABELS = {
  interrupt: '打断',
  steer: '改道',
  queue: '排队',
  ignore: '忽略',
  drop: '丢弃',
  idle: '新一轮',
};

export function summarizeEvent(event) {
  const p = event?.payload || {};
  switch (event?.type) {
    case 'agent_reply': {
      const replyText = (typeof p.text === 'string' && p.text.trim())
        ? p.text.trim()
        : _extractReplyText(p.args);
      if (replyText) return `「${_trunc(replyText, 240)}」`;
      const toolLabel = _shortToolName(p.tool, event.mcp_id);
      return `${toolLabel || 'reply'}(${_trunc(JSON.stringify(p.args || {}), 200)})`;
    }
    case 'mcp_call': {
      if (p.text && !p.tool) return p.text;
      const toolLabel = _shortToolName(p.tool, event.mcp_id);
      return `${toolLabel}(${_trunc(JSON.stringify(p.args || {}), 200)})`;
    }
    case 'mcp_result':
      if (p.text !== undefined && p.result === undefined) return p.text;
      return `← ${_trunc(JSON.stringify(p.result), 400)}`;
    case 'agent_thought':  return p.text || '';
    // 单独一类，不并进 agent_thought：本功能最坏的失败模式是汇报里编造一个不存在的
    // 发现，得能和模型自己的想法分开看才抓得住。
    // 轮数维度已删（纯时间触发），payload 里只剩秒数 —— 再读 silent_rounds 会渲染成
    // 「静默undefined轮」。in_turn 区分"turn 还在跑"和"turn 结束后子代理还在干"。
    case 'narration':      return `📢 ${p.text || ''} (静默${p.silent_seconds}s${p.in_turn ? '' : '·后台'})`;
    case 'asr_result':     return `"${p.text || ''}"`;
    // 旁边听到、没在跟机器人说的话。在活动流里它此前没有任何痕迹：bg subagent
    // 可能被节流、或被判为「没有内容」而根本不 spawn，那句话就只存在于 DDS 上。
    // 说话人/语种/情绪只在有值时出现 —— perception 侧已经把无信息的取值压掉了，
    // 这里再补一层空值过滤，是因为一行日志的宽度比 prompt 更金贵。
    case 'asr_background': {
      const tags = ['speaker_name', 'speaker_id', 'lang', 'emotion', 'audio_event']
        .filter((k) => p[k])
        .map((k) => (k === 'speaker_name' || k === 'speaker_id' ? p[k] : `${p[k]}`));
      return `👂 "${p.text || ''}"${tags.length ? ` · ${tags.join(' · ')}` : ''}`;
    }
    // 主 agent 忙时，一条新事件被判成了什么（collector 的忙时判定）。结论放最前面，
    // 因为这一行要回答的就是「机器人为什么停了 / 为什么没理我」；rule 和 model 分开标，
    // 规则层的结论不花模型调用，判错了要改的地方也不一样。
    case 'steer_judge': {
      const label = _JUDGE_LABELS[p.verdict] || p.verdict || '?';
      const who = p.speaker ? ` · ${p.speaker}` : '';
      const by = p.by === 'model' ? '模型' : '规则';
      return `⚖ ${label}（${by}）"${_trunc(p.text || '', 120)}"${who}${p.reason ? ` — ${p.reason}` : ''}`;
    }
    case 'trigger': {
      if (p.user && p.platform && p.text) return `${p.user} (${p.platform}): ${p.text}`;
      return p.text || _trunc(JSON.stringify(p), 400);
    }
    case 'error':
    case 'mcp_error':
    case 'warn':
      return p.message || p.error || p.text || _trunc(JSON.stringify(p), 300);
    case 'project':
    case 'executor':
      return p.text || p.message || _trunc(JSON.stringify(p), 300);
    case 'project_start_begin':
      return `正在启动 ${(p.cards || []).length} 项服务…`;
    case 'project_start_item': {
      const name = p.tool || p.mcp_id || '服务';
      if (p.status === 'ready' || p.status === 'started') return `✓ ${name} 已就绪`;
      if (p.status === 'error' || p.status === 'failed') {
        return `✗ ${name} 启动失败${p.message ? `：${p.message}` : ''}`;
      }
      if (p.status === 'cancelled') return `○ ${name} 已取消`;
      return `… ${name} ${p.message || p.status || '启动中'}`;
    }
    case 'project_start_done':
      return p.has_error
        ? `启动完成，存在 ${(p.errors || []).length || 1} 项错误`
        : '✓ 智能控制启动完成';
    // 停止的第 2 段。逐项和汇总都进活动流,因为工具条上那个芯片会被收起、页面会被
    // 刷新,而「有一台设备没停下来」之后排查时只剩这里能找到。
    case 'project_stop_begin':
      return `正在收尾 ${(p.cards || []).length} 台设备…`;
    case 'project_stop_item':
      return p.status === 'stopped'
        ? `✓ ${p.tool} 已停止`
        : `✗ ${p.tool} 未停止${p.message ? `：${p.message}` : ''} —— 该设备可能仍在运行`;
    case 'project_stop_done': {
      const failed = p.failed || [];
      if (!failed.length) return `设备收尾完成：${p.stopped}/${p.total} 已停止`;
      return `设备收尾完成：${p.stopped}/${p.total} 已停止，`
        + `${failed.length} 台未停止（${failed.map((f) => f.tool).join('、')}）`;
    }
    case 'subagent_spawn':
      return `启动 ${p.id || 'subagent'}${p.priority != null ? ` (P${p.priority})` : ''}：${_trunc(p.goal || '', 160)}`;
    case 'subagent_complete': {
      const st = p.status === 'completed' || p.status === 'done' ? '完成' : (p.status || '结束');
      return `${p.id || 'subagent'} ${st}${p.rounds != null ? ` (${p.rounds}轮)` : ''}${p.output ? ` · ${_trunc(p.output, 160)}` : ''}`;
    }
    case 'peer_pair_request': return `${p.display_name || p.peer_id?.slice(0, 12) || 'peer'} 请求配对 · 验证码 ${p.code}`;
    case 'peer_unpaired':     return `${p.peer || p.peer_id?.slice(0, 12) || 'peer'} 已取消配对${p.actor ? ` (${p.actor})` : ''}`;
    case 'peer_tool_call':    return `${p.peer || 'peer'} → ${p.tool}${p.action ? `(${p.action})` : ''}`;
    case 'peer_tool_result':  return p.ok
      ? `${p.peer || 'peer'} ← ${p.tool} 完成${p.elapsed_ms != null ? ` ${p.elapsed_ms}ms` : ''}${p.action_id ? ` [${p.action_id}]` : ''}`
      : `${p.peer || 'peer'} ← ${p.tool} 失败: ${_trunc(String(p.error || ''), 200)}`;
    case 'render':         return `renderer=${p.renderer}`;
    case 'llm_request':    return `请求模型 · 第 ${(p.round ?? 0) + 1} 轮`;
    case 'llm_retry':      return `模型重试${p.reason ? ` (${p.reason})` : ''}`;
    case 'llm_usage':      return `tokens: in=${p.prompt_tokens} out=${p.completion_tokens} cached=${p.cached_tokens}`
                              + (p.elapsed_s != null ? ` · ${p.elapsed_s}s` : '');
    case 'turn_end':
      if (p.usage) return `✓ ${p.rounds}轮 ${p.duration_s}s | tokens: in=${p.usage.prompt_tokens} out=${p.usage.completion_tokens} cached=${p.usage.cached_tokens}`;
      return '✓ turn complete';
    case 'turn_cancelled': return '本轮对话已打断';
    case 'turn_truncated': return `上下文已截断（保留 ${p.kept ?? '?'} 条 · 共 ${p.total_rounds ?? '?'} 轮）`;
    case 'turn_steered': {
      const srcs = Array.isArray(p.sources) && p.sources.length ? ` (${p.sources.join(', ')})` : '';
      return `中途插入 ${p.count ?? 1} 条新消息${srcs}`;
    }
    case 'status':
      return 'connected' in p
        ? (p.connected ? '● 已连接' : '○ 断开')
        : (p.online ? '⬤ online' : '○ offline') + (p.mcp_id ? ` [${p.mcp_id}]` : '');
    default:               return _trunc(JSON.stringify(p), 300);
  }
}

export function buildActivityEntry(event) {
  const { category, subtype } = classifyEventDetail(event);
  const subtypeId = subtypeKey(category, subtype);
  const badge = eventBadge(event);
  const summary = summarizeEvent(event);
  const p = event?.payload;
  let searchBlob = `${event?.type || ''} ${event?.mcp_id || ''} ${badge.label} ${summary}`;
  if (p && typeof p === 'object' && p.tool) searchBlob += ` ${p.tool}`;
  return {
    event,
    category,
    subtype: subtypeId,
    badge,
    summary,
    searchText: searchBlob.toLowerCase(),
  };
}

export function matchesActivityFilter(entry, filter) {
  if (!entry || !filter) return true;
  if (filter.subtypes) {
    if (!filter.subtypes.has(entry.subtype)) return false;
  } else if (filter.categories) {
    if (!filter.categories.has(entry.category)) return false;
  }
  const q = (filter.query || '').trim().toLowerCase();
  if (!q) return true;
  return entry.searchText.includes(q);
}

const _IDLE_GAP_DIVIDER_S = 30;
const _SAME_UTTERANCE_WINDOW_S = 2;

/**
 * True when a subtle visual divider should separate two consecutive visible
 * activity entries (starting a new user turn, subagent/lifecycle task, or
 * resuming after an idle gap).
 */
export function needsActivityDivider(prevEntry, nextEntry) {
  if (!prevEntry || !nextEntry) return false;
  const prevEv = prevEntry.event || {};
  const nextEv = nextEntry.event || {};
  const prevT = prevEv.type || '';
  const nextT = nextEv.type || '';

  const hasTs = Number.isFinite(prevEv.ts) && Number.isFinite(nextEv.ts);
  const dt = hasTs ? nextEv.ts - prevEv.ts : 0;

  if (hasTs && dt >= _IDLE_GAP_DIVIDER_S) return true;

  if (nextT === 'project_start_begin' || nextT === 'project_stop_begin' || nextT === 'subagent_spawn') {
    return true;
  }
  if (nextT === 'trigger') {
    if ((prevT === 'trigger' || prevT === 'asr_result') && (!hasTs || dt <= _SAME_UTTERANCE_WINDOW_S)) {
      return false;
    }
    return true;
  }
  if (nextT === 'asr_result') {
    return prevT !== 'asr_result' && prevT !== 'trigger';
  }
  return false;
}

export function loadFilterState(rawJson) {
  const validSubtypes = new Set(ALL_ACTIVITY_SUBTYPES);
  const validCats = new Set(ALL_ACTIVITY_CATEGORIES);
  if (rawJson) {
    try {
      const parsed = JSON.parse(rawJson);
      if (parsed && Array.isArray(parsed.subtypes)) {
        const picked = parsed.subtypes.filter((s) => validSubtypes.has(s));
        return { subtypes: new Set(picked), query: '' };
      }
      // Backward compatibility with category-only persisted payloads.
      if (parsed && Array.isArray(parsed.categories)) {
        const expanded = parsed.categories
          .filter((c) => validCats.has(c))
          .flatMap((c) => subtypesForCategory(c));
        return { subtypes: new Set(expanded), query: '' };
      }
    } catch { /* fall back to default categories */ }
  }
  return { subtypes: new Set(DEFAULT_ACTIVITY_SUBTYPES), query: '' };
}

export function serializeFilterState(state) {
  const subs = [...(state?.subtypes || [])].filter((s) => ALL_ACTIVITY_SUBTYPES.includes(s));
  return JSON.stringify({ subtypes: subs });
}

export function formatEventDetail(event) {
  const p = event?.payload;
  if (!p || typeof p !== 'object' || Object.keys(p).length === 0) return '';
  try {
    return JSON.stringify(p, null, 2);
  } catch {
    return String(p);
  }
}

export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// **Cuts out of the middle, not off the end.**
//
// Every payload here is a JSON blob whose boilerplate comes first and whose
// point comes last: an ACP completion spends its first 180 characters on
// `type` / `action_id` / `status` before reaching `reason`, so a head-only cut
// reliably kept the part that could be guessed and dropped the part that could
// not. On the robot this showed up as an activity row that always ended in
// `"reaso`. The middle of a blob is the cheapest thing to lose.
function _trunc(str, n) {
  str = str || '';
  if (str.length <= n) return str;
  const tail = Math.min(Math.floor(n / 3), 200);
  return `${str.slice(0, n - tail)}…（省略 ${str.length - n} 字）…${str.slice(-tail)}`;
}
