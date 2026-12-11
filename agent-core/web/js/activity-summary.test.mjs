/**
 * activity-summary.test.mjs — 活动流事件摘要、分类与筛选逻辑测试。
 *
 * 这个文件存在的原因是 activity-log.js 本身在 `node --test` 下 import 不进来（它
 * 牵进 mobile.js，再牵进整棵 renderer 树和 three.js）。摘要与筛选逻辑因此拆到
 * activity-summary.js —— 一个不 import 任何东西的文件 —— 这样每种行和每条过滤
 * 规则都测得到。这里错一个分支，在 review 里看不出来，到机器人上就是一行原始 JSON。
 *
 * Run: cd agent-core && node --test "web/js/*.test.mjs"
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  ACTIVITY_CATEGORIES,
  ALL_ACTIVITY_SUBTYPES,
  DEFAULT_ACTIVITY_SUBTYPES,
  buildActivityEntry,
  categorySelectionState,
  classifyEvent,
  escapeHtml,
  eventBadge,
  eventSubtype,
  formatEventDetail,
  isHiddenActivityEvent,
  isUserFacingReply,
  loadFilterState,
  matchesActivityFilter,
  needsActivityDivider,
  serializeFilterState,
  summarizeEvent,
} from './activity-summary.js';

// ── 原有摘要回归测试 ──────────────────────────────────────────────────────────

test('背景语音带上说话人、语种和情绪', () => {
  assert.equal(
    summarizeEvent({ type: 'asr_background', payload: {
      text: '今天天气不错', speaker_name: '云强', lang: 'zh', emotion: 'HAPPY' } }),
    '👂 "今天天气不错" · 云强 · zh · HAPPY');
});

test('背景语音没有附加字段时只有那句话', () => {
  assert.equal(
    summarizeEvent({ type: 'asr_background', payload: { text: 'The.' } }),
    '👂 "The."');
});

test('空的说话人字段不占一行日志的宽度', () => {
  assert.equal(
    summarizeEvent({ type: 'asr_background', payload: {
      text: '嗯', speaker_name: '', speaker_id: null, lang: 'zh' } }),
    '👂 "嗯" · zh');
});

test('背景语音和前台识别结果是两种行', () => {
  // 同样一句话，前台那条已经由 trigger / asr_result 渲染过 —— 两者不能长得一样，
  // 否则「机器人在跟谁说话」这件事在日志里就看不出来了。
  const bg = summarizeEvent({ type: 'asr_background', payload: { text: '你好' } });
  const fg = summarizeEvent({ type: 'asr_result', payload: { text: '你好' } });
  assert.notEqual(bg, fg);
  assert.ok(bg.startsWith('👂'));
});

test('缺 payload 不抛', () => {
  assert.equal(summarizeEvent({ type: 'asr_background' }), '👂 ""');
});

test('未知类型回落到截断后的 JSON', () => {
  const out = summarizeEvent({ type: 'something_new', payload: { a: 1 } });
  assert.equal(out, '{"a":1}');
});

test('截断是从中间切的，两头都留着', () => {
  const long = 'x'.repeat(500);
  const out = summarizeEvent({ type: 'mcp_result', payload: { result: long } });
  assert.ok(out.includes('…（省略'));
  assert.ok(out.endsWith('x"'), out.slice(-20));
});

test('忙时判定：结论、判定方、原话、说话人、原因都在一行里', () => {
  assert.equal(
    summarizeEvent({ type: 'steer_judge', payload: {
      verdict: 'ignore', by: 'model', text: '中午吃啥', speaker: 'p-2', reason: '同事闲聊' } }),
    '⚖ 忽略（模型）"中午吃啥" · p-2 — 同事闲聊');
});

test('忙时判定：规则层的结论标成规则', () => {
  assert.equal(
    summarizeEvent({ type: 'steer_judge', payload: {
      verdict: 'interrupt', by: 'rule', text: '别说了', reason: '停止词' } }),
    '⚖ 打断（规则）"别说了" — 停止词');
});

test('忙时判定：不认识的结论原样显示，不抛', () => {
  assert.equal(summarizeEvent({ type: 'steer_judge', payload: { verdict: 'new_kind' } }),
    '⚖ new_kind（规则）""');
  assert.equal(summarizeEvent({ type: 'steer_judge' }), '⚖ ?（规则）""');
});

// ── 内部同步信令隐藏 ──────────────────────────────────────────────────────────

test('ping 与纯前端状态同步信令不进活动流', () => {
  for (const type of ['ping', 'canvas_editor', 'canvas_layout', 'tool_config_updated', 'project_state']) {
    assert.equal(isHiddenActivityEvent({ type }), true, `${type} should be hidden`);
  }
  for (const type of ['trigger', 'mcp_call', 'agent_reply', 'error', 'llm_request']) {
    assert.equal(isHiddenActivityEvent({ type }), false, `${type} should be visible`);
  }
});

// ── 已送达回复（agent_reply）vs 执行前调用尝试（reply_attempt） ────────────────

test('仅成功派发后的 agent_reply 归类为 Dialog/REPLY，执行前 reply_attempt 留在 Debug', () => {
  const deliveredReply = {
    type: 'agent_reply',
    mcp_id: 'tts',
    payload: { tool: 'mcp__tts__speak', text: '前面有一张桌子', args: { text: '前面有一张桌子' } },
  };
  assert.equal(isUserFacingReply(deliveredReply), true);
  assert.equal(classifyEvent(deliveredReply), 'dialog');
  assert.equal(eventSubtype(deliveredReply), 'dialog.reply');
  assert.deepEqual(eventBadge(deliveredReply), { label: 'REPLY', cls: 'agent_reply' });
  assert.equal(summarizeEvent(deliveredReply), '「前面有一张桌子」');

  // 执行前尚未确认成功的 reply_attempt 不能被渲染成 REPLY
  const attemptCall = {
    type: 'mcp_call',
    mcp_id: 'channel',
    payload: { tool: 'mcp__channel__channel_reply', args: { text: '已发送给你' }, reply_attempt: true },
  };
  assert.equal(isUserFacingReply(attemptCall), false);
  assert.equal(classifyEvent(attemptCall), 'debug');
  assert.deepEqual(eventBadge(attemptCall), { label: 'CALL', cls: 'debug' });

  const normalTool = {
    type: 'mcp_call',
    mcp_id: 'cam',
    payload: { tool: 'mcp__cam__capture', args: { resolution: '720p' } },
  };
  assert.equal(isUserFacingReply(normalTool), false);
  assert.equal(classifyEvent(normalTool), 'action');
  assert.deepEqual(eventBadge(normalTool), { label: 'ACTION', cls: 'mcp_call' });
  assert.equal(summarizeEvent(normalTool), 'capture({"resolution":"720p"})');
});

// ── 新增事件摘要（消灭原始 JSON 裸奔） ─────────────────────────────────────────

test('常见后端与控制事件都有可读中文摘要', () => {
  assert.equal(
    summarizeEvent({ type: 'error', payload: { message: '模型超时' } }),
    '模型超时');
  assert.equal(
    summarizeEvent({ type: 'trigger', payload: { user: '张三', platform: 'wecom', text: '在吗' } }),
    '张三 (wecom): 在吗');
  assert.equal(
    summarizeEvent({ type: 'llm_request', payload: { round: 0 } }),
    '请求模型 · 第 1 轮');
  assert.equal(
    summarizeEvent({ type: 'llm_retry', payload: { reason: 'no_user_output' } }),
    '模型重试 (no_user_output)');
  assert.equal(
    summarizeEvent({ type: 'turn_cancelled', payload: {} }),
    '本轮对话已打断');
  assert.equal(
    summarizeEvent({ type: 'turn_truncated', payload: { kept: 12, total_rounds: 20 } }),
    '上下文已截断（保留 12 条 · 共 20 轮）');
  assert.equal(
    summarizeEvent({ type: 'turn_steered', payload: { count: 2, sources: ['mic', 'qq'] } }),
    '中途插入 2 条新消息 (mic, qq)');
  assert.equal(
    summarizeEvent({ type: 'subagent_spawn', payload: { id: 'sa-1', priority: 1, goal: '巡检前台' } }),
    '启动 sa-1 (P1)：巡检前台');
  assert.equal(
    summarizeEvent({ type: 'subagent_complete', payload: { id: 'sa-1', status: 'completed', rounds: 3, output: '前台正常' } }),
    'sa-1 完成 (3轮) · 前台正常');
  assert.equal(
    summarizeEvent({ type: 'project_start_begin', payload: { cards: [{}, {}] } }),
    '正在启动 2 项服务…');
  assert.equal(
    summarizeEvent({ type: 'project_start_item', payload: { tool: 'asr', status: 'ready' } }),
    '✓ asr 已就绪');
  assert.equal(
    summarizeEvent({ type: 'project_start_item', payload: { tool: 'asr', status: 'error', message: '端口占用' } }),
    '✗ asr 启动失败：端口占用');
  assert.equal(
    summarizeEvent({ type: 'project_start_done', payload: { has_error: false } }),
    '✓ 智能控制启动完成');
  assert.equal(
    summarizeEvent({ type: 'peer_unpaired', payload: { peer: '小天', actor: 'local' } }),
    '小天 已取消配对 (local)');
});

// ── 分类规则与默认筛选 ────────────────────────────────────────────────────────

test('事件分类覆盖 dialog / action / error / system / debug（含 steer_judge 与 JSON 报错结果）', () => {
  assert.equal(classifyEvent({ type: 'trigger', payload: { text: '你好' } }), 'dialog');
  assert.equal(classifyEvent({ type: 'agent_reply', payload: { text: '你好呀' } }), 'dialog');
  assert.equal(classifyEvent({ type: 'agent_thought', payload: { text: '想一下' } }), 'dialog');
  assert.equal(classifyEvent({ type: 'narration', payload: { text: '正在找' } }), 'dialog');
  assert.equal(classifyEvent({ type: 'subagent_spawn', payload: { id: 's1' } }), 'action');
  assert.equal(classifyEvent({ type: 'peer_tool_call', payload: { tool: 'cam' } }), 'action');
  assert.equal(classifyEvent({ type: 'peer_tool_result', payload: { ok: true } }), 'action');
  assert.equal(classifyEvent({ type: 'peer_tool_result', payload: { ok: false, error: 'timeout' } }), 'error');
  assert.equal(classifyEvent({ type: 'mcp_result', payload: { result: '{"ok":true}' } }), 'debug');
  assert.equal(classifyEvent({ type: 'mcp_result', payload: { text: 'cam → ok', manual: true } }), 'action');
  assert.equal(classifyEvent({ type: 'mcp_result', payload: { result: 'Error: offline' } }), 'error');
  assert.equal(classifyEvent({ type: 'mcp_result', payload: { result: '{"ok":false,"error":"speaker offline"}' } }), 'error');
  assert.equal(classifyEvent({ type: 'mcp_result', payload: { result: 'anything', is_error: true } }), 'error');
  assert.equal(classifyEvent({ type: 'mcp_result', payload: { result: '[tts] 调用失败（-32000）：device busy' } }), 'error');
  assert.equal(classifyEvent({ type: 'project_stop_item', payload: { tool: 'tts', status: 'failed' } }), 'error');
  assert.equal(classifyEvent({ type: 'project_stop_item', payload: { tool: 'tts', status: 'stopped' } }), 'system');
  assert.equal(classifyEvent({ type: 'asr_background', payload: { text: '旁边声音' } }), 'system');
  assert.equal(classifyEvent({ type: 'steer_judge', payload: { verdict: 'ignore' } }), 'system');
  assert.equal(eventSubtype({ type: 'steer_judge', payload: { verdict: 'ignore' } }), 'system.judge');
  assert.equal(classifyEvent({ type: 'llm_request', payload: { round: 0 } }), 'debug');
  assert.equal(classifyEvent({ type: 'llm_usage', payload: {} }), 'debug');
  assert.equal(classifyEvent({ type: 'turn_end', payload: {} }), 'debug');
});

test('首次打开（无存储或存储损坏）默认开启 Dialog / Action / Alert 的全部子类型，且标签为英文', () => {
  assert.deepEqual(
    ACTIVITY_CATEGORIES.map((c) => c.label),
    ['Dialog', 'Action', 'Alert', 'System', 'Debug']);

  const fresh = loadFilterState(null);
  assert.deepEqual([...fresh.subtypes].sort(), [...DEFAULT_ACTIVITY_SUBTYPES].sort());
  assert.equal(categorySelectionState('dialog', fresh.subtypes), 'all');
  assert.equal(categorySelectionState('action', fresh.subtypes), 'all');
  assert.equal(categorySelectionState('error', fresh.subtypes), 'all');
  assert.equal(categorySelectionState('system', fresh.subtypes), 'none');
  assert.equal(categorySelectionState('debug', fresh.subtypes), 'none');

  const broken = loadFilterState('{not-valid-json');
  assert.deepEqual([...broken.subtypes].sort(), [...DEFAULT_ACTIVITY_SUBTYPES].sort());

  // 支持新格式（subtypes）持久化与恢复，以及部分选中状态（partial）
  const partialState = { subtypes: new Set(['dialog.input', 'dialog.reply', 'action.peer']), query: '' };
  const restoredPartial = loadFilterState(serializeFilterState(partialState));
  assert.equal(categorySelectionState('dialog', restoredPartial.subtypes), 'partial');
  assert.equal(categorySelectionState('action', restoredPartial.subtypes), 'partial');
  assert.equal(categorySelectionState('error', restoredPartial.subtypes), 'none');

  // 兼容旧版仅存 categories 的 localStorage 格式
  const legacy = loadFilterState(JSON.stringify({ categories: ['dialog', 'bogus'] }));
  assert.equal(categorySelectionState('dialog', legacy.subtypes), 'all');
  assert.equal(categorySelectionState('action', legacy.subtypes), 'none');

  const allState = { subtypes: new Set(ALL_ACTIVITY_SUBTYPES), query: '' };
  assert.equal(loadFilterState(serializeFilterState(allState)).subtypes.size, ALL_ACTIVITY_SUBTYPES.length);
});

test('子类型筛选可精确过滤同一大类下的细分事件', () => {
  const inputEntry = buildActivityEntry({ type: 'trigger', payload: { text: '你好' } });
  const thoughtEntry = buildActivityEntry({ type: 'agent_thought', payload: { text: '内部思考' } });
  const replyEntry = buildActivityEntry({
    type: 'agent_reply',
    mcp_id: 'tts',
    payload: { tool: 'mcp__tts__speak', text: '你好呀', args: { text: '你好呀' } },
  });
  const subagentEntry = buildActivityEntry({ type: 'subagent_spawn', payload: { id: 'sa-1', goal: '巡检' } });
  const peerEntry = buildActivityEntry({ type: 'peer_tool_call', payload: { peer: '天轶', tool: 'cam' } });

  assert.equal(eventSubtype(inputEntry.event), 'dialog.input');
  assert.equal(eventSubtype(thoughtEntry.event), 'dialog.thought');
  assert.equal(eventSubtype(replyEntry.event), 'dialog.reply');
  assert.equal(eventSubtype(subagentEntry.event), 'action.subagent');
  assert.equal(eventSubtype(peerEntry.event), 'action.peer');

  // 只勾选 Dialog 下的 INPUT + REPLY（隐藏 THOUGHT），以及 Action 下的 PEER（隐藏 SUBAGENT）
  const filter = { subtypes: new Set(['dialog.input', 'dialog.reply', 'action.peer']), query: '' };
  assert.equal(matchesActivityFilter(inputEntry, filter), true);
  assert.equal(matchesActivityFilter(replyEntry, filter), true);
  assert.equal(matchesActivityFilter(thoughtEntry, filter), false);
  assert.equal(matchesActivityFilter(peerEntry, filter), true);
  assert.equal(matchesActivityFilter(subagentEntry, filter), false);
});

test('默认筛选过滤掉调试与系统噪音，但保留对话、动作、告警与关键词搜索', () => {
  const concise = loadFilterState(null);
  const triggerEntry = buildActivityEntry({ type: 'trigger', payload: { text: '帮我拍张照' } });
  const replyEntry = buildActivityEntry({
    type: 'agent_reply',
    mcp_id: 'tts',
    payload: { tool: 'mcp__tts__speak', text: '拍好了', args: { text: '拍好了' } },
  });
  const replyAttemptEntry = buildActivityEntry({
    type: 'mcp_call',
    mcp_id: 'tts',
    payload: { tool: 'mcp__tts__speak', args: { text: '拍好了' }, reply_attempt: true },
  });
  const toolEntry = buildActivityEntry({
    type: 'mcp_call',
    mcp_id: 'cam',
    payload: { tool: 'mcp__cam__capture', args: { resolution: '720p' } },
  });
  const rawResultEntry = buildActivityEntry({
    type: 'mcp_result',
    mcp_id: 'cam',
    payload: { tool: 'mcp__cam__capture', result: '{"ok":true}' },
  });
  const errResultEntry = buildActivityEntry({
    type: 'mcp_result',
    mcp_id: 'cam',
    payload: { tool: 'mcp__cam__capture', result: 'Error: device busy' },
  });
  const bgEntry = buildActivityEntry({ type: 'asr_background', payload: { text: '路人聊天' } });
  const llmReqEntry = buildActivityEntry({ type: 'llm_request', payload: { round: 0 } });

  assert.equal(matchesActivityFilter(triggerEntry, concise), true);
  assert.equal(matchesActivityFilter(replyEntry, concise), true);
  assert.equal(matchesActivityFilter(replyAttemptEntry, concise), false);
  assert.equal(matchesActivityFilter(toolEntry, concise), true);
  assert.equal(matchesActivityFilter(errResultEntry, concise), true);
  assert.equal(matchesActivityFilter(rawResultEntry, concise), false);
  assert.equal(matchesActivityFilter(bgEntry, concise), false);
  assert.equal(matchesActivityFilter(llmReqEntry, concise), false);

  // 关键词搜索大小写不敏感，可按正文、工具名或 mcp_id 检索
  const searchFilter = { subtypes: concise.subtypes, query: 'CAPTURE' };
  assert.equal(matchesActivityFilter(toolEntry, searchFilter), true);
  assert.equal(matchesActivityFilter(replyEntry, searchFilter), false);
});

test('HTML 转义与详情格式化安全可靠', () => {
  assert.equal(
    escapeHtml('<event source="mic">a & b "c"</event>'),
    '&lt;event source=&quot;mic&quot;&gt;a &amp; b &quot;c&quot;&lt;/event&gt;');
  assert.equal(formatEventDetail({ type: 'turn_cancelled', payload: {} }), '');
  assert.ok(formatEventDetail({ type: 'mcp_call', payload: { tool: 'cam' } }).includes('"tool": "cam"'));
});

test('每次新对话/新任务/长间隔前自动分隔，但不误切同一轮输入', () => {
  const t0 = 1700000000;
  const trigger1 = buildActivityEntry({ type: 'trigger', ts: t0, payload: { text: '拍张照' } });
  const triggerDup = buildActivityEntry({ type: 'trigger', ts: t0 + 0.5, payload: { text: '拍张照' } });
  const action1 = buildActivityEntry({ type: 'mcp_call', ts: t0 + 2, payload: { tool: 'mcp__cam__capture' } });
  const reply1 = buildActivityEntry({ type: 'agent_reply', ts: t0 + 5, payload: { tool: 'mcp__tts__speak', text: '好了' } });
  const subagent = buildActivityEntry({ type: 'subagent_spawn', ts: t0 + 8, payload: { id: 'sa-1', goal: '巡检' } });
  const trigger2 = buildActivityEntry({ type: 'trigger', ts: t0 + 12, payload: { text: '二楼怎么样' } });
  const laterAction = buildActivityEntry({ type: 'mcp_call', ts: t0 + 50, payload: { tool: 'mcp__cam__capture' } });

  // 第一条之前不加分隔线
  assert.equal(needsActivityDivider(null, trigger1), false);
  // 同一轮的重复 trigger（如 channel + llm 连续推送）不拆开
  assert.equal(needsActivityDivider(trigger1, triggerDup), false);
  // 同一轮内部步骤之间不加分隔线
  assert.equal(needsActivityDivider(trigger1, action1), false);
  assert.equal(needsActivityDivider(action1, reply1), false);
  // 新子代理任务前加分隔线
  assert.equal(needsActivityDivider(reply1, subagent), true);
  // 新一轮用户触发前加分隔线
  assert.equal(needsActivityDivider(subagent, trigger2), true);
  // 即使没有 trigger（例如仅勾选 Action），超过 30 秒空闲间隔也自然隔开
  assert.equal(needsActivityDivider(action1, laterAction), true);
});
