import { openQROnboarding } from './qr-onboarding.js';

const statusText = {
  starting: '正在向企业微信请求二维码…',
  waiting: '请使用企业微信扫码，确认创建机器人并授权',
  configuring: '已授权，正在保存企业微信渠道…',
  connecting: '渠道已保存，正在连接企业微信…',
  connected: '企业微信已连接。请在 Canvas 配置渠道输入和回复卡片。',
  saved: '渠道已保存，但连接未成功，请在渠道列表检查状态或重试。',
  duplicate: '该机器人已配置，请检查已有企业微信渠道。',
  id_conflict: '渠道 ID 已被使用，请关闭后使用其他 ID 重新扫码。',
  expired: '二维码已过期，请重新扫码。',
  failed: '无法完成企业微信扫码授权，请查看日志或使用手动配置。',
  cancelled: '已取消扫码。',
};
const finalStates = new Set(['connected', 'saved', 'duplicate', 'id_conflict', 'expired', 'failed', 'cancelled']);

async function request(action, body) {
  const response = await fetch('/api/channel/wecom/qr/' + action, {
    method: 'POST',
    cache: 'no-store',
    keepalive: action === 'cancel',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(response.status === 403 ? '请先启用 Dashboard 身份验证。'
      : typeof error.detail === 'string' ? error.detail : statusText.failed);
  }
  return response.json();
}

export function openWecomOnboarding(container, channelId, onClose) {
  return openQROnboarding(container, {
    className: 'channel-wecom-onboarding',
    qrAlt: '企业微信连接二维码',
    statusText, finalStates,
    request: (action, sessionId) => request(action, action === 'start'
      ? { channel_id: channelId } : { session_id: sessionId }),
  }, onClose);
}
