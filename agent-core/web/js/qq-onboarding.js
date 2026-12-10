import { openQROnboarding } from './qr-onboarding.js';

const statusText = {
  starting: '正在向腾讯 QQ 请求二维码…',
  waiting: '请使用 QQ 扫码创建并连接 QQ 机器人',
  configuring: '已授权，正在保存 QQ 渠道…',
  gateway_pending: '渠道已保存，正在连接 QQ Gateway。',
  canvas_pending: 'QQ Gateway 已连接。在 Canvas 开启智能控制后，消息才能进入助手。',
  canvas_setup: '渠道已保存。请在 Canvas 把 QQ 输入和回复卡片连接到同一个 Decision Core。',
  connected: 'QQ 已连接，Canvas 消息输入已就绪。',
  expired: '二维码已过期，请重新扫码。',
  failed: '无法完成 QQ 连接，请检查网络后重试。',
  cancelled: '已取消扫码。',
};
const finalStates = new Set(['connected', 'expired', 'failed', 'cancelled']);

async function request(action, sessionId) {
  const response = await fetch('/api/channel/qq/qr/' + action, {
    method: 'POST',
    cache: 'no-store',
    keepalive: action === 'cancel',
    ...(sessionId ? {
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    } : {}),
  });
  if (!response.ok) throw new Error(response.status === 403
    ? '请先启用 Dashboard 身份验证。' : statusText.failed);
  return response.json();
}

export function openQQOnboarding(container, onClose) {
  return openQROnboarding(container, {
    className: 'channel-qq-onboarding',
    qrAlt: 'QQ 连接二维码',
    statusText, finalStates, request,
  }, onClose);
}
