const qrPrefix = 'data:image/svg+xml;base64,';

export function openQROnboarding(container, {
  className, qrAlt, statusText, finalStates, request,
}, onClose) {
  container.innerHTML = `
    <div class="${className}">
      <p role="status"></p>
      <img alt="${qrAlt}" hidden width="196" height="196" />
      <div class="channel-form-actions">
        <button class="btn-primary" type="button" data-retry hidden>重新扫码</button>
        <button class="btn-ghost" type="button" data-close>取消</button>
      </div>
    </div>`;
  const label = container.querySelector('[role=status]');
  const image = container.querySelector('img');
  const retry = container.querySelector('[data-retry]');
  const button = container.querySelector('[data-close]');
  let sessionId;
  let timer;
  let closed = false;

  function render(value) {
    label.textContent = statusText[value.status] || statusText.failed;
    retry.hidden = !['expired', 'failed', 'cancelled'].includes(value.status);
    button.textContent = value.channel_id || finalStates.has(value.status) ? '关闭' : '取消';
    image.hidden = !(value.status === 'waiting' && value.qr_data_url?.startsWith(qrPrefix));
    if (image.hidden) image.removeAttribute('src');
    else image.src = value.qr_data_url;
    if (!finalStates.has(value.status)) timer = setTimeout(() => advance('status'), 1500);
  }

  async function advance(action) {
    retry.hidden = true;
    try {
      const value = await request(action, action === 'start' ? undefined : sessionId);
      sessionId = value.session_id;
      if (closed) {
        await request('cancel', sessionId);
        return;
      }
      render(value);
    } catch (error) {
      if (!closed) {
        label.textContent = error.message;
        image.hidden = true;
        image.removeAttribute('src');
        retry.hidden = false;
      }
    }
  }

  function cancel() {
    if (closed) return;
    closed = true;
    clearTimeout(timer);
    window.removeEventListener('pagehide', cancel);
    if (sessionId) request('cancel', sessionId).catch(() => {});
    onClose();
  }

  retry.onclick = async () => {
    retry.hidden = true;
    if (sessionId) await request('cancel', sessionId).catch(() => {});
    if (!closed) {
      label.textContent = statusText.starting;
      advance('start');
    }
  };
  button.onclick = cancel;
  window.addEventListener('pagehide', cancel, { once: true });
  label.textContent = statusText.starting;
  advance('start');
  return cancel;
}
