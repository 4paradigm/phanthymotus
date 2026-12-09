const HEADER_BYTES = 17;
const POINT_BYTES = 12;

function readActiveMap(view, count) {
  const end = HEADER_BYTES + count * POINT_BYTES;
  if (!count || !(view.getUint8(12) & 4) || end + 4 > view.byteLength) return null;
  const length = view.getUint32(end, true);
  if (end + 4 + length !== view.byteLength) return null;
  try {
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(view.buffer, end + 4, length)));
    if (meta.version === 3 && meta.relocalize === true && meta.active_map &&
        Number.isInteger(meta.map_points) && meta.map_points > 0 && meta.map_points <= count) {
      return { name: meta.active_map, count: meta.map_points, view };
    }
  } catch {
    // Invalid optional metadata does not affect map viewing.
  }
  return null;
}

function mapProjection({ view, count }, width, height) {
  const points = [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < count; i++) {
    const offset = HEADER_BYTES + i * POINT_BYTES;
    const x = view.getFloat32(offset, true), y = view.getFloat32(offset + 4, true);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    points.push([x, y]);
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  }
  if (!points.length || width <= 32 || height <= 32) return null;
  const scale = Math.min((width - 32) / Math.max(1, maxX - minX),
                         (height - 32) / Math.max(1, maxY - minY));
  const left = (width - (maxX + minX) * scale) / 2;
  const top = (height + (maxY + minY) * scale) / 2;
  return {
    points,
    toScreen: (x, y) => [left + x * scale, top - y * scale],
    toMap: (x, y) => ({ x: (x - left) / scale, y: (top - y) / scale }),
  };
}

function element(tag, parent, text) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  parent.appendChild(node);
  return node;
}

function button(parent, label, click) {
  const node = element('button', parent, label);
  node.type = 'button';
  node.className = 'btn btn-sm';
  node.addEventListener('click', click);
  return node;
}

export class MapRelocalization {
  constructor(container, mcpId) {
    this.container = container;
    this.mcpId = mcpId;
  }

  onFrame(view, count) {
    const frame = this.mcpId && this.mcpId !== 'dashboard' && readActiveMap(view, count);
    if (this.frame?.name !== frame?.name) this.panel?.remove();
    this.frame = frame;
    if (!this.open && frame) {
      this.open = button(this.container, '重定位', () => this.pick());
      this.open.style.cssText = 'position:absolute;top:8px;left:8px;z-index:10';
    }
    if (this.open) this.open.style.display = frame ? '' : 'none';
  }

  pick() {
    if (!this.frame || this.panel?.isConnected) return;
    const width = this.container.clientWidth, height = this.container.clientHeight - 56;
    // Freeze the map while picking so updates cannot shift the selected pose.
    const { name } = this.frame;
    const map = mapProjection(this.frame, width, height);
    if (!map) return;
    const panel = this.panel = element('div', this.container);
    panel.style.cssText = 'position:absolute;inset:0;z-index:11;background:#101820;color:#fff;display:flex;flex-direction:column';
    const canvas = element('canvas', panel);
    canvas.width = width;
    canvas.height = height;
    canvas.style.cssText = 'width:100%;flex:1;min-height:0;cursor:crosshair;touch-action:none';
    const footer = element('div', panel);
    footer.style.cssText = 'display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:6px';
    const status = element('span', footer, '停车后，从当前位置拖向车头方向');
    status.setAttribute('role', 'status');
    let drag, pose;
    const confirm = button(footer, '确认重定位', async () => {
      if (!pose || this.frame?.name !== name || confirm.disabled) return;
      confirm.disabled = close.disabled = true;
      status.textContent = '等待底盘确认…';
      try {
        await this.submit(name, pose);
        status.textContent = '定位已确认';
      } catch (error) {
        status.textContent = error.message;
        confirm.disabled = false;
      } finally {
        close.disabled = false;
      }
    });
    confirm.disabled = true;
    const close = button(footer, '关闭', () => panel.remove());

    const background = document.createElement('canvas');
    background.width = width;
    background.height = height;
    const grid = background.getContext('2d');
    grid.fillStyle = '#9fb6cb';
    for (const [x, y] of map.points) grid.fillRect(...map.toScreen(x, y), 2, 2);
    const ctx = canvas.getContext('2d');
    const redraw = (tail, tip) => {
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(background, 0, 0);
      if (!tail || !tip) return;
      ctx.save();
      ctx.translate(...tip);
      ctx.rotate(Math.atan2(tip[1] - tail[1], tip[0] - tail[0]));
      ctx.strokeStyle = '#55d9a4';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(-Math.hypot(tip[0] - tail[0], tip[1] - tail[1]), 0);
      ctx.lineTo(0, 0);
      ctx.lineTo(-8, -5);
      ctx.moveTo(0, 0);
      ctx.lineTo(-8, 5);
      ctx.stroke();
      ctx.restore();
    };
    const position = (event) => {
      const rect = canvas.getBoundingClientRect();
      return [(event.clientX - rect.left) * width / rect.width,
              (event.clientY - rect.top) * height / rect.height];
    };
    canvas.addEventListener('pointerdown', event => {
      if (event.button !== 0 || drag || close.disabled) return;
      drag = { id: event.pointerId, tail: position(event) };
      pose = null;
      confirm.disabled = true;
      canvas.setPointerCapture(drag.id);
      redraw();
    });
    canvas.addEventListener('pointermove', event => {
      if (drag?.id === event.pointerId) redraw(drag.tail, position(event));
    });
    canvas.addEventListener('pointerup', event => {
      if (drag?.id !== event.pointerId) return;
      const { tail } = drag, tip = position(event);
      drag = null;
      if (Math.hypot(tip[0] - tail[0], tip[1] - tail[1]) < 6) {
        redraw();
        status.textContent = '拖动以设置车头方向';
        return;
      }
      const start = map.toMap(...tail), end = map.toMap(...tip);
      pose = { ...start, yaw: Math.atan2(end.y - start.y, end.x - start.x) };
      redraw(tail, tip);
      confirm.disabled = false;
      status.textContent = '请确认车身位置和朝向';
    });
    canvas.addEventListener('lostpointercapture', () => {
      if (!drag) return;
      drag = null;
      redraw();
    });
    redraw();
  }

  async submit(mapName, pose) {
    const response = await fetch('/api/mcp/' + encodeURIComponent(this.mcpId) + '/call?timeout_s=20', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool: 'controlled_spatial', arguments: { action: 'relocalize', map_name: mapName, ...pose } }),
    });
    const json = await response.json();
    if (!response.ok || json.code !== 200) throw new Error(json.detail || json.message || '重定位请求失败');
    let result = json.data?.result ?? json.data;
    if (Array.isArray(result)) result = result[0]?.text;
    if (typeof result === 'string') result = JSON.parse(result);
    if (result?.status !== 'localized' || result.map_name !== mapName) {
      throw new Error(result?.error || '底盘未确认定位');
    }
  }
}
