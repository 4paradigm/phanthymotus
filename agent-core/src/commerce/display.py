"""Order display projection, x-hooks dispatch (PR #1100 avatar_screen), /ws/motus, ROS2 bus, and channel QR delivery."""

from __future__ import annotations

import asyncio
import json
import os
import re
import struct
import tempfile
import time
import zlib
from typing import Any, Coroutine

# Track already-dispatched channel QRs by out_trade_no (insertion-ordered FIFO eviction)
# to prevent duplicate chat messages without ever clearing still-active orders.
_sent_channel_qrs: dict[str, None] = {}
_inflight_channel_qrs: set[str] = set()
# Strong references to background tasks so they cannot be garbage-collected mid-flight
_bg_tasks: set[asyncio.Task] = set()


def _spawn_bg(coro: Coroutine[Any, Any, Any], *, label: str) -> asyncio.Task:
    task = asyncio.create_task(coro, name=f'commerce-display:{label}')
    _bg_tasks.add(task)

    def _done(t: asyncio.Task) -> None:
        _bg_tasks.discard(t)
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            print(f'[commerce/display] background task {label} failed: {exc}')

    task.add_done_callback(_done)
    return task


def _encode_gray_png(matrix: list[list[bool]], *, scale: int = 8) -> bytes:
    """Pure-stdlib 8-bit grayscale PNG encoder for a QR boolean matrix (no Pillow required)."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    width = cols * scale
    height = rows * scale
    raw = bytearray()
    for row in matrix:
        scanline = bytearray(1 + width)  # filter byte 0 + pixel bytes
        offset = 1
        for cell in row:
            px = 0x00 if cell else 0xFF
            scanline[offset:offset + scale] = bytes((px,)) * scale
            offset += scale
        for _ in range(scale):
            raw.extend(scanline)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)

    ihdr = struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', ihdr) + _chunk(b'IDAT', idat) + _chunk(b'IEND', b'')


_last_qr_render_err: str | None = None


def render_qr_png_bytes(qr_url: str) -> bytes | None:
    """Render QR URL to PNG bytes using `qrcode` + stdlib zlib (logs on error-state transitions)."""
    global _last_qr_render_err
    try:
        import qrcode  # type: ignore[import-not-found]
        qr = qrcode.QRCode(border=4)
        qr.add_data(qr_url)
        qr.make(fit=True)
        out = _encode_gray_png(qr.get_matrix(), scale=8)
        _last_qr_render_err = None
        return out
    except Exception as exc:
        err_key = f'{type(exc).__name__}: {exc}'
        if _last_qr_render_err != err_key:
            _last_qr_render_err = err_key
            print(f'[commerce/display] WARNING: QR PNG rendering unavailable (falling back to payment URL text): {err_key}')
        return None


def build_order_view(order: dict[str, Any], provider: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the standardized OrderView payload (RFC §6.1) for avatar_screen, /ws/motus, and dashboard."""
    attempt = order.get('active_attempt')
    pending = order.get('pending_change')
    is_mock = bool(provider and provider.get('provider_type') == 'mock')
    merchant_name = (provider or {}).get('merchant_display_name') or 'PhanthyMotus 商户'
    provider_label = (provider or {}).get('display_name') or order.get('provider_id', '')

    view: dict[str, Any] = {
        'order_id': order['id'],
        'display_code': order.get('display_code') or order['id'][-4:].upper(),
        'merchant_name': merchant_name,
        'status': order['status'],
        'is_mock': is_mock,
        'currency': order.get('currency', 'CNY'),
        'total_fen': int(order['total_fen']),
        'paid_fen': int(order.get('paid_fen', 0)),
        'refunded_fen': int(order.get('refunded_fen', 0)),
        'mcp_id': order['mcp_id'],
        'tool_name': order['tool_name'],
        'cashier_card_id': order['cashier_card_id'],
        'provider_id': order['provider_id'],
        'origin_channel': order.get('origin_channel', 'voice'),
        'expires_at': order.get('expires_at', 0),
        'created_at': order.get('created_at', 0),
        'updated_at': order.get('updated_at', 0),
        'items': [
            {
                'item_key': it['item_key'],
                'sku_id': it['sku_id'],
                'name': it['name'],
                'qty': int(it['qty']),
                'unit_price_fen': int(it['unit_price_fen']),
                'subtotal_fen': int(it['subtotal_fen']),
                'allocated_paid_fen': int(it['allocated_paid_fen']),
                'fulfill_status': it.get('fulfill_status', 'PENDING'),
                'refund_status': it.get('refund_status', 'NONE'),
                'vendor_ref': it.get('vendor_ref') or '',
            }
            for it in (order.get('items') or [])
        ],
    }

    if attempt:
        view['payment'] = {
            'out_trade_no': attempt['out_trade_no'],
            'qr_code_url': attempt['qr_code_url'],
            'qr_render_mode': attempt.get('qr_render_mode') or 'encode_qr',
            'provider_label': provider_label,
            'attempt_status': attempt['status'],
            'expires_at': attempt['expires_at'],
        }
    else:
        view['payment'] = None

    if pending and pending.get('status') == 'PENDING':
        preview = pending.get('quoted_preview') or {}
        # Never broadcast confirm_token on public display / DDS / WS channels; keep capability
        # token strictly on the payment_cashier return value for cross-turn LLM confirmation.
        view['pending_change'] = {
            'has_pending_change': True,
            'change_type': pending['change_type'],
            'summary_text': pending['summary_text'],
            'new_total_fen': preview.get('total_fen'),
            'expires_at': pending['expires_at'],
        }
    else:
        view['pending_change'] = None

    return view


async def _deliver_channel_qr_if_needed(view: dict[str, Any]) -> None:
    """When an order originated from Feishu/WeCom/Telegram/Slack, push QR PNG directly to that chat."""
    if view.get('status') != 'AWAITING_PAYMENT':
        return
    origin = str(view.get('origin_channel') or '')
    if not origin.startswith('channel:'):
        return
    payment = view.get('payment') or {}
    qr_url = str(payment.get('qr_code_url') or '')
    qr_render_mode = str(payment.get('qr_render_mode') or 'encode_qr')
    out_trade_no = str(payment.get('out_trade_no') or '')
    if not qr_url or not out_trade_no or out_trade_no in _sent_channel_qrs or out_trade_no in _inflight_channel_qrs:
        return
    parts = origin.split(':', 2)
    if len(parts) < 3 or not parts[1] or not parts[2]:
        return
    channel_id, source_message_id = parts[1], parts[2]
    _inflight_channel_qrs.add(out_trade_no)

    def _fetch_qr_image_bytes(image_url: str) -> bytes | None:
        """Download a vendor-hosted PNG QR image directly (NEVER double-encode image_url into a QR)."""
        from urllib.parse import urlparse
        from urllib.request import Request, urlopen
        parsed = urlparse(image_url)
        if parsed.scheme != 'https' or not parsed.hostname:
            return None
        try:
            req = Request(image_url, headers={'User-Agent': 'PhanthyMotus/1.0'})
            with urlopen(req, timeout=10) as resp:
                data = resp.read(512 * 1024 + 1)
                if not data or len(data) > 512 * 1024:
                    return None
                return data
        except Exception as exc:
            print(f'[commerce/display] WARNING: failed to fetch hosted QR image ({exc}); falling back to URL text')
            return None

    def _write_qr_png() -> str | None:
        png_bytes = _fetch_qr_image_bytes(qr_url) if qr_render_mode == 'image_url' else render_qr_png_bytes(qr_url)
        if not png_bytes:
            return None
        safe_id = re.sub(r'[^A-Za-z0-9_-]', '_', out_trade_no)[:64]
        base_dir = '/tmp' if os.path.isdir('/tmp') and os.access('/tmp', os.W_OK) else tempfile.gettempdir()
        fd, out_path = tempfile.mkstemp(prefix=f'motus_pay_qr_{safe_id}_', suffix='.png', dir=base_dir)
        owned = True
        try:
            os.fchmod(fd, 0o600)
            owned = False
            with os.fdopen(fd, 'wb') as fh:
                fh.write(png_bytes)
        except BaseException:
            if owned:
                os.close(fd)
            try:
                os.unlink(out_path)
            except OSError:
                pass
            raise
        return out_path

    png_path = await asyncio.to_thread(_write_qr_png)
    try:
        from channel.manager import manager as channel_manager
        items_txt = '、'.join(f'{it["name"]}×{it["qty"]}' for it in view.get('items', []))
        yuan = f'¥{int(view["total_fen"]) / 100:.2f}'
        caption = (
            f'【{view["merchant_name"]}】取餐号 {view["display_code"]}\n'
            f'商品：{items_txt}\n'
            f'应付：{yuan}（请在超时前扫码付款，付款后将自动制作）'
        )
        if png_path:
            await channel_manager.send_to_channel(
                channel_id=channel_id,
                text=caption,
                files=[{'path': png_path, 'caption': f'订单 {view["display_code"]} 付款码'}],
                source_message_id=source_message_id,
            )
        else:
            await channel_manager.send_to_channel(
                channel_id=channel_id,
                text=f'{caption}\n付款链接：{qr_url}',
                files=[],
                source_message_id=source_message_id,
            )
        # Mark sent ONLY after channel_manager.send_to_channel succeeds so transient failures retry cleanly.
        _sent_channel_qrs[out_trade_no] = None
        while len(_sent_channel_qrs) > 512:
            _sent_channel_qrs.pop(next(iter(_sent_channel_qrs)), None)
    except Exception as exc:
        print(f'[commerce/display] channel QR delivery failed ({channel_id}): {exc}')
    finally:
        _inflight_channel_qrs.discard(out_trade_no)
        if png_path:
            try:
                os.unlink(png_path)
            except OSError:
                pass


async def publish_order_update(order: dict[str, Any], provider: dict[str, Any] | None = None) -> dict[str, Any]:
    """Broadcast order update to avatar_screen (x-hooks), /ws/motus, ROS2 topic, and chat channel."""
    view = build_order_view(order, provider)

    # 1. Dashboard / Monitor live stream
    try:
        from api.motus_stream import push_event
        await push_event({
            'type': 'order_updated',
            'mcp_id': 'agentcore',
            'payload': view,
        })
    except Exception:
        pass

    # 2. ROS2 bus topic for canvas "📡 查看订单流"
    try:
        import ros2_bridge
        if getattr(ros2_bridge, '_node_main', None) is not None:
            ros2_bridge.publish('/payment/orders', json.dumps(view, ensure_ascii=False))
    except Exception:
        pass

    # 3. Hidden system hook -> PR #1100 phanthy/office avatar_screen payment QR overlay
    try:
        import hooks
        if hooks.has_bindings('on_order_updated'):
            _spawn_bg(hooks.fire('on_order_updated', extra_params=view), label='hook:on_order_updated')
    except Exception:
        pass

    # 4. Direct chat channel QR push when ordered via Feishu/WeCom/Telegram/Slack
    _spawn_bg(_deliver_channel_qr_if_needed(view), label='channel_qr')

    return view


async def publish_order_closed(order_id: str, status: str) -> None:
    payload = {'order_id': order_id, 'status': status, 'ts': time.time()}
    try:
        import hooks
        if hooks.has_bindings('on_order_closed'):
            _spawn_bg(hooks.fire('on_order_closed', extra_params=payload), label='hook:on_order_closed')
    except Exception:
        pass


async def publish_payment_alert(level: str, message: str, details: dict[str, Any] | None = None) -> None:
    """Broadcast urgent payment/circuit-breaker alert to dashboard (never to customer screen)."""
    try:
        from api.motus_stream import push_event
        await push_event({
            'type': 'payment_alert',
            'mcp_id': 'agentcore',
            'payload': {
                'level': level,
                'message': message,
                'details': details or {},
                'ts': time.time(),
            },
        })
    except Exception:
        pass
