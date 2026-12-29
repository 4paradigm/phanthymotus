"""Order display projection, x-hooks dispatch (PR #1100 avatar_screen), /ws/motus, ROS2 bus, and channel QR delivery."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
from typing import Any

# Track already-dispatched channel QRs by out_trade_no to prevent duplicate chat messages
_sent_channel_qrs: set[str] = set()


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
            'provider_label': provider_label,
            'attempt_status': attempt['status'],
            'expires_at': attempt['expires_at'],
        }
    else:
        view['payment'] = None

    if pending and pending.get('status') == 'PENDING':
        preview = pending.get('quoted_preview') or {}
        view['pending_change'] = {
            'confirm_token': pending['confirm_token'],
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
    out_trade_no = str(payment.get('out_trade_no') or '')
    if not qr_url or not out_trade_no or out_trade_no in _sent_channel_qrs:
        return
    parts = origin.split(':', 2)
    if len(parts) < 3 or not parts[1] or not parts[2]:
        return
    channel_id, source_message_id = parts[1], parts[2]
    _sent_channel_qrs.add(out_trade_no)
    if len(_sent_channel_qrs) > 512:
        _sent_channel_qrs.clear()

    def _render_qr_png() -> str | None:
        try:
            import qrcode  # type: ignore[import-not-found]
            img = qrcode.make(qr_url)
            safe_id = re.sub(r'[^A-Za-z0-9_-]', '_', out_trade_no)[:64]
            base_dir = '/tmp' if os.path.isdir('/tmp') and os.access('/tmp', os.W_OK) else tempfile.gettempdir()
            out_path = os.path.join(base_dir, f'motus_pay_qr_{safe_id}.png')
            img.save(out_path)
            return out_path
        except Exception:
            return None

    png_path = await asyncio.to_thread(_render_qr_png)
    if not png_path:
        return
    try:
        from channel.manager import manager as channel_manager
        items_txt = '、'.join(f'{it["name"]}×{it["qty"]}' for it in view.get('items', []))
        yuan = f'¥{int(view["total_fen"]) / 100:.2f}'
        caption = (
            f'【{view["merchant_name"]}】取餐号 {view["display_code"]}\n'
            f'商品：{items_txt}\n'
            f'应付：{yuan}（请在超时前扫码付款，付款后将自动制作）'
        )
        await channel_manager.send_to_channel(
            channel_id=channel_id,
            text=caption,
            files=[{'path': png_path, 'caption': f'订单 {view["display_code"]} 付款码'}],
            source_message_id=source_message_id,
        )
    except Exception as exc:
        print(f'[commerce/display] channel QR delivery failed ({channel_id}): {exc}')
    finally:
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
            asyncio.create_task(hooks.fire('on_order_updated', extra_params=view))
    except Exception:
        pass

    # 4. Direct chat channel QR push when ordered via Feishu/WeCom/Telegram/Slack
    asyncio.create_task(_deliver_channel_qr_if_needed(view))

    return view


async def publish_order_closed(order_id: str, status: str) -> None:
    payload = {'order_id': order_id, 'status': status, 'ts': time.time()}
    try:
        import hooks
        if hooks.has_bindings('on_order_closed'):
            asyncio.create_task(hooks.fire('on_order_closed', extra_params=payload))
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
