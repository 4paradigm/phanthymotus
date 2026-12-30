/**
 * payments.test.mjs — Unit tests for pure UI helpers in web/js/payments.js.
 *
 * Run: cd agent-core && node --test "web/js/payments.test.mjs"
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  canManualRefundOrder,
  escapeHtml,
  formatTimestamp,
  formatYuan,
  isOrderQrVisible,
  isOrderReconcilable,
  statusBadgeClass,
} from './payments.js';

test('formatYuan formats fen accurately and handles unpriced inputs', () => {
  assert.equal(formatYuan(0), '¥0.00');
  assert.equal(formatYuan(1), '¥0.01');
  assert.equal(formatYuan(1850), '¥18.50');
  assert.equal(formatYuan('2500'), '¥25.00');
  assert.equal(formatYuan(null), '未定价');
  assert.equal(formatYuan(undefined), '未定价');
  assert.equal(formatYuan(''), '未定价');
  assert.equal(formatYuan('not-a-number'), '未定价');
});

test('escapeHtml neutralizes HTML and attribute injection characters', () => {
  assert.equal(escapeHtml('<script>"a"&\'b\'</script>'), '&lt;script&gt;&quot;a&quot;&amp;&#39;b&#39;&lt;/script&gt;');
  assert.equal(escapeHtml(null), '');
  assert.equal(escapeHtml(undefined), '');
});

test('statusBadgeClass maps order FSM states to visual severities', () => {
  assert.equal(statusBadgeClass('FULFILLED'), 'ok');
  assert.equal(statusBadgeClass('PAID_QUEUED'), 'ok');
  assert.equal(statusBadgeClass('AWAITING_PAYMENT'), 'warn');
  assert.equal(statusBadgeClass('PENDING_CHANGE_CONFIRM'), 'warn');
  assert.equal(statusBadgeClass('DISPATCHING'), 'warn');
  assert.equal(statusBadgeClass('FULFILLING'), 'warn');
  assert.equal(statusBadgeClass('REFUND_MANUAL'), 'err');
  assert.equal(statusBadgeClass('MANUAL_REVIEW'), 'err');
  assert.equal(statusBadgeClass('LATE_PAID'), 'err');
  assert.equal(statusBadgeClass('CANCELLED'), 'muted');
  assert.equal(statusBadgeClass('REFUNDED'), 'muted');
  assert.equal(statusBadgeClass('UNKNOWN'), 'muted');
});

test('canManualRefundOrder reflects remaining refundable balance only', () => {
  assert.equal(canManualRefundOrder({ paid_fen: 1800, refunded_fen: 0 }), true);
  assert.equal(canManualRefundOrder({ paid_fen: 1800, refunded_fen: 900 }), true);
  assert.equal(canManualRefundOrder({ paid_fen: 1800, refunded_fen: 1800 }), false);
  assert.equal(canManualRefundOrder({ paid_fen: 0, refunded_fen: 0 }), false);
  assert.equal(canManualRefundOrder(null), false);
});

test('isOrderQrVisible and isOrderReconcilable match FSM phases', () => {
  assert.equal(isOrderQrVisible('AWAITING_PAYMENT'), true);
  assert.equal(isOrderQrVisible('PENDING_CHANGE_CONFIRM'), true);
  assert.equal(isOrderQrVisible('PAID_QUEUED'), false);
  assert.equal(isOrderQrVisible('CANCELLED'), false);

  assert.equal(isOrderReconcilable('NEEDS_RECONCILIATION'), true);
  assert.equal(isOrderReconcilable('DISPATCHING'), true);
  assert.equal(isOrderReconcilable('CLOSING'), true);
  assert.equal(isOrderReconcilable('FULFILLING'), true);
  assert.equal(isOrderReconcilable('REFUNDING'), true);
  assert.equal(isOrderReconcilable('PARTIAL_REFUNDING'), true);
  assert.equal(isOrderReconcilable('FULFILLED'), false);
  assert.equal(isOrderReconcilable('AWAITING_PAYMENT'), false);
});

test('formatTimestamp returns dash for falsy timestamps and non-empty string for epoch seconds', () => {
  assert.equal(formatTimestamp(0), '-');
  assert.equal(formatTimestamp(null), '-');
  assert.ok(formatTimestamp(1735540000).length > 5);
});
