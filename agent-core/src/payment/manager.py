"""PaymentManager — provider CRUD, credential isolation, health checks, adapter factory."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from payment import vault
from payment.adapter import (
    DEFAULT_RISK_LIMITS,
    PROVIDER_SCHEMAS,
    HealthCheckResult,
    PaymentAdapter,
    ProviderConfigError,
    is_mock_payment_allowed,
    non_secret_keys_for,
    secret_keys_for,
    validate_provider_fields,
)
from payment.adapters import ADAPTER_CLASSES


_ID_RE = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$')


def _normalize_risk_limits(raw: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_RISK_LIMITS)
    if not isinstance(raw, dict):
        return out
    if 'auto_refund_enabled' in raw:
        out['auto_refund_enabled'] = bool(raw['auto_refund_enabled'])
    for int_key, lo, hi in (
        ('max_single_auto_refund_fen', 100, 1_000_000),
        ('max_window_auto_refunds', 1, 100),
        ('window_seconds', 60, 86400),
        ('max_daily_auto_refund_fen', 100, 10_000_000),
    ):
        if int_key in raw and raw[int_key] is not None:
            val = int(raw[int_key])
            if val < lo or val > hi:
                raise ProviderConfigError(f'{int_key} must be within [{lo}, {hi}]')
            out[int_key] = val
    if 'poll_interval_s' in raw and raw['poll_interval_s'] is not None:
        val_f = float(raw['poll_interval_s'])
        if val_f < 0.5 or val_f > 30.0:
            raise ProviderConfigError('poll_interval_s must be within [0.5, 30.0]')
        out['poll_interval_s'] = val_f
    return out


class PaymentManager:
    """Manages configured payment & commerce providers backed by CommerceStore + 0600 secrets."""

    def __init__(self, store=None, driver_caller=None):
        self._store = store
        self._driver_caller = driver_caller

    def _get_store(self):
        if self._store is None:
            from commerce.store import commerce_store
            self._store = commerce_store
        return self._store

    def list_schemas(self) -> dict[str, Any]:
        """Return provider schemas, hiding Mock unless ALLOW_MOCK_PAYMENT=1."""
        mock_ok = is_mock_payment_allowed()
        out = {}
        for ptype, schema in PROVIDER_SCHEMAS.items():
            if ptype == 'mock' and not mock_ok:
                continue
            out[ptype] = schema
        return out

    def _present_provider(self, row: dict[str, Any]) -> dict[str, Any]:
        ptype = row['provider_type']
        sec_keys = secret_keys_for(ptype)
        flags = vault.configured_secret_flags(row['id'], sec_keys)
        return {
            'id': row['id'],
            'provider_type': ptype,
            'display_name': row['display_name'],
            'merchant_display_name': row['merchant_display_name'],
            'enabled': bool(row['enabled']),
            'is_default': bool(row['is_default']),
            'is_mock': ptype == 'mock',
            'config': dict(row.get('config') or {}),
            'risk_limits': dict(row.get('risk_limits') or DEFAULT_RISK_LIMITS),
            'secret_configured': flags,
            'all_secrets_configured': all(flags.values()) if flags else True,
            'last_health_ok': row.get('last_health_ok'),
            'last_health_message': row.get('last_health_message') or '',
            'last_health_at': row.get('last_health_at'),
            'created_at': row.get('created_at'),
            'updated_at': row.get('updated_at'),
        }

    def list_providers(self) -> list[dict[str, Any]]:
        rows = self._get_store().list_providers()
        return [self._present_provider(r) for r in rows]

    def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        row = self._get_store().get_provider(provider_id)
        return self._present_provider(row) if row else None

    def add_provider(
        self,
        *,
        provider_id: str,
        provider_type: str,
        display_name: str,
        merchant_display_name: str,
        config: dict[str, Any] | None = None,
        secrets: dict[str, str] | None = None,
        risk_limits: dict[str, Any] | None = None,
        enabled: bool = True,
        is_default: bool = False,
    ) -> dict[str, Any]:
        pid = str(provider_id or '').strip()
        if not _ID_RE.fullmatch(pid):
            raise ProviderConfigError('provider id must match ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$')
        if provider_type not in PROVIDER_SCHEMAS:
            raise ProviderConfigError(f'Unknown provider_type: {provider_type}')
        if not str(display_name or '').strip():
            raise ProviderConfigError('display_name is required')
        if not str(merchant_display_name or '').strip():
            raise ProviderConfigError('merchant_display_name is required')

        store = self._get_store()
        if store.get_provider(pid) is not None:
            raise ProviderConfigError(f'Provider already exists: {pid}')

        raw_cfg = dict(config or {})
        raw_sec = dict(secrets or {})
        sec_keys = secret_keys_for(provider_type)
        non_sec_keys = non_secret_keys_for(provider_type)

        # Separate accidentally mixed secret keys from config dict so secrets never touch SQLite.
        for k in list(raw_cfg.keys()):
            if k in sec_keys:
                val = raw_cfg.pop(k)
                if val and k not in raw_sec:
                    raw_sec[k] = str(val)

        clean_cfg = {k: v for k, v in raw_cfg.items() if k in non_sec_keys}
        clean_sec = {k: str(v).strip() for k, v in raw_sec.items() if k in sec_keys and v is not None and str(v).strip()}
        norm_risk = _normalize_risk_limits(risk_limits)

        validate_provider_fields(provider_type, clean_cfg, clean_sec)

        vault.save_secrets(pid, clean_sec, replace=True)
        try:
            row = store.insert_provider(
                provider_id=pid,
                provider_type=provider_type,
                display_name=display_name.strip(),
                merchant_display_name=merchant_display_name.strip(),
                config=clean_cfg,
                risk_limits=norm_risk,
                enabled=bool(enabled),
                is_default=bool(is_default),
            )
        except Exception:
            vault.delete_secrets(pid)
            raise
        return self._present_provider(row)

    def update_provider(
        self,
        provider_id: str,
        *,
        display_name: str | None = None,
        merchant_display_name: str | None = None,
        config: dict[str, Any] | None = None,
        secrets: dict[str, str] | None = None,
        risk_limits: dict[str, Any] | None = None,
        enabled: bool | None = None,
        is_default: bool | None = None,
    ) -> dict[str, Any]:
        store = self._get_store()
        current = store.get_provider(provider_id)
        if current is None:
            raise KeyError(f'Provider not found: {provider_id}')

        ptype = current['provider_type']
        sec_keys = secret_keys_for(ptype)
        non_sec_keys = non_secret_keys_for(ptype)

        merged_cfg = dict(current.get('config') or {})
        incoming_sec = dict(secrets or {})
        if config is not None:
            for k, v in config.items():
                if k in sec_keys:
                    if v is not None and str(v).strip():
                        incoming_sec[k] = str(v).strip()
                elif k in non_sec_keys:
                    merged_cfg[k] = v

        existing_sec = vault.load_secrets(provider_id)
        merged_sec = dict(existing_sec)
        for k, v in incoming_sec.items():
            if k in sec_keys and v is not None and str(v).strip():
                merged_sec[k] = str(v).strip()

        merged_risk = (
            _normalize_risk_limits({**(current.get('risk_limits') or {}), **risk_limits})
            if risk_limits is not None
            else dict(current.get('risk_limits') or DEFAULT_RISK_LIMITS)
        )

        new_enabled = current['enabled'] if enabled is None else bool(enabled)
        if ptype == 'mock' and new_enabled and not is_mock_payment_allowed():
            raise ProviderConfigError('Mock payment provider requires ALLOW_MOCK_PAYMENT=1')

        validate_provider_fields(ptype, merged_cfg, merged_sec)
        if incoming_sec:
            vault.save_secrets(provider_id, incoming_sec, replace=False)

        updated = store.update_provider(
            provider_id,
            display_name=display_name.strip() if display_name is not None else None,
            merchant_display_name=(
                merchant_display_name.strip() if merchant_display_name is not None else None
            ),
            config=merged_cfg,
            risk_limits=merged_risk,
            enabled=new_enabled if enabled is not None else None,
            is_default=is_default,
        )
        return self._present_provider(updated)

    def delete_provider(self, provider_id: str) -> None:
        store = self._get_store()
        if store.get_provider(provider_id) is None:
            raise KeyError(f'Provider not found: {provider_id}')
        active_count = store.count_non_terminal_orders_for_provider(provider_id)
        if active_count > 0:
            raise RuntimeError(
                f'Cannot delete provider "{provider_id}": {active_count} non-terminal order(s) still reference it'
            )
        store.delete_provider(provider_id)
        vault.delete_secrets(provider_id)

    def get_adapter(self, provider_id: str, *, require_enabled: bool = True) -> PaymentAdapter:
        store = self._get_store()
        row = store.get_provider(provider_id)
        if row is None:
            raise ProviderConfigError(f'Payment provider not found: {provider_id}')
        if require_enabled and not row['enabled']:
            raise ProviderConfigError(f'Payment provider "{provider_id}" is disabled')
        ptype = row['provider_type']
        if ptype == 'mock' and not is_mock_payment_allowed():
            raise ProviderConfigError('Mock payment provider requires ALLOW_MOCK_PAYMENT=1')
        cls = ADAPTER_CLASSES.get(ptype)
        if cls is None:
            raise ProviderConfigError(f'No adapter implementation for provider type: {ptype}')
        secrets = vault.load_secrets(provider_id)
        if ptype == 'driver_hosted':
            return cls(
                provider_id,
                row.get('config') or {},
                secrets,
                store=store,
                driver_caller=self._driver_caller,
            )
        return cls(provider_id, row.get('config') or {}, secrets)

    def get_default_provider_id(self) -> str | None:
        rows = self._get_store().list_providers()
        for r in rows:
            if r['enabled'] and r['is_default']:
                return r['id']
        for r in rows:
            if r['enabled']:
                return r['id']
        return None

    async def test_provider(self, provider_id: str) -> HealthCheckResult:
        adapter = await asyncio.to_thread(self.get_adapter, provider_id, require_enabled=False)
        res = await adapter.health_check()
        await asyncio.to_thread(
            self._get_store().record_provider_health, provider_id, res.ok, res.message, time.time(),
        )
        return res


payment_manager = PaymentManager()
