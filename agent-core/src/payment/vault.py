"""Isolated 0600 credential storage for payment providers.

Secrets are deliberately stored outside config.main (data.db) and outside any
LLM sandbox path (/work, /tmp). All writes are atomic and permissions are locked
to 0700 (dir) / 0600 (file). Secrets are write-only at the API layer.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import tempfile
import threading


_SAFE_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
_lock = threading.RLock()


def _secrets_dir() -> pathlib.Path:
    configured = os.environ.get('PAYMENT_CREDENTIALS_DIR', '').strip()
    if configured:
        return pathlib.Path(configured)
    prod = pathlib.Path('/opt/phanthy-motus/data/commerce/secrets')
    if prod.parent.exists() or os.access('/opt/phanthy-motus', os.W_OK):
        return prod
    return pathlib.Path('./resource/commerce/secrets').resolve()


def _ensure_dir() -> pathlib.Path:
    d = _secrets_dir()
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def _path_for(provider_id: str) -> pathlib.Path:
    if not _SAFE_ID_RE.fullmatch(provider_id or ''):
        raise ValueError(f'Invalid provider_id for credential storage: {provider_id!r}')
    return _ensure_dir() / f'{provider_id}.json'


def load_secrets(provider_id: str) -> dict[str, str]:
    with _lock:
        path = _path_for(provider_id)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v}


def save_secrets(provider_id: str, updates: dict[str, str], *, replace: bool = False) -> dict[str, bool]:
    """Save secrets atomically with mode 0600.

    When replace=False (default), empty/None values in `updates` preserve
    existing secrets (write-only update semantics).
    Returns `{key: True}` mask map — never secret values.
    """
    with _lock:
        existing = {} if replace else load_secrets(provider_id)
        merged = dict(existing)
        for k, v in (updates or {}).items():
            if v is None:
                continue
            s = str(v).strip()
            if s:
                merged[str(k)] = s
        path = _path_for(provider_id)
        tmp_path: pathlib.Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(prefix='.secret-', dir=str(path.parent))
            tmp_path = pathlib.Path(tmp_name)
            try:
                os.chmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                json.dump(merged, fh, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return {k: True for k in merged}


def delete_secrets(provider_id: str) -> None:
    with _lock:
        try:
            path = _path_for(provider_id)
        except ValueError:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def configured_secret_flags(provider_id: str, secret_keys: set[str]) -> dict[str, bool]:
    secrets = load_secrets(provider_id)
    return {k: bool(secrets.get(k)) for k in sorted(secret_keys)}
