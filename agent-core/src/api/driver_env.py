"""Driver settings exposed by Compose substitutions, and read-only endpoint checks."""

import asyncio
import base64
import hashlib
import io
import ipaddress
import json
import os
import re
import socket
import subprocess
import tarfile
import tempfile
import time
from contextlib import nullcontext, suppress
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
import fastapi
import yaml

router = fastapi.APIRouter()

_DENY = {'ACCESS_TOKEN', 'DB_PATH', 'COMPOSE_DIR', 'CONTAINER_NAME', 'PATH', 'HOME', 'MODELS_PATH'}
_INTERNAL = ('_AGENT_CORE_URL', '_AGENT_CORE_HOSTNAME', '_AGENT_CORE_ADDRESS',
             '_CA_CERT', '_SSH_KNOWN_HOSTS')
_LABELS = {'_ROBOT_URL': '机器人连接地址', '_STATE_URL': '状态连接地址',
           '_IP': '设备 IP', '_HOST': '设备主机', '_SERIAL': '设备序列号'}
_PORTS = {'ws': 80, 'wss': 443, 'http': 80, 'https': 443}


def parse_service_env_vars(service: dict) -> list[dict]:
    """Only whole-value substitutions declare editable variables, never literals."""
    env = service.get('environment')
    if isinstance(env, list):
        env = dict(v.split('=', 1) for v in env if isinstance(v, str) and '=' in v)
    if not isinstance(env, dict):
        return []
    fields = {}
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        match = re.fullmatch(r'\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(:?-)([^{}\r\n]*))?\}', value)
        if not match:
            continue
        var, operator, default = match.groups('')
        name = var.upper()
        if var in fields or any(k in _DENY or k.endswith(_INTERNAL) for k in (key.upper(), name)):
            continue
        if any(s in name for s in ('PASSWORD', 'TOKEN', 'SECRET', 'API_KEY')):
            kind = 'secret'
        elif name.endswith('_URL') or re.match(r'(?i)^(?:wss?|https?)://', default):
            kind = 'url'
        elif name.endswith(('_IP', '_HOST', '_ADDRESS')):
            kind = 'host'
        else:
            kind = 'text'
        label = next((v for k, v in _LABELS.items() if name.endswith(k)), var)
        fields[var] = dict(env_var=var, container_key=key, label=label, kind=kind,
                           default=default, empty_uses_default=operator == ':-')
    return list(fields.values())


def _match(driver, services):
    names = (driver.get('service_name'), driver['id'], driver.get('container_name'),
             'embodied-' + driver['id'])
    for name in names:
        if name and isinstance(services.get(name), dict):
            return name, services[name]
    for name, service in services.items():
        if (isinstance(name, str) and isinstance(service, dict) and service.get('container_name')
                and service['container_name'] in names):
            return name, service
    return '', {}


def _from_image(driver, docker):
    # containers.create only uses the local image and never starts its entrypoint.
    if not driver.get('image'):
        return '', {}
    try:
        container = docker().containers.create(driver['image'])
        try:
            chunks, _ = container.get_archive('/deploy/service.yml')
            buf = io.BytesIO()
            for chunk in chunks:
                buf.write(chunk)
                if buf.tell() > 1024 * 1024:
                    return '', {}
            buf.seek(0)
            with tarfile.open(fileobj=buf, mode='r:') as archive:
                entry = archive.getmember('service.yml')
                if not entry.isfile():
                    return '', {}
                doc = yaml.safe_load(archive.extractfile(entry))
        finally:
            container.remove(force=True, v=True)
        services = doc.get('services', doc)
        if not isinstance(services, dict):
            return '', {}
        if 'environment' in services:
            return driver.get('service_name') or driver['id'], services
        if len(services) == 1:
            name, service = next(iter(services.items()))
            if isinstance(name, str) and isinstance(service, dict):
                return name, service
        return _match(driver, services)
    except Exception:
        # An undeployed driver need not have a local image or service fragment yet.
        return '', {}


def _compose_dir():
    return Path(os.environ.get('COMPOSE_DIR', '/opt/phanthy-motus'))


def _read(path):
    try:
        return path.read_bytes().decode('utf-8')  # Preserve CRLF in unrelated lines.
    except FileNotFoundError:
        return ''


def _services(root):
    doc = yaml.safe_load(_read(root / 'docker-compose.yml')) or {}
    if not isinstance(doc, dict) or not isinstance(doc.get('services', {}), dict):
        raise ValueError('Invalid compose services')
    return doc.get('services', {})


# Consume quoted values as a unit: a line inside a multiline secret isn't another key.
_ASSIGNMENT = re.compile(
    r'(?m)^[ \t]*(?:export[ \t]+)?(?P<key>[\w.-]+)[ \t]*=[ \t]*'
    r'''(?P<value>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|[^\r\n]*?)'''
    r'(?P<comment>[ \t]+#[^\r\n]*)?[ \t]*(?P<eol>\r?\n|$)')


def _overrides(text):
    result = {}
    for match in _ASSIGNMENT.finditer(text):
        value = match['value']
        if value.startswith("'") and value.endswith("'"):
            value = value[1:-1].replace(r"\'", "'")
        elif value.startswith('"') and value.endswith('"'):
            try:
                value = json.loads(value).replace('$$', '$')
            except ValueError:
                value = value[1:-1]
        result[match['key']] = value
    return result


def _encode(value):
    if re.fullmatch(r'[\w./:@%?=+,&~\[\]-]*', value):
        return value
    if "'" not in value and '\\' not in value:
        return f"'{value}'"  # Compose treats single-quoted $ and # literally.
    return json.dumps(value.replace('$', '$$'), ensure_ascii=False)


def _save(path, text, changes):
    seen = set()

    def replace(m):
        key = m['key']
        if key not in changes:
            return m[0]
        seen.add(key)
        comment = m['comment'] or ''
        if changes[key] is None:
            return comment + m['eol'] if comment else ''
        return f"{key}={_encode(changes[key])}{comment}{m['eol']}"

    text = _ASSIGNMENT.sub(replace, text)
    for key, value in changes.items():
        if key not in seen and value is not None:
            if text and not text.endswith('\n'):
                text += '\n'
            text += f'{key}={_encode(value)}\n'
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            os.fchmod(tmp.fileno(), 0o600)
            tmp.write(text.encode('utf-8'))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(tmp.name)
    return text


def _render(fields, overrides):
    result = []
    for spec in fields:
        field = spec.copy()
        value = overrides.get(field['env_var'])
        empty_default = field.pop('empty_uses_default')
        effective = field['default'] if value is None or (not value and empty_default) else value
        secret = field['kind'] == 'secret'
        field.update(override=None if secret else value, override_set=value is not None,
                     effective='******' if secret and effective else effective,
                     is_custom=effective != field['default'])
        if secret and field['default']:
            field['default'] = '******'
        result.append(field)
    return result


def env_summaries(manifest):
    """One snapshot per catalog request; no temporary containers in the list path."""
    root = _compose_dir()
    try:
        services, overrides = _services(root), _overrides(_read(root / '.env'))
    except (OSError, ValueError, yaml.YAMLError):
        services, overrides = {}, {}
    result = {}
    for driver in manifest:
        _, service = _match(driver, services)
        fields = _render(parse_service_env_vars(service), overrides)
        custom = [f for f in fields if f['is_custom']]
        result[driver['id']] = dict(has_env_config=bool(fields), custom_env_count=len(custom),
                                    custom_env_summary='、'.join(f['label'] for f in custom
                                                                 if f['kind'] != 'secret'))
    return result


def _validate(fields, values):
    allowed = {f['env_var']: f for f in fields}
    changes = {}
    for key, value in values.items():
        field = allowed.get(key)
        if not field or (value is not None and (not isinstance(value, str) or re.search(r'[\r\n\0]', value))):
            raise fastapi.HTTPException(400, 'Invalid driver setting')
        if not value or value == field['default']:
            value = None
        elif field['kind'] == 'url' and not _target(value, False):
            raise fastapi.HTTPException(400, 'Invalid driver URL')
        changes[key] = value
    return changes


def _recreate(root, name, specs):
    # Compose gives the launching process's environment precedence over .env.
    env = os.environ.copy()
    for field in specs:
        env.pop(field['env_var'], None)
    try:
        result = subprocess.run(
            ['docker', 'compose', '-f', str(root / 'docker-compose.yml'), 'up', '-d',
             '--no-deps', '--force-recreate', name], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if result.returncode == 0:
            return
    except (OSError, subprocess.SubprocessError):
        pass
    raise fastapi.HTTPException(500, 'Settings saved but driver restart failed')


def _config(driver_id, values=None, apply=False):
    from api import drivers

    driver = next((d for d in drivers._load_manifest() if d['id'] == driver_id), None)
    if not driver:
        raise fastapi.HTTPException(404, 'Driver not found in manifest')
    root = _compose_dir()
    path = root / '.env'
    try:
        with drivers._compose_lock(str(root)) if values is not None else nullcontext():
            name, service = _match(driver, _services(root))
            deployed = bool(name)
            if not deployed:
                name, service = _from_image(driver, drivers._docker)
            specs = parse_service_env_vars(service)
            text = _read(path)
            running = False
            if values is None or (apply and deployed):
                container = service.get('container_name') or driver.get('container_name', '')
                running = drivers._get_status_sync(driver_id, container).get('status') == 'running'
            restart = apply and deployed and running
            if values is not None:
                if restart and not re.fullmatch(r'\w[\w.-]*', name):
                    raise fastapi.HTTPException(400, 'Invalid compose service name')
                text = _save(path, text, _validate(specs, values))
                if restart:
                    _recreate(root, name, specs)
            fields = _render(specs, _overrides(text))
            data = dict(fields=fields, has_custom=any(f['is_custom'] for f in fields))
            if values is None:
                return dict(data, driver_id=driver_id, service_name=name, running=running)
            return dict(data, applied=True, restarted=restart)
    except (OSError, ValueError, yaml.YAMLError):
        raise fastapi.HTTPException(500, 'Driver configuration operation failed') from None


@router.get('/{driver_id}/env')
def get_driver_env(driver_id: str):
    return {'code': 200, 'data': _config(driver_id)}


@router.put('/{driver_id}/env')
def set_driver_env(driver_id: str, body: object = fastapi.Body(...)):
    if (not isinstance(body, dict) or not isinstance(body.get('values'), dict) or not body['values']
            or not isinstance(body.get('apply', False), bool)):
        raise fastapi.HTTPException(400, 'Expected driver settings and optional apply flag')
    return {'code': 200, 'data': _config(driver_id, body['values'], body.get('apply', False))}


# ── Read-only discovery ──────────────────────────────────────────────────────

def _target(value, allow_host):
    if not isinstance(value, str) or not value or re.search(r'[\s\x00-\x1f\\]', value):
        return None
    try:
        bare = allow_host and '://' not in value
        url = urlsplit('//' + value if bare else value)
        if not url.hostname or url.port == 0 or url.netloc.endswith(':'):
            return None
        if not bare and url.scheme not in _PORTS:
            return None
        if bare and (url.path or url.query or url.fragment):
            return None
        # SSH user@host is a display-only host; never forward URL credentials.
        if url.password is not None or (url.username is not None and (not bare or url.port)):
            return None
        if ':' in url.hostname:
            ipaddress.IPv6Address(url.hostname)
        elif not re.fullmatch(r'[a-z0-9_][a-z0-9._-]*', url.hostname):
            return None
        return url
    except ValueError:
        return None


def _arp_hosts():
    hosts = []
    with suppress(OSError):
        with open('/proc/net/arp') as arp:
            for line in arp:
                parts = line.split()
                try:
                    ip = ipaddress.IPv4Address(parts[0])
                    if int(parts[2], 0) and not ip.is_link_local and str(ip) not in hosts:
                        hosts.append(str(ip))
                except (ValueError, IndexError):
                    continue
                if len(hosts) == 16:
                    break
    return hosts


def _candidates(field, extras):
    default, current = field['default'], field['effective']
    host = field['kind'] == 'host'
    seen = set()
    candidates = []

    def add(value, source, label):
        url = _target(value, host)
        if not url or value in seen or len(seen) == 24:
            return
        seen.add(value)
        candidates.append((url, dict(url=value, source=source, label=label, detail={},
                                     is_default=value == default, is_current=value == current,
                                     reachable=False, verified=False, latency_ms=None)))

    add(default, 'official_default', '官方默认')
    add(current, 'current', '当前配置')
    base = _target(default, host) or _target(current, host)
    if base and (base.port or base.scheme):
        # Never copy query parameters (which may carry credentials) to other hosts.
        port = f':{base.port}' if base.port else ''
        prefix = f'{base.scheme}://' if base.scheme else ''
        add(f'{prefix}127.0.0.1{port}{base.path}', 'localhost', '本机 / 转发')
    for value in extras:
        if len(seen) == 24:
            break
        add(value, 'manual', '手动检测')
    if base and (base.port or base.scheme) and len(seen) < 24:
        for ip in _arp_hosts():
            add(f'{prefix}{ip}{port}{base.path}', 'lan', '局域网')
    return candidates


async def _connect(host, port):
    # Pin protocol checks to the address validated before TCP, not a second DNS lookup.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        addresses = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
        ip = ipaddress.ip_address(addresses[0][4][0])
    address = getattr(ip, 'ipv4_mapped', None) or ip
    if (address.is_link_local or address.is_multicast or address.is_unspecified
            or str(address) in {'100.100.100.200', '168.63.129.16', 'fd00:ec2::254'}):
        raise OSError('Blocked endpoint')
    _, writer = await asyncio.open_connection(str(ip), port)
    writer.close()
    await writer.wait_closed()
    return f'[{ip}]' if ip.version == 6 else str(ip)


async def _protocol(client, url, ip):
    secure = url.scheme in ('https', 'wss')
    headers = {'Host': url.netloc}
    target = url._replace(scheme='https' if secure else 'http', fragment='',
                          netloc=f'{ip}:{url.port}' if url.port else ip).geturl()
    options = dict(headers=headers, allow_redirects=False, server_hostname=url.hostname if secure else None)
    if url.scheme in ('http', 'https'):
        async with client.head(target, **options):
            return True
    # A single upgrade request: no redirect, WebSocket frames or robot commands.
    key = base64.b64encode(os.urandom(16)).decode()
    headers.update({'Connection': 'Upgrade', 'Upgrade': 'websocket',
                    'Sec-WebSocket-Version': '13', 'Sec-WebSocket-Key': key})
    async with client.get(target, **options) as response:
        digest = hashlib.sha1((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()
        return (response.status == 101 and response.headers.get('Upgrade', '').lower() == 'websocket'
                and response.headers.get('Sec-WebSocket-Accept') == base64.b64encode(digest).decode())


async def _identity(client, ip):
    async with client.get(f'http://{ip}:8888/get_robot_info', allow_redirects=False,
                          headers={'Accept-Encoding': 'identity'}) as response:
        if response.status != 200:
            return {}
        try:
            await response.content.readexactly(16385)
            return {}  # Oversized response.
        except asyncio.IncompleteReadError as eof:
            body = json.loads(eof.partial)
    info = body.get('data', body) if isinstance(body, dict) else None
    if not isinstance(info, dict):
        return {}
    fields = ('sn', 'serial', 'accid', 'robot_type', 'model', 'configuration')
    detail = {k: v for k, v in info.items() if k in fields
              and (type(v) is int or (isinstance(v, str) and v.strip() and len(v) <= 128 and v.isprintable()))}
    if type(info.get('simulation')) is bool:
        detail['simulation'] = info['simulation']
    return detail


async def _probe(client, var, url, item):
    port = url.port or _PORTS.get(url.scheme)
    if not port:
        return item
    start = time.monotonic()
    try:
        ip = await asyncio.wait_for(_connect(url.hostname, port), 0.6)
    except (OSError, ValueError, asyncio.TimeoutError):
        return item
    item.update(reachable=True, latency_ms=round((time.monotonic() - start) * 1000, 1))
    checks = [_protocol(client, url, ip)] if url.scheme else []
    if var == 'TRON2_ROBOT_URL' or port == 5000:
        checks.append(_identity(client, ip))
    # The two checks share the same budget; a stalled one can't erase the other's result.
    results = await asyncio.gather(*(asyncio.wait_for(check, 0.5) for check in checks),
                                   return_exceptions=True)
    for result in results:
        if isinstance(result, dict):
            item['detail'] = result
        if result is True or item['detail']:
            item['verified'] = True
    return item


@router.post('/{driver_id}/env/detect')
async def detect_driver_env(driver_id: str, body: object = fastapi.Body(None)):
    body = {} if body is None else body
    if not isinstance(body, dict) or not isinstance(body.get('extra_urls', []), list):
        raise fastapi.HTTPException(400, 'Expected endpoint settings')
    config = await asyncio.to_thread(_config, driver_id)
    field = next((f for f in config['fields'] if f['kind'] in ('url', 'host')
                  and body.get('env_var', f['env_var']) == f['env_var']), None)
    if not field:
        raise fastapi.HTTPException(400, 'Expected a driver URL or host')
    var = field['env_var']
    candidates = _candidates(field, body.get('extra_urls', []))
    async with aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar(), auto_decompress=False) as client:
        items = await asyncio.gather(*(_probe(client, var, url, item) for url, item in candidates))
    items.sort(key=lambda c: (not c['reachable'], not c['verified'], not c['is_default'],
                              c['latency_ms'] is None, c['latency_ms'] or 0.0))
    return {'code': 200, 'data': {'env_var': var, 'default': field['default'], 'candidates': items}}
