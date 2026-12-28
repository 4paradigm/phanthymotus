"""Exercise the driver routes with real Compose files, but no Docker or live probes."""
import asyncio
import base64
import hashlib
import io
import json
import stat
import subprocess
import tarfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, mock_open, patch

import aiohttp
import fastapi
import pytest
import yaml
from fastapi.testclient import TestClient

ENV = '/api/drivers/tron2/env'
DETECT = ENV + '/detect'
URL = 'TRON2_ROBOT_URL'
DEFAULT = 'ws://192.168.1.1:5000/control'
CURRENT = 'ws://192.168.1.2:5000/control'
SECRET = 'never-echo-this-value'
SERVICE = {'environment': [
    'SERIAL=${TRON2_SERIAL}', 'ROBOT_URL=${TRON2_ROBOT_URL:-' + DEFAULT + '}',
    'PASSWORD=${TRON2_PASSWORD}', 'ARM_IP=${RM75_ARM_IP-192.168.1.4}',
]}


@pytest.fixture
def api(monkeypatch, tmp_path):
    # config migrates its database on first import.
    monkeypatch.setenv('DB_PATH', str(tmp_path / 'unit.db'))
    monkeypatch.setenv('COMPOSE_DIR', str(tmp_path))
    from api import driver_env, drivers

    driver = dict(id='tron2', name='TRON2', service_name='arm', image='local:1')
    compose = tmp_path / 'docker-compose.yml'
    compose.write_text(yaml.safe_dump({'services': {'arm': SERVICE}}))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, '', ''))
    docker = Mock()
    status = Mock(return_value={'status': 'running'})
    lock = Mock(wraps=drivers._compose_lock)
    monkeypatch.setattr(drivers, '_compose_lock', lock)
    monkeypatch.setattr(drivers, '_load_manifest', lambda: [driver])
    monkeypatch.setattr(drivers, '_get_status_sync', status)
    monkeypatch.setattr(drivers, '_docker', lambda: docker)
    monkeypatch.setattr(subprocess, 'run', run)
    app = fastapi.FastAPI()
    app.include_router(drivers.router, prefix='/api')
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, driver=driver, compose=compose, env=tmp_path / '.env',
                              docker=docker, status=status, run=run, lock=lock, module=driver_env)


def data(response):
    assert response.status_code == response.json()['code'] == 200
    assert SECRET not in response.text
    return response.json()['data']


def fields(result):
    return {field['env_var']: field for field in result['fields']}


def test_dict_env_types_labels_and_exclusions(api):
    hidden = ('D_AGENT_CORE_URL D_AGENT_CORE_HOSTNAME D_AGENT_CORE_ADDRESS D_CA_CERT '
              'D_SSH_KNOWN_HOSTS ACCESS_TOKEN DB_PATH COMPOSE_DIR CONTAINER_NAME PATH HOME MODELS_PATH')
    kinds = {'D_STATE_URL': 'url', 'D_ADDRESS': 'host', 'D_HOST': 'host', 'D_SERIAL': 'text',
             'D_TOKEN_URL': 'secret', 'D_PASSWORD': 'secret', 'D_SECRET': 'secret', 'D_API_KEY': 'secret'}
    env = {key: '${' + key + '}' for key in [*kinds, *hidden.split()]}
    for scheme in ('ws', 'wss', 'http', 'https'):
        key = 'D_' + scheme.upper()
        env[key] = '${' + key + ':-' + scheme + '://example.test}'
        kinds[key] = 'url'
    parsed = api.module.parse_service_env_vars({'environment': {**env, 'LITERAL': 'constant'}})
    assert {f['env_var']: f['kind'] for f in parsed} == kinds
    labels = {f['env_var']: f['label'] for f in parsed}
    assert labels['D_STATE_URL'] == '状态连接地址'
    assert labels['D_HOST'] == '设备主机'
    assert labels['D_SERIAL'] == '设备序列号'
    assert labels['D_HTTPS'] == 'D_HTTPS'


@pytest.mark.parametrize('name,container', [('tron2', 'other'), ('arm', 'other'), ('alias', 'robot')])
def test_discover_by_id_service_or_container(api, name, container):
    api.driver['container_name'] = 'robot'
    services = {'unrelated': {}, name: {**SERVICE, 'container_name': container}}
    api.compose.write_text(yaml.safe_dump({'services': services}))
    result = data(api.client.get(ENV))
    assert (result['driver_id'], result['service_name']) == ('tron2', name)
    assert result['running'] is True and result['has_custom'] is False
    config = fields(result)
    assert config[URL]['default'] == config[URL]['effective'] == DEFAULT
    assert config[URL]['container_key'] == 'ROBOT_URL'
    assert config[URL]['label'] == '机器人连接地址'
    assert config['RM75_ARM_IP']['kind'] == 'host'
    assert config['RM75_ARM_IP']['default'] == '192.168.1.4'
    assert config['RM75_ARM_IP']['label'] == '设备 IP'
    assert config['TRON2_PASSWORD']['override_set'] is False
    api.docker.containers.create.assert_not_called()


def test_image_fragment_is_read_without_starting_or_recreating(api):
    api.compose.write_text('services: {unrelated: {}}')
    payload = yaml.safe_dump({'arm': SERVICE}).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as archive:
        entry = tarfile.TarInfo('service.yml')
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    container = api.docker.containers.create.return_value
    container.get_archive.return_value = ([buf.getvalue()], {})
    data(api.client.get('/api/drivers'))
    api.docker.containers.create.assert_not_called()
    assert fields(data(api.client.get(ENV)))[URL]['default'] == DEFAULT
    saved = data(api.client.put(ENV, json={'values': {URL: CURRENT}, 'apply': True}))
    assert fields(saved)[URL]['effective'] == CURRENT
    assert saved['applied'] is True and saved['restarted'] is False
    container.get_archive.assert_called_with('/deploy/service.yml')
    container.remove.assert_called()
    container.start.assert_not_called()
    api.docker.images.pull.assert_not_called()
    api.docker.api.pull.assert_not_called()
    api.run.assert_not_called()


def test_private_atomic_save_redaction_and_reset(api, monkeypatch):
    monkeypatch.setenv(URL, CURRENT)  # Process environment must not shadow a reset.
    original = '# preserve\nACCESS_TOKEN=keep\n\nOTHER=1\n'
    api.env.write_text(original)
    values = {URL: CURRENT, 'TRON2_PASSWORD': SECRET}
    with api.env.open() as before:
        saved = data(api.client.put(ENV, json={'values': values, 'apply': False}))
        assert before.read() == original  # No truncation of the old inode.
    assert str(api.lock.call_args.args[0]) == str(api.env.parent)
    assert stat.S_IMODE(api.env.stat().st_mode) == 0o600
    assert api.env.read_text().startswith(original) and SECRET in api.env.read_text()
    assert saved['applied'] is True and saved['restarted'] is False
    api.run.assert_not_called()
    for result in (saved, data(api.client.get(ENV))):
        config = fields(result)
        assert result['has_custom'] is True
        assert config[URL]['is_custom'] is True and config[URL]['override_set'] is True
        assert config[URL]['effective'] == config[URL]['override'] == CURRENT
        secret = config['TRON2_PASSWORD']
        assert secret['override'] is None and secret['override_set'] is True and secret['effective']
    item, = data(api.client.get('/api/drivers'))
    assert item['has_env_config'] is True and item['custom_env_count'] == 2
    assert isinstance(item['custom_env_summary'], str) and item['custom_env_summary']
    reset = {URL: DEFAULT, 'TRON2_PASSWORD': None}
    result = data(api.client.put(ENV, json={'values': reset, 'apply': True}))
    assert result['has_custom'] is False and api.env.read_text() == original
    assert result['applied'] is True and result['restarted'] is True
    api.run.assert_called_once()
    assert api.run.call_args.args[0] == [
        'docker', 'compose', '-f', str(api.compose), 'up', '-d', '--no-deps', '--force-recreate', 'arm']
    assert URL not in api.run.call_args.kwargs['env']


def test_secret_default_and_multiline_entries_are_not_exposed(api):
    service = {'environment': {'PASSWORD': '${TRON2_PASSWORD:-' + SECRET + '}',
                               'SERIAL': '${TRON2_SERIAL:-new}'}}
    api.compose.write_text(yaml.safe_dump({'services': {'arm': service}}))
    original = f"ACCESS_TOKEN='first line\nTRON2_SERIAL={SECRET}\nlast line'\n"
    api.env.write_text(original)
    config = fields(data(api.client.get(ENV)))
    assert config['TRON2_SERIAL']['effective'] == 'new'
    assert not config['TRON2_PASSWORD']['override_set']
    data(api.client.put(ENV, json={'values': {'TRON2_SERIAL': 'replacement'}}))
    assert api.env.read_text().startswith(original)


def test_concurrent_partial_updates_preserve_both_overrides(api):
    from concurrent.futures import ThreadPoolExecutor

    api.env.write_bytes(b'# header\r\nACCESS_TOKEN=keep\r\n')
    changes = [{URL: CURRENT}, {'TRON2_SERIAL': 'A # 2 = $VERSION'}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda v: api.client.put(ENV, json={'values': v}), changes))
    assert all(data(result)['applied'] for result in results)
    assert api.env.read_bytes().startswith(b'# header\r\nACCESS_TOKEN=keep\r\n')
    config = fields(data(api.client.get(ENV)))
    for change in changes:
        for key, value in change.items():
            assert config[key]['effective'] == value
    api.run.assert_not_called()


def test_replace_failure_leaves_no_partial_file_or_restart(api):
    api.env.write_text('ACCESS_TOKEN=keep\n')
    before = set(api.env.parent.iterdir())
    body = {'values': {'TRON2_PASSWORD': SECRET}, 'apply': True}
    with patch('os.replace', side_effect=OSError('write failed')):
        response = api.client.put(ENV, json=body)
    assert response.status_code >= 500 and SECRET not in response.text
    assert api.env.read_text() == 'ACCESS_TOKEN=keep\n'
    assert set(api.env.parent.iterdir()) - before <= {api.env.parent / '.compose.lock'}
    api.run.assert_not_called()


def test_empty_restores_default_without_starting_stopped_service(api):
    api.status.return_value = {'status': 'stopped'}
    api.env.write_text(f'{URL}={CURRENT}\n')
    result = data(api.client.put(ENV, json={'values': {URL: ''}, 'apply': True}))
    assert result['restarted'] is False and fields(result)[URL]['effective'] == DEFAULT
    assert URL not in api.env.read_text()
    api.run.assert_not_called()


@pytest.mark.parametrize('bad', [
    {URL: 'ftp://robot'}, {URL: 'ws:///path'}, {'ACCESS_TOKEN': 'no'}, {'UNDECLARED': 'no'},
    {URL: 'https://user:pass@robot'}, {URL: 'ws://192.168.1.2:65536'}, {URL: 'ws://bad host'},
    *[{'TRON2_SERIAL': 'a' + char + 'KEY=b'} for char in '\r\n\0'],
])
def test_reject_whole_batch_before_writing(api, bad):
    original = 'ACCESS_TOKEN=keep\n'
    api.env.write_text(original)
    response = api.client.put(ENV, json={'values': {'TRON2_PASSWORD': SECRET, **bad}, 'apply': True})
    assert response.status_code == 400 and SECRET not in response.text
    assert api.env.read_text() == original
    api.run.assert_not_called()


def test_recreate_failure_does_not_leak_compose_output(api):
    api.run.return_value = subprocess.CompletedProcess([], 1, '', f'warning: {SECRET}')
    response = api.client.put(ENV, json={'values': {'TRON2_PASSWORD': SECRET}, 'apply': True})
    assert response.status_code >= 500 and SECRET not in response.text
    assert fields(data(api.client.get(ENV)))['TRON2_PASSWORD']['override_set']


def test_arp_only_active_ipv4_capped(api):
    rows = [('192.168.2.1', '0x0'), ('169.254.1.1', '0x2'), ('bad', '0x2'), ('::1', '0x2')]
    active = [f'192.168.3.{i}' for i in range(1, 20)]
    rows.extend((ip, '0x2') for ip in active)
    arp = 'IP address HW type Flags HW address Mask Device\n' + ''.join(
        f'{ip} 0x1 {flags} aa:bb:cc:dd:ee:ff * eth0\n' for ip, flags in rows)
    with patch('builtins.open', mock_open(read_data=arp)):
        assert list(api.module._arp_hosts()) == active[:16]


@pytest.fixture
def probes(api, monkeypatch):
    tcp = AsyncMock(side_effect=TimeoutError)
    session = MagicMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(asyncio, 'open_connection', tcp)
    monkeypatch.setattr(aiohttp, 'ClientSession', Mock(return_value=session))
    monkeypatch.setattr(api.module, '_arp_hosts', lambda: ['192.168.1.9'])
    return tcp, session


def test_detect_sorts_missing_latency_last_within_rank(api, probes, monkeypatch):
    delays = {'http://192.168.1.7': 7.5, 'http://192.168.1.8': 0.0}

    async def probe(client, var, url, item):
        item['latency_ms'] = delays.get(item['url'])
        return item

    monkeypatch.setattr(api.module, '_probe', probe)
    items = data(api.client.post(DETECT, json={'extra_urls': list(delays)}))['candidates']
    assert all(not c['reachable'] and not c['verified'] for c in items)
    assert items[0]['is_default']
    assert [c['latency_ms'] for c in items[1:]] == [0.0, 7.5, None, None]


def test_detect_bounded_offline_and_host_without_guessed_ports(api, probes):
    tcp, session = probes
    assert data(api.client.post(DETECT))['env_var'] == URL
    tcp.reset_mock()
    extra = [f'ws://192.168.2.{ip}:5000' for ip in range(1, 32)]
    result = data(api.client.post(DETECT, json={'extra_urls': [DEFAULT, *extra]}))
    candidates = result['candidates']
    assert result['env_var'] == URL and result['default'] == DEFAULT
    assert len({c['url'] for c in candidates}) == len(candidates) == tcp.await_count == 24
    assert candidates[0]['is_default'] and not candidates[0]['reachable']
    assert candidates[0]['url'] == DEFAULT and candidates[0]['label'] == '官方默认'
    tcp.reset_mock()
    api.env.write_text('RM75_ARM_IP=192.168.1.5\n')
    body = {'env_var': 'RM75_ARM_IP', 'extra_urls': ['192.168.1.6']}
    hosts = data(api.client.post(DETECT, json=body))['candidates']
    assert {c['url'] for c in hosts} == {'192.168.1.4', '192.168.1.5', '192.168.1.6'}
    for key in ('TRON2_SERIAL', 'TRON2_PASSWORD', 'UNKNOWN'):
        assert api.client.post(DETECT, json={'env_var': key}).status_code == 400
    tcp.assert_not_awaited()
    session.get.assert_not_called()
    session.head.assert_not_called()


@pytest.mark.parametrize('detail', [
    {'sn': 'S1', 'model': 'M', 'robot_type': 'T'},
    {'accid': 'DACH_TRON2_SIM_FRONTDESK_01', 'serial': 'DACH_TRON2_SIM_FRONTDESK_01',
     'configuration': 'upper_limb', 'simulation': True},
], ids=['legacy', 'limx'])
def test_detect_read_only_handshakes_identity_filter_and_ranking(api, probes, detail):
    tcp, session = probes
    api.env.write_text(f'{URL}={CURRENT}\n')
    manual = 'https://192.168.1.8:8443/health'
    identity = 'http://192.168.1.9:8888/get_robot_info'

    async def connect(host, port):
        if host == '192.168.1.1':
            raise TimeoutError
        return None, Mock(wait_closed=AsyncMock())

    def reply(status, headers=None, body=b''):
        stream = asyncio.StreamReader()
        stream.feed_data(body)
        stream.feed_eof()
        response = MagicMock(status=status, headers=headers or {}, content=stream)
        response.__aenter__.return_value = response
        return response

    def get(url, **kwargs):
        if url == identity:
            info = {**detail, 'extra': 'private', 'working_mode': 'idle', 'token': SECRET}
            return reply(200, {'Content-Type': 'application/json'}, json.dumps({'data': info}).encode())
        if url == 'http://192.168.1.2:5000/control':
            key = kwargs['headers']['Sec-WebSocket-Key']
            digest = hashlib.sha1((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()
            return reply(101, {'Connection': 'Upgrade', 'Upgrade': 'websocket',
                               'Sec-WebSocket-Accept': base64.b64encode(digest).decode()})
        return reply(404)

    tcp.side_effect = connect
    session.get.side_effect = get
    session.head.side_effect = lambda *a, **kw: reply(405)
    with patch('asyncio.wait_for', wraps=asyncio.wait_for) as timed:
        result = data(api.client.post(DETECT, json={'extra_urls': [CURRENT, manual, manual]}))
    limits = {c.kwargs['timeout'] if 'timeout' in c.kwargs else c.args[1] for c in timed.call_args_list}
    assert {0.6, 0.5} <= limits
    candidates = result['candidates']
    by_source = {c['source']: c for c in candidates}
    assert set(by_source) == {'official_default', 'current', 'manual', 'localhost', 'lan'}
    assert tcp.await_count == len(candidates) == 5
    assert by_source['current']['is_current'] and by_source['current']['verified']
    assert by_source['lan']['url'] == 'ws://192.168.1.9:5000/control'
    assert by_source['lan']['verified'] is True  # Its WebSocket upgrade returned 404.
    assert by_source['lan']['detail'] == detail
    assert by_source['manual']['verified']
    assert by_source['localhost']['reachable'] and not by_source['localhost']['verified']
    assert not by_source['official_default']['reachable']
    assert candidates == sorted(candidates, key=lambda c: (
        not c['reachable'], not c['verified'], not c['is_default'], c['latency_ms'] or 0))
    session.head.assert_called_once()
    assert session.head.call_args.args[0] == manual
    calls = session.get.call_args_list + session.head.call_args_list
    assert all(c.kwargs['allow_redirects'] is False for c in calls)
    session.post.assert_not_called()
