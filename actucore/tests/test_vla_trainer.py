"""Orin management client contract. HTTP is in memory; no listener, GPU or robot."""
from hashlib import sha256
import http.client
import io
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import sys
import tarfile
import tempfile
from threading import Event, Thread
import time
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

ACTUCORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ACTUCORE))
from plugins.vla_trainer import VLATrainerPlugin


KEY = 'test-only-management-bearer-not-a-credential'
CONFIG = {'endpoint': 'http://127.0.0.1:12345', 'api_key': KEY}
CAM = {'top': 'base_0_rgb', 'wrist': 'left_wrist_0_rgb'}
MS = 1_000_000
SPLIT = dict(train=['train-1'], val=['val-1'], camera_map=CAM)
JOB = dict(request_id='fit-1', dataset_version='ds-' + 'a' * 64, camera_map=CAM, gpu_ids=[2], steps=4)
MODEL = 'm-' + 'b' * 64


def write_events(raw, events):
    (raw / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events), encoding='utf-8')


def sealed(root, eid='train-1', seed=0, *, refs='multi'):
    """Write an external raw attempt using only the on-disk contract."""
    raw = root / eid
    views = [('top', 'overhead', 'png', (12, 8)), ('wrist', 'left_wrist', 'jpg', (8, 6))]
    if refs != 'multi':
        views = views[:1]
    events, cameras, stats = [], {}, {}
    t0 = 1_700_000_000_000_000_000 + seed * 1000 * MS
    for j, (key, role, ext, (width, height)) in enumerate(views):
        (raw / 'images' / key).mkdir(parents=True)
        cameras[key] = dict(cam_key=key, camera_id=f'bench-{key}', role=role, topic=f'/bench/{key}',
                            format={'png': 'image/png', 'jpg': 'image/jpeg'}[ext], id_source='camera_map')
        first = t0 + j * MS // 4
        last = first + 200 * MS
        stats[key] = dict(count=3, width=width, height=height, first_stamp_ns=first, last_stamp_ns=last,
                          first_received_ns=first + MS // 8, last_received_ns=last + MS // 8)

    def event(kind, stamp_ns, **fields):
        events.append(dict(kind=kind, stamp_ns=stamp_ns, received_ns=stamp_ns + MS // 8, **fields))

    for i in range(3):
        t = t0 + i * 100 * MS
        stamps = {}
        for j, (key, _, ext, size) in enumerate(views):
            path = f'images/{key}/{i:06d}.{ext}'
            with Image.new('RGB', size, (17 + i * 31, 63 + seed * 11, 127 + j * 39)) as frame:
                frame.save(raw / path)
            stamps[key] = t + j * MS // 4
            event('image', stamps[key], camera=key, path=path, width=size[0], height=size[1])
        state = t + MS // 2
        event('state', state, values=[i + seed])
        if i < 2:  # Each stream has a final observation after the last action.
            evidence = {'obs_stamps_ns': {'images': stamps, 'state': state}}
            if refs == 'single':
                evidence = {'obs_stamps_ns': {'image': stamps['top'], 'state': state}}
            elif refs == 'scalar':
                evidence = {'obs_stamp_ms': t // MS}
            event('action', t + MS, values=[seed - i], source='external-fixture', seq=i + 1, **evidence)
    manifest = dict(episode_id=eid, task='Observe the colored blocks', robot_type='bench', fps=10,
                    state_names=['joint'], action_names=['target'], action_mode='joint_position',
                    cameras=cameras, camera_stats=stats, counts={'image': 3 * len(views), 'state': 3, 'action': 2},
                    queue={'dropped': 0, 'per_stream': {}}, raw_status='valid', outcome='success')
    (raw / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    write_events(raw, events)
    return raw


def response(status=200, obj=None, *, raw=None, location=None):
    body = json.dumps({} if obj is None else obj).encode() if raw is None else raw
    return SimpleNamespace(status=status, read=io.BytesIO(body).read,
                           getheader=lambda key, default=None: location if key.lower() == 'location' else default)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        pytest.fail('management tests must not bind, connect, or resolve names')

    for method in ('bind', 'listen', 'connect', 'connect_ex'):
        monkeypatch.setattr(socket.socket, method, no_network)
    monkeypatch.setattr(socket, 'getaddrinfo', no_network)
    monkeypatch.delenv('ACTUCORE_VLA_TRAINER_API_KEY', raising=False)
    # The test owns its scratch space, not the host's TMPDIR (e.g. macOS /var -> /private/var).
    scratch = tmp_path.resolve(strict=True) / 'upload-scratch'
    scratch.mkdir(mode=0o700)
    monkeypatch.setenv('TMPDIR', str(scratch))


@pytest.fixture
def wire(monkeypatch):
    wire = SimpleNamespace(calls=[], reply=lambda *_: response())

    def request(method, path, body=None, headers=None):
        headers = {k.lower(): v for k, v in headers.items()}
        if headers.get('content-type') == 'application/x-tar':
            # HTTPConnection reads a file in blocks, not one multi-GB bytes object.
            body = b''.join(iter(lambda: body.read(8192), b''))
        wire.calls.append((method, path, headers, body))

    for scheme in ('HTTP', 'HTTPS'):
        cls = Mock(name=scheme + 'Connection')
        cls.return_value.request.side_effect = request
        cls.return_value.getresponse.side_effect = lambda: wire.reply(*wire.calls[-1])
        monkeypatch.setattr(http.client, scheme + 'Connection', cls)
        setattr(wire, scheme, cls)
    return wire


@pytest.fixture
def card(tmp_path):
    return VLATrainerPlugin(CONFIG, recording_root=tmp_path / 'raw')


def dispatch(card, action, **args):
    return card.dispatch('vlatrainer', {'action': action, **args})


def call(card, action, **args):
    reply = dispatch(card, action, **args)
    deadline = time.monotonic() + 20
    while reply.get('state') == 'in_progress':
        assert time.monotonic() < deadline, f'{action} never settled'
        time.sleep(.01)
        reply = dispatch(card, 'operation_status', operation_id=reply['operation_id'])
    return reply


def error(reply):
    assert reply['state'] == 'error' and isinstance(reply['error'], str) and reply['error'], reply
    assert KEY not in json.dumps(reply)


def test_wire_archive_hashes_only_raw_files_and_retries_match(card, wire, tmp_path):
    raw = sealed(tmp_path / 'raw')
    files = {p.relative_to(raw).as_posix(): p.read_bytes() for p in raw.rglob('*') if p.is_file()}
    (raw / 'lerobot').mkdir()
    (raw / 'lerobot' / 'train.parquet').write_bytes(b'exported view, not raw')
    wire.reply = lambda *_: response(201, {'episode_id': raw.name})
    assert call(card, 'upload_episode', episode_id=raw.name) == {'episode_id': raw.name}
    method, path, headers, data = wire.calls[0]
    assert (method, path) == ('PUT', '/v1/episodes/train-1')
    assert headers['content-type'] == 'application/x-tar' and int(headers['content-length']) == len(data)
    assert headers['x-content-sha256'] == sha256(data).hexdigest() and 'transfer-encoding' not in headers
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as arc:
        assert arc.getnames() == [*sorted(files), 'SHA256SUMS']  # no duplicates, directories or extras
        assert all(m.isfile() and m.uid == m.gid == m.mtime == 0 and not (m.uname or m.gname or m.pax_headers)
                   for m in arc.getmembers())
        for name, original in files.items():
            assert arc.extractfile(name).read() == original
        expected = ''.join(f'{sha256(files[n]).hexdigest()}  {n}\n' for n in sorted(files))
        assert arc.extractfile('SHA256SUMS').read() == expected.encode()
    assert not (raw / 'SHA256SUMS').exists()
    assert call(card, 'upload_episode', episode_id=raw.name) == {'episode_id': raw.name}
    assert len(wire.calls) == 2 and wire.calls[1] == wire.calls[0]


@pytest.mark.parametrize('refs', ['single', 'scalar'])
def test_single_camera_accepts_legacy_observation_references(card, wire, tmp_path, refs):
    raw = sealed(tmp_path / 'raw', refs=refs)
    wire.reply = lambda *_: response(201, {'episode_id': raw.name})
    assert call(card, 'upload_episode', episode_id=raw.name) == {'episode_id': raw.name}
    assert len(wire.calls) == 1


@pytest.mark.parametrize('use_tmpdir', [True, False], ids=['admin-tmpdir', 'os-temp'])
def test_upload_stages_outside_recording_root(card, wire, tmp_path, monkeypatch, use_tmpdir):
    from plugins.vla_trainer import archive

    root = sealed(tmp_path / 'raw').parent
    admin = Path(os.environ['TMPDIR'])
    default = tmp_path.resolve() / 'os-temp'
    default.mkdir(mode=0o700)
    monkeypatch.setattr(archive, '_SYSTEM_TMP', default)
    monkeypatch.setattr(tempfile, 'tempdir', str(default))
    if not use_tmpdir:
        monkeypatch.delenv('TMPDIR')
    expected = admin if use_tmpdir else default

    def snapshot():
        entries = {}
        for p in (root, *root.rglob('*')):
            s = p.stat()  # Ignore atime, but catch even temporary create-and-unlink in a directory.
            entries[p] = (s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns, p.read_bytes() if p.is_file() else None)
        return entries

    file = Mock(wraps=tempfile.TemporaryFile)
    stage = Mock(wraps=tempfile.TemporaryDirectory)
    monkeypatch.setattr(tempfile, 'TemporaryFile', file)
    monkeypatch.setattr(tempfile, 'TemporaryDirectory', stage)
    before = snapshot()
    assert call(card, 'upload_episode', episode_id='train-1') == {}
    assert len(wire.calls) == 1
    for factory in (file, stage):
        factory.assert_called_once()
        assert Path(factory.call_args.kwargs.get('dir') or tempfile.gettempdir()) == expected
    assert not list(admin.iterdir()) and not list(default.iterdir())
    assert snapshot() == before


@pytest.mark.parametrize('subdir, prefix', [('', ''), ('scratch', ''), ('scratch', '/')],
                         ids=['raw-root', 'inside-raw-root', 'ambiguous-absolute-path'])
def test_upload_refuses_scratch_inside_recording_root(card, wire, tmp_path, monkeypatch, subdir, prefix):
    root = sealed(tmp_path / 'raw').parent
    scratch = root / subdir
    scratch.mkdir(exist_ok=True, mode=0o700)
    before = scratch.stat().st_mtime_ns
    monkeypatch.setenv('TMPDIR', prefix + str(scratch))
    error(call(card, 'upload_episode', episode_id='train-1'))
    assert not wire.HTTP.called and not wire.HTTPS.called
    assert scratch.stat().st_mtime_ns == before


def test_client_to_worker_lifecycle(card, wire, tmp_path):
    # Fake only the HTTP exchange, not the client or its archive builder.
    dataset = {'dataset_version': JOB['dataset_version'], 'camera_map': CAM}
    first = {'state': 'queued', 'job_id': 'job-a'}
    cancelled = {'state': 'cancelled', 'job_id': 'job-a'}
    second = {'state': 'queued', 'job_id': 'job-b'}
    trained = {'state': 'succeeded', 'job_id': 'job-b', 'model_version': MODEL}
    deployed = {'state': 'starting', 'deployment_id': 'candidate',
                'inference_path': '/v1/deployments/candidate/inference'}
    ready = {**deployed, 'state': 'ready'}
    stopped = {**deployed, 'state': 'stopped'}
    dep = dict(request_id='stage-1', model_version=MODEL, gpu_ids=[3])
    replies = iter([(201, dataset), (202, first), (200, cancelled), (202, second), (200, trained),
                    (202, deployed), (200, ready), (200, stopped)])

    def reply(method, path, headers, data):
        if method == 'PUT':
            return response(201, {'episode_id': path.rsplit('/', 1)[1], 'archive_sha256': sha256(data).hexdigest()})
        return response(*next(replies))

    wire.reply = reply
    for seed, eid in enumerate(('train-1', 'val-1')):
        sealed(tmp_path / 'raw', eid, seed)
        uploaded = call(card, 'upload_episode', episode_id=eid)
        _, _, headers, data = wire.calls[-1]
        assert uploaded == {'episode_id': eid, 'archive_sha256': sha256(data).hexdigest()}
        assert headers['content-type'] == 'application/x-tar'
        assert headers['x-content-sha256'] == uploaded['archive_sha256']
    assert call(card, 'create_dataset', **SPLIT) == dataset
    assert [(m, p) for m, p, _, _ in wire.calls] == [
        ('PUT', '/v1/episodes/train-1'), ('PUT', '/v1/episodes/val-1'), ('POST', '/v1/datasets')]

    assert call(card, 'submit_job', **{**JOB, 'request_id': 'cancel-me'}) == first
    assert call(card, 'cancel_job', job_id=first['job_id']) == cancelled
    assert call(card, 'submit_job', **JOB) == second
    assert call(card, 'job_status', job_id=second['job_id']) == trained
    assert call(card, 'deploy_model', **{**dep, 'model_version': trained['model_version']}) == deployed
    ident = deployed['deployment_id']
    assert call(card, 'deployment_status', deployment_id=ident) == ready
    assert call(card, 'delete_deployment', deployment_id=ident) == stopped

    job_payload = {**JOB, 'recipe': 'pi05_lora'}
    actual = []
    for method, path, headers, body in wire.calls[2:]:
        if body is None:
            assert 'content-type' not in headers
        else:
            assert headers['content-type'] == 'application/json'
        actual.append((method, path, json.loads(body) if body is not None else None))
    assert actual == [
        ('POST', '/v1/datasets', SPLIT), ('POST', '/v1/jobs', {**job_payload, 'request_id': 'cancel-me'}),
        ('POST', '/v1/jobs/job-a/cancel', None), ('POST', '/v1/jobs', job_payload), ('GET', '/v1/jobs/job-b', None),
        ('POST', '/v1/deployments', dep), ('GET', '/v1/deployments/candidate', None),
        ('DELETE', '/v1/deployments/candidate', None)]
    assert all(h['authorization'] == 'Bearer ' + KEY and h['accept'] == 'application/json'
               and KEY.encode() not in (b or b'') for _, _, h, b in wire.calls)


def test_slow_compile_has_one_pollable_receipt(card, wire, tmp_path):
    raw = sealed(tmp_path / 'raw')
    entered, release = Event(), Event()
    result = {'dataset_version': JOB['dataset_version']}

    def slow(*_):
        entered.set()
        assert release.wait(5), 'client did not return a receipt before compilation completed'
        return response(201, result)

    wire.reply = slow
    try:
        pending = dispatch(card, 'create_dataset', **SPLIT)
        assert pending['state'] == 'in_progress' and entered.wait(2)
        receipt = {'operation_id': pending['operation_id']}
        assert dispatch(card, 'operation_status', **receipt) == pending
        assert dispatch(card, 'create_dataset', **SPLIT) == pending
        for busy in (dispatch(card, 'create_dataset', **{**SPLIT, 'val': ['different']}),
                     dispatch(card, 'upload_episode', episode_id=raw.name)):
            error(busy)
            assert busy['status'] == 409
    finally:
        release.set()
    assert call(card, 'operation_status', **receipt) == result
    error(call(card, 'operation_status', operation_id='absent'))
    assert len(wire.calls) == 1


@pytest.mark.parametrize('name', ['episode', 'images', 'camera', 'manifest', 'journal', 'frame',
                                  'hardlinked-manifest', 'hardlinked-frame'])
def test_upload_never_follows_links(card, wire, tmp_path, name):
    raw = sealed(tmp_path / 'raw')
    paths = {'episode': raw, 'images': raw / 'images', 'camera': raw / 'images/top',
             'manifest': raw / 'manifest.json', 'journal': raw / 'events.jsonl', 'frame': raw / 'images/top/000000.png'}
    path = paths[name.removeprefix('hardlinked-')]
    outside = tmp_path / 'outside'
    # Keep identical, valid contents: only the trust-boundary check can reject them.
    path.rename(outside)
    if name.startswith('hardlinked-'):
        os.link(outside, path)
    else:
        path.symlink_to(outside, target_is_directory=outside.is_dir())
    error(call(card, 'upload_episode', episode_id=raw.name))
    assert not wire.HTTP.called and not wire.HTTPS.called


@pytest.mark.parametrize('alias', ['recording_root', 'TMPDIR'])
def test_upload_refuses_aliased_admin_paths(wire, tmp_path, monkeypatch, alias):
    root = tmp_path.resolve() / 'raw'
    episode = sealed(root)
    link = tmp_path / 'alias'
    link.symlink_to(root if alias == 'recording_root' else os.environ['TMPDIR'], target_is_directory=True)
    if alias == 'TMPDIR':
        monkeypatch.setenv('TMPDIR', str(link))
    card = VLATrainerPlugin(CONFIG, recording_root=link if alias == 'recording_root' else root)
    error(call(card, 'upload_episode', episode_id=episode.name))
    assert not wire.HTTP.called and not wire.HTTPS.called


@pytest.mark.parametrize('damage', ['active', 'not-successful', 'unvalidated', 'other-id', 'counts',
                                    'broken-json', 'missing-journal', 'missing-frame', 'bad-last-image', 'extra-image'])
def test_reported_seal_does_not_replace_local_revalidation(card, wire, tmp_path, damage):
    raw = sealed(tmp_path / 'raw')
    manifest, tail = raw / 'manifest.json', raw / 'images/top/000002.png'
    m = json.loads(manifest.read_bytes())
    if damage in ('active', 'not-successful', 'unvalidated', 'other-id', 'counts'):
        change = {'active': {'outcome': 'recording'}, 'not-successful': {'outcome': 'failed'},
                  'unvalidated': {'raw_status': None}, 'other-id': {'episode_id': 'other'},
                  'counts': {'counts': {**m['counts'], 'action': 99}}}[damage]
        manifest.write_text(json.dumps({**m, **change}), encoding='utf-8')
    elif damage == 'broken-json':
        manifest.write_bytes(b'{')
    elif damage == 'missing-journal':
        (raw / 'events.jsonl').unlink()
    elif damage == 'missing-frame':
        tail.unlink()
    elif damage == 'bad-last-image':
        tail.write_bytes(b'not a valid PNG')
    else:
        (tail.parent / '000003.png').write_bytes(tail.read_bytes())  # valid but not in this journal
    error(call(card, 'upload_episode', episode_id=raw.name))
    assert not wire.HTTP.called and not wire.HTTPS.called
    assert not list(Path(os.environ['TMPDIR']).iterdir())


@pytest.mark.parametrize('field,value', [
    ('cameras.wrist.camera_id', 'bench-top'), ('cameras.wrist.topic', 'bench/wrist'),
    ('camera_stats.wrist.last_stamp_ns', 1), ('state_names', ['joint', 'joint']), ('fps', True),
    ('raw_error', KEY), ('queue.dropped', 1), ('queue.writer_errors', 1),
    ('queue.per_stream', {'image:wrist': {'dds_lost': 1}}), ('queue.per_stream', [])])
def test_upload_rejects_inconsistent_metadata_and_queue_loss(card, wire, tmp_path, field, value):
    raw = sealed(tmp_path / 'raw')
    manifest = raw / 'manifest.json'
    metadata = target = json.loads(manifest.read_bytes())
    *parents, key = field.split('.')
    for parent in parents:
        target = target[parent]
    target[key] = value
    manifest.write_text(json.dumps(metadata), encoding='utf-8')
    error(call(card, 'upload_episode', episode_id=raw.name))
    assert not wire.HTTP.called and not wire.HTTPS.called


@pytest.mark.parametrize('damage', ['missing-view-ref', 'future-ref', 'no-exact-ref', 'late-receipt',
                                    'duplicate-source-stamp', 'missing-final-state', 'seq-gap', 'source-switch'])
def test_upload_rechecks_causal_observations_and_action_sequence(card, wire, tmp_path, damage):
    raw = sealed(tmp_path / 'raw')
    events = [json.loads(line) for line in (raw / 'events.jsonl').read_bytes().splitlines()]
    first, last = (event for event in events if event['kind'] == 'action')
    state0, state1, final = (event for event in events if event['kind'] == 'state')
    refs = first['obs_stamps_ns']['images']
    if damage == 'missing-view-ref':
        del refs['wrist']
    elif damage == 'future-ref':
        refs['wrist'] = first['stamp_ns'] + 1
    elif damage == 'no-exact-ref':
        refs['wrist'] += 1
    elif damage == 'late-receipt':
        wrist = next(event for event in events if event.get('camera') == 'wrist')
        wrist['received_ns'] = first['stamp_ns'] + 1
        manifest = raw / 'manifest.json'
        metadata = json.loads(manifest.read_bytes())
        metadata['camera_stats']['wrist']['first_received_ns'] = wrist['received_ns']
        manifest.write_text(json.dumps(metadata), encoding='utf-8')
    elif damage == 'duplicate-source-stamp':
        state1['stamp_ns'] = state0['stamp_ns']
        last['obs_stamps_ns']['state'] = state0['stamp_ns']
    elif damage == 'missing-final-state':
        final['stamp_ns'] = last['stamp_ns'] - 1
    elif damage == 'seq-gap':
        last['seq'] += 1
    else:
        last['source'] = 'different-fixture'
    write_events(raw, events)
    error(call(card, 'upload_episode', episode_id=raw.name))
    assert not wire.HTTP.called and not wire.HTTPS.called


@pytest.mark.parametrize('damage', ['wrong-format', 'truncated-pixels'])
def test_upload_rechecks_image_decoding_even_for_unused_final_view(card, wire, tmp_path, damage):
    raw = sealed(tmp_path / 'raw')
    frame = raw / 'images/wrist/000002.jpg'
    if damage == 'wrong-format':
        with Image.new('RGB', (8, 6)) as pixels:
            pixels.save(frame, format='PNG')
    else:
        frame.write_bytes(frame.read_bytes()[:-2])  # Remove JPEG EOI, but leave the header readable.
    with Image.open(frame) as header:
        assert header.size == (8, 6)
        if damage == 'truncated-pixels':
            with pytest.raises(OSError):
                header.load()
    error(call(card, 'upload_episode', episode_id=raw.name))
    assert not wire.HTTP.called and not wire.HTTPS.called


@pytest.mark.parametrize('action,fields', [
    ('upload_episode', {}), ('upload_episode', {'episode_id': '../train-1'}),
    ('job_status', {'job_id': '/tmp/other'}), ('cancel_job', {'job_id': 'id?also=1'}),
    ('delete_deployment', {'deployment_id': 'a%2Fb'}), ('deployment_status', {'deployment_id': 'x\nY'}),
    ('create_dataset', {**SPLIT, 'train': []}), ('create_dataset', {**SPLIT, 'val': SPLIT['train']}),
    ('create_dataset', {**SPLIT, 'train': ['train-1', 'shared'], 'val': ['val-1', 'shared']}),
    ('create_dataset', {**SPLIT, 'train': ['a', 'a']}), ('create_dataset', {**SPLIT, 'val': ['../val']}),
    ('submit_job', {**JOB, 'camera_map': {}}), ('submit_job', {**JOB, 'camera_map': {'../top': 'base_0_rgb'}}),
    ('submit_job', {**JOB, 'camera_map': {**CAM, 'another': 'base_0_rgb'}}),
    ('submit_job', {**JOB, 'camera_map': {'top': '/tmp/config'}}), ('submit_job', {**JOB, 'steps': True}),
    ('submit_job', {**JOB, 'steps': 0}), ('submit_job', {**JOB, 'recipe': 'some_module.py'}),
    ('submit_job', {**JOB, 'gpu_ids': [-1]}), ('submit_job', {**JOB, 'gpu_ids': [True]}),
    ('submit_job', {**JOB, 'gpu_ids': [0, 0]}), ('deploy_model', {'model_version': MODEL, 'gpu_ids': [0]})])
def test_bad_action_values_never_reach_transport(card, wire, action, fields):
    error(call(card, action, **fields))
    assert not wire.calls


def test_only_management_arguments_and_no_control_or_inference(card, wire):
    tool, = card.get_tools()
    assert tool['name'] == 'vlatrainer' and not tool['topic_in'] and not tool['topic_out']
    schema = tool['inputSchema']
    assert schema['additionalProperties'] is False
    permitted = {'info', 'upload_episode', 'create_dataset', 'operation_status', 'submit_job', 'job_status',
                 'cancel_job', 'deploy_model', 'deployment_status', 'delete_deployment'}
    assert set(schema['properties']['action']['enum']) == set(schema['x-action-params']) == permitted
    assert KEY not in json.dumps([tool, call(card, 'info')])
    for field in ('url', 'endpoint', 'path', 'recording_root', 'api_key', 'headers', 'config', 'command', 'verify'):
        assert field not in schema['properties']
        error(call(card, 'submit_job', **JOB, **{field: KEY}))
    for action in ('config', 'infer', 'start', 'control'):
        error(call(card, action))
    assert not wire.calls


@pytest.fixture
def bundle_module(monkeypatch):
    monkeypatch.syspath_prepend(str(ACTUCORE.parent))
    monkeypatch.setitem(sys.modules, 'logsafe', SimpleNamespace(install=lambda: None))
    monkeypatch.setitem(sys.modules, 'rclpy.executors', SimpleNamespace())
    import actucore.main as main
    return main


def test_bundle_reads_trainer_root_not_legacy_recorder_root(bundle_module, wire, tmp_path):
    raw = sealed(tmp_path / 'external-raw')
    bundle = bundle_module.ActuCoreBundle({'plugins': {
        'vla_trainer': {**CONFIG, 'recording_root': str(raw.parent)},
        'vla_recorder': {'recording_root': str(tmp_path / 'missing-legacy-root')}}})
    assert [t['name'] for t in bundle.get_all_tools()] == ['vlatrainer']
    assert call(bundle, 'info')['configured'] is True
    assert not wire.calls
    wire.reply = lambda *_: response(201, {'episode_id': raw.name})
    assert call(bundle, 'upload_episode', episode_id=raw.name) == {'episode_id': raw.name}
    assert len(wire.calls) == 1
    with tarfile.open(fileobj=io.BytesIO(wire.calls[0][3]), mode='r:') as archive:
        assert archive.extractfile('manifest.json').read() == (raw / 'manifest.json').read_bytes()


@pytest.mark.parametrize('settings, configured', [({}, False), ({'endpoint': CONFIG['endpoint']}, False),
    ({'api_key': KEY}, False), (CONFIG, True), ({**CONFIG, 'endpoint': 'http://192.0.2.1:12345'}, False),
    ({**CONFIG, 'api_key': 'malformed fixture bearer'}, False)])
def test_bundle_info_never_exposes_management_configuration(bundle_module, wire, caplog, settings, configured):
    bundle = bundle_module.ActuCoreBundle({'plugins': {'vla_trainer': settings}})
    assert call(bundle, 'info') == {'state': 'idle', 'configured': configured, 'topic_in': [], 'topic_out': []}
    assert not wire.calls
    assert all(value not in caplog.text for value in settings.values())


def test_mcp_rejected_credentials_are_not_logged(bundle_module, monkeypatch, caplog, wire, tmp_path):
    main = bundle_module
    caplog.set_level(logging.DEBUG)
    bundle = main.ActuCoreBundle({'plugins': {'vla_trainer': {**CONFIG, 'enabled': True,
                                                            'recording_root': str(tmp_path / 'raw')}}})
    assert [t['name'] for t in bundle.get_all_tools()] == ['vlatrainer']
    monkeypatch.setattr(main, '_bundle', bundle)
    payload = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'vlatrainer',
                         'arguments': {'action': 'submit_job', **JOB, 'api_key': KEY}}}).encode()
    handler = main.make_handler()
    rpc = handler.__new__(handler)  # the real MCP dispatch, with no HTTP server or socket
    rpc.headers, rpc.rfile, rpc._send = {'Content-Length': str(len(payload))}, io.BytesIO(payload), Mock()
    rpc.do_POST()
    code, body = rpc._send.call_args.args
    assert code == 200 and KEY not in body and KEY not in caplog.text
    error(json.loads(json.loads(body)['result']['content'][0]['text']))
    assert not wire.calls


@pytest.mark.parametrize('endpoint', ['http://worker.invalid', 'http://192.0.2.10', 'http://0.0.0.0:3000',
    'http://8.8.8.8', 'http://9.255.255.255', 'http://11.0.0.0', 'http://172.15.255.255', 'http://172.32.0.0',
    'http://192.167.255.255', 'http://192.169.0.0', 'http://100.64.0.1', 'http://169.254.1.1',
    'http://198.51.100.1', 'http://203.0.113.1', 'http://224.0.0.1', 'http://[fc00::1]', 'http://[fe80::1]',
    'http://[::ffff:10.0.0.1]', 'http://[::ffff:127.0.0.1]', 'http://[::1%25lo0]',
    'http://10.001.2.3', 'http://10.1', 'http://10.1.2.3.', 'http://167772161', 'http://0x0a000001',
    'http://localhost.', 'http://10.1.2.3:0', 'http://10.1.2.3/x', 'http://10.1.2.3%2f',
    'http://127.0.0.1.invalid', 'https://user:pw@worker.invalid', 'https://worker.invalid/api',
    'https://worker.invalid?query', 'https://worker.invalid#fragment', 'file:///tmp/example',
    'https://worker.invalid:65536', 'https://worker.invalid\r\nX-Test: other'])
def test_insecure_or_non_origin_endpoint_refused(tmp_path, wire, endpoint):
    with pytest.raises(ValueError) as exc:
        VLATrainerPlugin({**CONFIG, 'endpoint': endpoint}, recording_root=tmp_path)
    assert KEY not in str(exc.value) and not wire.calls


@pytest.mark.parametrize('endpoint,scheme,host', [('http://localhost:8443', 'HTTP', '127.0.0.1'),
    ('http://127.0.0.2:8443', 'HTTP', '127.0.0.2'), ('http://[::1]:8443', 'HTTP', '::1'),
    ('http://10.0.0.0:8443', 'HTTP', '10.0.0.0'), ('http://10.255.255.255:8443', 'HTTP', '10.255.255.255'),
    ('http://172.16.0.0:8443', 'HTTP', '172.16.0.0'), ('http://172.31.255.255:8443', 'HTTP', '172.31.255.255'),
    ('http://192.168.0.0:8443', 'HTTP', '192.168.0.0'), ('http://192.168.255.255:8443', 'HTTP', '192.168.255.255'),
    ('https://172.16.2.3:8443/', 'HTTPS', '172.16.2.3'), ('https://worker.invalid:8443', 'HTTPS', 'worker.invalid')])
def test_transport_is_direct_and_tls_verifies(wire, tmp_path, monkeypatch, endpoint, scheme, host):
    for name in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        monkeypatch.setenv(name, 'http://proxy.invalid:3128')
    c = VLATrainerPlugin({**CONFIG, 'endpoint': endpoint}, recording_root=tmp_path)
    assert call(c, 'job_status', job_id='my-job') == {}
    conn = getattr(wire, scheme)
    conn.assert_called_once()
    assert conn.call_args.args == (host, 8443)
    if scheme == 'HTTPS':
        ctx = conn.call_args.kwargs['context']
        assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
    assert wire.calls[0][1] == '/v1/jobs/my-job' and wire.calls[0][2]['authorization'] == 'Bearer ' + KEY
    conn.return_value.close.assert_called_once()


def test_private_ip_tls_uses_process_ca_and_rejects_wrong_peer_before_bearer(tmp_path, monkeypatch):
    openssl = shutil.which('openssl')
    if openssl is None:
        pytest.skip('OpenSSL CLI is needed to generate a temporary test certificate')
    config, cert, key = (tmp_path / name for name in ('tls.cnf', 'cert.pem', 'key.pem'))
    ip, port = '172.16.2.3', 8443
    config.write_text('[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n'
                      '[dn]\nCN=private fixture\n[ext]\nbasicConstraints=critical,CA:TRUE\n'
                      f'subjectAltName=IP:{ip}\n', encoding='ascii')
    subprocess.run([openssl, 'req', '-new', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
                    '-config', str(config), '-out', str(cert), '-keyout', str(key)],
                   capture_output=True, check=True, timeout=10)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(cert, key)
    monkeypatch.delenv('SSL_CERT_FILE', raising=False)
    monkeypatch.delenv('SSLKEYLOGFILE', raising=False)
    setsockopt = socket.socket.setsockopt

    def socketpair_option(sock, level, option, *args):
        if sock.family == socket.AF_UNIX and (level, option) == (socket.IPPROTO_TCP, socket.TCP_NODELAY):
            return  # http.client's TCP-only optimization is irrelevant to this TLS fixture.
        return setsockopt(sock, level, option, *args)

    monkeypatch.setattr(socket.socket, 'setsockopt', socketpair_option)

    for host, trusted, accepted in [(ip, False, False), ('172.16.2.4', True, False), (ip, True, True)]:
        if trusted:
            monkeypatch.setenv('SSL_CERT_FILE', str(cert))
        # TLS and HTTP are real; only the dial is substituted, with no bind or external connection.
        client, peer = socket.socketpair()
        client.settimeout(3)
        peer.settimeout(3)
        received = []

        def serve():
            with peer:
                try:
                    with server_ctx.wrap_socket(peer, server_side=True) as stream, stream.makefile('rb') as source:
                        received.append(source.readline(4096))
                        headers = http.client.parse_headers(source)
                        received.append(headers.get('Authorization'))
                        stream.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}')
                except ssl.SSLError:
                    pass  # The client rejected an untrusted or mismatched certificate.

        dial = Mock(return_value=client)
        monkeypatch.setattr(socket, 'create_connection', dial)
        th = Thread(target=serve, daemon=True)
        th.start()
        try:
            card = VLATrainerPlugin({**CONFIG, 'endpoint': f'https://{host}:{port}'})
            result = call(card, 'job_status', job_id='tls-job')
        finally:
            client.close()
            th.join(4)
        assert not th.is_alive()
        assert [args.args[0] for args in dial.call_args_list] == [(host, port)]
        if accepted:
            assert result == {} and received == [b'GET /v1/jobs/tls-job HTTP/1.1\r\n', 'Bearer ' + KEY]
        else:
            error(result)
            assert received == []


def test_private_https_redirect_does_not_move_bearer(wire):
    card = VLATrainerPlugin({**CONFIG, 'endpoint': 'https://172.16.2.3:8443'})
    wire.reply = lambda *_: response(307, raw=KEY.encode(), location='http://10.1.2.3:8080/' + KEY)
    reply = call(card, 'job_status', job_id='redirect')
    error(reply)
    assert reply['status'] == 307 and len(wire.calls) == 1 and not wire.HTTP.called


@pytest.mark.parametrize('status,body', [(401, KEY.encode()), (409, KEY.encode()), (307, b'{}'),
    (200, KEY.encode()), (200, json.dumps({'nested': [{'echo': KEY}]}).encode()), (200, b'[1]'),
    (200, b'{}' + b' ' * (1 << 20)), (None, None)],
    ids=['unauthorized', 'conflict', 'redirect', 'malformed', 'echo', 'not-object', 'oversized', 'io-error'])
def test_error_redacts_bearer_and_never_follows_or_retries(card, wire, caplog, status, body):
    caplog.set_level(logging.DEBUG)
    if status is None:
        wire.HTTP.return_value.getresponse.side_effect = OSError(KEY)
    else:
        wire.reply = lambda *_: response(status, raw=body, location='https://elsewhere.invalid/' + KEY)
    result = call(card, 'job_status', job_id='test-id')
    error(result)
    if status in (401, 409, 307):
        assert result['status'] == status
    assert len(wire.calls) == 1 and not wire.HTTPS.called and KEY not in caplog.text
    wire.HTTP.return_value.close.assert_called_once()


def test_unconfigured_card_is_inert(tmp_path, wire):
    for cfg in ({}, {'endpoint': CONFIG['endpoint']}, {'api_key': KEY}):
        c = VLATrainerPlugin(cfg, recording_root=tmp_path)
        assert not call(c, 'info')['configured']
        error(call(c, 'job_status', job_id='my-job'))
    assert not wire.calls


def run_guarded(tmp_path, program, *args):
    # A fresh interpreter catches imports even when another test loaded torch or a ROS stub.
    guard = '''
import http.client, socket, sys
from unittest.mock import Mock

offline = Mock(side_effect=AssertionError('no sockets or DNS'))
socket.socket.__init__ = socket.getaddrinfo = offline
class Guard:
    attempted = []
    def find_spec(self, name, *unused):
        if (name.split('.')[0] in {'torch', 'torchvision', 'jax', 'jaxlib', 'lerobot', 'openpi', 'transformers',
                                   'huggingface_hub', 'flax', 'pyarrow', 'datasets', 'rclpy', 'requests',
                                   'sensor_msgs', 'std_msgs', 'services'}
                or {'vla_recorder', 'openpi_worker'} & set(name.split('.'))):
            self.attempted.append(name)
            raise RuntimeError('unexpected trainer dependency: ' + name)
sys.meta_path.insert(0, Guard())
sys.path.insert(0, sys.argv[1])
'''
    checks = '\nassert not Guard.attempted, Guard.attempted\noffline.assert_not_called()\n'
    process = subprocess.run([sys.executable, '-I', '-B', '-c', guard + program + checks, str(ACTUCORE), *args],
                             cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert process.returncode == 0, process.stderr


def test_default_bundle_has_only_idle_trainer_and_explicit_opt_out(tmp_path):
    run_guarded(tmp_path, '''
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(sys.argv[1]).parent))
sys.modules['logsafe'] = SimpleNamespace(install=lambda: None)
# The host may import ROS for startup. The inert card must not use any ROS APIs.
ros = sys.modules['rclpy'] = ModuleType('rclpy')
ros.executors = sys.modules['rclpy.executors'] = ModuleType('rclpy.executors')
http.client.HTTPConnection = http.client.HTTPSConnection = Mock(side_effect=AssertionError('unexpected transport'))

from actucore.main import ActuCoreBundle

legacy = {'enabled': True, 'recording_root': '/unused-legacy-root'}
for cfg in ({}, {'plugins': {'vla_recorder': legacy}}):
    bundle = ActuCoreBundle(cfg)
    tool, = bundle.get_all_tools()
    assert tool['name'] == 'vlatrainer' and not tool['topic_in'] and not tool['topic_out'], tool
    assert bundle.dispatch('vlatrainer', {'action': 'info'}) == {
        'state': 'idle', 'configured': False, 'topic_in': [], 'topic_out': []}
    assert bundle._plugins[0]._root == Path('/recordings/vla')
disabled = ActuCoreBundle({'plugins': {'vla_trainer': {'enabled': False}, 'vla_recorder': legacy}})
assert disabled.get_all_tools() == []
assert disabled.dispatch('vlatrainer', {'action': 'info'}) is None
http.client.HTTPConnection.assert_not_called()
''')


def test_import_and_real_upload_without_model_or_ros_libraries(tmp_path):
    raw = sealed(tmp_path / 'raw')
    run_guarded(tmp_path, '''
import io, time

from plugins.vla_trainer import VLATrainerPlugin
http.client.HTTPConnection = Mock()
conn = http.client.HTTPConnection.return_value
conn.getresponse.return_value.status = 201
conn.getresponse.return_value.read.side_effect = io.BytesIO(b'{"episode_id":"train-1"}').read
c = VLATrainerPlugin({'endpoint': 'http://127.0.0.1:12345', 'api_key': 'test-only-lightweight-client'},
                     recording_root=sys.argv[2])
reply = c.dispatch('vlatrainer', {'action': 'upload_episode', 'episode_id': 'train-1'})
while reply.get('state') == 'in_progress':
    time.sleep(.01)
    reply = c.dispatch('vlatrainer', {'action': 'operation_status', 'operation_id': reply['operation_id']})
assert reply == {'episode_id': 'train-1'}, reply
conn.request.assert_called_once()
''', str(raw.parent))
