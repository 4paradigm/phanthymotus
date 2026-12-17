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
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

ACTUCORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ACTUCORE))
from plugins.vla_trainer import VLATrainerPlugin


KEY = 'test-only-management-bearer-not-a-credential'
TRACE_A, TRACE_B = 'trace-synthetic-a', 'trace-synthetic-b'
RPC_META = {'_trace_id': TRACE_A, 'instance_id': 'instance-synthetic'}
NEW_KEY = 'test-only-replacement-management-sentinel'
CONFIG = {'endpoint': 'http://127.0.0.1:12345', 'api_key': KEY}
NEW_ENDPOINT = 'https://172.16.2.3:8443'
CAM = {'top': 'base_0_rgb', 'wrist': 'left_wrist_0_rgb'}
MS = 1_000_000
SPLIT = dict(train=['train-1'], val=['val-1'], camera_map=CAM)
JOB = dict(request_id='fit-1', dataset_version='ds-' + 'a' * 64, camera_map=CAM, gpu_ids=[2], steps=4)
MODEL = 'm-' + 'b' * 64
BAG_ID = '20231114T221320Z'
MCAP_MAGIC = b'\x89MCAP0\r\n'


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


def recorder_zip(root, *, damage=None, compress=zipfile.ZIP_STORED, customize=None):
    """A synthetic flat archive in the format of Recorder #453, without a ROS writer."""
    root.mkdir(parents=True, exist_ok=True)
    start = 1_700_000_000_000_000_000
    span = 100 * MS

    def stream(topic, fmt, ros_type, n, **extra):
        return dict(topic=topic, format=fmt, ros_type=ros_type, written=n, received=n,
                    queue_dropped=0, has_samples=n > 0, first_recv_ns=start if n else None,
                    last_recv_ns=start + span if n else None, max_gap_ns=span if n else 0,
                    clock_regressions=0, observed_hz=10.0 if n else None, **extra)

    camera = stream('/cam/top', 'image/jpeg', 'sensor_msgs/msg/CompressedImage',
                    0 if damage == 'zero-images' else 2, cam_key='top', camera_id='serial-top', role='overhead',
                    id_source='raw_topic' if damage == 'unnamed-camera' else 'camera_map')
    joints = stream('/skeleton', 'state/joint' if damage == 'joint-format' else 'sensor/skeleton',
                    'std_msgs/msg/String', 2)
    if damage in ('empty-joints', 'unknown-joints', 'invalid-joints'):
        joints['joint_messages_' + {'empty-joints': 'empty', 'unknown-joints': 'unknown_shape',
                                    'invalid-joints': 'invalid_json'}[damage]] = 2
    streams = [camera, joints]
    manifest = dict(schema_version=1, episode_id='wrong-id' if damage == 'wrong-id' else BAG_ID,
                    task='Observe the colored blocks', state='saved', started_at_ns=start,
                    ended_at_ns=start + span, duration_ns=span, error='', serialization_format='cdr',
                    streams=streams, degraded=False, bag_timestamp='recorder receive time, Unix nanoseconds',
                    queue_dropped=0)
    if damage == 'explicit-fps':
        manifest['fps'] = 12
    manifest.update({'null-error': {'error': None}, 'degraded': {'degraded': True},
                     'queue-drop': {'queue_dropped': 1}}.get(damage, {}))
    if customize is not None:
        customize(manifest)
    metadata = {'rosbag2_bagfile_information': {'storage_identifier': 'mcap',
                 'relative_file_paths': ['bag_0.mcap'], 'message_count': sum(x['written'] for x in streams),
                 'topics_with_message_count': [{'topic_metadata': {'name': x['topic'], 'type': x['ros_type'],
                                               'serialization_format': 'cdr'}, 'message_count': x['written']}
                                              for x in streams]}}
    synthetic_records = b'fixture-mcap-body-not-a-real-bag' * 512
    bag = (b'badmagic' if damage == 'bad-header' else MCAP_MAGIC) + synthetic_records
    bag += b'badmagic' if damage == 'bad-footer' else MCAP_MAGIC
    path = root / f'record-{BAG_ID}.zip'
    with zipfile.ZipFile(path, 'w', compression=compress) as archive:
        archive.writestr('manifest.json', '{' if damage == 'bad-json' else json.dumps(manifest))
        archive.writestr('metadata.yaml', json.dumps(metadata))  # JSON is a valid YAML subset.
        archive.writestr('nested/bag_0.mcap' if damage == 'nonflat-member' else 'bag_0.mcap', bag)
        if damage == 'extra-member':
            archive.writestr('unrelated.txt', 'not a Recorder output')
        if damage == 'duplicate-member':
            with pytest.warns(UserWarning, match='Duplicate name'):
                archive.writestr('manifest.json', json.dumps(manifest))
    if damage in ('truncated', 'bad-bag-crc'):
        data = path.read_bytes()
        if damage == 'truncated':
            path.write_bytes(data[:-8])
        else:
            n = data.index(synthetic_records) + len(synthetic_records) // 2
            path.write_bytes(data[:n] + bytes([data[n] ^ 1]) + data[n + 1:])
    return path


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
        if headers.get('content-type') in ('application/x-tar', 'application/zip'):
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


@pytest.mark.parametrize('flavor', [None, 'joint-format', 'explicit-fps', 'unknown-joints', 'invalid-joints'])
def test_recorder_zip_list_and_original_wire_bytes(card, wire, tmp_path, flavor):
    root = tmp_path / 'raw'
    bag = recorder_zip(root, damage=flavor, compress=zipfile.ZIP_DEFLATED if flavor else zipfile.ZIP_STORED)
    raw = sealed(root)
    (root / f'.record-{BAG_ID}.partial').mkdir()
    reply = dispatch(card, 'list_episodes')
    assert reply['total'] == 2 and reply['truncated'] is False
    listed, legacy = reply['episodes']
    assert listed['episode_id'] == BAG_ID and listed['format'] == 'recorder_zip' and listed['ready_for_upload'] is True
    assert listed['cameras'] == ['top'] and listed['counts'] == {'image': 2, 'state': 2, 'action': 0}
    assert listed['fps'] == (12 if flavor == 'explicit-fps' else None)
    assert legacy['episode_id'] == raw.name and legacy['format'] == 'm1_raw' and legacy['ready_for_upload'] is True
    assert not wire.calls and str(root) not in json.dumps(reply)

    data = bag.read_bytes()
    wire.reply = lambda *_: response(201, {'episode_id': BAG_ID})
    assert call(card, 'upload_episode', episode_id=BAG_ID) == {'episode_id': BAG_ID}
    method, path, headers, body = wire.calls[0]
    assert (method, path) == ('PUT', '/v1/episodes/' + BAG_ID)
    assert headers['content-type'] == 'application/zip' and headers['authorization'] == 'Bearer ' + KEY
    assert int(headers['content-length']) == len(data) and headers['x-content-sha256'] == sha256(data).hexdigest()
    assert 'transfer-encoding' not in headers and body == data == bag.read_bytes()
    assert len(wire.calls) == 1


@pytest.mark.parametrize('damage,status', [
    ('zero-images', 'no_valid_samples'), ('unnamed-camera', 'no_valid_samples'),
    ('empty-joints', 'no_valid_samples'), ('bad-json', 'incomplete_or_invalid'),
    ('wrong-id', 'incomplete_or_invalid'), ('truncated', 'incomplete_or_invalid'),
    ('nonflat-member', 'incomplete_or_invalid'), ('extra-member', 'incomplete_or_invalid'),
    ('duplicate-member', 'incomplete_or_invalid'), ('null-error', 'incomplete_or_invalid'),
    ('degraded', 'incomplete_or_invalid'), ('queue-drop', 'incomplete_or_invalid'),
])
def test_recorder_zip_shape_or_missing_samples_never_upload(card, wire, tmp_path, damage, status):
    recorder_zip(tmp_path / 'raw', damage=damage)
    reply = dispatch(card, 'list_episodes')
    row, = reply['episodes']
    assert row['episode_id'] == BAG_ID and row['ready_for_upload'] is False and row['status'] == status
    error(call(card, 'upload_episode', episode_id=BAG_ID))
    assert not wire.calls and str(tmp_path) not in json.dumps(reply)


def test_recorder_v1_png_format_is_still_uploadable(card, wire, tmp_path):
    recorder_zip(tmp_path / 'raw', customize=lambda m: m['streams'][0].update(
        format='image/png', ros_type='sensor_msgs/msg/Image'))
    row, = dispatch(card, 'list_episodes')['episodes']
    assert row['ready_for_upload'] is True and row['cameras'] == ['top']
    assert row['counts'] == {'image': 2, 'state': 2, 'action': 0}
    assert not wire.calls
    assert call(card, 'upload_episode', episode_id=BAG_ID) == {}
    assert wire.calls[0][2]['content-type'] == 'application/zip'


def test_recorder_v2_classifies_camera_and_complete_action_topic_segments(card, wire, tmp_path):
    def manifest_v2(m):
        m['schema_version'] = 2
        camera, joints = m['streams']
        camera.pop('format')
        joints.pop('format')
        joints.update(topic='/fixture/action_states_right/state/joints', joint_messages_empty=1)
        for topic, written, empty in (('/fixture/action_states_right/action/joints', 5, 1), ('/bench/action', 3, 0),
                                      ('/action/bench/joints', 7, 0), ('/bench/Control/joints', 13, 0),
                                      ('/bench/control//joints', 17, 0)):
            m['streams'].append(dict(joints, topic=topic, written=written, received=written,
                                     joint_messages_empty=empty))
        m['streams'].extend([
            dict(joints, topic='/bench/command', format='control/joint', written=11, received=11),
            dict(joints, topic='/bench/control/state', format='state/joint', written=2, received=2),
            dict(camera, topic='/cam/top/info', ros_type='sensor_msgs/msg/CameraInfo', cam_key='intrinsics'),
            dict(camera, topic='/cam/offline', ros_type=None, format='image/jpeg',
                 cam_key='offline', written=0, received=0, has_samples=False),
        ])

    package = recorder_zip(tmp_path / 'raw', customize=manifest_v2)
    row, = dispatch(card, 'list_episodes')['episodes']
    assert row['ready_for_upload'] is True and row['cameras'] == ['top']
    assert row['counts'] == {'image': 2, 'state': 22, 'action': 35}
    assert not wire.calls
    assert call(card, 'upload_episode', episode_id=BAG_ID) == {}
    method, path, headers, body = wire.calls[0]
    assert (method, path, headers['content-type']) == ('PUT', '/v1/episodes/' + BAG_ID, 'application/zip')
    assert body == package.read_bytes()


@pytest.mark.parametrize('flavor', ['control-only', 'camera-info-only'])
def test_recorder_v2_metadata_or_control_is_not_a_training_observation(card, wire, tmp_path, flavor):
    def manifest_v2(m):
        m['schema_version'] = 2
        camera, joints = m['streams']
        camera.pop('format')
        if flavor == 'control-only':
            joints['format'] = 'control/joint'
        else:
            camera['ros_type'] = 'sensor_msgs/msg/CameraInfo'
            camera['format'] = 'image/jpeg'  # v2 ignores the old camera label for non-image ROS types.

    recorder_zip(tmp_path / 'raw', customize=manifest_v2)
    row, = dispatch(card, 'list_episodes')['episodes']
    assert row['status'] == 'no_valid_samples' and row['ready_for_upload'] is False
    assert row['counts'] == ({'image': 2, 'state': 0, 'action': 2} if flavor == 'control-only'
                             else {'image': 0, 'state': 2, 'action': 0})
    error(call(card, 'upload_episode', episode_id=BAG_ID))
    assert not wire.calls


@pytest.mark.parametrize('schema,field,value', [
    (1, 'missing-format', None), (2, 'format', 0), (2, 'ros_type', None),
    (2, 'identity_error', 'unresolved camera'), (2, 'discovery_warning', 'offline'),
    (2, 'queue_dropped', 1), (2, 'queue_dropped', False), (2, 'queue_dropped', '0'),
    (2, 'joint_messages_empty', True), (2, 'joint_messages_empty', 3),
    (3, None, None), (True, None, None),
])
def test_recorder_manifest_versions_and_stream_diagnostics_fail_closed(card, wire, tmp_path, schema, field, value):
    def invalid(m):
        m['schema_version'] = schema
        stream = m['streams'][1]
        if field == 'missing-format':
            stream.pop('format')
        elif field is not None:
            stream[field] = value
            if field in ('identity_error', 'discovery_warning', 'queue_dropped'):
                # Even a dormant/unknown stream must pass diagnostics before it is skipped.
                stream.update(ros_type=None, written=0, received=0, has_samples=False)

    recorder_zip(tmp_path / 'raw', customize=invalid)
    row, = dispatch(card, 'list_episodes')['episodes']
    assert row['status'] == 'incomplete_or_invalid' and row['ready_for_upload'] is False
    error(call(card, 'upload_episode', episode_id=BAG_ID))
    assert not wire.calls


@pytest.mark.parametrize('damage', ['bad-header', 'bad-footer', 'bad-bag-crc'])
def test_recorder_zip_upload_checks_bag_that_listing_never_opens(card, wire, tmp_path, monkeypatch, damage):
    from plugins.vla_trainer import archive

    recorder_zip(tmp_path / 'raw', damage=damage)
    member_open = zipfile.ZipFile.open
    member_chunks = archive._zip_chunks
    payloads = []

    def only_manifest(package, member, *args, **kwargs):
        assert getattr(member, 'filename', member) == 'manifest.json'
        return member_open(package, member, *args, **kwargs)

    def only_manifest_chunks(source, member, offset):
        payloads.append(member.filename)
        return member_chunks(source, member, offset)

    with monkeypatch.context() as listing:
        listing.setattr(zipfile.ZipFile, 'open', only_manifest)
        listing.setattr(archive, '_zip_chunks', only_manifest_chunks)
        row, = dispatch(card, 'list_episodes')['episodes']
        assert row['ready_for_upload'] is True  # summary only, upload does the byte check
        assert payloads == ['manifest.json']
    result = call(card, 'upload_episode', episode_id=BAG_ID)
    error(result)
    assert not wire.calls and str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize('hard', [False, True], ids=['symlink', 'hardlink'])
def test_recorder_zip_ignores_linked_file_and_never_uploads(card, wire, tmp_path, hard):
    source = recorder_zip(tmp_path / 'outside')
    root = tmp_path / 'raw'
    root.mkdir()
    alias = root / source.name
    if hard:
        os.link(source, alias)
    else:
        alias.symlink_to(source)
    result = dispatch(card, 'list_episodes')
    assert result['total'] == 0 and result['episodes'] == []
    error(call(card, 'upload_episode', episode_id=BAG_ID))
    assert not wire.calls and source.is_file()


def test_m1_and_recorder_same_id_fail_closed_without_choosing(card, wire, tmp_path):
    root = tmp_path / 'raw'
    recorder_zip(root)
    sealed(root, BAG_ID)
    result = dispatch(card, 'list_episodes')
    assert result['total'] == 1 and result['truncated'] is False
    row, = result['episodes']
    assert (row['episode_id'], row['format'], row['status'], row['ready_for_upload']) == (
        BAG_ID, None, 'ambiguous_duplicate', False,
    )
    error(call(card, 'upload_episode', episode_id=BAG_ID))
    assert not wire.calls


@pytest.mark.parametrize('race', ['second-source', 'replaced-root'])
def test_recorder_zip_does_not_upload_when_snapshot_source_changes(card, wire, tmp_path, monkeypatch, race):
    from plugins.vla_trainer import archive

    root = tmp_path / 'raw'
    recorder_zip(root)
    read_snapshot = archive._read_recorder_zip
    changes = []

    def change_after_validation(source, size, episode_id, *, upload=False):
        result = read_snapshot(source, size, episode_id, upload=upload)
        if upload:
            changes.append(episode_id)
            if race == 'second-source':
                (root / BAG_ID).mkdir()
            else:
                root.rename(tmp_path / 'retired-recordings')
                recorder_zip(root)
        return result

    monkeypatch.setattr(archive, '_read_recorder_zip', change_after_validation)
    result = call(card, 'upload_episode', episode_id=BAG_ID)
    error(result)
    assert changes == [BAG_ID] and not wire.calls and str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize('compression', [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED], ids=['wire', 'expanded'])
def test_recorder_zip_byte_budgets_without_large_fixture(card, wire, tmp_path, monkeypatch, compression):
    from plugins.vla_trainer import archive

    package = recorder_zip(tmp_path / 'raw', compress=compression)
    with zipfile.ZipFile(package) as z:
        expanded = sum(i.file_size for i in z.infolist())
    if compression == zipfile.ZIP_STORED:
        budget = package.stat().st_size - 1
        assert expanded <= budget < package.stat().st_size
    else:
        budget = expanded - 1
        assert package.stat().st_size < budget < expanded
    monkeypatch.setattr(archive, '_MAX_ARCHIVE', budget)
    row, = dispatch(card, 'list_episodes')['episodes']
    assert row['status'] == 'incomplete_or_invalid' and row['ready_for_upload'] is False
    error(call(card, 'upload_episode', episode_id=BAG_ID))
    assert not wire.calls


@pytest.mark.parametrize('fps', [1, 30, 120])
def test_optional_dataset_fps_schema_and_wire(card, wire, fps):
    schema = card.get_tools()[0]['inputSchema']
    assert schema['properties']['fps'] == {'type': 'integer', 'minimum': 1, 'maximum': 120}
    assert 'fps' in schema['x-action-params']['create_dataset']['params']
    assert 'fps' not in schema['x-action-params']['create_dataset']['required']
    assert all('fps' not in entry['params'] for name, entry in schema['x-action-params'].items() if name != 'create_dataset')
    assert call(card, 'create_dataset', **SPLIT) == {}
    assert call(card, 'create_dataset', **SPLIT, fps=fps, **RPC_META) == {}
    assert [(m, p, json.loads(body)) for m, p, _, body in wire.calls] == [
        ('POST', '/v1/datasets', SPLIT), ('POST', '/v1/datasets', {**SPLIT, 'fps': fps}),
    ]


@pytest.mark.parametrize('fps', [False, True, 1.0, '30', None, 0, -1, 121])
def test_dataset_fps_strict_and_never_accepted_on_job(card, wire, fps):
    assert dispatch(card, 'create_dataset', **SPLIT, fps=fps) == {
        'state': 'error', 'status': 422, 'error': 'fps must be an integer between 1 and 120',
    }
    assert dispatch(card, 'submit_job', **JOB, fps=30)['status'] == 422
    assert not wire.calls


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
    hardlinked = name.startswith('hardlinked-')
    path = paths[name[len('hardlinked-'):] if hardlinked else name]
    outside = tmp_path / 'outside'
    # Keep identical, valid contents: only the trust-boundary check can reject them.
    path.rename(outside)
    if hardlinked:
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
        # Keep the JPEG scan header, but remove all entropy-coded pixel data.
        jpeg = frame.read_bytes()
        scan_length_at = jpeg.index(b'\xff\xda') + 2  # Start of Scan marker, then its length field.
        scan_data_at = scan_length_at + int.from_bytes(jpeg[scan_length_at:scan_length_at + 2], 'big')
        assert scan_data_at < len(jpeg) - 2
        frame.write_bytes(jpeg[:scan_data_at])
    with Image.open(frame) as header:
        assert header.size == (8, 6)
        if damage == 'truncated-pixels':
            with pytest.raises(OSError):
                header.load()
    error(call(card, 'upload_episode', episode_id=raw.name))
    assert not wire.HTTP.called and not wire.HTTPS.called


def test_upload_checks_decoded_format_with_legacy_pillow(card, wire, tmp_path, monkeypatch):
    raw = sealed(tmp_path / 'raw')  # includes both JPEG and PNG cameras
    modern_open = Image.open

    def legacy_open(fp, mode='r'):
        return modern_open(fp, mode)

    monkeypatch.setattr(Image, 'open', legacy_open)
    wire.reply = lambda *_: response(201, {'episode_id': raw.name})
    assert call(card, 'upload_episode', episode_id=raw.name) == {'episode_id': raw.name}
    assert len(wire.calls) == 1

    frame = raw / 'images/wrist/000002.jpg'
    with Image.new('RGB', (8, 6)) as pixels:
        pixels.save(frame, format='GIF')
    denied = call(card, 'upload_episode', episode_id=raw.name)
    error(denied)
    assert len(wire.calls) == 1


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
    management = {'info', 'list_episodes', 'upload_episode', 'create_dataset', 'operation_status', 'submit_job',
                  'job_status', 'cancel_job', 'deploy_model', 'deployment_status', 'delete_deployment'}
    assert set(schema['properties']['action']['enum']) == management | {'config', 'start', 'stop'}
    assert set(schema['x-action-params']) == management
    assert {k for k, v in schema['x-action-params'].items() if v.get('readOnly') is True} == {
        'info', 'list_episodes', 'operation_status', 'job_status', 'deployment_status',
    }
    cfg = tool['configSchema']
    assert cfg == {'type': 'object', 'required': [], 'properties': {
        'endpoint': {'type': 'string', 'scope': 'shared', 'x-sensitive': True},
        'api_key': {'type': 'string', 'scope': 'shared', 'format': 'password'},
    }}
    assert 'recording_root' not in json.dumps(cfg) and CONFIG['endpoint'] not in json.dumps(tool)
    assert KEY not in json.dumps([tool, call(card, 'info')])
    for field in ('url', 'endpoint', 'path', 'recording_root', 'api_key', 'headers', 'config', 'command', 'verify'):
        denied = call(card, 'submit_job', **JOB, **RPC_META, **{field: KEY})
        error(denied)
        assert denied['status'] == 422
    for field in ('url', 'path', 'recording_root', 'headers', 'config', 'command', 'verify'):
        assert field not in schema['properties']
    for action in ('infer', 'control'):
        error(call(card, action))
    assert not wire.calls


@pytest.fixture
def bundle_module(monkeypatch):
    monkeypatch.syspath_prepend(str(ACTUCORE.parent))
    monkeypatch.setitem(sys.modules, 'logsafe', SimpleNamespace(install=lambda: None))
    monkeypatch.setitem(sys.modules, 'rclpy.executors', SimpleNamespace())
    import actucore.main as main
    return main


def in_memory_rpc(main, method, params=None):
    payload = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params or {})).encode()
    handler = main.make_handler()
    rpc = handler.__new__(handler)
    rpc.headers, rpc.rfile, rpc._send = {'Content-Length': str(len(payload))}, io.BytesIO(payload), Mock()
    rpc.do_POST()
    code, body = rpc._send.call_args.args
    assert code == 200
    return json.loads(body)['result']


def test_real_mcp_trainer_lifecycle_and_schema_without_io(bundle_module, monkeypatch, caplog, wire, tmp_path):
    main = bundle_module
    bundle = main.ActuCoreBundle({'plugins': {'vla_trainer': {'recording_root': str(tmp_path / 'raw')}}})
    monkeypatch.setattr(main, '_bundle', bundle)
    caplog.set_level(logging.DEBUG)
    listed = in_memory_rpc(main, 'tools/list')['tools']
    tool, = listed
    assert tool['name'] == 'vlatrainer' and tool['topic_in'] == tool['topic_out'] == []
    assert set(tool['configSchema']['properties']) == {'endpoint', 'api_key'}

    def action(name, **params):
        result = in_memory_rpc(main, 'tools/call', {
            'name': 'vlatrainer', 'arguments': {'action': name, **RPC_META, **params},
        })
        return json.loads(result['content'][0]['text'])

    assert action('info')['configured'] is False
    empty = {'episodes': [], 'total': 0, 'truncated': False}
    assert action('list_episodes') == {'state': 'idle', 'configured': False, **empty}
    for name, field in (('list_episodes', 'url'), ('info', 'api_key'), ('start', 'endpoint'),
                        ('stop', 'concurrent'), ('config', 'concurrent')):
        denied = action(name, **{field: KEY})
        error(denied)
        assert denied['status'] == 422
    assert action('stop')['state'] == 'idle'
    assert action('config', endpoint=NEW_ENDPOINT, api_key=NEW_KEY) == {'state': 'idle', 'configured': True}
    for name, expected in (('start', 'running'), ('start', 'running'), ('stop', 'idle'), ('stop', 'idle')):
        heartbeat = {'state': expected, 'configured': True, 'topic_in': [], 'topic_out': []}
        assert action(name) == action('info') == heartbeat
        assert action('list_episodes') == {'state': expected, 'configured': True, **empty}
        assert not wire.HTTP.called and not wire.HTTPS.called
    assert all(secret not in caplog.text + json.dumps(listed) for secret in (NEW_ENDPOINT, NEW_KEY, TRACE_A))


def test_trace_metadata_does_not_split_an_inflight_upload(bundle_module, monkeypatch, caplog, wire, tmp_path):
    main = bundle_module
    raw = sealed(tmp_path / 'raw')
    bundle = main.ActuCoreBundle({'plugins': {'vla_trainer': {**CONFIG, 'recording_root': str(raw.parent)}}})
    monkeypatch.setattr(main, '_bundle', bundle)
    caplog.set_level(logging.DEBUG)
    entered, release = Event(), Event()

    def worker_reply(method, path, headers, body):
        if method == 'PUT':
            entered.set()
            assert release.wait(8), 'test did not release the upload'
            return response(201, {'episode_id': raw.name})
        return response(202, {'job_id': 'job-fixture'})

    def action(name, trace=None, **args):
        meta = {} if trace is None else {**RPC_META, '_trace_id': trace}
        result = in_memory_rpc(main, 'tools/call', {
            'name': 'vlatrainer', 'arguments': {'action': name, **meta, **args},
        })
        return json.loads(result['content'][0]['text'])

    wire.reply = worker_reply
    try:
        denied = action('upload_episode', TRACE_A, episode_id=raw.name, url='http://fixture.invalid')
        error(denied)
        assert denied['status'] == 422 and not wire.calls
        pending = action('upload_episode', TRACE_A, episode_id=raw.name)
        assert pending['state'] == 'in_progress' and entered.wait(3)
        assert action('upload_episode', TRACE_B, episode_id=raw.name) == pending
        assert action('upload_episode', episode_id=raw.name) == pending
        assert action('operation_status', TRACE_B, operation_id=pending['operation_id']) == pending
        assert len(wire.calls) == 1 and not release.is_set()
    finally:
        release.set()
    assert call(bundle, 'operation_status', operation_id=pending['operation_id'], **RPC_META) == {'episode_id': raw.name}
    assert action('submit_job', TRACE_B, **JOB) == {'job_id': 'job-fixture'}
    upload, job = wire.calls
    assert upload[:2] == ('PUT', '/v1/episodes/' + raw.name)
    with tarfile.open(fileobj=io.BytesIO(upload[3]), mode='r:') as archive:
        assert archive.extractfile('manifest.json').read() == (raw / 'manifest.json').read_bytes()
    assert job[:2] == ('POST', '/v1/jobs') and json.loads(job[3]) == {**JOB, 'recipe': 'pi05_lora'}
    for marker in (TRACE_A, TRACE_B, RPC_META['instance_id'], '_trace_id'):
        assert marker not in caplog.text
        assert all(marker not in json.dumps(call[:3]) and marker.encode() not in call[3] for call in wire.calls)


def test_config_is_atomic_partial_and_empty_restores_yaml_values(card, wire):
    def set_config(**fields):
        reply = dispatch(card, 'config', **fields)
        assert all(value not in json.dumps(reply) for value in (KEY, NEW_KEY, NEW_ENDPOINT))
        return reply

    def read_pair(scheme, host, port, key):
        assert call(card, 'job_status', job_id='my-job') == {}
        assert getattr(wire, scheme).call_args.args == (host, port)
        assert wire.calls[-1][2]['authorization'] == 'Bearer ' + key

    ok = {'state': 'idle', 'configured': True}
    assert set_config(endpoint=NEW_ENDPOINT) == ok
    read_pair('HTTPS', '172.16.2.3', 8443, KEY)
    assert set_config(api_key=NEW_KEY) == ok
    read_pair('HTTPS', '172.16.2.3', 8443, NEW_KEY)
    for invalid in ({'endpoint': CONFIG['endpoint'], 'api_key': 'bad key'},
                    {'endpoint': 'http://192.0.2.1:12345', 'api_key': KEY}):
        error(set_config(**invalid))
        read_pair('HTTPS', '172.16.2.3', 8443, NEW_KEY)
    assert set_config(recording_root='/unused') == {
        'state': 'error', 'status': 422, 'adapter_ok': False, 'error': 'unexpected config argument',
    }
    assert set_config(endpoint='') == ok
    read_pair('HTTP', '127.0.0.1', 12345, NEW_KEY)
    assert set_config(api_key='') == ok
    read_pair('HTTP', '127.0.0.1', 12345, KEY)
    assert set_config(endpoint=NEW_ENDPOINT, api_key=NEW_KEY) == ok
    assert set_config(endpoint=None, api_key=None) == ok
    read_pair('HTTP', '127.0.0.1', 12345, KEY)
    assert dispatch(card, 'start')['state'] == 'running'
    assert set_config(endpoint=NEW_ENDPOINT, api_key=NEW_KEY) == {'state': 'running', 'configured': True}


def test_yaml_bearer_is_validated_without_origin_and_bad_env_cannot_break_bundle(monkeypatch, bundle_module, wire):
    keyvar = 'ACTUCORE_VLA_TRAINER_API_KEY'
    monkeypatch.setenv(keyvar, 'bad env bearer')
    with pytest.raises(ValueError, match='bearer'):
        VLATrainerPlugin({'api_key': 'bad yaml bearer'})
    bundle = bundle_module.ActuCoreBundle({})
    assert not dispatch(bundle, 'info')['configured'] and not wire.calls


@pytest.mark.parametrize('endpoint', [None, CONFIG['endpoint']])
def test_valid_environment_bearer_is_preserved_even_without_origin(monkeypatch, wire, endpoint):
    keyvar = 'ACTUCORE_VLA_TRAINER_API_KEY'
    cfg = {} if endpoint is None else {'endpoint': endpoint}
    monkeypatch.setenv(keyvar, KEY)
    c = VLATrainerPlugin(cfg)
    assert dispatch(c, 'info')['configured'] is bool(endpoint)
    if endpoint is None:
        error(dispatch(c, 'job_status', job_id='unconfigured'))
        assert not wire.calls
        assert dispatch(c, 'config', endpoint=CONFIG['endpoint'])['configured'] is True
    assert dispatch(c, 'job_status', job_id='using-env') == {}
    assert wire.calls[-1][2]['authorization'] == 'Bearer ' + KEY


@pytest.mark.parametrize('endpoint,allowed', [
    ('https://172.31.1.2:8443', True), ('http://10.0.0.3:8443', True),
    ('https://127.0.0.1:8443', True), ('https://localhost:8443', True),
    ('https://[::1]:8443', True), ('https://worker.invalid:8443', False),
    ('https://192.0.2.23:8443', False), ('http://127.0.0.2:8443', False),
    ('https://172.31.1.2', False),
])
def test_config_preserves_host_local_only_policy(wire, endpoint, allowed):
    c = VLATrainerPlugin(CONFIG, local_only=True)
    reply = dispatch(c, 'config', endpoint=endpoint, api_key=NEW_KEY)
    if allowed:
        assert reply == {'state': 'idle', 'configured': True}
    else:
        error(reply)
    assert not wire.calls
    assert dispatch(c, 'job_status', job_id='private') == {}
    assert wire.calls[0][2]['authorization'] == 'Bearer ' + (NEW_KEY if allowed else KEY)


@pytest.mark.parametrize('blocked_at', ['connect', 'response'])
def test_config_does_not_hold_request_lock_and_old_reply_stays_redacted(card, wire, caplog, blocked_at):
    entered, release, configured = Event(), Event(), Event()
    old_reply, new_cfg = [], []
    caplog.set_level(logging.DEBUG)

    def wait_for_reconfiguration():
        entered.set()
        assert release.wait(5), 'test did not release old response'

    def old_response():
        if blocked_at == 'response':
            wait_for_reconfiguration()
        return response(200, {'nested': {'server_echo': KEY}})

    def reconfigure():
        new_cfg.append(dispatch(card, 'config', endpoint=NEW_ENDPOINT, api_key=NEW_KEY))
        configured.set()

    wire.HTTP.return_value.getresponse.side_effect = old_response
    if blocked_at == 'connect':
        old_connection = wire.HTTP.return_value

        def old_connect(*_args, **_kwargs):
            wait_for_reconfiguration()
            return old_connection

        wire.HTTP.side_effect = old_connect
    old = Thread(target=lambda: old_reply.append(dispatch(card, 'job_status', job_id='old')), daemon=True)
    new = Thread(target=reconfigure, daemon=True)
    old.start()
    try:
        assert entered.wait(2), 'old request never reached transport'
        new.start()
        assert configured.wait(2) and old.is_alive() and not release.is_set(), 'config blocked on old I/O'
        assert new_cfg == [{'state': 'idle', 'configured': True}]
        assert dispatch(card, 'job_status', job_id='new') == {}
        for ctor, target in ((wire.HTTP, ('127.0.0.1', 12345)), (wire.HTTPS, ('172.16.2.3', 8443))):
            ctor.assert_called_once()
            assert ctor.call_args.args == target
    finally:
        release.set()
        old.join(5)
        if new.ident is not None:
            new.join(5)
    assert not old.is_alive() and not new.is_alive()
    assert {(p, h['authorization']) for _, p, h, _ in wire.calls} == {
        ('/v1/jobs/old', 'Bearer ' + KEY), ('/v1/jobs/new', 'Bearer ' + NEW_KEY),
    }
    assert len(wire.calls) == 2
    assert len(old_reply) == 1
    error(old_reply[0])
    assert all(secret not in caplog.text + json.dumps([old_reply, new_cfg]) for secret in (KEY, NEW_KEY, NEW_ENDPOINT))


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


def test_list_is_local_and_accepts_empty_or_missing_recording_directory(card, tmp_path, wire):
    c = VLATrainerPlugin({}, recording_root=tmp_path / 'raw')
    expected = {'state': 'idle', 'configured': False, 'episodes': [], 'total': 0, 'truncated': False}
    assert dispatch(c, 'info')['configured'] is False
    assert dispatch(c, 'list_episodes') == expected
    (tmp_path / 'raw').mkdir()
    assert dispatch(c, 'list_episodes') == expected
    assert dispatch(c, 'start')['state'] == 'running'
    assert dispatch(c, 'list_episodes') == {**expected, 'state': 'running'}
    assert not wire.HTTP.called and not wire.HTTPS.called


def test_list_projects_safe_metadata_and_degrades_bad_json(card, wire, tmp_path):
    healthy = sealed(tmp_path / 'raw', 'z-complete')
    failed = sealed(tmp_path / 'raw', 'b-failed')
    malformed = sealed(tmp_path / 'raw', 'a-malformed')
    (malformed / 'manifest.json').write_text('{', encoding='utf-8')
    manifest = failed / 'manifest.json'
    data = json.loads(manifest.read_text())
    data.update(outcome='failed', task=f'Use {tmp_path}/not-in-reply', robot_type='Bearer ' + KEY,
                private_details={'path': str(tmp_path), 'api_key': KEY})
    manifest.write_text(json.dumps(data), encoding='utf-8')
    reply = dispatch(card, 'list_episodes')
    bad_row, failed_row, good_row = reply['episodes']
    assert (reply['total'], reply['truncated']) == (3, False)
    assert bad_row['episode_id'] == malformed.name and bad_row['ready_for_upload'] is False
    assert bad_row['status'] == 'incomplete_or_invalid'
    assert (bad_row['cameras'], bad_row['counts']) == ([], {})
    assert failed_row['episode_id'] == failed.name and failed_row['ready_for_upload'] is False
    assert failed_row['outcome'] == 'failed'
    assert good_row == {'episode_id': healthy.name, 'format': 'm1_raw', 'ready_for_upload': True, 'outcome': 'success',
                        'raw_status': 'valid', 'task': 'Observe the colored blocks', 'robot_type': 'bench',
                        'cameras': ['top', 'wrist'], 'fps': 10, 'counts': {'image': 6, 'state': 3, 'action': 2}}
    assert all(secret not in json.dumps(reply) for secret in (str(tmp_path), KEY, 'private_details'))
    assert not wire.calls


@pytest.mark.parametrize('kind', ['root', 'ancestor', 'episode', 'manifest', 'journal', 'images',
                                  'manifest-hardlink', 'journal-hardlink', 'manifest-fifo', 'journal-fifo',
                                  'images-file'])
def test_list_refuses_aliases_and_nonregular_entries(tmp_path, wire, kind):
    ancestor = tmp_path / 'parent'
    root = ancestor / 'raw'
    raw = sealed(root)
    paths = {'root': root, 'ancestor': ancestor, 'episode': raw, 'manifest': raw / 'manifest.json',
             'journal': raw / 'events.jsonl', 'images': raw / 'images'}
    target = paths[kind.split('-')[0]]
    outside = tmp_path / 'outside'
    target.rename(outside)
    if kind.endswith('-hardlink'):
        os.link(outside, target)
    elif kind.endswith('-fifo'):
        os.mkfifo(target)
    elif kind.endswith('-file'):
        target.write_text('not a directory')
    else:
        target.symlink_to(outside, target_is_directory=outside.is_dir())
    reply = dispatch(VLATrainerPlugin({}, recording_root=root), 'list_episodes', **RPC_META)
    if kind in ('root', 'ancestor'):
        error(reply)
        assert reply == {'state': 'error', 'error': 'unable to inspect recording directory'}
    elif kind == 'episode':
        assert reply == {'state': 'idle', 'configured': False, 'episodes': [], 'total': 0, 'truncated': False}
    else:
        row, = reply['episodes']
        assert row['status'] == 'incomplete_or_invalid' and row['ready_for_upload'] is False
    assert str(tmp_path) not in json.dumps(reply) and not wire.calls


def test_list_is_stably_bounded_and_never_reads_journal_or_images(card, wire, tmp_path, monkeypatch):
    root = tmp_path / 'raw'
    first = sealed(root, 'a-complete')
    for i in reversed(range(205)):
        (root / f'z-{i:03}').mkdir()
    with (first / 'events.jsonl').open('ab') as sparse:
        sparse.truncate(40 << 20)
    attempts = []
    open_file = os.open

    def observe_open(path, *args, **kw):
        name = Path(os.fsdecode(path)).name
        attempts.append(name)
        assert name not in ('events.jsonl', 'top', 'wrist'), name
        return open_file(path, *args, **kw)

    monkeypatch.setattr(os, 'open', observe_open)
    result = dispatch(card, 'list_episodes')
    assert result['total'] == 206 and result['truncated'] is True
    assert len(result['episodes']) == 200
    assert [r['episode_id'] for r in result['episodes']] == ['a-complete'] + [f'z-{i:03}' for i in range(199)]
    assert result['episodes'][0]['ready_for_upload'] is True
    assert 'z-199' not in attempts and 'z-204' not in attempts and not wire.calls


def run_guarded(tmp_path, program, *args, pillow=True):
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
                                   'sensor_msgs', 'std_msgs', 'services', 'rosbag2_py', 'mcap', 'mcap_ros2'}
                or {'vla_recorder', 'openpi_worker'} & set(name.split('.'))):
            self.attempted.append(name)
            raise RuntimeError('unexpected trainer dependency: ' + name)
sys.meta_path.insert(0, Guard())
sys.path.insert(0, sys.argv[1])
'''
    if not pillow:
        guard = guard.replace("'torch',", "'PIL', 'torch',")
    checks = '\nassert not Guard.attempted, Guard.attempted\noffline.assert_not_called()\n'
    env = {'PATH': os.defpath, 'HOME': str(tmp_path), 'TMPDIR': os.environ['TMPDIR'],
           'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
    process = subprocess.run([sys.executable, '-I', '-B', '-c', guard + program + checks, str(ACTUCORE), *args],
                             cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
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


def test_list_without_pillow_or_model_or_ros(tmp_path):
    raw = sealed(tmp_path / 'raw')
    run_guarded(tmp_path, '''
from plugins.vla_trainer import VLATrainerPlugin
c = VLATrainerPlugin({}, recording_root=sys.argv[2])
result = c.dispatch('vlatrainer', {'action': 'list_episodes'})
assert result['total'] == 1 and result['episodes'][0]['ready_for_upload'] is True, result
''', str(raw.parent), pillow=False)


def test_recorder_zip_does_not_import_pillow_ros_mcap_or_models(tmp_path):
    package = recorder_zip(tmp_path / 'raw')
    run_guarded(tmp_path, '''
import io, time

from plugins.vla_trainer import VLATrainerPlugin
http.client.HTTPConnection = Mock()
conn = http.client.HTTPConnection.return_value
conn.getresponse.return_value.status = 201
conn.getresponse.return_value.read.side_effect = io.BytesIO(b'{}').read
def sink(method, path, *, headers, body):
    assert (method, path, headers['Content-Type']) == ('PUT', '/v1/episodes/' + sys.argv[3], 'application/zip')
    assert body.read(4) == b'PK\\x03\\x04'
conn.request.side_effect = sink
card = VLATrainerPlugin({'endpoint': 'http://127.0.0.1:12345', 'api_key': 'test-only-lightweight-client'},
                        recording_root=sys.argv[2])
def call(action, **args):
    return card.dispatch('vlatrainer', {'action': action, **args})
listed, = call('list_episodes')['episodes']
assert listed['format'] == 'recorder_zip' and listed['ready_for_upload'] is True, listed
reply = call('upload_episode', episode_id=sys.argv[3])
end = time.monotonic() + 5
while reply.get('state') == 'in_progress' and time.monotonic() < end:
    time.sleep(.01)
    reply = call('operation_status', operation_id=reply['operation_id'])
assert reply == {}, reply
conn.request.assert_called_once()
''', str(package.parent), BAG_ID, pillow=False)
