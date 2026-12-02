"""Archive publication, raw bytes, backpressure, collisions and interrupted bags.

On a ROS-enabled Jetson, bypass the suite's ROS stubs for real MCAP round trips:
    python3 -m pytest --noconftest perception/tests/test_recorder_storage.py
"""

import json
from pathlib import Path
import sys
import time
import threading
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.recorder import storage


STREAMS = [{'topic': '/joints', 'ros_type': 'std_msgs/msg/String', 'format': 'sensor/skeleton'}]


class Writer:
    def __init__(self, folder, streams):
        self.folder = folder
        self.folder.mkdir()
        self.messages = []
        self.streams = streams

    def write(self, topic, raw, timestamp):
        self.messages.append((topic, raw, timestamp))

    def close(self):
        counts = [{'topic_metadata': {'name': stream['topic']},
                   'message_count': sum(row[0] == stream['topic'] for row in self.messages)}
                  for stream in self.streams]
        info = {'storage_identifier': 'mcap', 'relative_file_paths': ['bag_0.mcap'],
                'message_count': len(self.messages), 'topics_with_message_count': counts}
        (self.folder / 'metadata.yaml').write_text(json.dumps({'rosbag2_bagfile_information': info}))
        (self.folder / 'bag_0.mcap').write_bytes(storage._MCAP_MAGIC * 2)


@pytest.fixture
def episode(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, '_open_writer', Writer)
    return storage.Episode(tmp_path, '将物体移到左侧', STREAMS)


def test_save_drains_and_publishes_flat_package_with_timestamp(episode, tmp_path):
    before = episode.stats()
    assert before['ended_at_ns'] is None and before['duration_ns'] is None
    writer = episode._writer
    buf = bytearray(b'\x00\x01\x02')
    assert episode.write('/joints', buf, 1_000_000_000)
    buf[-1] = 0
    assert episode.write('/joints', buf, 1_125_000_000)
    result = episode.save()
    assert result == str(tmp_path / f'record-{episode.episode_id}.zip')
    assert episode.save() == result and not episode.partial.exists()
    assert writer.messages == [('/joints', b'\x00\x01\x02', 1_000_000_000),
                               ('/joints', b'\x00\x01\x00', 1_125_000_000)]
    with zipfile.ZipFile(result) as archive:
        assert set(archive.namelist()) == {'manifest.json', 'metadata.yaml', 'bag_0.mcap'}
        assert archive.testzip() is None
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['task'] == '将物体移到左侧'
        assert manifest['state'] == 'saved'
        assert episode.episode_id == time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(manifest['started_at_ns'] // 10**9))
        after = episode.stats()
        for key in ('started_at_ns', 'ended_at_ns', 'duration_ns'):
            assert after[key] == manifest[key]
        assert after['started_at_ns'] == before['started_at_ns']
        assert after['duration_ns'] == after['ended_at_ns'] - after['started_at_ns']
        stream = manifest['streams'][0]
        assert stream['observed_hz'] == 8 and stream['written'] == 2
        assert stream['max_gap_ns'] == 125_000_000 and stream['queue_dropped'] == 0
    with pytest.raises(RuntimeError):
        episode.discard()
    assert list(tmp_path.glob('*.zip')) == [Path(result)]


def test_discard_only_removes_own_partial(episode, tmp_path):
    unrelated = tmp_path / 'another.zip'
    unrelated.write_bytes(b'old')
    episode.discard()
    episode.discard()
    assert not episode.partial.exists() and list(tmp_path.glob('*.zip')) == [unrelated]
    assert unrelated.read_bytes() == b'old'


def test_slow_writer_bounds_nonblocking_queue_and_explicitly_counts_drops(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    class SlowWriter(Writer):
        def write(self, *args):
            entered.set()
            assert release.wait(5)
            super().write(*args)

    monkeypatch.setattr(storage, '_open_writer', SlowWriter)
    episode = storage.Episode(tmp_path, '', STREAMS, queue_size=1, queue_bytes=2)
    try:
        assert episode.write('/joints', b'x', 1) and entered.wait(5)
        assert not episode.write('/joints', b'yz', 2)  # byte cap
        assert episode.write('/joints', b'y', 3)
        assert not episode.write('/joints', b'', 4)  # item cap
    finally:
        release.set()
    result = episode.save()
    with zipfile.ZipFile(result) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['queue_dropped'] == 2
        assert manifest['streams'][0]['received'] == 4
        assert manifest['streams'][0]['written'] == 2


def test_writer_error_and_interruption_preserve_partial(episode, tmp_path):
    def fail(*args):
        raise OSError('disk full')

    episode._writer.write = fail
    episode.write('/joints', b'data', 123)
    with pytest.raises(RuntimeError, match='disk full'):
        episode.save()
    assert not list(tmp_path.glob('*.zip'))
    assert 'disk full' in episode.stats()['error']
    assert json.loads((episode.partial / 'manifest.json').read_text())['state'] == 'save_failed'
    episode.interrupt('project stopped')
    assert not episode.write('/joints', b'data', 125)
    assert json.loads((episode.partial / 'manifest.json').read_text())['state'] == 'interrupted'


def test_atomic_publish_keeps_external_file_and_can_be_retried(episode, tmp_path):
    final = tmp_path / f'record-{episode.episode_id}.zip'
    final.write_bytes(b'previous archive')
    with pytest.raises(FileExistsError):
        episode.save()
    assert final.read_bytes() == b'previous archive' and episode.partial.exists()
    final.unlink()
    assert episode.save() == str(final)


def test_rosbag2_round_trip_when_mcap_is_installed(tmp_path):
    rosbag = pytest.importorskip('rosbag2_py')
    # ROS 2 little-endian CDR for std_msgs/msg/String { data: 'ok' }.
    raw = b'\x00\x01\x00\x00\x03\x00\x00\x00ok\x00'
    episode = storage.Episode(tmp_path, '', STREAMS)
    assert episode.write('/joints', raw, 123456789)
    with zipfile.ZipFile(episode.save()) as package:
        package.extractall(tmp_path / 'replay')
    reader = rosbag.SequentialReader()
    reader.open(rosbag.StorageOptions(uri=str(tmp_path / 'replay'), storage_id='mcap'),
                rosbag.ConverterOptions('', ''))
    assert tuple(reader.read_next()) == ('/joints', raw, 123456789)
    assert not reader.has_next()


def test_discarded_episode_id_is_never_reused_in_same_second(tmp_path, monkeypatch):
    clock = FakeClock(monkeypatch)
    monkeypatch.setattr(storage, '_open_writer', Writer)
    first = storage.Episode(tmp_path, '', [])
    first.discard()
    second = storage.Episode(tmp_path, '', [])
    assert first.episode_id == '20261202T000000Z' and second.episode_id == '20261202T000001Z'
    assert second.stats()['started_at_ns'] == clock.ns
    with zipfile.ZipFile(second.save()) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['episode_id'] == second.episode_id and manifest['streams'] == []


def test_silent_topic_and_late_observed_frame_id(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, '_open_writer', Writer)
    streams = [*STREAMS, {'topic': '/cam', 'ros_type': 'sensor_msgs/msg/CompressedImage'}]
    episode = storage.Episode(tmp_path, '', streams)
    episode.write('/cam', b'jpeg', 99)
    episode.update_stream_metadata({'/cam': {'observed_frame_id': 'left'}})
    with zipfile.ZipFile(episode.save()) as archive:
        joints, camera = json.loads(archive.read('manifest.json'))['streams']
        assert joints['received'] == joints['written'] == 0
        assert joints['has_samples'] is False and camera['has_samples'] is True
        assert joints['last_recv_ns'] is None and joints['observed_hz'] is None
        assert camera['written'] == 1 and camera['observed_frame_id'] == 'left'


@pytest.mark.parametrize('streams', [[], STREAMS], ids=['no-wires', 'silent-topic'])
def test_empty_rosbag2_round_trip_when_mcap_is_installed(tmp_path, streams):
    rosbag = pytest.importorskip('rosbag2_py')
    episode = storage.Episode(tmp_path, '', streams)
    with zipfile.ZipFile(episode.save()) as package:
        package.extractall(tmp_path / 'replay')
        manifest = json.loads(package.read('manifest.json'))
        assert all(s['written'] == 0 for s in manifest['streams'])
    reader = rosbag.SequentialReader()
    reader.open(rosbag.StorageOptions(uri=str(tmp_path / 'replay'), storage_id='mcap'),
                rosbag.ConverterOptions('', ''))
    assert not reader.has_next()


@pytest.mark.parametrize('failure,phrase', [('sync', 'durability unconfirmed'),
                                             ('cleanup', 'staging cleanup failed')])
def test_post_publication_failure_keeps_saved_archive_and_warning(episode, monkeypatch, failure, phrase):
    def fail(*_):
        raise OSError('injected filesystem failure')

    if failure == 'sync':
        monkeypatch.setattr(storage, '_sync_dir', fail)
    else:
        monkeypatch.setattr(storage.shutil, 'rmtree', fail)
    episode.write('/joints', b'data', 123)
    final = Path(episode.save())
    assert episode.save() == str(final) and episode.partial.is_dir()
    assert episode.stats()['state'] == 'saved'
    assert len(episode.stats()['warnings']) == 1 and phrase in episode.stats()['warnings'][0]
    with zipfile.ZipFile(final) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read('manifest.json'))['episode_id'] == episode.episode_id
    with pytest.raises(RuntimeError, match='saved recording'):
        episode.discard()
    assert final.is_file()


class FakeClock:
    def __init__(self, monkeypatch):
        self.ns = 1796169600 * 10**9 + 900_000_000  # 2026-12-02 00:00:00.9 UTC
        self.elapsed = 0
        monkeypatch.setattr(storage.time, 'time_ns', lambda: self.ns)
        monkeypatch.setattr(storage.time, 'sleep', self.sleep)
        monkeypatch.setattr(storage.time, 'monotonic', lambda: self.elapsed)

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)
        self.elapsed += seconds


def test_skips_legacy_archive_and_draft_before_start_and_rechecks_after_save(tmp_path, monkeypatch):
    clock = FakeClock(monkeypatch)
    monkeypatch.setattr(storage, '_open_writer', Writer)
    prior = tmp_path / 'record-20261202T000000Z.zip'
    prior.write_bytes(b'prior')
    draft = tmp_path / '.record-20261202T000001Z.partial'
    draft.mkdir()
    first = storage.Episode(tmp_path, '', [])
    assert first.episode_id == '20261202T000002Z'
    assert Path(first.save()).name == 'record-20261202T000002Z.zip'
    second = storage.Episode(tmp_path, '', [])
    assert second.episode_id == '20261202T000003Z'
    second.discard()
    assert prior.read_bytes() == b'prior' and draft.is_dir() and clock.elapsed < 3


def test_clock_rollback_uses_real_unused_second(tmp_path, monkeypatch):
    clock = FakeClock(monkeypatch)
    monkeypatch.setattr(storage, '_open_writer', Writer)
    first = storage.Episode(tmp_path, '', [])
    first.discard()
    clock.ns -= 100 * 10**9
    earlier = storage.Episode(tmp_path, '', [])
    assert earlier.episode_id < first.episode_id and earlier.stats()['started_at_ns'] == clock.ns
    earlier.discard()
    assert clock.elapsed == 0
