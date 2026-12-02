"""One raw ROS 2 bag per recording, published as a portable ZIP on save."""

from copy import deepcopy
import fcntl
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import threading
import time
import zipfile


_BAG_NAME = 'bag_0.mcap'
_MCAP_MAGIC = b'\x89MCAP0\r\n'
_STOP = object()


def _create_topic(writer, stream):
    import rosbag2_py as bag

    writer.create_topic(bag.TopicMetadata(
        name=stream['topic'], type=stream['ros_type'], serialization_format='cdr',
        offered_qos_profiles=stream.get('offered_qos_profiles', '')))


def _open_writer(path, streams):
    # Keep plugins/list and card discovery usable without the optional MCAP backend.
    import rosbag2_py as bag

    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(path), storage_id='mcap'),
                bag.ConverterOptions('', ''))
    for stream in streams:
        _create_topic(writer, stream)
    return writer


def _sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _reserve_start(directory):
    # Discard removes its draft. Remember only the last start second to keep an
    # immediate restart (even in a new process) from reusing the same name.
    marker = directory / '.recorder-last-start'
    deadline = time.monotonic() + 5
    while True:
        with os.fdopen(os.open(marker, os.O_RDWR | os.O_CREAT, 0o644), 'r+') as last:
            fcntl.flock(last, fcntl.LOCK_EX)
            now = time.time_ns()
            second, fraction = divmod(now, 1_000_000_000)
            episode_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(second))
            stem = 'record-' + episode_id
            partial = directory / ('.' + stem + '.partial')
            final = directory / (stem + '.zip')
            if last.read() != episode_id and not os.path.lexists(final):
                try:
                    partial.mkdir()
                except FileExistsError:
                    pass  # Older deployments reserve this same draft path.
                else:
                    try:
                        last.seek(0)
                        last.write(episode_id)
                        last.truncate()
                        last.flush()
                        os.fsync(last.fileno())
                        _sync_dir(directory)
                    except OSError:
                        partial.rmdir()
                        raise
                    return episode_id, now, partial, final
        if time.monotonic() >= deadline:
            raise RuntimeError('No unused UTC recording second in the last five seconds; check the clock')
        time.sleep(1 - fraction / 1_000_000_000)


class Episode:
    """A bounded single-writer queue. ROS callbacks never wait for disk I/O."""

    def __init__(self, data_dir, task, streams, *, queue_size=256,
                 queue_bytes=64 * 1024 * 1024):
        streams = deepcopy(list(streams))
        topics = [s['topic'] for s in streams]
        if len(set(topics)) != len(topics):
            raise ValueError('Recording requires distinct input topics')
        if queue_size <= 0 or queue_bytes <= 0:
            raise ValueError('Recorder queue limits must be positive')
        self.task = task
        self.streams = streams
        self._by_topic = {s['topic']: s for s in streams}
        self._ended = None
        self._dir = Path(data_dir).expanduser().resolve()
        self._dir.mkdir(parents=True, exist_ok=True)
        self.episode_id, self._started, self.partial, self._final = _reserve_start(self._dir)
        self._bag = self.partial / 'bag'
        self._lock = threading.Lock()
        self._actions = threading.Lock()
        self._queue = queue.Queue(maxsize=queue_size)
        self._queue_bytes = queue_bytes
        self._pending_bytes = 0
        self._state = 'recording'
        self._error = ''
        self._warnings = []
        self._counts = {topic: dict(received=0, written=0, queue_dropped=0,
                                    first_recv_ns=None, last_recv_ns=None,
                                    max_gap_ns=0, clock_regressions=0) for topic in topics}
        try:
            self._write_manifest()
            known = [stream for stream in streams if stream.get('ros_type')]
            self._writer = _open_writer(self._bag, known)
            self._registered = {s['topic'] for s in known}
            self._thread = threading.Thread(target=self._run, name='recorder-writer', daemon=True)
            self._thread.start()
        except BaseException:
            self._writer = None
            shutil.rmtree(self.partial)
            raise

    def bind_stream(self, stream):
        """Bind a selected topic before subscribing. The worker owns bag registration."""
        topic = stream['topic']
        ros_type = stream.get('ros_type')
        if not isinstance(ros_type, str) or not ros_type.strip():
            raise ValueError(f'{topic}: binding requires a ROS message type')
        with self._lock:
            if self._state != 'recording':
                raise RuntimeError(f'Recording is {self._state}')
            if topic not in self._by_topic:
                raise ValueError(f'Topic was not selected for this recording: {topic}')
            selected = self._by_topic[topic]
            for key in ('ros_type', 'format', 'camera_id', 'cam_key', 'role'):
                if key in stream and selected.get(key) and selected[key] != stream[key]:
                    raise ValueError(f'{topic}: conflicting {key}')
            selected.update(deepcopy(stream))

    def write(self, topic, raw_bytes, recv_ns):
        """Queue the original CDR; Humble indexes by the supplied receive time.

        Source headers and timestamps are retained verbatim in the message itself.
        """
        with self._lock:
            if self._state != 'recording':
                return False
            counters = self._counts[topic]
            if not self._by_topic[topic].get('ros_type'):
                raise ValueError(f'{topic}: bind a ROS type before writing')
            previous = counters['last_recv_ns']
            counters['received'] += 1
            if previous is None:
                counters['first_recv_ns'] = recv_ns
            else:
                gap = recv_ns - previous
                counters['max_gap_ns'] = max(counters['max_gap_ns'], gap)
                counters['clock_regressions'] += int(gap < 0)
            counters['last_recv_ns'] = recv_ns
            if self._error:
                return False
            size = len(raw_bytes)
            if self._pending_bytes + size <= self._queue_bytes:
                try:
                    self._queue.put_nowait((topic, bytes(raw_bytes), recv_ns))
                except queue.Full:
                    pass
                else:
                    self._pending_bytes += size
                    return True
            counters['queue_dropped'] += 1
            return False

    def _register_if_known(self, topic):
        if topic not in self._registered:
            with self._lock:
                stream = self._by_topic[topic].copy()
            if stream.get('ros_type'):
                _create_topic(self._writer, stream)
                self._registered.add(topic)

    def _run(self):
        while True:
            entry = self._queue.get()
            if entry is _STOP:
                # A type can become known while its publisher remains silent.
                # Only genuinely unresolved topics exist solely in the manifest.
                if not self._error:
                    for topic in self._by_topic:
                        try:
                            self._register_if_known(topic)
                        except Exception as exc:
                            self._error = f'Registering {topic}: {exc}'
                            break
                return
            topic, raw, timestamp = entry
            try:
                if not self._error:
                    self._register_if_known(topic)
                    self._writer.write(topic, raw, timestamp)
                    with self._lock:
                        self._counts[topic]['written'] += 1
            except Exception as exc:
                with self._lock:
                    self._error = f'Writing {topic}: {exc}'
            finally:
                with self._lock:
                    self._pending_bytes -= len(raw)

    def stats(self):
        with self._lock:
            return {'state': self._state, 'error': self._error, 'warnings': list(self._warnings),
                    'episode_id': self.episode_id, 'started_at_ns': self._started,
                    'ended_at_ns': self._ended,
                    'duration_ns': None if self._ended is None else self._ended - self._started,
                    'streams': deepcopy(self._counts)}

    def update_stream_metadata(self, updates):
        """Attach episode observations (such as a late first frame ID) before finalizing."""
        with self._actions, self._lock:
            if self._state in ('saved', 'discarded', 'interrupted'):
                raise RuntimeError(f'Recording is {self._state}')
            for stream in self.streams:
                extra = updates.get(stream['topic'], {})
                if extra.keys() & {'topic', 'ros_type', 'format', 'cam_key', 'camera_id', 'role'}:
                    raise ValueError('Cannot change the identity of a recorded stream')
                stream.update(deepcopy(extra))

    def _write_manifest(self, state=None, reason=None):
        snapshot = self.stats()
        streams = []
        for stream in self.streams:
            counters = snapshot['streams'][stream['topic']]
            rate = None
            if counters['received'] > 1:
                span = counters['last_recv_ns'] - counters['first_recv_ns']
                if span > 0:
                    rate = (counters['received'] - 1) * 1e9 / span
            streams.append({**stream, **counters, 'observed_hz': rate,
                            'has_samples': counters['written'] > 0})
        manifest = {'schema_version': 2, 'episode_id': self.episode_id, 'task': self.task,
                    'state': state or snapshot['state'], 'started_at_ns': snapshot['started_at_ns'],
                    'ended_at_ns': snapshot['ended_at_ns'], 'duration_ns': snapshot['duration_ns'],
                    'error': reason or snapshot['error'],
                    'serialization_format': 'cdr', 'streams': streams,
                    'degraded': any(s['queue_dropped'] or s.get('identity_error') or
                                    s.get('discovery_warning') for s in streams),
                    'bag_timestamp': 'recorder receive time, Unix nanoseconds',
                    'queue_dropped': sum(s['queue_dropped'] for s in streams)}
        path = self.partial / 'manifest.json'
        temp = path.with_suffix('.tmp')
        with temp.open('w', encoding='utf-8') as out:
            json.dump(manifest, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write('\n')
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)

    def _stop(self):
        if self._state != 'recording':
            return
        with self._lock:
            self._state = 'stopped'
            self._ended = time.time_ns()
        self._queue.put(_STOP)
        self._thread.join()
        # Older Humble builds finalize only on destruction. No worker retains
        # the writer once the thread has drained and joined.
        try:
            close = getattr(self._writer, 'close', None)
            if close is not None:
                close()
        except Exception as exc:
            self._error = self._error or f'Closing ROS bag: {exc}'
        finally:
            self._writer = None

    def _verify_bag(self):
        import yaml

        metadata = yaml.safe_load((self._bag / 'metadata.yaml').read_text('utf-8'))
        info = metadata['rosbag2_bagfile_information']
        if info['storage_identifier'] != 'mcap' or info['relative_file_paths'] != [_BAG_NAME]:
            raise ValueError('Unexpected bag storage or relative file path in metadata.yaml')
        actual = {t['topic_metadata']['name']: t['message_count']
                  for t in (info['topics_with_message_count'] or [])}
        expected = {topic: counters['written'] for topic, counters in self._counts.items()}
        # Some rosbag2 releases omit topics with zero messages from the summary.
        if (info['message_count'] != sum(expected.values()) or
                set(actual) - set(expected) or
                any(actual.get(t, 0) != n for t, n in expected.items())):
            raise ValueError('ROS bag message counts differ from recorder counts')
        with (self._bag / _BAG_NAME).open('rb') as data:
            if data.read(len(_MCAP_MAGIC)) != _MCAP_MAGIC:
                raise ValueError('Invalid MCAP file header')
            data.seek(-len(_MCAP_MAGIC), os.SEEK_END)
            if data.read() != _MCAP_MAGIC:
                raise ValueError('Incomplete MCAP file footer')

    def save(self):
        with self._actions:
            if self._state == 'saved':
                return str(self._final)
            if self._state in ('discarded', 'interrupted'):
                raise RuntimeError(f'Recording is {self._state}')
            self._stop()
            archive = self.partial / 'archive.tmp'
            try:
                if self._error:
                    raise RuntimeError(self._error)
                self._verify_bag()
                self._write_manifest('saved')
                with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED,
                                     allowZip64=True) as package:
                    for path in (self.partial / 'manifest.json', self._bag / 'metadata.yaml',
                                 self._bag / _BAG_NAME):
                        package.write(path, path.name)
                with archive.open('rb') as src:
                    os.fsync(src.fileno())
                # Atomic no-replace publication, even if another process created
                # the destination after this recording reserved its timestamp.
                os.link(archive, self._final)
            except Exception as exc:
                archive.unlink(missing_ok=True)
                self._write_manifest('save_failed', str(exc))
                raise
            # Publication commits at link(). A later cleanup failure cannot undo the
            # visible ZIP. Keep the staging copy if directory durability is uncertain.
            warning = None
            try:
                _sync_dir(self._dir)
            except OSError as exc:
                warning = (f'Archive is visible at {self._final}; directory sync failed, '
                           f'power-loss durability unconfirmed. Kept {self.partial}: {exc}')
            else:
                try:
                    shutil.rmtree(self.partial)
                except OSError as exc:
                    warning = f'Archive saved at {self._final}; staging cleanup failed at {self.partial}: {exc}'
            with self._lock:
                self._state = 'saved'
                if warning:
                    self._warnings.append(warning)
            if warning:
                logging.getLogger(__name__).warning('%s', warning)
            return str(self._final)

    def discard(self):
        with self._actions:
            if self._state == 'discarded':
                return
            if self._state == 'saved':
                raise RuntimeError('Cannot discard a saved recording')
            self._stop()
            shutil.rmtree(self.partial)
            self._state = 'discarded'

    def interrupt(self, reason):
        with self._actions:
            if self._state in ('saved', 'discarded', 'interrupted'):
                return
            self._stop()
            self._state = 'interrupted'
            self._write_manifest(reason=reason)
