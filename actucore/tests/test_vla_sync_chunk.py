"""Real cloud transport and timer/lifecycle timing; the only peer is this test's loopback server.

Run with pytest -s for per-call timings (ms, monotonic), request counts and published values.
No background ROS executor: every tick and every synthetic feedback sample is explicit.
"""

from collections import Counter, defaultdict
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.vla import negotiate
from plugins.vla.plugin import Observation, VLAPlugin
from plugins.vla.providers.vla_cloud import VLACloudProvider


HOST = '127.0.0.1'
MODEL = 'offline-fixture'
NAMES = ['test_joint']
OLD = [[-0.11], [-0.12], [-0.13]]
NEW = [[0.21], [0.22], [0.23]]
STATE, CAMERA = '/offline/state', '/offline/camera'
READY, RECEIPT = '/offline/ready', '/offline/receipt'
SYNC = 'motus.sync_chunk/1'
BUDGET = dict(max_infer_wait_ms=1200, max_state_drift=[0.1], max_exec_steps=3,
              chunk_deadline_ms=700)
CAPS = dict(schema='motus.vla/1', model=MODEL, ready=True, control_mode='joint_position',
            action_dim=1, state_dim=1, state_names=NAMES, action_names=NAMES, control_hz=30,
            chunk_size=3, needs_state=True, n_cameras=1, camera_keys=['view'], supports_rtc=False)
DESC = dict(control_interface='motus.control/1', mode='joint_position', dof=1, joint_names=NAMES,
            limits=dict(lower=[-1], upper=[1], max_delta_per_step=[0.5], max_velocity=[2]),
            rate=dict(max_hz=50, expected_hz=30, watchdog_ms=200, max_obs_age_ms=400),
            sync_chunk=dict(schema=SYNC, ready_topic=READY, receipt_topic=RECEIPT, **BUDGET))

@pytest.mark.parametrize(('model_count', 'driver_count'), [(0, 2), (2, 0), (2, 2), (0, 1), (1, 0), (0, 0)])
def test_sync_requires_both_sides_to_declare_multi_group_actions(model_count, driver_count):
    joints = [f'joint{i}' for i in range(1, 8)] + ['gripper']
    arm = dict(name='arm', mode='joint_position', offset=0, count=7)
    gripper = dict(name='gripper', mode='joint_position', offset=7, count=1)
    model_groups = [arm, gripper] if model_count == 2 else [dict(arm, count=8)] * model_count
    driver_groups = [dict(arm, unit='rad', resource='arm'),
                     dict(gripper, unit='normalized', resource='gripper')]
    if driver_count < 2:
        driver_groups = [dict(driver_groups[0], count=8)] * driver_count
    budget = dict(max_infer_wait_ms=5000, max_state_drift=[0.03] * 7 + [0.05],
                  max_exec_steps=20, chunk_deadline_ms=15000)
    cfg = dict(execution_mode='sync_chunk', sync_chunk=dict(budget, exec_steps=10))
    caps = dict(CAPS, action_dim=8, state_dim=8, state_names=joints, action_names=joints,
                chunk_size=50, control_groups=model_groups)
    desc = dict(DESC, dof=8, joint_names=joints, sync_chunk=dict(DESC['sync_chunk'], **budget))
    if driver_count:
        desc['groups'] = driver_groups

    if max(model_count, driver_count) > 1 and min(model_count, driver_count) == 0:
        with pytest.raises(ValueError, match='action groups on both sides'):
            negotiate.sync_options(cfg, caps, desc)
        assert negotiate.sync_options(dict(cfg, execution_mode='continuous'), caps, desc) is None
    else:
        assert negotiate.sync_options(cfg, caps, desc)['exec_steps'] == 10


HARD_MS = 120
DRIPS, DRIP_S = 30, 0.020  # a valid JSON body can finish only after at least 600 ms
LIMIT_MS = 50


class Bench:
    def __init__(self):
        self.raw = defaultdict(list)
        self.facts = {}

    def call(self, label, func, *args, **kwargs):
        before = time.perf_counter_ns()
        try:
            return func(*args, **kwargs)
        finally:
            self.raw[label].append((time.perf_counter_ns() - before) / 1e6)

    def fast(self, label, func, *args, **kwargs):
        result = self.call(label, func, *args, **kwargs)
        assert self.raw[label][-1] < LIMIT_MS, f'{label} took {self.raw[label][-1]:.3f} ms'
        return result


@pytest.fixture
def bench(request):
    result = Bench()
    yield result
    summary = {}
    for label, raw in result.raw.items():
        ordered = sorted(raw)
        summary[label] = dict(n=len(raw), p50=ordered[math.ceil(len(raw) * .50) - 1],
                              p95=ordered[math.ceil(len(raw) * .95) - 1], max=ordered[-1])
    print('VLA_HTTP ' + json.dumps(dict(case=request.node.name, raw_ms=result.raw,
                                        summary_ms=summary, **result.facts)))


class Reply:
    def __init__(self, *, held=False, drip=False, actions=OLD, delay=0.):
        self.arrived, self.release, self.finished = (threading.Event() for _ in range(3))
        self.drip, self.actions, self.delay = drip, actions, delay
        self.bytes_at = []
        self.complete = False
        if not held:
            self.release.set()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(2)

    def respond(self, reply, body):
        s = self.server
        before = time.perf_counter_ns()
        reply.arrived.set()
        try:
            if not reply.release.wait(2):  # failure escape, never the mechanism of a passing case
                s.errors.append('response gate timed out')
                return
            if reply.delay and s.closing.wait(reply.delay):
                return
            data = json.dumps(body, allow_nan=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data) + (DRIPS if reply.drip else 0)))
            self.end_headers()
            if reply.drip:
                for _ in range(DRIPS):
                    self.wfile.write(b' ')  # legal JSON whitespace, not a partial error response
                    self.wfile.flush()
                    reply.bytes_at.append(time.perf_counter_ns())
                    if s.closing.wait(DRIP_S):
                        return
            self.wfile.write(data)
            self.wfile.flush()
            reply.complete = True
        except (BrokenPipeError, ConnectionResetError):
            pass  # expected when the production deadline shuts the client socket
        finally:
            if self.path == '/infer':
                s.service_ms.append((time.perf_counter_ns() - before) / 1e6)
            reply.finished.set()

    def do_GET(self):
        with self.server.lock:
            self.server.hits[self.path] += 1
        if self.path == '/healthz':
            self.respond(self.server.health, dict(status='ok', ready=True, model=MODEL))
        elif self.path == '/capabilities':
            self.respond(Reply(), CAPS)
        else:
            self.send_error(404)

    def do_POST(self):
        s = self.server
        if self.path != '/infer':
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        with s.lock:
            i = len(s.requests)
            s.hits[self.path] += 1
            s.requests.append(payload)
            s.active += 1
            s.peak = max(s.peak, s.active)
        try:
            if i >= len(s.replies):
                s.errors.append('unexpected extra inference')
                self.send_error(503)
                return
            reply = s.replies[i]
            self.respond(reply, dict(schema=CAPS['schema'], model=MODEL, seq=payload['seq'],
                                     actions=reply.actions))
        finally:
            with s.lock:
                s.active -= 1


@pytest.fixture
def http(monkeypatch, bench):
    initial_threads = set(threading.enumerate())
    server = ThreadingHTTPServer((HOST, 0), Handler)
    allowed = server.server_address
    server.url = f'http://{HOST}:{allowed[1]}'
    server.lock, server.closing = threading.Lock(), threading.Event()
    server.health, server.replies = Reply(), []
    server.hits, server.requests = Counter(), []
    server.errors, server.service_ms, server.active, server.peak = [], [], 0, 0
    for var in ('NO_PROXY', 'no_proxy'):
        monkeypatch.setenv(var, HOST)

    # A wrong port, proxy, host or attempted DNS lookup must not touch any other service.
    def restrict(original, *, resolve=False):
        def checked(*args, **kwargs):
            target = tuple(args[:2]) if resolve else args[1]
            if target != allowed:
                server.errors.append('attempted non-fixture destination')
                raise OSError('only this test listener is permitted')
            return original(*args, **kwargs)
        return checked

    monkeypatch.setattr(socket, 'getaddrinfo', restrict(socket.getaddrinfo, resolve=True))
    for attr in ('connect', 'connect_ex'):
        monkeypatch.setattr(socket.socket, attr, restrict(getattr(socket.socket, attr)))
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01},
                              name='offline-vla-http')
    thread.start()
    try:
        yield server
    finally:
        server.closing.set()
        for reply in [server.health, *server.replies]:
            reply.release.set()
        server.shutdown()
        server.server_close()
        limit = time.monotonic() + 2
        # Also catch daemon probe/inference/close threads, which server_close alone can't join.
        while (remaining := set(threading.enumerate()) - initial_threads) and time.monotonic() < limit:
            for t in remaining:
                t.join(max(0, limit - time.monotonic()))
        survivors = [t.name for t in set(threading.enumerate()) - initial_threads]
        bench.facts.update(http_hits=dict(server.hits), infer_count=len(server.requests),
                           infer_prompts=[p['prompt'] for p in server.requests],
                           peak_infer=server.peak, server_infer_ms=server.service_ms,
                           surviving_threads=survivors)
        assert not survivors and not server.errors and server.active == 0, (survivors, server.errors)


def until(check, *, pump=lambda: None, why, timeout=1.6):
    limit = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < limit, why
        pump()
        time.sleep(.002)


def provider(http, timeout_ms):
    return VLACloudProvider(DESC, dict(endpoint=http.url, cloud_model_name=MODEL,
                                       timeout_ms=timeout_ms))


def test_health_reads_cache_not_the_held_request(http, bench):
    http.health.release.clear()
    with closing(provider(http, 400)) as cloud:
        cloud.capabilities()
        bench.fast('probe_start', cloud.start_health_probe)
        assert http.health.arrived.wait(1)
        for _ in range(24):
            assert bench.fast('health_while_held', cloud.health) is False
        assert http.hits['/healthz'] == 1 and not http.health.finished.is_set()
        http.health.release.set()
        until(lambda: bench.fast('health_after_release', cloud.health), why='health cache stayed false')
        for _ in range(24):
            assert bench.fast('health_cached_ready', cloud.health) is True
        assert http.hits['/healthz'] == 1


def test_slow_health_probe_cancels_at_deadline_but_keeps_cache_until_expiry(http, bench, monkeypatch):
    with closing(provider(http, HARD_MS)) as cloud:
        cloud.capabilities()
        cloud.start_health_probe()
        until(cloud.health, why='initial probe never populated a healthy cache')
        expiry = cloud._healthy_until
        slow = http.health = Reply(held=True, drip=True)
        assert slow.arrived.wait(2), 'no refresh of the cached verdict'
        assert bench.fast('health_during_refresh', cloud.health) is True
        # Measure cancellation on the client, not when the server notices the disconnect.
        flight = cloud._active['health']
        slow.release.set()
        assert bench.call('probe_deadline', flight.done.wait, .4)
        elapsed = bench.raw['probe_deadline'][0]
        bench.facts.update(budget_ms=HARD_MS, planned_drip_ms=DRIPS * DRIP_S * 1000,
                           drip_bytes_at_return=len(slow.bytes_at), complete_at_return=slow.complete)
        assert HARD_MS * .70 <= elapsed < HARD_MS + 40
        assert flight.cancelled and slow.finished.wait(.4)
        assert 3 <= len(slow.bytes_at) < DRIPS and not slow.complete
        assert http.hits['/healthz'] == 2
        assert cloud._healthy_until == expiry and bench.fast('health_after_timeout', cloud.health) is True
        monkeypatch.setattr('plugins.vla.providers.vla_cloud.time', SimpleNamespace(monotonic=lambda: expiry + .01))
        assert bench.fast('health_after_expiry', cloud.health) is False


@pytest.mark.parametrize('fault', ['freeze', 'slow-drip'])
def test_infer_deadline_is_absolute_not_a_per_read_timeout(http, bench, fault):
    reply = Reply(held=fault == 'freeze', drip=fault == 'slow-drip')
    http.replies.append(reply)
    obs = Observation(images={'view': b'fixture-frame'}, prompt='deadline-test',
                      state=[0.0], t_capture_ms=time.time_ns() // 10**6)
    with closing(provider(http, 800)) as cloud:
        cloud.capabilities()
        cloud.configure_infer_timeout(HARD_MS)
        with pytest.raises((RuntimeError, TimeoutError), match=r'(?i)(deadline|time[ -]?out|timed out)'):
            bench.call('infer', cloud.infer, obs)
        elapsed = bench.raw['infer'][0]
        bench.facts.update(budget_ms=HARD_MS, planned_drip_ms=DRIPS * DRIP_S * 1000,
                           drip_bytes_at_return=len(reply.bytes_at), complete_at_return=reply.complete)
        assert reply.arrived.is_set() and len(http.requests) == 1
        assert HARD_MS * .70 <= elapsed < HARD_MS + 40, f'{fault}: {elapsed:.3f} ms'
        assert not reply.complete
        if fault == 'slow-drip':
            assert 3 <= len(reply.bytes_at) < DRIPS
        reply.release.set()


def test_same_slow_drip_really_completes_with_a_longer_deadline(http, bench):
    reply = Reply(drip=True)
    http.replies.append(reply)
    with closing(provider(http, 1800)) as cloud:
        obs = Observation(images={'view': b'fixture-frame'}, prompt='drip-positive-control',
                          state=[0.], t_capture_ms=time.time_ns() // 10**6)
        assert bench.call('full_drip', cloud.infer, obs) == OLD
    assert reply.finished.wait(1) and reply.complete and len(reply.bytes_at) == DRIPS
    gaps = [(b - a) / 1e6 for a, b in zip(reply.bytes_at, reply.bytes_at[1:])]
    bench.facts.update(byte_gaps_ms=gaps, per_byte_deadline_ms=HARD_MS)
    assert max(gaps) < HARD_MS < bench.raw['full_drip'][0]


@pytest.fixture
def rig(http, bench, monkeypatch):
    messages, subs = [], {}
    graph = {t: ['std_msgs/msg/String'] for t in (STATE, READY, RECEIPT)}
    graph[CAMERA] = ['sensor_msgs/msg/CompressedImage']

    class Node:
        def __init__(self, _): pass
        def create_publisher(self, *_):
            return SimpleNamespace(publish=lambda m: messages.append(json.loads(m.data)))
        def create_timer(self, _, cb): return cb
        def destroy_timer(self, _): pass
        def destroy_node(self): pass
        def get_topic_names_and_types(self): return list(graph.items())
        def create_subscription(self, _, topic, cb, qos): subs[topic] = cb

    monkeypatch.setitem(sys.modules, 'rclpy.node', SimpleNamespace(Node=Node))
    # conftest installs the in-memory rclpy.qos and sensor/std message classes.
    card = VLAPlugin(dict(provider='vla_cloud', endpoint=http.url, cloud_model_name=MODEL,
                          timeout_ms=500, execution_mode='sync_chunk', sync_chunk=BUDGET), None)
    wires = [dict(topic=STATE, format='state/joint'), dict(topic=CAMERA, format='image/jpeg',
             camera_info=dict(schema='motus.camera/1', topic=CAMERA, id='view'))]

    def start(task):
        out = card.dispatch('start', dict(control_interface=DESC, input_topics=[STATE, CAMERA],
                                          input_bindings=wires, task=task))
        assert out['state'] in ('loading', 'paused'), out
        assert out['execution_mode'] == 'sync_chunk'

    def execute(task):
        out = bench.fast('execute', card.dispatch, 'execute', {'task': task})
        assert out['state'] in ('loading', 'running') and out['task'] == task, out

    def observe(ns=None, *, ready=True):
        ns = time.time_ns() if ns is None else ns
        stamp = SimpleNamespace(sec=ns // 10**9, nanosec=ns % 10**9)
        subs[CAMERA](SimpleNamespace(header=SimpleNamespace(stamp=stamp), data=b'fixture-frame'))
        for topic, data in [(STATE, dict(names=NAMES)),
                            (READY, dict(schema=SYNC, kind='state', stationary=True, ready=True, holder=None))]:
            if topic != READY or ready:
                subs[topic](SimpleNamespace(data=json.dumps(dict(values=[0.], stamp_ms=ns // 10**6, **data))))
        return ns

    def tick():
        bench.fast('tick', card._tick)

    try:
        yield SimpleNamespace(card=card, start=start, execute=execute, observe=observe, tick=tick, messages=messages)
    finally:
        for reply in [http.health, *http.replies]:
            reply.release.set()
        card.stop()
        bench.facts['published_values'] = [m['values'] for m in messages]


def burst(tick, count):
    for _ in range(count):
        tick()
        time.sleep(.004)


def test_current_synchronous_rtt_versus_nonblocking_ticks(http, bench, rig):
    # Same production client, payload shape and injected latency on both sides of the comparison.
    delay = .085
    http.replies.extend(Reply(delay=delay) for _ in range(6))
    obs = Observation(images={'view': b'fixture-frame'}, prompt='latency-reference',
                      state=[0.], t_capture_ms=time.time_ns() // 10**6)
    with closing(provider(http, 500)) as cloud:
        cloud.capabilities()
        for _ in range(5):
            assert bench.call('synchronous_infer', cloud.infer, obs) == OLD
    http.health.release.clear()
    rig.start('latency-reference')
    rig.observe()
    assert http.health.arrived.wait(1)
    burst(rig.tick, 12)
    assert bench.fast('info_during_slow_health', rig.card.dispatch, 'info', {})['state'] == 'loading'
    assert not rig.messages and len(http.requests) == 5
    http.health.release.set()
    until(lambda: rig.card.dispatch('info', {})['state'] == 'paused', pump=rig.tick,
          why='health did not settle to standby')
    rig.observe()
    burst(rig.tick, 12)
    assert not rig.card.dispatch('info', {})['inference_in_flight']
    assert not rig.messages and len(http.requests) == 5
    rig.execute('latency-reference')
    rig.observe()  # Refresh state and ready after slow CI/health probing.
    bench.call('execute_to_first_publish', until, lambda: bool(rig.messages),
               pump=rig.tick, why='no output for current timing comparison')
    assert rig.messages[0]['values'] == OLD[0] and len(http.requests) == 6
    assert min(bench.raw['synchronous_infer']) >= delay * 1000


@pytest.mark.parametrize('action', ['pause', 'interrupt', 'stop', 'execute'])
def test_lifecycle_during_a_real_inflight_inference(http, bench, rig, action):
    old, new = Reply(held=True, actions=OLD), Reply(held=True, actions=NEW)
    http.replies.extend([old, new])
    rig.start('old-task')
    rig.execute('old-task')
    rig.observe()
    until(old.arrived.is_set, pump=rig.tick, why='first HTTP inference was never issued')
    burst(rig.tick, 16)
    assert len(http.requests) == 1 and not rig.messages and not old.finished.is_set()
    assert rig.card.dispatch('info', {})['inference_in_flight']

    out = bench.fast(action, rig.card.dispatch, action, {'task': 'new-task'} if action == 'execute' else {})
    if action == 'execute':
        assert out['state'] in ('running', 'loading') and out['task'] == 'new-task'
    else:
        assert out['state'] == dict(pause='paused', interrupt='interrupted', stop='idle')[action]
    assert not old.finished.is_set()
    burst(rig.tick, 4)
    if action == 'stop':
        rig.start('new-task')  # restarting the card cannot free the old physical slot
        rig.execute('new-task')
    rig.observe()
    burst(rig.tick, 10)
    assert len(http.requests) == 1 and not rig.messages and not old.finished.is_set()
    old.release.set()
    assert old.finished.wait(1) and old.complete  # a valid old chunk really reached the transport
    if action in ('pause', 'interrupt'):
        burst(rig.tick, 6)
        assert not rig.messages and len(http.requests) == 1
        assert bench.fast('resume', rig.card.dispatch, 'resume', {})['state'] == 'running'
    rig.observe()
    until(new.arrived.is_set, pump=rig.tick, why='replacement inference was not issued')
    assert not rig.messages, 'retired reply replayed before replacement HTTP response'
    assert [p['prompt'] for p in http.requests] == [
        'old-task', 'new-task' if action in ('execute', 'stop') else 'old-task']
    new.release.set()
    until(lambda: len(rig.messages) >= len(NEW), pump=rig.tick, why='fresh sentinel chunk not published')
    burst(rig.tick, 4)  # no terminal receipt: no refill and no repeated tail
    values = [m['values'] for m in rig.messages]
    bench.facts.update(late_publications=sum(v in OLD for v in values),
                       residual_publications=max(0, len(values) - len(NEW)),
                       fresh_publications=sum(v in NEW for v in values))
    assert values == NEW and len(http.requests) == 2 and http.peak == 1


@pytest.mark.parametrize('action', ['pause', 'interrupt', 'stop', 'execute'])
def test_partly_published_sync_chunk_leaves_no_residual_step(http, bench, rig, action):
    old = Reply(held=True)
    http.replies.append(old)
    rig.start('old-task')
    rig.execute('old-task')
    rig.observe()
    until(old.arrived.is_set, pump=rig.tick, why='no inference for initial chunk')
    old.release.set()
    until(lambda: bool(rig.messages), pump=rig.tick, why='no first step')
    assert [m['values'] for m in rig.messages] == OLD[:1]
    assert rig.messages[0]['chunk'] == {'index': 0, 'size': len(OLD)}
    bench.fast(action, rig.card.dispatch, action, {'task': 'new-task'} if action == 'execute' else {})
    if action in ('pause', 'interrupt'):
        burst(rig.tick, 4)
        assert bench.fast('resume', rig.card.dispatch, 'resume', {})['state'] == 'running'
    elif action == 'stop':
        rig.start('new-task')
        rig.execute('new-task')
    rig.observe()
    burst(rig.tick, 24)  # longer than two 30 Hz periods; deliberately no terminal feedback
    bench.facts['residual_publications'] = len(rig.messages) - 1
    assert len(rig.messages) == len(http.requests) == 1


@pytest.mark.parametrize('halt', ['pause', 'stop'])
def test_reset_sync_recovers_lost_receipt_without_replaying_old_work(http, rig, halt):
    old, new = Reply(held=True), Reply(actions=NEW)
    http.replies.extend([old, new])
    call = rig.card.dispatch
    rig.start('recover')
    rig.execute('recover')
    rig.observe()
    until(old.arrived.is_set, pump=rig.tick, why='no initial HTTP request')
    confirm = {'confirm_stopped': True}
    assert 'paused' in call('reset_sync', confirm)['message']
    # Publish only the first step, then simulate a disconnected receipt path.
    old.release.set()
    until(lambda: bool(rig.messages), pump=rig.tick, why='no leased step')
    first, = rig.messages
    mode = 'paused' if halt == 'pause' else 'idle'
    assert call(halt, {})['state'] == mode
    until(lambda: call('info', {})['sync_phase'] == 'blocked', why='the physical lease did not expire')
    before = call('info', {})
    assert before['sync_lease_pending'] and before['error']
    for bad in ({}, {'confirm_stopped': False}, {'confirm_stopped': 1}, {'confirm_stopped': 'true'}):
        assert call('reset_sync', bad)['state'] == 'error'
    assert call('info', {})['generation'] == before['generation']
    assert call('info', {})['error'] == before['error']
    queued = time.time_ns()
    result = call('reset_sync', confirm)
    assert result['state'] == mode and result['generation'] > before['generation']
    assert not call('info', {})['sync_lease_pending']
    burst(rig.tick, 4)
    assert call('info', {})['state'] == mode and len(rig.messages) == 1
    if halt == 'stop':
        rig.start('recover')
        rig.execute('recover')
    terminal = dict(schema=SYNC, kind='terminal', status='completed', stationary=True,
                    stamp_ms=time.time_ns() // 10**6,
                    **{k: first[k] for k in ('source', 'session_id', 'generation', 'chunk_id')})
    assert not rig.card.ingest_feedback(terminal, 'terminal')
    rig.observe(queued)
    if halt == 'pause':
        assert call('resume', {})['state'] == 'running'
    burst(rig.tick, 4)
    assert len(rig.messages) == len(http.requests) == 1
    rig.observe(ready=False)
    burst(rig.tick, 4)
    assert len(rig.messages) == len(http.requests) == 1
    rig.observe()
    until(lambda: len(rig.messages) == 2, pump=rig.tick, why='fresh observation did not resume')
    recovered = rig.messages[-1]
    assert recovered['generation'] > first['generation']
    assert recovered['chunk']['index'] == 0 and recovered['values'] == NEW[0]


@pytest.mark.parametrize('halt', ['pause', 'stop'])
def test_reset_sync_refuses_still_running_worker_after_invalidation(http, rig, halt):
    old = Reply(held=True)
    http.replies.append(old)
    rig.start('retire')
    rig.execute('retire')
    rig.observe()
    until(old.arrived.is_set, pump=rig.tick, why='no initial HTTP request')
    call = rig.card.dispatch
    mode = 'paused' if halt == 'pause' else 'idle'
    assert call(halt, {})['state'] == mode
    confirm = {'confirm_stopped': True}
    assert 'inference worker' in call('reset_sync', confirm)['message']
    assert not old.finished.is_set() and not rig.messages
    old.release.set()
    # No timer calls here: reset must reap the exited slot, even when stopped.
    until(lambda: call('reset_sync', confirm)['state'] == mode, why='inference worker did not retire')
    assert not call('info', {})['inference_in_flight'] and not rig.messages
