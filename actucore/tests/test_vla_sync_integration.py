"""Real ActuCore -> JSON -> real Driver control sink; no ROS or hardware.

Set MOTUS_SYNC_DRIVER_WORKTREE to the explicit Driver worktree to enable the
cross-repository tests. No fallback to CWD, a globally installed Driver or a
sibling checkout. Run with -s for the wire/effect counts.
"""
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import socket
import sys
from threading import Event
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SCHEMA = 'motus.sync_chunk/1'
READY, RECEIPT, STATE = '/bench/ready', '/bench/receipt', '/bench/joints'
VIEWS = {'left': '/bench/left', 'top': '/bench/top'}
NAMES = ['joint_a', 'joint_b']
SOURCE = 'mcp__actucore__vla'
BUDGET = dict(max_infer_wait_ms=500, max_state_drift=[0.03, 0.04],
              max_exec_steps=2, chunk_deadline_ms=600)
DESCRIPTOR = dict(control_interface='motus.control/1', mode='joint_position', dof=2,
                  joint_names=NAMES, units={'angle': 'rad'},
                  limits={'lower': [-1, -1], 'upper': [1, 1], 'max_delta_per_step': [0.2, 0.2],
                          'max_velocity': [2.0, 2.0]},
                  force_torque=None,
                  rate=dict(max_hz=100, expected_hz=20, watchdog_ms=150, max_obs_age_ms=300),
                  sync_chunk=dict(schema=SCHEMA, ready_topic=READY, receipt_topic=RECEIPT, **BUDGET))
CAPS = dict(control_mode='joint_position', action_dim=2, chunk_size=3, control_hz=20,
            needs_state=True, n_cameras=2, camera_keys=list(VIEWS),
            state_names=NAMES, action_names=NAMES)


@pytest.fixture
def driver(monkeypatch):
    requested = os.environ.get('MOTUS_SYNC_DRIVER_WORKTREE')
    if not requested:
        pytest.skip('set MOTUS_SYNC_DRIVER_WORKTREE to explicitly enable cross-repo checks')
    root = Path(requested)
    assert root.is_absolute() and (root / 'common/control/sink.py').is_file(), requested
    root = root.resolve(strict=True)
    monkeypatch.syspath_prepend(str(root))
    mod = importlib.import_module('common.control.sink')
    assert Path(mod.__file__).resolve() == root / 'common/control/sink.py'
    return mod


class Clocks:
    wall = 1_780_000_000_000
    mono = 73_000

    def advance(self, ms, *, wall=True):
        self.mono += ms
        if wall:
            self.wall += ms


class Plant:
    """apply queues a target; only independent feedback changes measured q."""
    def __init__(self, driver, clock, descriptor):
        self.clock = clock
        self.measured = [0.01, -0.01]
        self.applied, self.holds = [], []
        self.sink = driver.ControlSink(descriptor, self.apply, clock=lambda: clock.mono,
                                       wall_clock=lambda: clock.wall,
                                       on_watchdog=lambda: self.holds.append(clock.mono))

    def apply(self, values, gripper):
        assert gripper is None
        self.applied.append(list(values))

    def sample(self, *, stationary=True, **fields):
        payload = dict(schema=SCHEMA, kind='state', stamp_ms=self.clock.wall,
                       values=list(self.measured), ready=True, stationary=stationary, holder=None)
        payload.update(fields)
        return payload

    def settle(self, token):
        assert token is not None and self.applied
        self.measured = self.applied[-1].copy()
        return self.sink.sync_feedback(self.sample(), token=token, completed=True)

    def confirm_hold(self):
        token = self.sink.sync_abort_token
        assert token is not None
        self.clock.advance(1)
        self.sink.sync_feedback(self.sample(), token=token, aborted=True)
        terminal, = self.sink.drain_receipts()
        assert terminal['status'] == 'aborted' and terminal['stationary'] is True
        return terminal


class Provider:
    def __init__(self):
        self.calls = []
        self.entered = Event()
        self.release = Event()
        self.release.set()
        self.caps = deepcopy(CAPS)
        self.reply = [[0.012, -0.01], [0.018, -0.02], [0.13, 0.13]]

    def capabilities(self):
        return self.caps

    def configure_infer_timeout(self, ms):
        self.infer_budget = ms

    def health(self):
        return True

    def close(self):
        pass

    def infer(self, obs):
        self.calls.append(obs)
        self.entered.set()
        assert self.release.wait(1)
        return deepcopy(self.reply)


@pytest.fixture
def rig(monkeypatch, request):
    from plugins.vla import plugin as vla

    # Do not even import the real ROS bindings. The test bus serializes both ways.
    for name in ('std_msgs.msg', 'sensor_msgs.msg'):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(
            String=SimpleNamespace, CompressedImage=SimpleNamespace, Image=SimpleNamespace))
    monkeypatch.setattr(vla, '_sensor_qos', lambda: object())

    def no_network(*args, **kwargs):
        pytest.fail('cross-repo fixture must not start a network transport')

    monkeypatch.setattr(socket.socket, 'connect', no_network)
    monkeypatch.setattr(socket.socket, 'bind', no_network)
    clock, provider, published, subscriptions = Clocks(), Provider(), [], {}
    graph = {topic: ['sensor_msgs/msg/CompressedImage'] for topic in VIEWS.values()}
    graph.update({topic: ['std_msgs/msg/String'] for topic in (STATE, READY, RECEIPT)})
    monkeypatch.setattr(vla, 'time', SimpleNamespace(time=lambda: clock.wall / 1000,
                                                     monotonic=lambda: clock.mono / 1000))

    def open_publisher(card, mode):
        card._node = SimpleNamespace(get_topic_names_and_types=lambda: list(graph.items()),
                                     create_subscription=lambda _, topic, cb, qos: subscriptions.setdefault(topic, cb),
                                     destroy_node=lambda: None)
        card._publisher = SimpleNamespace(publish=lambda msg: published.append(json.loads(msg.data)))

    def discover():
        return {'integration-fixture': lambda *args, **kwargs: provider}

    discover.errors = {}
    monkeypatch.setattr(vla, 'discover', discover)
    monkeypatch.setattr(vla.VLAPlugin, '_open_publisher', open_publisher)
    card = vla.VLAPlugin(dict(provider='integration-fixture', execution_mode='sync_chunk',
                             sync_chunk=deepcopy(BUDGET)), executor=None)
    request.addfinalizer(lambda: card.dispatch('stop', {}))
    request.addfinalizer(provider.release.set)
    wires = [dict(topic=VIEWS[key], format='image/jpeg',
                  camera_info=dict(schema='motus.camera/1', id=key, topic=VIEWS[key]))
             for key in VIEWS]
    wires.append(dict(topic=STATE, format='state/joint'))

    def start(desc=None):
        return card.dispatch('start', dict(control_interface=desc or deepcopy(DESCRIPTOR),
                                           input_topics=[w['topic'] for w in wires],
                                           input_bindings=wires, task='first-task'))

    def emit(topic, payload):
        subscriptions[topic](SimpleNamespace(data=json.dumps(payload)))

    def observe(measured, *, images=VIEWS, state=True, skew=0, names=NAMES):
        for key in images:
            stamp = clock.wall - skew
            card.ingest_image(key, key.encode(), stamp_ms=stamp, received_mono=clock.mono / 1000,
                              stamp_ns=stamp * 1_000_000)
        if state:
            emit(STATE, dict(values=measured, names=names, stamp_ms=clock.wall))

    def pump_until(predicate):
        deadline = time.monotonic() + 1.0
        while not predicate() and time.monotonic() < deadline:
            card._tick()
            time.sleep(0.001)
        assert predicate(), card._info()

    def no_infer(expected):
        provider.entered.clear()
        for _ in range(3):
            card._tick()
            assert not provider.entered.wait(0.01), card._info()
        assert len(provider.calls) == expected

    return SimpleNamespace(card=card, start=start, emit=emit, observe=observe,
                           clock=clock, provider=provider, published=published,
                           subscriptions=subscriptions, pump_until=pump_until, no_infer=no_infer)


def start_and_execute(rig):
    assert rig.start()['state'] == 'paused'
    out = rig.card.dispatch('execute', {'task': 'first-task'})
    assert out['state'] == 'running' and out['task'] == 'first-task', out


def start_with_plant(rig, driver):
    plant = Plant(driver, rig.clock, deepcopy(DESCRIPTOR))
    start_and_execute(rig)
    assert {READY, RECEIPT, STATE, *VIEWS.values()} == rig.subscriptions.keys()
    return plant


@pytest.mark.parametrize('bad', ['legacy-descriptor', 'relative-topic', 'same-topic',
                                  'unknown-mode', 'reversed-model-joints', 'absent-chunk-size',
                                  'bool-chunk-size', 'descriptor-oversize', 'nonfinite-drift'])
def test_sync_fails_closed_at_start(rig, bad):
    descriptor = deepcopy(DESCRIPTOR)
    policy = descriptor['sync_chunk']
    caps = rig.provider.caps
    if bad == 'legacy-descriptor':
        descriptor.pop('sync_chunk')
    elif bad == 'relative-topic':
        policy['ready_topic'] = 'relative'
    elif bad == 'same-topic':
        policy['receipt_topic'] = policy['ready_topic']
    elif bad == 'unknown-mode':
        descriptor['mode'] = caps['control_mode'] = 'joint_velocity'
    elif bad == 'reversed-model-joints':
        caps['state_names'] = NAMES[::-1]
    elif bad == 'absent-chunk-size':
        caps.pop('chunk_size')
    elif bad == 'bool-chunk-size':
        caps['chunk_size'] = True
    elif bad == 'descriptor-oversize':
        policy['max_exec_steps'] = CAPS['chunk_size'] + 1
    elif bad == 'nonfinite-drift':
        policy['max_state_drift'] = [0.01, float('nan')]
    assert rig.start(descriptor)['state'] == 'error'
    assert not rig.published and not rig.provider.calls


def send_block(rig, plant):
    start = len(rig.published)
    rig.observe(plant.measured)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.pump_until(lambda: len(rig.published) == start + 1)
    first = rig.published[-1]
    assert plant.sink.submit(first).applied
    rig.clock.advance(50)
    plant.sink.sync_feedback(plant.sample(stationary=False))
    rig.pump_until(lambda: len(rig.published) == start + 2)
    final = rig.published[-1]
    outcome = plant.sink.submit(final)
    assert outcome.applied and outcome.sync_token is not None, outcome
    return first, final, outcome.sync_token


@pytest.mark.parametrize('bad', ['not-ready', 'moving', 'holder', 'old-ready',
                                  'old-camera', 'missing-camera', 'old-state', 'joint-order', 'drift'])
def test_first_infer_requires_fresh_stationary_measured_observation(rig, bad):
    start_and_execute(rig)
    x = rig.clock
    q = [0.01, -0.01]
    if bad == 'old-state':
        rig.observe(q, images=[])
        x.advance(501)
    rig.observe(q, images=['left'] if bad == 'missing-camera' else VIEWS,
                state=bad != 'old-state', skew=501 if bad == 'old-camera' else 0,
                names=list(reversed(NAMES)) if bad == 'joint-order' else NAMES)
    rig.emit(READY, dict(schema=SCHEMA, kind='state', values=[q[0] + 0.05, q[1]] if bad == 'drift' else q,
                         stamp_ms=x.wall - (501 if bad == 'old-ready' else 0),
                         ready=bad != 'not-ready', stationary=bad != 'moving',
                         holder='other-source' if bad == 'holder' else None))
    rig.no_infer(0)
    assert rig.published == []
    # Positive control: these conditions alone don't accidentally break the harness.
    x.advance(10)
    rig.observe(q)
    rig.emit(READY, dict(schema=SCHEMA, kind='state', values=q, stamp_ms=x.wall,
                         ready=True, stationary=True, holder=None))
    rig.pump_until(lambda: len(rig.published) == 1)


def test_started_inference_cannot_publish_after_measured_drift(rig):
    start_and_execute(rig)
    q = [0.01, -0.01]
    rig.observe(q)
    ready = dict(schema=SCHEMA, kind='state', values=q, stamp_ms=rig.clock.wall,
                 ready=True, stationary=True, holder=None)
    rig.emit(READY, ready)
    rig.provider.release.clear()
    rig.card._tick()
    assert rig.provider.entered.wait(0.5)
    rig.clock.advance(10)
    q_now = [q[0] + 0.05, q[1]]
    rig.emit(READY, dict(ready, stamp_ms=rig.clock.wall, values=q_now))
    rig.provider.release.set()
    # Leave q_obs frozen; an immediate retry with mismatched ready/state is
    # also forbidden. Wait across scheduling cycles for the late result.
    until = time.monotonic() + 0.1
    while time.monotonic() < until:
        rig.card._tick()
        time.sleep(0.001)
    assert len(rig.provider.calls) == 1 and not rig.published


def test_next_inference_needs_real_terminal_and_every_post_completion_sample(rig, driver):
    plant = start_with_plant(rig, driver)
    first, final, token = send_block(rig, plant)
    assert [c['chunk'] for c in (first, final)] == [{'index': 0, 'size': 2}, {'index': 1, 'size': 2}]
    assert first['source'] == SOURCE and first['execution_mode'] == 'sync_chunk'
    assert final['seq'] > first['seq']
    for field in ('session_id', 'generation', 'chunk_id', 'chunk_deadline_ms', 'obs_stamp_ms', 'obs_state'):
        assert first[field] == final[field], field
    assert first['obs_state'] == plant.measured != plant.applied[-1]
    assert 0 < first['chunk_deadline_ms'] - first['stamp_ms'] <= BUDGET['chunk_deadline_ms']
    assert plant.sink.drain_receipts() == []

    # Valid physical progress may maintain the lease after the watchdog window;
    # accepting/applying the final target (or ticking) cannot synthesize completed.
    for _ in range(3):
        rig.clock.advance(70)
        active = plant.sink.sync_feedback(plant.sample(stationary=False), token=token, progress=True)
        assert active and active['ready'] is False
        rig.emit(READY, active)
        plant.sink.tick()
        rig.card._tick()
        assert plant.sink.drain_receipts() == []
        assert len(rig.provider.calls) == 1 and len(rig.published) == 2
    assert plant.holds == []

    rig.clock.advance(1)
    premature = plant.sink.sync_feedback(plant.sample(), completed=True)
    assert premature is None or premature['ready'] is False
    assert plant.sink.drain_receipts() == []
    rig.clock.advance(1)
    ready = plant.settle(token)
    terminal, = plant.sink.drain_receipts()
    assert terminal['status'] == 'completed' and terminal['stationary'] is True
    assert ready['ready'] is True
    rig.emit(READY, ready)
    rig.clock.advance(1)
    rig.observe(plant.measured)
    for field, wrong in dict(source='other-source', session_id='wrong-session',
                             generation=first['generation'] + 1, chunk_id=999,
                             stationary=False, stamp_ms=first['stamp_ms'] - 1).items():
        rig.emit(RECEIPT, {**terminal, field: wrong})
        rig.clock.advance(1)
        rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
        rig.observe(plant.measured)
        rig.no_infer(1)
    before = len(rig.provider.calls)

    rig.emit(RECEIPT, terminal)
    # Source stamps are after the terminal's stamp, but these signals arrived
    # before the card consumed it. Both causality checks must hold.
    rig.clock.advance(1)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.no_infer(1)
    rig.observe(plant.measured)
    rig.pump_until(lambda: len(rig.published) == 3)
    next_first = rig.published[-1]
    assert next_first['chunk_id'] > first['chunk_id'] and next_first['seq'] > final['seq']
    assert next_first['obs_state'] == plant.measured
    assert plant.sink.submit(next_first).applied
    rig.clock.advance(50)
    plant.sink.sync_feedback(plant.sample(stationary=False))
    rig.pump_until(lambda: len(rig.published) == 4)
    next_final = rig.published[-1]
    next_outcome = plant.sink.submit(next_final)
    assert next_outcome.applied and next_outcome.sync_token is not None
    rig.clock.advance(1)
    plant.settle(next_outcome.sync_token)
    next_terminal, = plant.sink.drain_receipts()
    assert next_terminal['chunk_id'] == next_first['chunk_id']
    # Even with a fresh wire stamp and all new data, the duplicate for the
    # old block must not substitute for the newer block's own receipt.
    rig.emit(RECEIPT, dict(terminal, stamp_ms=next_terminal['stamp_ms']))
    rig.clock.advance(1)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.observe(plant.measured)
    rig.no_infer(2)
    print(json.dumps(dict(infer_before_completion=before, infer_after_completion=len(rig.provider.calls),
                          publications=len(rig.published), driver_applies=len(plant.applied),
                          watchdog_holds=len(plant.holds)), sort_keys=True))


@pytest.mark.parametrize('missing', ['left', 'top', 'state'])
def test_a_single_pre_completion_modality_blocks_second_inference(rig, driver, missing):
    plant = start_with_plant(rig, driver)
    _, _, token = send_block(rig, plant)
    rig.clock.advance(15)
    assert plant.settle(token)['ready'] is True
    terminal, = plant.sink.drain_receipts()
    rig.emit(RECEIPT, terminal)
    rig.clock.advance(1)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.observe(plant.measured, images=[k for k in VIEWS if k != missing], state=missing != 'state')
    rig.no_infer(1)
    assert len(rig.published) == 2
    rig.observe(plant.measured, images=[missing] if missing in VIEWS else [], state=missing == 'state')
    rig.pump_until(lambda: len(rig.published) == 3)


def test_completing_before_deadline_cannot_deliver_a_stale_receipt_after_it(rig, driver):
    plant = start_with_plant(rig, driver)
    _, final, token = send_block(rig, plant)
    rig.clock.advance(25)
    plant.settle(token)
    terminal, = plant.sink.drain_receipts()
    assert terminal['status'] == 'completed'
    rig.clock.advance(final['chunk_deadline_ms'] - rig.clock.wall + 1)
    rig.observe(plant.measured)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.emit(RECEIPT, terminal)
    rig.no_infer(1)
    assert len(rig.published) == 2


def test_watchdog_is_not_replaced_by_chunk_deadline(rig, driver):
    plant = start_with_plant(rig, driver)
    _, final, _ = send_block(rig, plant)
    rig.clock.advance(DESCRIPTOR['rate']['watchdog_ms'] + 1, wall=False)
    # The wire deadline remains unexpired even though the monotonic watchdog fires.
    assert rig.clock.wall < final['chunk_deadline_ms']
    plant.sink.tick()
    assert plant.holds
    assert plant.sink.drain_receipts() == []
    assert not plant.sink.submit(dict(final, stamp_ms=rig.clock.wall, seq=final['seq'] + 1)).applied
    terminal = plant.confirm_hold()
    assert terminal['chunk_id'] == final['chunk_id']


def test_continuous_observation_age_and_ttl_keep_their_legacy_limits(driver):
    # Continuous clients must still honor the established observation-age cap.
    clock = Clocks()
    plant = Plant(driver, clock, deepcopy(DESCRIPTOR))
    continuous = dict(schema='motus.control/1', source=SOURCE, mode='joint_position', dof=2,
                      seq=1, priority=50, ttl_ms=100, values=plant.measured.copy())
    clean_sink = plant.sink
    assert not clean_sink.submit(dict(continuous, stamp_ms=clock.wall,
                                      obs_stamp_ms=clock.wall - 301)).applied
    assert not clean_sink.submit(dict(continuous, stamp_ms=clock.wall - 40,
                                      obs_stamp_ms=clock.wall - 40, ttl_ms=39)).applied
    assert clean_sink.submit(dict(continuous, stamp_ms=clock.wall, obs_stamp_ms=clock.wall - 300)).applied
    assert plant.applied == [plant.measured]


def test_expired_wire_step_cannot_use_remaining_block_budget(rig, driver):
    plant = start_with_plant(rig, driver)
    rig.observe(plant.measured)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.pump_until(lambda: len(rig.published) == 1)
    first = rig.published[0]
    assert plant.sink.submit(first).applied
    rig.clock.advance(50)
    plant.sink.sync_feedback(plant.sample(stationary=False))
    rig.pump_until(lambda: len(rig.published) == 2)
    step = rig.published[-1]
    step = dict(step, stamp_ms=rig.clock.wall - 40, ttl_ms=39)
    assert rig.clock.wall <= step['chunk_deadline_ms']
    assert not plant.sink.submit(step).applied and len(plant.applied) == 1


@pytest.mark.parametrize('wrong', ['index-repeat', 'seq-repeat', 'obs-state-changed', 'obs-stamp-changed'])
def test_malformed_followup_cannot_apply_inside_live_lease(rig, driver, wrong):
    plant = start_with_plant(rig, driver)
    rig.observe(plant.measured)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.pump_until(lambda: len(rig.published) == 1)
    first = rig.published[0]
    assert plant.sink.submit(first).applied
    rig.clock.advance(50)
    plant.sink.sync_feedback(plant.sample(stationary=False))
    rig.pump_until(lambda: len(rig.published) == 2)
    step = rig.published[-1]
    patches = {'index-repeat': {'chunk': {'index': 0, 'size': 2}},
               'seq-repeat': {'seq': first['seq']},
               'obs-state-changed': {'obs_state': [0, 0]},
               'obs-stamp-changed': {'obs_stamp_ms': step['obs_stamp_ms'] + 1}}
    assert not plant.sink.submit({**step, **patches[wrong]}).applied
    assert len(plant.applied) == 1
    assert all(receipt['status'] != 'completed' for receipt in plant.sink.drain_receipts())


def test_wall_rollback_cannot_extend_block_lease(rig, driver):
    plant = start_with_plant(rig, driver)
    start_mono = rig.clock.mono
    _, final, token = send_block(rig, plant)
    # Watchdog sees validated progress throughout. Only the block's monotonic
    # deadline can expire. Roll the wall back before it advances slowly.
    rig.clock.wall -= 10
    limit = start_mono + BUDGET['chunk_deadline_ms']
    while rig.clock.mono < limit - 20:
        rig.clock.advance(min(90, limit - 20 - rig.clock.mono), wall=False)
        rig.clock.wall += 1
        if rig.clock.wall <= final['stamp_ms']:
            rig.clock.wall = final['stamp_ms'] + 1
        assert plant.sink.sync_feedback(plant.sample(stationary=False), token=token, progress=True)
        plant.sink.tick()
        assert not plant.sink.drain_receipts() and not plant.holds
    rig.clock.advance(30, wall=False)
    rig.clock.wall += 1
    assert rig.clock.wall < final['chunk_deadline_ms']
    plant.sink.tick()
    assert plant.sink.drain_receipts() == []
    plant.sink.sync_feedback(plant.sample(), token=token, completed=True)
    assert plant.sink.drain_receipts() == []
    assert plant.confirm_hold()['chunk_id'] == final['chunk_id']


def test_new_execute_does_not_replace_live_previous_lease(rig, driver):
    plant = start_with_plant(rig, driver)
    first, _, token = send_block(rig, plant)
    out = rig.card.dispatch('execute', {'task': 'replacement-task'})
    assert out['task'] == 'replacement-task'
    assert rig.card._info()['generation'] > first['generation']
    rig.clock.advance(50)
    rig.observe(plant.measured)
    active = plant.sink.sync_feedback(plant.sample(stationary=False), token=token, progress=True)
    assert active and not active['ready']
    rig.emit(READY, active)
    rig.no_infer(1)
    assert len(plant.applied) == len(rig.published) == 2
    rig.clock.advance(10)
    ready = plant.settle(token)
    terminal, = plant.sink.drain_receipts()
    assert terminal['status'] == 'completed' and ready['ready'] is True
    # Deliver terminal only, then ready, then progressively remove every stale
    # input. Neither same-source lease identity nor a new task can bypass these.
    rig.emit(RECEIPT, terminal)
    rig.no_infer(1)
    rig.clock.advance(1)
    rig.emit(READY, plant.sink.sync_feedback(plant.sample()))
    rig.observe(plant.measured, images=['top'], state=True)
    rig.no_infer(1)
    rig.observe(plant.measured, images=['left'], state=False)
    rig.pump_until(lambda: len(rig.published) == 3)
    latest = rig.published[-1]
    assert latest['generation'] > first['generation'] and latest['chunk_id'] != first['chunk_id']
    assert [obs.prompt for obs in rig.provider.calls] == ['first-task', 'replacement-task']
    assert plant.sink.submit(latest).applied


def test_driver_wrong_new_generation_aborts_instead_of_replacing_live_block(rig, driver):
    plant = start_with_plant(rig, driver)
    first, final, token = send_block(rig, plant)
    rig.clock.advance(50)
    command = dict(first, generation=first['generation'] + 1, seq=final['seq'] + 1,
                   chunk_id=final['chunk_id'] + 1, stamp_ms=rig.clock.wall,
                   obs_stamp_ms=rig.clock.wall, chunk_deadline_ms=rig.clock.wall + 500)
    assert not plant.sink.submit(command).applied
    assert len(plant.applied) == 2 and not plant.sink.drain_receipts()
    rig.clock.advance(1)
    assert plant.settle(token) is None
    assert not plant.sink.drain_receipts()
    terminal = plant.confirm_hold()
    assert (terminal['generation'], terminal['chunk_id']) == (first['generation'], first['chunk_id'])
