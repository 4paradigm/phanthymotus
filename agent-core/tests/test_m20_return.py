"""Independent scenarios for the one-shot simulation, never a device test."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m20_power.return_plan import DockConfig, Observation, ReturnSimulation, demo, preflight


CFG = DockConfig(28, 10, 4, 6, 0, 2.3, -1.5, math.pi / 2)
OTHER = replace(CFG, x_m=2.4)


def sample(t, **changes):
    base = Observation(battery_at=t, soc=27, charge_at=t, charge=0, map_id=0,
                       connected=True, localized=True, route_available=True,
                       obstacle=False, estop=False, other_tasks_quiescent=True,
                       remote_released=True, interlock_held=True,
                       native_dock_verified=True, travel_left_pct=10)
    return replace(base, **changes)


def armed(ttl=120):
    sim = ReturnSimulation(CFG)
    assert sim.authorize(CFG, approved=True, now=0, ttl_s=ttl)
    return sim


def en_route():
    sim = armed()
    assert sim.tick(sample(1, soc=28), now=1).event == "sim_goal"
    return sim


def arrival(sim, **changes):
    return replace(sample(2, soc=17, navigation="arrived", goal_id=sim.goal_id,
                          recognized_dock=CFG, travel_left_pct=0), **changes)


def docking():
    sim = en_route()
    assert sim.tick(arrival(sim), now=2).event == "sim_native_dock"
    return sim


def paired(t, **changes):
    return replace(sample(t, soc=16, charge=2, recognized_dock=CFG,
                          travel_left_pct=0, inflow_w=18, inflow_at=t), **changes)


def check_lock(sim, result, why):
    assert result.phase == "locked" and result.reason == why
    assert result.event == "sim_stop_unconfirmed"
    assert not sim.authorize(CFG, approved=True, now=125, ttl_s=120)
    followup = sim.tick(sample(126), now=126)
    assert followup.phase == "locked" and followup.event is None


@pytest.mark.parametrize("change", [
    {"map_id": 1}, {"map_id": False}, {"threshold_pct": 20}, {"threshold_pct": 101},
    {"travel_pct": 0}, {"dock_pct": True}, {"reserve_pct": 1.5},
    {"x_m": float("inf")}, {"y_m": float("nan")}, {"yaw_rad": -3.2}, {"yaw_rad": "0"},
])
def test_invalid_map_pose_or_energy_plan(change):
    with pytest.raises(ValueError):
        replace(CFG, **change)


def test_read_only_threshold_budget_and_native_codes():
    assert preflight(CFG, 29, 0) == "above_threshold"
    assert preflight(CFG, 28, 0) == preflight(CFG, 20, 0) == "low_battery_read_only"
    assert preflight(CFG, 19, 0) == preflight(CFG, 0, 0) == "insufficient_budget"
    assert [preflight(CFG, 22, code) for code in range(1, 6)] == [
        "approaching_dock", "reported_charging", "leaving_dock", "charger_fault", "docked_no_charge"]
    for soc, charge in [(True, 0), (-1, 0), (101, 0), (10, 6), (None, 0), (15, False)]:
        assert preflight(CFG, soc, charge) == "invalid_sample"


def test_authorization_bound_to_target_and_trip_duration():
    sim = ReturnSimulation(CFG)
    assert sim.tick(sample(1), now=1).reason == "authorization_required"
    assert not sim.authorize(OTHER, approved=True, now=0, ttl_s=30)
    assert not sim.authorize(CFG, approved=1, now=0, ttl_s=30)
    for ttl in (0, 301, True, float("nan")):
        assert not sim.authorize(CFG, approved=True, now=0, ttl_s=ttl)
    assert sim.authorize(CFG, approved=True, now=1, ttl_s=3)
    assert sim.tick(sample(2, soc=29), now=2).phase == "armed"
    assert sim.tick(sample(3), now=3).event == "sim_goal"
    assert not sim.authorize(CFG, approved=True, now=3, ttl_s=120)
    check_lock(sim, sim.tick(sample(4), now=4), "authorization_expired")


def test_concurrent_start_cannot_issue_two_goals():
    sim = ReturnSimulation(CFG)
    with ThreadPoolExecutor(2) as pool:
        grants = list(pool.map(lambda _: sim.authorize(CFG, approved=True, now=0, ttl_s=30), range(2)))
        steps = list(pool.map(lambda _: sim.tick(sample(1), now=1), range(2)))
    assert sum(grants) == 1
    assert sorted(s.event for s in steps) == ["sim_goal", "sim_stop_unconfirmed"]
    assert sim.tick(sample(2), now=2).phase == "locked"


@pytest.mark.parametrize(("changes", "why"), [
    ({"soc": 19}, "insufficient_budget"), ({"travel_left_pct": 11}, "route_over_budget"),
    ({"soc": False}, "invalid_sample"), ({"charge": 2}, "reported_charging"),
    ({"navigation": "running"}, "existing_navigation"), ({"map_id": 1}, "localization_lost"),
    ({"localized": False}, "localization_lost"), ({"route_available": False}, "unreachable"),
    ({"other_tasks_quiescent": False}, "task_conflict"), ({"remote_released": False}, "manual_control"),
    ({"interlock_held": False}, "interlock_lost"), ({"estop": True}, "emergency_stop"),
    ({"obstacle": True}, "obstacle"), ({"connected": False}, "communication_loss"),
    ({"native_dock_verified": False}, "dock_unverified"), ({"travel_left_pct": None}, "unknown_cost"),
    ({"charge_at": 1.1}, "stale_or_replayed"), ({"battery_at": -3}, "stale_or_replayed"),
])
def test_preconditions(changes, why):
    sim = armed()
    check_lock(sim, sim.tick(sample(1, **changes), now=1), why)
    assert sim.goal_id is None


@pytest.mark.parametrize(("changes", "why"), [
    ({"navigation": "failed"}, "arrival_unconfirmed"), ({"goal_id": "old"}, "wrong_goal"),
    ({"travel_left_pct": 1}, "arrival_unconfirmed"), ({"soc": 9}, "insufficient_budget"),
    ({"recognized_dock": None}, "dock_not_identified"), ({"recognized_dock": OTHER}, "dock_not_identified"),
    ({"interlock_held": False}, "interlock_lost"), ({"obstacle": True}, "obstacle"),
    ({"localized": False}, "localization_lost"), ({"charge": 2}, "unexpected_charge_state"),
])
def test_arrival_is_revalidated_before_docking(changes, why):
    sim = en_route()
    check_lock(sim, sim.tick(arrival(sim, **changes), now=2), why)


@pytest.mark.parametrize(("changes", "why"), [
    ({"charge": 5}, "docked_no_charge"), ({"charge": 4}, "charger_fault"),
    ({"charge": 3}, "leaving_dock"), ({"dock_failed": True}, "dock_failure"),
    ({"recognized_dock": None}, "dock_not_identified"), ({"navigation": "running"}, "navigation_conflict"),
    ({"remote_released": False}, "manual_control"), ({"soc": 5}, "reserve_breached"),
    ({"connected": False}, "communication_loss"), ({"charge_at": 2}, "stale_or_replayed"),
])
def test_faults_even_with_positive_inflow(changes, why):
    sim = docking()
    check_lock(sim, sim.tick(paired(3, **changes), now=3), why)


@pytest.mark.parametrize("inflow", [None, False, float("nan"), float("inf"), 0, -2])
def test_two_consecutive_pairs_after_dock_request(inflow):
    sim = docking()
    assert sim.tick(paired(3, charge=1), now=3).reason == "awaiting_charge_report"
    assert sim.tick(paired(4), now=4).reason == "need_second_pair"
    assert sim.tick(paired(5, inflow_w=inflow), now=5).reason == "inflow_unconfirmed"
    assert sim.tick(paired(6), now=6).phase == "verifying"
    assert sim.tick(paired(7), now=7).phase == "sim_charging"
    assert not sim.authorize(CFG, approved=True, now=8, ttl_s=60)
    assert sim.tick(sample(9), now=9).event is None


def test_feedback_must_be_new_on_each_independent_channel():
    for channel in ("battery_at", "charge_at", "inflow_at"):
        sim = docking()
        assert sim.tick(paired(3), now=3).phase == "verifying"
        check_lock(sim, sim.tick(paired(4, **{channel: 3}), now=4), "stale_or_replayed")
    sim = docking()
    sim.tick(paired(3), now=3)
    check_lock(sim, sim.tick(paired(4, charge=0), now=4), "charge_interrupted")


def test_missing_inflow_clock_resets_the_confirmation_sequence():
    sim = docking()
    assert sim.tick(paired(3), now=3).reason == "need_second_pair"
    assert sim.tick(paired(4, inflow_at=None), now=4).reason == "inflow_unconfirmed"
    assert sim.tick(paired(5, inflow_at=4.9), now=5).reason == "need_second_pair"
    assert sim.tick(paired(6, inflow_at=5.8), now=6).phase == "sim_charging"


@pytest.mark.parametrize("stamp", [True, float("nan"), float("inf"), 3.1])
def test_invalid_or_future_inflow_clock(stamp):
    sim = docking()
    check_lock(sim, sim.tick(paired(3, inflow_at=stamp), now=3), "stale_or_replayed")


def test_inflow_must_postdate_dock_and_cannot_be_replayed_from_approach():
    sim = docking()
    check_lock(sim, sim.tick(paired(3, inflow_at=2), now=3), "pre_request_sample")
    sim = docking()
    sim.tick(paired(3, charge=1), now=3)
    check_lock(sim, sim.tick(paired(4, inflow_at=3), now=4), "stale_or_replayed")
    sim = docking()
    sim.tick(paired(4, charge=1, inflow_at=None), now=4)
    check_lock(sim, sim.tick(paired(6, inflow_at=2.5), now=6), "stale_or_replayed")


def test_cancel_estop_missing_feedback_and_time():
    for make in (armed, en_route, docking):
        sim = make()
        check_lock(sim, sim.cancel(), "cancelled")
        sim = make()
        check_lock(sim, sim.cancel(emergency=True), "emergency_stop")
    sim = docking()
    check_lock(sim, sim.tick(None, now=3), "missing_feedback")
    sim = en_route()
    check_lock(sim, sim.tick(arrival(sim), now=0), "invalid_clock")
    sim = docking()
    check_lock(sim, sim.tick(paired(6), now=6), "heartbeat_timeout")
    sim = en_route()
    check_lock(sim, sim.tick(arrival(sim), now=91), "navigation_timeout")
    sim = docking()
    check_lock(sim, sim.tick(paired(32), now=32), "dock_timeout")


def test_two_demonstrations_never_claim_physical_success():
    run = demo()
    assert run["simulation_only"] is True and run["hardware_calls"] == 0
    nominal = run["traces"]["nominal"]
    assert [r["inflow_at"] for r in nominal[-2:]] == [5.9, 6.9]
    assert [r["event"] for r in nominal if r["event"]] == ["sim_goal", "sim_native_dock"]
    assert [r["phase"] for r in nominal] == [
        "armed", "navigating", "navigating", "docking", "docking", "verifying", "sim_charging"]
    assert run["traces"]["docked_without_charge"][-1]["phase"] == "locked"
