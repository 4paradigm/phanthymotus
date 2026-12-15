"""M20 read-only energy check and an isolated, one-shot virtual chassis.

Only preflight() is used by the online watcher. The replay below takes synthetic
observations and returns labels. There is no transport, device or dispatch hook.
All timestamps are seconds on the same simulated monotonic clock.
"""
from dataclasses import asdict, dataclass
import json
import math
from threading import Lock
from uuid import uuid4


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class DockConfig:
    """Fixed, surveyed staging pose in map 0. Costs are SOC percentage points."""
    threshold_pct: int
    travel_pct: int
    dock_pct: int
    reserve_pct: int
    map_id: int
    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self):
        budgets = (self.threshold_pct, self.travel_pct, self.dock_pct, self.reserve_pct)
        if any(type(n) is not int or not 1 <= n <= 100 for n in budgets):
            raise ValueError("threshold and budget must be integer points in [1, 100]")
        if self.threshold_pct <= self.travel_pct + self.dock_pct + self.reserve_pct:
            raise ValueError("threshold must allow for travel, docking and reserve")
        if type(self.map_id) is not int or self.map_id != 0:
            raise ValueError("only map 0 is supported")
        if not all(map(_finite, (self.x_m, self.y_m, self.yaw_rad))) or abs(self.yaw_rad) > math.pi:
            raise ValueError("invalid staging pose in metres and radians")


def preflight(config: DockConfig, soc: int, charge: int) -> str:
    """Classify an already validated battery + BasicStatus.Charge pair. No grant."""
    if type(soc) is not int or not 0 <= soc <= 100 or type(charge) is not int or not 0 <= charge <= 5:
        return "invalid_sample"
    if charge:
        return ("approaching_dock", "reported_charging", "leaving_dock",
                "charger_fault", "docked_no_charge")[charge - 1]
    if soc > config.threshold_pct:
        return "above_threshold"
    if soc < config.travel_pct + config.dock_pct + config.reserve_pct:
        return "insufficient_budget"
    return "low_battery_read_only"


@dataclass(frozen=True)
class Observation:
    # Independent, timestamped BMS and charge reports. The virtual wattmeter's
    # positive inflow is calibrated in the fixture, never inferred from raw amps.
    battery_at: float
    soc: int
    charge_at: float
    charge: int
    map_id: int
    connected: bool
    localized: bool
    route_available: bool
    obstacle: bool
    estop: bool
    other_tasks_quiescent: bool
    remote_released: bool
    interlock_held: bool
    native_dock_verified: bool
    travel_left_pct: int
    navigation: str = "idle"
    goal_id: str | None = None
    recognized_dock: DockConfig | None = None
    dock_failed: bool = False
    inflow_w: float | None = None
    inflow_at: float | None = None


@dataclass(frozen=True)
class Result:
    phase: str
    reason: str
    event: str | None = None


def _unsafe(f: Observation):
    checks = (
        (f.estop is False, "emergency_stop"),
        (f.connected is True, "communication_loss"),
        (f.other_tasks_quiescent is True, "task_conflict"),
        (f.remote_released is True, "manual_control"),
        (f.interlock_held is True, "interlock_lost"),
        (f.localized is True and type(f.map_id) is int and f.map_id == 0, "localization_lost"),
        (f.obstacle is False, "obstacle"),
        (f.route_available is True, "unreachable"),
        (f.native_dock_verified is True, "dock_unverified"),
        (f.dock_failed is False, "dock_failure"),
        (type(f.travel_left_pct) is int and 0 <= f.travel_left_pct <= 100, "unknown_cost"),
    )
    return next((reason for ok, reason in checks if not ok), None)


class ReturnSimulation:
    """One shared virtual chassis for one trip. No automatic retries or handback."""
    MAX_AGE = 3.0

    def __init__(self, config: DockConfig):
        self._config = config
        self._lock = Lock()
        self._phase = "idle"
        self._goal_id = None
        self._last_time = self._issued = self._expires = 0.0
        self._battery_at = self._charge_at = self._inflow_at = -1.0
        self._phase_start = 0.0
        self._confirmed = 0

    @property
    def goal_id(self):
        return self._goal_id

    def authorize(self, target: DockConfig, *, approved: bool, now: float, ttl_s: float) -> bool:
        with self._lock:
            if (self._phase != "idle" or approved is not True or target != self._config
                    or not _finite(now) or now < 0 or not _finite(ttl_s) or not 0 < ttl_s <= 300):
                return False
            self._issued = self._last_time = now
            self._expires = now + ttl_s
            self._phase = "armed"
            return True

    def _hold(self, why):
        # Loss of a link or a cancellation request cannot prove standstill.
        # Retain ownership and require manual review even on a missing reply.
        self._phase = "locked"
        return Result(self._phase, why, "sim_stop_unconfirmed")

    def cancel(self, *, emergency=False):
        with self._lock:
            return self._hold("emergency_stop" if emergency else "cancelled")

    def tick(self, frame: Observation | None, *, now: float) -> Result:
        """One independent observation pair or None for a missing heartbeat."""
        with self._lock:
            if self._phase in ("locked", "sim_charging"):
                return Result(self._phase, "manual_review_required")
            if self._phase == "idle":
                return Result("idle", "authorization_required")
            if not _finite(now) or now < self._last_time:
                return self._hold("invalid_clock")
            if now >= self._expires:
                return self._hold("authorization_expired")
            if self._phase == "navigating" and now - self._phase_start >= 90:
                return self._hold("navigation_timeout")
            if self._phase in ("docking", "verifying") and now - self._phase_start >= 30:
                return self._hold("dock_timeout")
            if not isinstance(frame, Observation):
                return self._hold("missing_feedback")
            if why := _unsafe(frame):
                return self._hold(why)
            if now - self._last_time > self.MAX_AGE:
                return self._hold("heartbeat_timeout")
            for stamp, last in ((frame.battery_at, self._battery_at), (frame.charge_at, self._charge_at)):
                if (not _finite(stamp) or not 0 <= now - stamp <= self.MAX_AGE
                        or stamp < self._issued or stamp <= last
                        or (last >= 0 and stamp - last > self.MAX_AGE)):
                    return self._hold("stale_or_replayed")
                if self._phase != "armed" and stamp <= self._phase_start:
                    return self._hold("pre_request_sample")
            self._last_time = now
            self._battery_at, self._charge_at = frame.battery_at, frame.charge_at
            return self._advance(frame, now)

    def _advance(self, f, now):
        cfg = self._config
        check = preflight(cfg, f.soc, f.charge)
        if check == "invalid_sample" or f.charge in (3, 4, 5):
            return self._hold(check)
        if self._phase == "armed":
            if f.navigation != "idle" or f.goal_id is not None:
                return self._hold("existing_navigation")
            if check == "above_threshold":
                return Result("armed", check)
            if check != "low_battery_read_only":
                return self._hold(check)
            if f.travel_left_pct > cfg.travel_pct:
                return self._hold("route_over_budget")
            self._goal_id = uuid4().hex
            self._phase, self._phase_start = "navigating", now
            return Result(self._phase, "authorized_low_battery", "sim_goal")

        if f.soc < cfg.reserve_pct:
            return self._hold("reserve_breached")
        if self._phase == "navigating":
            if f.charge != 0:
                return self._hold("unexpected_charge_state")
            if f.soc < f.travel_left_pct + cfg.dock_pct + cfg.reserve_pct:
                return self._hold("insufficient_budget")
            if f.goal_id != self._goal_id:
                return self._hold("wrong_goal")
            if f.navigation == "running":
                return Result(self._phase, "en_route")
            if f.navigation != "arrived" or f.travel_left_pct != 0:
                return self._hold("arrival_unconfirmed")
            if f.recognized_dock != cfg:
                return self._hold("dock_not_identified")
            self._phase, self._phase_start = "docking", now
            return Result(self._phase, "identified_at_staging_pose", "sim_native_dock")

        if f.navigation != "idle" or f.goal_id is not None:
            return self._hold("navigation_conflict")
        if f.recognized_dock != cfg or f.travel_left_pct != 0:
            return self._hold("dock_not_identified")
        # Track every meter observation, even while the device is still
        # approaching. A cached reading cannot be reused with a later report.
        stamp = f.inflow_at
        if stamp is not None:
            if (not _finite(stamp) or not 0 <= now - stamp <= self.MAX_AGE
                    or stamp <= self._inflow_at
                    or (self._confirmed and stamp - self._inflow_at > self.MAX_AGE)):
                return self._hold("stale_or_replayed")
            if stamp <= self._phase_start:
                return self._hold("pre_request_sample")
            self._inflow_at = stamp
        if f.charge != 2:
            if self._phase == "verifying":
                return self._hold("charge_interrupted")
            return Result(self._phase, "awaiting_charge_report")
        self._phase = "verifying"
        if stamp is None or not _finite(f.inflow_w) or f.inflow_w <= 0:
            self._confirmed = 0
            return Result(self._phase, "inflow_unconfirmed")
        self._confirmed += 1
        if self._confirmed < 2:
            return Result(self._phase, "need_second_pair")
        self._phase = "sim_charging"
        return Result(self._phase, "simulated_charge_and_inflow")


def demo():
    """Known-map virtual progression, including an explicit negative case."""
    cfg = DockConfig(30, 12, 3, 5, 0, 1.2, -0.4, 0.0)
    traces = {}
    for case in ("nominal", "docked_without_charge"):
        sim = ReturnSimulation(cfg)
        sim.authorize(cfg, approved=True, now=0, ttl_s=120)
        traces[case] = []

        def step(at, soc, remaining, charge=0, **feedback):
            frame = Observation(at, soc, at, charge, map_id=0, connected=True,
                                localized=True, route_available=True, obstacle=False,
                                estop=False, other_tasks_quiescent=True, remote_released=True,
                                interlock_held=True, native_dock_verified=True,
                                travel_left_pct=remaining, **feedback)
            result = sim.tick(frame, now=at)
            traces[case].append({"s": at, "soc_pct": soc, "charge": charge,
                                 "inflow_w": frame.inflow_w, "inflow_at": frame.inflow_at,
                                 **asdict(result)})

        step(1, 31, 12)
        step(2, 30, 12)
        step(3, 29, 6, navigation="running", goal_id=sim.goal_id)
        step(4, 28, 0, navigation="arrived", goal_id=sim.goal_id, recognized_dock=cfg)
        step(5, 28, 0, 1, recognized_dock=cfg)
        if case == "nominal":
            step(6, 28, 0, 2, inflow_w=8, inflow_at=5.9, recognized_dock=cfg)
            step(7, 28, 0, 2, inflow_w=10, inflow_at=6.9, recognized_dock=cfg)
        else:
            step(6, 28, 0, 5)
    return {"simulation_only": True, "hardware_calls": 0, "config": asdict(cfg), "traces": traces}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
