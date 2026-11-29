#!/usr/bin/env python3
"""Replay a fixed-heading right detour from stationary front depth recordings.

Grid coordinates are forward row, right column, in the recording's body frame.
Unknown cells are blocked. The only exception is the footprint already occupied
by the stationary robot, and even there observed obstacle returns are retained.
Use the timeline subcommand for capture schedules, recorded wire logs and
optional in-process Navi simulation. No replay opens a live control publisher.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.navi import camera, depth, motion  # noqa: E402
from plugins.navi.local_path import (  # noqa: E402
    FREE, OCCUPIED, UNKNOWN, Geometry, footprint_region, observe, plan_right,
)



@dataclass(frozen=True)
class SourceRow:
    """Keep original recorder bytes and any compressed depth payload together."""
    raw: bytes
    image: bytes | None
    sha256: str


def read_sources(directory):
    """Read existing recorder streams. Row indices are zero-based per stream."""
    result = {}
    for stream in ("depth", "objects", "odom", "body_mount"):
        path = directory / f"{stream}.jsonl"
        if not path.exists():
            continue
        with path.open("rb") as rows:
            for index, raw in enumerate(rows):
                entry = json.loads(raw)
                if type(entry["received_ns"]) is not int:
                    raise ValueError(f"{stream} row {index} requires integer received_ns")
                image = None
                if stream == "depth":
                    image_path = (directory / entry["data"]["file"]).resolve()
                    if not image_path.is_relative_to(directory.resolve()):
                        raise ValueError("depth file must be within the capture")
                    image = image_path.read_bytes()
                digest = hashlib.sha256(raw)
                if image is not None:
                    digest.update(hashlib.sha256(image).digest())
                result[stream, index] = SourceRow(raw, image, digest.hexdigest())
    return result


def _source_header(data):
    header = data.get("header") or {}
    stamp = header.get("stamp") or {}
    ns = data.get("source_stamp_ns")
    if ns is None and type(stamp.get("sec")) is int and type(stamp.get("nanosec")) is int:
        ns = stamp["sec"] * 10**9 + stamp["nanosec"]
    return ns, data.get("source_frame_id", header.get("frame_id"))


def replay_schedule(sources, schedule=None, *, card=None, set_clock=None, before=None, after=None):
    """Apply stable, explicit deliveries and control/publisher ticks to an offline Navi card.

    With no card this describes the schedule only. A replay harness owns its virtual
    wall/monotonic clocks and local sink. This function never opens a transport.
    """
    if (card is None) != (set_clock is None):
        raise ValueError("an offline card and virtual clock must be supplied together")
    if schedule is None:
        schedule = sorted((dict(at_ns=json.loads(source.raw)["received_ns"], stream=key[0], row=key[1])
                           for key, source in sources.items()), key=lambda event: event["at_ns"])
    plan = []
    previous = None
    for event in schedule:
        at = event["at_ns"]
        if type(at) is not int or previous is not None and at < previous:
            raise ValueError("schedule must have nondecreasing integer at_ns")
        previous = at
        stream = event["stream"]
        if stream in ("control", "publisher"):
            source = None
        else:
            if type(event["row"]) is not int or (stream, event["row"]) not in sources:
                raise ValueError(f"unknown source row {event}")
            source = sources[stream, event["row"]]
        plan.append((at, stream, source, event))
    deliveries = []
    for at, stream, source, event in plan:
        result = dict(at_ns=at, stream=stream)
        if card is not None:
            set_clock(at)
        if before is not None:
            before()
        if source is None:
            if card is not None:
                (card._tick if stream == "control" else card._dispatch_command)()
        else:
            entry = json.loads(source.raw)
            data = entry["data"]
            ns, frame = _source_header(data)
            vendor = data.get("vendor") or {}
            result.update(stamp_source=vendor.get("stamp_source", data.get("stamp_source")),
                          sample_timestamps_ms=vendor.get("sample_timestamps_ms"),
                          mount_stamp_ns=data.get("stamp_ns") if stream == "body_mount" else None,
                          row=event["row"], sha256=source.sha256, received_ns=entry["received_ns"],
                          source_stamp_ns=ns, source_frame_id=frame, stamp_ms=data.get("stamp_ms"),
                          publication_timestamp=data.get("timestamp"))
            if card is not None and stream == "depth":
                sec, nano = divmod(ns or 0, 10**9)
                header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nano), frame_id=frame)
                card._on_depth_map(SimpleNamespace(header=header, data=source.image))
            elif card is not None:
                card._on_string(stream, SimpleNamespace(data=json.dumps(data)))
        if after is not None:
            after(result)
        deliveries.append(result)
    return deliveries


def _distribution(values):
    quantiles = np.percentile(values, [50, 95, 99]).tolist() if values else [None] * 3
    return dict(count=len(values), p50=quantiles[0], p95=quantiles[1], p99=quantiles[2],
                max=max(values, default=None))


def wire_metrics(records, *, complete=False, watchdog_ms=None, observed_until=None):
    """Summarize successful Task 5 local writes. Completeness requires independent capture evidence."""
    if watchdog_ms is not None and (not math.isfinite(watchdog_ms) or watchdog_ms <= 0):
        raise ValueError("watchdog_ms must be finite and positive")
    observed_until = observed_until or {}
    sessions = {}
    for record in records:
        key = record["session"], record["seq"]
        rows = sessions.setdefault(key[0], {})
        if key[1] in rows and rows[key[1]] != record:
            raise ValueError(f"conflicting successful write {key}")
        if len(record["values"]) != 6 or not all(math.isfinite(x) for x in record["values"]):
            raise ValueError(f"invalid twist at {key}")
        rows[key[1]] = record
    gaps, restarts, ages, remaining, overdue = [], [], [], [], []
    stops = Counter()
    zeroes = holes = writes = at_watchdog = 0
    tails = {}
    for session, rows in sessions.items():
        previous = stop_time = None
        for seq, row in sorted(rows.items()):
            writes += 1
            moving = any(row["values"])
            ms = row["write_monotonic_s"] * 1000
            ages.append(row["write_ms"] - row["obs_stamp_ms"])
            remaining.append(row["stamp_ms"] + row["ttl_ms"] - row["write_ms"])
            if not moving:
                zeroes += 1
            if previous is not None:
                difference = seq - previous["seq"]
                holes += difference - 1
                elapsed = ms - previous["write_monotonic_s"] * 1000
                if elapsed < 0:
                    raise ValueError("write monotonic time moved backwards within a session")
                same = all(previous.get(k) == row.get(k) for k in ("epoch", "action_id"))
                if not same or (difference != 1 and not complete):
                    stop_time = None
                elif any(previous["values"]):
                    if watchdog_ms is not None and elapsed >= watchdog_ms - 1e-7:
                        at_watchdog += 1
                    if watchdog_ms is not None and elapsed > watchdog_ms + 1e-7:
                        overdue.append(elapsed)
                    if moving:
                        gaps.append(elapsed)
                    else:
                        stops[row.get("reason") or "unknown"] += 1
                        stop_time = ms
                elif moving and stop_time is not None:
                    restarts.append(ms - stop_time)
                    stop_time = None
            previous = row
        end = observed_until.get(session)
        duration = None
        if complete and end is not None and previous is not None:
            duration = (end-previous["write_monotonic_s"])*1000
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("observation ended before the last successful write")
            if any(previous["values"]) and watchdog_ms is not None:
                if duration >= watchdog_ms - 1e-7:
                    at_watchdog += 1
                if duration > watchdog_ms + 1e-7:
                    overdue.append(duration)
        tails[session] = duration
    return dict(successful_writes=writes, zero_writes=zeroes, stop_episodes=sum(stops.values()),
                stop_reasons=dict(stops), sequence_holes=holes, failed_sends=None,
                complete=complete, moving_gap_ms=_distribution(gaps), restart_delay_ms=_distribution(restarts),
                packet_observation_stamp_age_ms=_distribution(ages), packet_admission_remaining_ms=_distribution(remaining),
                watchdog_overruns=len(overdue) if watchdog_ms is not None else None,
                watchdog_ms=watchdog_ms, watchdog_limit_reached=at_watchdog if watchdog_ms is not None else None,
                observed_tail_ms=tails)


def written_guard(card, wire, *, elapsed_s=None, points=()):
    """Snapshot the specified successful owner's proof before replay advances.

    elapsed_s and measured forward/right points must share the guard's prediction
    origin. Missing alignment or an old owner leaves envelope membership unknown.
    """
    with card._output_lock:
        if (wire["session"], wire["seq"]) != (card._wire_session, card._last_wire_seq):
            return None
        check = card._wire_forward_check
        if check is None or check.motion_guard is None or not any(wire["values"]):
            return None
        guard = check.motion_guard
        trace = guard.trace
        command = wire["values"]
        if any(command[2:5]) or tuple(command[axis] for axis in (0, 1, 5)) != trace.command:
            return None
        covered = None if elapsed_s is None else motion.measured_points_covered(trace, guard.footprint, elapsed_s, points)
        commitment = card._state.route_commitment
        revision = check.sweep_evidence.checked_revision if check.sweep_evidence else None
        return dict(checked_ms=guard.checked_ms, deadline_ms=guard.deadline_ms,
                    trace=asdict(trace), footprint=asdict(guard.footprint),
                    reconciled_mapped_depth_ms=revision[0][6] if revision else None,
                    reconciled_driver_entrance_ms=revision[0][11] if revision else None,
                    prior_range_deadline_ms=check.prior_range_deadline_ms,
                    depth_receipt_ms=check.frame_id,
                    depth_source_stamp_ns=check.source_id, depth_observation_ms=check.depth_ms,
                    feedback_ms=check.feedback_ms, target_observation_ms=check.target_capture_ms, target_source_ms=check.target_source_ms,
                    target_receipt_ms=check.target_receipt_ms, remaining_ms=guard.deadline_ms-wire["write_ms"],
                    goal=guard.goal, target_generation=guard.generation,
                    original_goal_generation=commitment.generation if commitment else None,
                    anchor_reference_ms=commitment.anchor.reference_ms if commitment and commitment.anchor else None,
                    detour_axis=commitment.axis if commitment else None, detour_side=commitment.side if commitment else None,
                    finite_points=guard.finite_points, straight_entry=guard.straight_entry,
                    approach_standoff_m=guard.approach_standoff_m, trace_command=trace.command,
                    stopped=trace.stopped, stopped_duration_s=trace.duration, travel_bound_m=trace.travel_bound_m,
                    measured_points_covered=covered)


WIRE_PREFIX = "navi wire write: "


def read_wire_log(path):
    """Read native DEBUG lines; other diagnostics include proposals and vetoes."""
    rows = []
    with path.open() as log:
        for line in log:
            if WIRE_PREFIX in line:
                rows.append(json.loads(line.split(WIRE_PREFIX, 1)[1]))
    return rows


_SIMULATION_LOCK = threading.Lock()


def simulate(sources, schedule, setup):
    """Run one isolated Navi instance with explicit clocks, timer ticks and an in-memory transport.

    setup supplies the original startup config, negotiated start arguments, role-to-topic
    bindings and navigate_to arguments. This synchronous entry point owns the process's
    Navi clock for its duration. ROS message types are required, a running graph is not.
    """
    from plugins.navi import plugin

    writes, packets, publications, decisions = [], [], [], []
    counters = Counter()
    callbacks = []
    clock_ns = 0
    reconciling = 0

    class Clock:
        def time(self):
            seconds = clock_ns / 1e9
            rounded_ms = int(seconds * 1000)
            intended_ms = clock_ns // 10**6
            if rounded_ms != intended_ms:
                return math.nextafter(seconds, math.inf if rounded_ms < intended_ms else -math.inf)
            return seconds

        def monotonic(self):
            return 100 + (clock_ns - first_ns) / 1e9

    class OfflineCard(plugin.NaviPlugin):
        def _open_publisher(self):
            self._publisher = SimpleNamespace(publish=lambda msg: packets.append(json.loads(msg.data)))

        def _bind_inputs(self, *args):
            return dict(setup["binding"]), ""

        def _post_acp(self, action_id, status, result):
            # A simulation has no ACP recipient.
            pass

        def _recheck_dwa_motion(self, *args, **kwargs):
            counters["full_recheck_calls"] += 1
            return super()._recheck_dwa_motion(*args, **kwargs)

        def _reconcile_motion_proof(self, *args, **kwargs):
            nonlocal reconciling
            counters["reconciliation_calls"] += 1
            reconciling += 1
            try:
                return super()._reconcile_motion_proof(*args, **kwargs)
            finally:
                reconciling -= 1

    card = OfflineCard(setup["config"], executor=None)

    class Capture(logging.Handler):
        def emit(self, record):
            if record.msg == "navi wire write: %s":
                row = json.loads(record.args[0])
                if row["session"] == card._wire_session:
                    row["guard"] = written_guard(card, row)
                    row["matched_selection"] = None
                    check = card._wire_forward_check
                    if row["guard"] is not None:
                        guard = check.motion_guard
                        match = selections.get(id(guard))
                        revision = check.sweep_evidence.checked_revision if check.sweep_evidence else None
                        if match and match[0]() is guard and revision in (None, check.input_revision):
                            row["matched_selection"] = match[1]
                    writes.append(row)
            elif record.msg == "navi dwa publication: %s":
                publications.append(json.loads(record.args[0]))

    if schedule is None:
        raise ValueError("simulation requires explicit control and publisher ticks")
    first_ns = schedule[0]["at_ns"] if schedule else 0

    def advance(ns):
        nonlocal clock_ns
        clock_ns = ns

    selections = {}

    def observe_selection(depth, config, state, route, target_distance, target_bearing, **options):
        proposal = select(depth, config, state, route, target_distance, target_bearing, **options)
        if proposal is not None:
            guard = proposal.guard
            key = id(guard)
            guard_ref = weakref.ref(guard, lambda _: selections.pop(key, None))
            attempt = state.dwa_trace["attempts"][-1]
            info = dict(branch=proposal.branch, reference=proposal.reference.points,
                        reference_index=proposal.choice.reference_index, finite_prefix=guard.finite_points,
                        clearance_profile=deepcopy(attempt.get("clearance_profile")))
            selections[key] = guard_ref, info
        return proposal

    current = {}

    def before():
        current.clear()
        current.update(counts=counters.copy(), start=time.perf_counter_ns(), wire_start=len(writes),
                       pair=card._pair_diagnostics[-1] if card._pair_diagnostics else None,
                       projection=card._depth_projection)

    def after(event):
        stream = event["stream"]
        row = dict(stream=stream, at_ns=event["at_ns"], host_duration_ms=(time.perf_counter_ns()-current["start"])/1e6,
                   write_seqs=[item["seq"] for item in writes[current["wire_start"]:]])
        if stream in ("control", "publisher"):
            row.update({k: counters[k]-current["counts"][k] for k in ("full_recheck_calls", "reconciliation_calls", "incremental_collision_checks")})
        if stream == "control" and card._last_decision is not None:
            trace = card._state.dwa_trace
            row["decision_id"] = trace.get("decision_id")
            staged = card._staged_diagnostic
            identity = staged[1] if staged and staged[1].decision_id == trace.get("decision_id") else None
            decisions.append(dict(at_ns=event["at_ns"], action_id=identity.action_id if identity else None,
                                  epoch=identity.epoch if identity else None,
                                  discarded_proposal=identity.discarded_proposal if identity else None,
                                  expired_route=identity.expired_route if identity else None,
                                  decision_id=trace.get("decision_id"), status=card._last_decision.status,
                                  attempts=deepcopy(trace.get("attempts", [])),
                                  repair_searches=deepcopy(trace.get("repair_searches", []))))
        new_pairs = []
        for pair in reversed(card._pair_diagnostics):
            if pair is current["pair"]:
                break
            new_pairs.append(dict(pair))
        if new_pairs:
            row["pairs"] = list(reversed(new_pairs))
        if (stream == "depth" and card._depth_projection is not current["projection"]
                and card._depth_projection is not None and event["source_stamp_ns"] == card._depth_source_ns
                and camera.source_capture_clock(card._depth_vendor) and event["source_stamp_ns"] is not None):
            # Synchronous callback completion on the virtual wall clock. CPU time is separate.
            row["source_to_projected_callback_return_ms"] = (event["at_ns"]-event["source_stamp_ns"])/1e6
        callbacks.append(row)

    handler = Capture()
    logger = plugin.log
    def count_evaluation(*args, **kwargs):
        if reconciling:
            counters["incremental_collision_checks"] += 1
        return evaluate(*args, **kwargs)

    with _SIMULATION_LOCK, patch.object(plugin, "time", Clock()):
        evaluate = motion.evaluate_motion
        select = plugin.policy_mod._dwa_detour
        advance(first_ns)
        started = card._start(setup["start"])
        if started.get("state") != "running":
            raise ValueError(f"Navi replay startup failed: {started}")
        if card._config.local_planning and card._config.local_geometry is not None:
            card._command_timer = object()  # the explicit schedule owns this independent timer
        action = card._navigate_to(setup["navigate_to"])
        if action.get("state") != "running":
            raise ValueError(f"Navi replay action failed: {action}")
        if not setup["binding"].get("depth_map") or not setup["binding"].get("objects"):
            raise ValueError("supply the recorded depth_map and objects bindings")
        previous_level = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            with patch.object(motion, "evaluate_motion", count_evaluation), patch.object(plugin.policy_mod, "_dwa_detour", observe_selection):
                applied = replay_schedule(sources, schedule, card=card, set_clock=advance, before=before, after=after)
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
    keys = ("seq", "values", "source", "mode", "stamp_ms", "ttl_ms", "obs_stamp_ms")
    if [tuple(p[k] for k in keys) for p in packets] != [tuple(w[k] for k in keys) for w in writes]:
        raise ValueError("local sink and successful-write records disagree")
    rate = card._descriptor.get("rate") or {}
    end = {card._wire_session: 100 + (clock_ns-first_ns)/1e9}
    metrics = wire_metrics(writes, complete=True, watchdog_ms=rate.get("watchdog_ms"), observed_until=end)
    metrics["candidate_budget_exhaustions"] = sum(a.get("reason") == "candidate_budget" for d in decisions for a in d["attempts"])
    metrics["search_deadlines"] = sum(a.get("reason") == "search_deadline" for d in decisions for a in d["attempts"])
    for source in ("depth_observation_ms", "reconciled_mapped_depth_ms", "reconciled_driver_entrance_ms",
                   "target_source_ms", "feedback_ms"):
        metrics[source.removesuffix("_ms")+"_age_at_write_ms"] = _distribution([
            w["write_ms"]-w["guard"][source] for w in writes if w["guard"] and w["guard"].get(source) is not None])
    metrics["proof_remaining_at_write_ms"] = _distribution([w["guard"]["remaining_ms"] for w in writes if w["guard"]])
    pairs = [pair for row in callbacks for pair in row.get("pairs", [])]
    metrics["absolute_pair_skew_ms"] = _distribution([abs(p["source_stamp_ns"]-p["depth_stamp_ns"])/1e6 for p in pairs])
    metrics["source_to_projected_callback_return_ms"] = _distribution([c["source_to_projected_callback_return_ms"]
        for c in callbacks if "source_to_projected_callback_return_ms" in c])
    for role in ("control", "publisher"):
        runs = [c for c in callbacks if c["stream"] == role]
        metrics[role+"_host_duration_ms"] = _distribution([c["host_duration_ms"] for c in runs])
        metrics[role+"_virtual_interval_ms"] = _distribution([(b["at_ns"]-a["at_ns"])/1e6 for a,b in zip(runs,runs[1:])])
    return dict(clock="virtual delivery/control/write; host_duration_ms uses performance counter",
                source_clock_declarations=setup["start"].get("camera_info"),
                odom_interface=setup["start"].get("odom_interfaces", setup["start"].get("odom_interface")),
                deliveries=applied, callbacks=callbacks, decisions=decisions, publications=publications,
                writes=writes, metrics=metrics)


def measurement_report(writes, measurements, guards=()):
    """Summarize independently annotated measurements by test condition.

    Each measurement has a condition and kind (mission, obstacle, floor, braking,
    outline, driver, or platform_timing). A packet observation also carries its session and seq.
    Points must already be registered to the recorded prediction's forward/right
    frame, with elapsed_s relative to that prediction. Unobserved fields stay null.
    """
    by_packet = {(row["session"], row["seq"]): row for row in writes}
    proofs = {(row["session"], row["seq"]): row for row in guards}
    by_condition = {}
    for row in measurements:
        group = by_condition.setdefault(row["condition"], {})
        group.setdefault(row["kind"], []).append(row)

    def binary(rows, field):
        known = [r[field] for r in rows if type(r.get(field)) is bool]
        return dict(positive=sum(known), observed=len(known), rate=sum(known)/len(known) if known else None)

    def measured(rows, field):
        return [r[field] for r in rows if type(r.get(field)) in (int, float) and math.isfinite(r[field])]

    conditions = {}
    for condition, group in by_condition.items():
        missions = group.get("mission", [])
        obstacles = group.get("obstacle", [])
        braking = group.get("braking", [])
        outline = group.get("outline", [])
        coverage = []
        driver_delay, applied = [], []
        for row in outline:
            key = (row.get("session"), row.get("seq"))
            wire, proof = by_packet.get(key), proofs.get(key)
            if not wire or not proof or wire["values"] != proof["values"] or not any(wire["values"]):
                continue
            guard = proof.get("guard") or {}
            if row.get("elapsed_s") is None or not guard.get("trace") or not guard.get("footprint"):
                continue
            trace = motion.MotionTrace(**guard["trace"])
            if tuple(trace.command or ()) != tuple(wire["values"][i] for i in (0, 1, 5)):
                continue
            covered = motion.measured_points_covered(trace, motion.FootprintSpec(**guard["footprint"]),
                                                     row["elapsed_s"], row.get("points", []))
            if covered is not None:
                coverage.append({"covered": bool(covered)})
        for row in group.get("driver", []):
            wire = by_packet.get((row.get("session"), row.get("seq")))
            if wire:
                applied.append(row)
                # A mapped host timestamp is a separate measurement from device-local receipt.
                if row.get("received_host_ms") is not None:
                    driver_delay.append(row["received_host_ms"] - wire["write_ms"])
        platform = group.get("platform_timing", [])
        clearance = measured(outline, "clearance_m")
        conditions[condition] = dict(
            mission_success=binary(missions, "completed_original_goal"), contact=binary(missions, "contact"),
            takeover=binary(missions, "takeover"), false_zero_episodes=_distribution(measured(missions, "false_zeros")),
            longest_stall_ms=_distribution(measured(missions, "longest_stall_ms")),
            recovery_ms=_distribution(measured(missions, "recovery_ms")), completion_ms=_distribution(measured(missions, "completion_ms")),
            detection=binary(obstacles, "detected"), first_reliable_distance_m=_distribution(measured(obstacles, "first_reliable_distance_m")),
            false_occupied=binary(group.get("floor", []), "false_occupied"), stopping_distance_m=_distribution(measured(braking, "distance_m")),
            minimum_observed_clearance_m=min(clearance, default=None), measured_clearance_samples=len(clearance),
            outline_envelope=binary(coverage, "covered"), driver_accepted=binary(applied, "accepted"),
            write_to_driver_ms=_distribution(driver_delay),
            platform_timing_ms={name: _distribution(measured(platform, name)) for name in
                                ("full_check_ms", "incremental_check_ms", "scheduler_ms", "delivery_jitter_ms")})
    return dict(observation_count=len(measurements), conditions=conditions, results_available=bool(conditions))


def timeline_main(argv):
    args = argparse.ArgumentParser(description="Inspect source-preserving delivery schedules and recorded Navi writes.")
    args.add_argument("capture", type=Path)
    args.add_argument("--schedule", type=Path, help="JSON list of {at_ns, stream, row}; control/publisher ticks omit row")
    args.add_argument("--run-config", type=Path, help="offline Navi setup JSON with config, start, binding and navigate_to; requires ROS message types")
    args.add_argument("--measurements", type=Path, help="independent annotation JSONL, grouped by condition and kind")
    args.add_argument("--guards", type=Path, help="JSONL of captured successful rows with their original serialized guard, for outline coverage")
    args.add_argument("--wire-log", type=Path, help="native DEBUG log from the recorded run")
    args.add_argument("--complete-writes", action="store_true", help="capture independently covers every successful write")
    args.add_argument("--observed-until", type=Path, help="JSON map of session to capture end in host monotonic seconds")
    args.add_argument("--watchdog-ms", type=float, help="negotiated receive watchdog of the recorded run")
    args.add_argument("--report", type=Path, required=True)
    params = args.parse_args(argv)
    sources = read_sources(params.capture)
    schedule = json.loads(params.schedule.read_text()) if params.schedule else None
    wire = read_wire_log(params.wire_log) if params.wire_log else []
    if params.complete_writes and not params.wire_log:
        args.error("--complete-writes requires a capture log")
    ends = json.loads(params.observed_until.read_text()) if params.observed_until else None
    result = dict(source_inventory=[dict(stream=k[0], row=k[1], sha256=v.sha256) for k, v in sources.items()],
                  proposed_deliveries=replay_schedule(sources, schedule), recorded_writes=wire,
                  recorded_write_metrics=wire_metrics(wire, complete=params.complete_writes, watchdog_ms=params.watchdog_ms, observed_until=ends)
                  if params.wire_log else None)
    measurements = [json.loads(line) for line in params.measurements.read_text().splitlines()] if params.measurements else []
    guards = [json.loads(line) for line in params.guards.read_text().splitlines()] if params.guards else []
    result["physical_measurements"] = measurement_report(wire, measurements, guards)
    if params.run_config:
        result["simulation"] = simulate(sources, schedule, json.loads(params.run_config.read_text()))
    params.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    if sys.argv[1:2] == ["timeline"] and "--box-roi" not in sys.argv[2:]:
        return timeline_main(sys.argv[2:])
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("capture", type=Path)
    args.add_argument("--end-ns", type=int, required=True)
    args.add_argument("--seconds", type=float, default=3)
    args.add_argument("--box-roi", type=int, nargs=4, required=True,
                      metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                      help="visible box face in 640x480 depth pixels")
    args.add_argument("--report", type=Path, required=True)
    params = args.parse_args()
    root = params.capture.parent
    cards = {r["tool"]: r["data"] for l in (root / "cards-before.jsonl").open()
             if (r := json.loads(l)).get("data")}
    decl = cards["camera_front_depth"]["camera_info"][0]
    k = camera.horizontal_intrinsics(decl)
    k_y = camera.vertical_intrinsics(decl)
    camera_forward = -decl["vendor"]["camera_optical_from_cloud"][2][3]
    half_width = cards["loco_servo"]["control_interface"]["footprint"]["half_width"] + .10
    half_length = 0.30  # standing body estimate from the S10 model
    geometry = Geometry(k, k_y, np.linalg.inv(decl["vendor"]["camera_optical_from_cloud"]),
                        half_length, half_length, .40)
    span = params.end_ns - int(params.seconds * 1e9)
    def window(key):
        return [r for l in (params.capture / f"{key}.jsonl").open()
                if span <= (r := json.loads(l))["received_ns"] <= params.end_ns
                and not r["first_after_subscription"]]

    odom = window("odom")
    odom_v = np.asarray([[a["data"]["twist"][i] for i in (0, 1, 5)] for a in odom])
    if len(odom_v) < 10 or np.any(np.percentile(abs(odom_v), 95, axis=0) > [.04, .06, .04]):
        raise SystemExit("stationary replay requires a stable odometry window")
    frames = window("depth")
    if len(frames) < 3:
        raise SystemExit("need at least three new depth frames")

    resolution = .025
    r_axis = np.arange(-60, 61) * resolution
    f_axis = np.arange(-22, 141) * resolution
    right, forward = np.meshgrid(r_axis, f_axis)
    free_count = np.zeros(right.shape, dtype=int)
    occupied = np.zeros(right.shape, dtype=bool)
    box_rights, box_depths = [], []
    left, top, right_px, bottom = params.box_roi
    fx, cx = k.for_width(640)
    for frame in frames:
        m = depth.decode((params.capture / frame["data"]["file"]).read_bytes())
        free, hits = observe(m, geometry, right, forward, resolution, depth.ground_mask(m, k, k_y))
        free_count += free
        occupied |= hits
        box = m[top:bottom, left:right_px]
        box_x = box * ((np.arange(left, right_px) - cx) / fx)
        box_rights.append(np.nanpercentile(box_x, 95))
        box_depths.append(np.nanmedian(box))

    grid = np.full(right.shape, UNKNOWN, dtype=np.int8)
    grid[free_count >= max(2, math.ceil(len(frames) * .6))] = FREE
    grid[occupied] = OCCUPIED

    def index(z, x):
        return (round((z - f_axis[0]) / resolution), round((x - r_axis[0]) / resolution))

    start = index(0, 0)
    right_of_box = float(np.median(box_rights)) + half_width + 2 * resolution
    front_face = float(np.median(box_depths)) + camera_forward
    via = index(front_face, right_of_box)
    # A provisional replay waypoint beyond the observed face. Its distance
    # reserves the rear half of the robot and 0.25 m beyond the visible face.
    goal = index(front_face + half_length + .25, 0)
    half_cells = tuple(math.floor(half / resolution + .5) for half in (half_length, half_width))
    path = plan_right(grid, start, via, goal, half_cells)
    geometry_only = plan_right(grid, start, via, goal, half_cells, allow_unknown=True)
    first_move = {}
    new = np.zeros_like(grid, dtype=bool)
    current = np.zeros_like(new)
    current[footprint_region(start, half_cells)] = True
    for name, (dr, dc) in {"right": (0, 1), "forward": (1, 0), "forward_right": (1, 1)}.items():
        new[:] = False
        new[footprint_region((start[0]+dr, start[1]+dc), half_cells)] = True
        cells = grid[new & ~current]
        first_move[name] = {label: int((cells == value).sum()) for label, value in
                            (("unknown", UNKNOWN), ("free", FREE), ("occupied", OCCUPIED))}

    def points(route):
        return None if route is None else [[round(float(r_axis[x]), 3), round(float(f_axis[z]), 3)]
                                           for z, x in route]

    report = dict(depth_frames=len(frames), odom_samples=len(odom),
                  odom_median=np.median(odom_v, axis=0).tolist(), odom_stamp_sources=sorted({
                      a["data"]["vendor"].get("stamp_source", "unknown") for a in odom}),
                  footprint_width_m=2 * half_width, standing_length_estimate_m=2 * half_length,
                  box_visible_face_optical_m=float(np.median(box_depths)),
                  first_move_new_cells=first_move, verified_right_path=points(path),
                  path_ignoring_unknown_for_diagnosis=points(geometry_only),
                  resolution_m=resolution)
    params.report.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(params.report.with_suffix(".npz"), grid=grid, right=r_axis,
                        forward=f_axis, start=start, via=via, goal=goal,
                        path=path or [], geometry_only=geometry_only or [])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
