"""Unified saved-map place-navigation local refinement, sweep guard, and route monitoring.

Separates saved-map local control (`navigate_to_place`) from visual target
tracking (`policy.py`) and ROS/MCP transport (`plugin.py`). All spatial and
velocity thresholds are derived from the active chassis `Config` rather than
per-robot magic constants.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from . import policy as policy_mod

log = logging.getLogger(__name__)

ACTION_DIM = 6
_PLACE_STATIC_REVERSE_MAX_M = 0.20


def crop_near_body_points(body_points):
    """Crop body-frame obstacle points to the local sweep window for 10 Hz checks."""
    if body_points is None or not len(body_points):
        return body_points
    arr = np.asarray(body_points, dtype=float)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        near = (arr[:, 0] >= -0.8) & (arr[:, 0] <= 2.2) & (np.abs(arr[:, 1]) <= 1.5)
        return arr[near] if near.any() else arr[:0]
    return body_points


def _try_open_side_pivot(route, config, yaw_err, clear_live):
    """Rotate in place toward the clearer side (preferring the reference path) if live-clear."""
    if config.wz_max <= 0.0:
        return None
    margin = max(0.08, config.clearance_margin_m)
    turn_dir = route.local_esdf.open_turn_sign(
        config.half_width_m, margin,
        prev_sign=route.escape_turn_sign, goal_yaw_rad=yaw_err,
    )
    if turn_dir is None:
        return None
    wz_esc = turn_dir * max(config.floor_wz, min(0.40, config.wz_max * 0.6))
    if not clear_live((0.0, 0.0, wz_esc)):
        return None
    route.escape_turn_sign = 1 if turn_dir > 0 else -1
    cmd = [0.0] * ACTION_DIM
    cmd[5] = wz_esc
    return cmd


def _try_wall_pull_out(config, wz_hint, clear_live):
    """When in-place pivot is blocked beside/behind a wall but front is open, pull forward."""
    if config.vx_max <= 0.0:
        return None
    pull_vx = max(config.floor_vx, min(0.22, config.vx_max * 0.55))
    if pull_vx <= 0.0 or pull_vx < config.floor_vx:
        return None
    pull_wz = max(config.floor_wz_moving, min(0.25, config.wz_max * 0.4))
    candidates = [
        (pull_vx, 0.0, 0.0),
        (max(config.floor_vx, pull_vx * 0.65), 0.0, 0.0),
    ]
    if wz_hint and 0.0 < pull_wz <= config.wz_max:
        candidates.extend([
            (max(config.floor_vx, pull_vx * 0.75), 0.0, math.copysign(pull_wz, wz_hint)),
            (max(config.floor_vx, pull_vx * 0.75), 0.0, -math.copysign(pull_wz, wz_hint)),
        ])
    for pvx, pvy, pwz in candidates:
        if pvx >= config.floor_vx and clear_live((pvx, pvy, pwz)):
            cmd = [0.0] * ACTION_DIM
            cmd[0], cmd[1], cmd[5] = pvx, pvy, pwz
            return cmd
    return None


def refine_place_decision(
    decision,
    *,
    route,
    config,
    state,
    depth,
    odom,
    published_twist,
    live_near_pts,
    distance: float,
    yaw_err: float,
    on_final_leg: bool,
    at_goal: bool,
    onward,
    now: float,
    dt: float,
    depth_mount_required: bool,
    clear_live,
    clear_static,
):
    """Apply unified ESDF MPPI refinement, slew smoothing, sweep guard, and bounded escape."""
    stop = [0.0] * ACTION_DIM
    ovx = float(odom.get("vx") or 0.0) if isinstance(odom, dict) else float(published_twist[0])
    ovy = float(odom.get("vy") or 0.0) if isinstance(odom, dict) else float(published_twist[1])
    owz = float(odom.get("wz") or 0.0) if isinstance(odom, dict) else float(published_twist[2])
    route.local_esdf.update(
        decision.place_body_points,
        odom_delta=(ovx * max(0.0, dt), ovy * max(0.0, dt), owz * max(0.0, dt)),
        now_s=now,
    )

    if not decision.publishes:
        decision.values = stop
    else:
        margin = max(0.08, config.clearance_margin_m)
        corridor_lookahead = max(1.05, 2.0 * config.half_width_m + config.obstacle_stop_m)
        close_goal_m = max(0.45, config.place_arrival_tolerance_m + 0.25)
        has_pts = decision.place_body_points is not None and len(decision.place_body_points) > 0
        if (live_near_pts is not None and len(live_near_pts) > 0
                and route.local_esdf.corridor_obstacle_near(
                    config.half_width_m, lookahead_m=corridor_lookahead, margin_m=margin)):
            route.mppi_hold_s = 0.4
        else:
            route.mppi_hold_s = max(0.0, route.mppi_hold_s - max(0.0, dt))

        front_brake_avoidable = (
            decision.status == policy_mod.AVOIDING
            and state.reactive.front_blocked
            and not any(decision.values)
            and distance > close_goal_m
            and has_pts
        )
        forward_near_obs = (
            decision.status == policy_mod.APPROACHING
            and decision.values[0] > 0.0 and abs(decision.values[1]) < 1e-6
            and not state.reactive.front_blocked
            and distance > close_goal_m and abs(yaw_err) <= math.radians(75)
            and has_pts
            and route.mppi_hold_s > 0.0
        )

        # Single unified local ESDF MPPI controller for obstacle-aware arcs.
        if forward_near_obs or (front_brake_avoidable and abs(yaw_err) <= math.radians(85)):
            mppi_vx_max = (
                min(config.vx_max, float(decision.values[0]))
                if forward_near_obs else config.vx_max * 0.55
            )
            mppi_cmd = route.local_esdf.mppi_step(
                distance, yaw_err,
                vx_max=mppi_vx_max,
                wz_max=config.wz_max,
                floor_vx=config.floor_vx,
                floor_wz_moving=config.floor_wz_moving,
                radius_m=config.half_width_m,
                half_length_m=max(config.half_width_m, 0.5 * (config.reactive_rear_m or 0.0)),
                safety_margin_m=margin,
                prev_vx=float(published_twist[0]),
                prev_wz=float(published_twist[2]),
            )
            applied_mppi = None
            if mppi_cmd is not None:
                if clear_live((mppi_cmd[0], 0.0, mppi_cmd[1])):
                    applied_mppi = mppi_cmd
                else:
                    slow_vx = max(config.floor_vx, mppi_cmd[0] * 0.6)
                    if slow_vx > 0.0 and clear_live((slow_vx, 0.0, mppi_cmd[1])):
                        applied_mppi = (slow_vx, mppi_cmd[1])
            if applied_mppi is not None:
                if front_brake_avoidable:
                    decision.values = [0.0] * ACTION_DIM
                    decision.status = policy_mod.APPROACHING
                    decision.reason = "局部 MPPI 平滑绕障"
                decision.values[0], decision.values[5] = applied_mppi[0], applied_mppi[1]
            elif front_brake_avoidable and not decision.static_reverse_candidate:
                esc = _try_open_side_pivot(route, config, yaw_err, clear_live)
                if esc is not None:
                    decision.values = esc
                    decision.status = policy_mod.AVOIDING
                    decision.reason = "前向受阻：朝实时开阔侧转向脱困"
        elif front_brake_avoidable and not decision.static_reverse_candidate:
            esc = _try_open_side_pivot(route, config, yaw_err, clear_live)
            if esc is not None:
                decision.values = esc
                decision.status = policy_mod.AVOIDING
                decision.reason = "前向受阻：朝实时开阔侧转向脱困"

        if decision.values and decision.values[0] > 0.0:
            route.escape_turn_sign = 0

    if decision.publishes and any(decision.values):
        vx, vy, wz = decision.values[0], decision.values[1], decision.values[5]
        prev_vx = float(published_twist[0])
        prev_wz = float(published_twist[2])
        # Asymmetric cruise slew-rate smoother (never delays emergency braking).
        if (vx > 0.05 and prev_vx > 0.05
                and not state.reactive.front_blocked
                and decision.place_body_points is not None
                and len(decision.place_body_points) > 0):
            max_dvx_up = max(0.06, 0.60 * max(0.0, dt))
            max_dvx_dn = max(0.08, 0.80 * max(0.0, dt))
            if vx - prev_vx > max_dvx_up:
                cand_vx = prev_vx + max_dvx_up
                if clear_live((cand_vx, vy, wz)):
                    vx = cand_vx
                    decision.values[0] = vx
            elif prev_vx - vx > max_dvx_dn:
                cand_vx = max(config.floor_vx, prev_vx - max_dvx_dn)
                if clear_live((cand_vx, vy, wz)):
                    vx = cand_vx
                    decision.values[0] = vx
            max_dwz = max(0.18, 1.8 * max(0.0, dt))
            if abs(wz - prev_wz) > max_dwz:
                cand_wz = prev_wz + math.copysign(max_dwz, wz - prev_wz)
                if clear_live((vx, vy, cand_wz)):
                    wz = cand_wz
                    decision.values[5] = wz

        # High-deadband heading hysteresis while moving.
        if vx > 0.0 and wz == 0.0 and config.floor_wz_moving > 0.0:
            enter_rad = math.radians(10)
            exit_rad = math.radians(5)
            if abs(yaw_err) >= enter_rad or (
                    route.turn_sign != 0 and abs(yaw_err) >= exit_rad
                    and (yaw_err > 0) == (route.turn_sign > 0)):
                wz_boost = math.copysign(config.floor_wz_moving, yaw_err)
                if clear_live((vx, vy, wz_boost)):
                    wz = wz_boost
                    decision.values[5] = wz_boost
                    route.turn_sign = 1 if wz_boost > 0 else -1
            elif abs(yaw_err) < exit_rad:
                route.turn_sign = 0
        elif wz != 0.0:
            route.turn_sign = 1 if wz > 0 else -1

        # Outermost live swept-footprint guard with graceful speed/arc fallback.
        if not clear_live((vx, vy, wz)):
            if (vx == 0.0 and wz == 0.0 and vy != 0.0
                    and decision.checked_alt_vy
                    and clear_live((0.0, decision.checked_alt_vy, 0.0))):
                alt_twist = [0.0] * ACTION_DIM
                alt_twist[1] = decision.checked_alt_vy
                decision = policy_mod.Decision(
                    alt_twist, policy_mod.AVOIDING, "反应式避障：侧移绕障",
                    distance_m=decision.distance_m, bearing=decision.bearing,
                    place_body_points=decision.place_body_points,
                )
            else:
                pivot = decision.checked_pivot_wz
                found_forward = False
                if vx > 0.0:
                    candidates = []
                    if wz and not vy:
                        candidates.append((vx, 0.0, 0.0))
                    if wz:
                        candidates.extend([(vx, vy, wz * 0.5), (vx, vy, wz * 0.25)])
                    candidates.extend([(vx * s, vy * s, wz * s) for s in (0.75, 0.6, 0.35)])
                    if wz:
                        candidates.append((vx * 0.6, vy * 0.6, wz * 0.25))
                    fvx = config.floor_vx
                    if fvx > 0.0 and vx > fvx:
                        ratio = fvx / vx
                        candidates.append((fvx, vy * ratio, wz * ratio))
                        if wz:
                            candidates.append((fvx, vy * ratio, wz * 0.25))
                        if not vy:
                            candidates.append((fvx, 0.0, 0.0))
                    elif wz and not vy:
                        candidates.append((vx * 0.5, 0.0, 0.0))
                    seen = set()
                    for svx, svy, swz in candidates:
                        if (svx, svy, swz) in seen:
                            continue
                        seen.add((svx, svy, swz))
                        if (svx < config.floor_vx
                                or (svy and abs(svy) < config.floor_vy)
                                or (swz and abs(swz) < config.floor_wz_moving)):
                            continue
                        if clear_live((svx, svy, swz)):
                            stop[0], stop[1], stop[5] = svx, svy, swz
                            found_forward = True
                            break
                if not found_forward and pivot and clear_live((0.0, 0.0, pivot)):
                    stop[5] = pivot
                elif (not found_forward and vx == 0.0 and wz != 0.0
                      and not state.reactive.front_blocked):
                    pull = _try_wall_pull_out(config, wz, clear_live)
                    if pull is not None:
                        stop = pull
                        found_forward = True
                reason_text = (
                    "贴墙避障：先向前拉出转向净空"
                    if (found_forward and vx == 0.0 and wz != 0.0)
                    else "近场实时障碍限制车身扫掠"
                )
                decision = policy_mod.Decision(
                    stop, policy_mod.AVOIDING, reason_text,
                    distance_m=decision.distance_m, bearing=decision.bearing,
                    place_body_points=decision.place_body_points,
                    static_reverse_candidate=decision.static_reverse_candidate,
                )

    if decision.values and abs(decision.values[1]) > 1e-6:
        state.reverse_stuck_s = 0.0

    # Wall-hugging pivot deadlock escape when policy stopped with open front.
    if (decision.status == policy_mod.AVOIDING
            and (not decision.values or not any(decision.values))
            and not state.reactive.front_blocked
            and not on_final_leg
            and "原地转向净空不足" in (decision.reason or "")):
        pull = _try_wall_pull_out(config, 0.0, clear_live)
        if pull is not None:
            decision = policy_mod.Decision(
                pull, policy_mod.AVOIDING, "贴墙避障：先向前拉出转向净空",
                distance_m=decision.distance_m, bearing=decision.bearing,
                place_body_points=decision.place_body_points,
            )

    # Bounded reverse escape when trapped in front+pivot deadlock.
    if (decision.status == policy_mod.AVOIDING
            and (not decision.values or not any(decision.values))
            and decision.static_reverse_candidate
            and (state.reverse_cooldown_s <= 0.0 or state.reverse_escaping)):
        rev_speed = max(config.reverse_escape_speed, config.floor_vx)
        rev_vx = max(config.vx_min, -rev_speed)
        has_live_lidar = bool(depth and depth.get("lidar_verified_mount"))
        max_rev_m = (
            config.reverse_escape_max_m
            if has_live_lidar
            else min(config.reverse_escape_max_m, _PLACE_STATIC_REVERSE_MAX_M)
        )
        rev_clear = (
            clear_live((rev_vx, 0.0, 0.0)) if has_live_lidar
            else clear_static((rev_vx, 0.0, 0.0), onward)
        )
        if abs(rev_vx) >= config.floor_vx - 1e-6 and rev_clear:
            state.reverse_stuck_s += max(0.0, dt)
            if ((state.reverse_stuck_s >= config.reverse_escape_wait_s
                 or state.reverse_escaping)
                    and state.reverse_escape_m < max_rev_m):
                state.reverse_escaping = True
                odom_vx = odom.get("vx") if isinstance(odom, dict) else None
                meas_rev = (
                    abs(min(0.0, float(odom_vx)))
                    if isinstance(odom_vx, (int, float)) and math.isfinite(odom_vx)
                    else 0.0
                )
                step_m = max(meas_rev, abs(rev_vx) * 0.5) * max(0.0, dt)
                state.reverse_escape_m += step_m
                rev_twist = [0.0] * ACTION_DIM
                rev_twist[0] = rev_vx
                decision = policy_mod.Decision(
                    rev_twist, policy_mod.AVOIDING, "反应式避障：地图护航短距后退脱困",
                    distance_m=decision.distance_m, bearing=decision.bearing,
                    place_body_points=decision.place_body_points,
                )

    # Final-step deadband unsticking when close (<= 0.45 m) to the goal.
    if (on_final_leg and distance <= 0.45 and not at_goal
            and decision.status not in (policy_mod.ARRIVED, policy_mod.BLIND, policy_mod.FAILED)
            and (not depth_mount_required or decision.place_body_points is not None)):
        if not decision.values or not any(decision.values):
            fvx = config.floor_vx
            if (fvx > 0.0 and not state.reactive.front_blocked
                    and abs(yaw_err) <= math.radians(25)
                    and clear_live((fvx, 0.0, 0.0))):
                creep = [0.0] * ACTION_DIM
                creep[0] = fvx
                decision = policy_mod.Decision(
                    creep, policy_mod.APPROACHING, "末段低速逼近目标点",
                    distance_m=distance, bearing=decision.bearing,
                )

    return decision


def update_blocked_zone(
    decision,
    *,
    route,
    config,
    state,
    x: float,
    y: float,
    yaw: float,
    dx: float,
    dy: float,
    distance: float,
    yaw_err: float,
    goal_dist: float,
    at_goal: bool,
    was_recovering: bool,
    dt: float,
) -> bool:
    """Track sustained passage blockage; stamp a collision-sized blocked zone and return True to replan."""
    en_route = (
        not at_goal
        and not was_recovering
        and not route.recovery
        and decision.status not in (policy_mod.BLIND, policy_mod.ARRIVED, policy_mod.FAILED)
        and goal_dist > max(0.85, config.obstacle_stop_m + 0.25)
    )
    if not en_route:
        route.route_block_s = 0.0
        route.route_block_anchor = None
        return False

    if (route.route_block_anchor is None
            or math.hypot(x - route.route_block_anchor[0], y - route.route_block_anchor[1]) >= 0.35):
        route.route_block_anchor = (x, y)
        route.route_block_s = 0.0

    turning_in_place = (
        not state.reactive.front_blocked
        and decision.values is not None
        and abs(decision.values[5]) >= max(0.05, config.floor_wz)
        and (decision.status == policy_mod.ALIGNING or abs(yaw_err) > math.radians(45))
    )
    blocked_tick = (
        not turning_in_place
        and (
            decision.status == policy_mod.AVOIDING
            or state.reactive.front_blocked
            or not decision.values
            or decision.values[0] <= 0.02
        )
    )
    if not blocked_tick:
        route.route_block_s = max(0.0, route.route_block_s - max(0.0, dt))
        return False

    route.route_block_s += max(0.0, dt)
    if route.route_block_s < 5.5 or route.blocked_replans >= 5 or route.replanning:
        return False

    stamp_dist = 0.75
    pts = decision.place_body_points
    if pts is not None and len(pts) > 0:
        arr = np.asarray(pts, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            fx, fy = arr[:, 0], arr[:, 1]
            corridor = (
                np.isfinite(fx) & np.isfinite(fy)
                & (fx >= 0.15) & (fx <= 1.35)
                & (np.abs(fy) <= config.half_width_m + 0.15)
            )
            if corridor.any():
                cfx = fx[corridor]
                near_front = cfx <= float(np.min(cfx)) + 0.30
                stamp_dist = max(0.45, min(1.05, float(np.median(cfx[near_front]))))

    if distance > 1e-3:
        ux, uy = dx / distance, dy / distance
    else:
        ux, uy = math.cos(yaw), math.sin(yaw)
    bx = x + stamp_dist * ux
    by = y + stamp_dist * uy
    zone_radius = max(0.42, config.half_width_m + max(0.08, config.clearance_margin_m))
    duplicate = any(
        math.hypot(bx - zx, by - zy) < max(0.45, zone_radius)
        for zx, zy, _ in route.blocked_zones
    )
    if not duplicate:
        route.blocked_zones.append((bx, by, zone_radius))
        if len(route.blocked_zones) > 12:
            route.blocked_zones.pop(0)
    route.blocked_replans += 1
    route.route_block_s = 0.0
    route.route_block_anchor = None
    log.info(
        "navi: passage blocked for >=5.5s near (%.2f, %.2f) (r=%.2fm); "
        "stamping blocked zone #%d and replanning alternate route",
        bx, by, zone_radius, len(route.blocked_zones),
    )
    return True
