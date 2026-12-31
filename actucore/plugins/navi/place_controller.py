"""Unified saved-map place-navigation local refinement, sweep guard, and route monitoring.

Separates saved-map local control (`navigate_to_place`) from visual target
tracking (`policy.py`) and ROS/MCP transport (`plugin.py`). All spatial and
velocity thresholds are derived from the active chassis `Config` rather than
per-robot magic constants.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
import hashlib
import json
import threading
import time
import uuid

from .local_esdf import LocalEsdf
from .map_planner import NavigationMap

_MAX_LIMITER_STATES = 8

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


def _corner_speed_cap(path, index: int, x: float, y: float, vx_max: float) -> float:
    """Curvature-regulated forward speed cap ahead of sharp path corners (Nav2 RPP style)."""
    if vx_max <= 0.18 or not path or index <= 0 or index >= len(path) - 1:
        return vx_max
    vx_pt, vy_pt = path[index]
    d_corner = math.hypot(vx_pt - x, vy_pt - y)
    if d_corner >= 1.0:
        return vx_max
    p_prev = path[index - 1]
    p_next = path[index + 1]
    ax, ay = vx_pt - p_prev[0], vy_pt - p_prev[1]
    bx, by = p_next[0] - vx_pt, p_next[1] - vy_pt
    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
    if la < 1e-4 or lb < 1e-4:
        return vx_max
    cos_a = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
    corner_rad = math.acos(cos_a)
    if corner_rad <= math.radians(30.0):
        return vx_max
    alpha = max(0.0, min(1.0, (1.0 - d_corner) / 0.8))
    v_corner = max(0.18, vx_max * math.cos(0.5 * min(math.pi * 0.85, corner_rad)))
    return vx_max - alpha * (vx_max - v_corner)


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
    """Apply slew smoothing, sweep guard, and bounded escape on top of unified CBF-DWA."""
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
        close_goal_m = max(0.45, config.place_arrival_tolerance_m + 0.25)
        has_pts = decision.place_body_points is not None and len(decision.place_body_points) > 0
        front_brake_avoidable = (
            decision.status == policy_mod.AVOIDING
            and state.reactive.front_blocked
            and not any(decision.values)
            and distance > close_goal_m
            and has_pts
        )
        if front_brake_avoidable and not decision.static_reverse_candidate:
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

        # When about to pivot in place while backed up close to a rear wall or
        # charging dock (inside the turning-sweep envelope + 0.15 m margin),
        # pull forward into open space first before rotating.
        if (not at_goal and vx == 0.0 and vy == 0.0 and wz != 0.0
                and not state.reactive.front_blocked
                and live_near_pts is not None and len(live_near_pts) > 0):
            rear_half = (
                0.5 * config.reactive_rear_m
                if config.reactive_rear_m is not None
                else 1.5 * config.half_width_m
            )
            rear_sweep_r = (
                math.hypot(rear_half, config.half_width_m)
                + max(0.06, config.clearance_margin_m)
                + 0.15
            )
            arr = np.asarray(live_near_pts, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                rx, ry = arr[:, 0], arr[:, 1]
                rear_close = (
                    np.isfinite(rx) & np.isfinite(ry)
                    & (rx < -0.10) & (np.abs(ry) <= config.half_width_m + 0.30)
                    & ((rx * rx + ry * ry) <= rear_sweep_r * rear_sweep_r)
                )
                if rear_close.any():
                    pull = _try_wall_pull_out(config, wz, clear_live)
                    if pull is not None:
                        vx, vy, wz = pull[0], pull[1], pull[5]
                        decision.values = pull
                        decision.status = policy_mod.AVOIDING
                        decision.reason = "后方贴墙/充电桩：先向前驶离再转向"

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


def detect_proactive_path_blockage(
    decision,
    *,
    route,
    config,
    state,
    x: float,
    y: float,
    yaw: float,
    goal_dist: float,
    at_goal: bool,
    was_recovering: bool,
    dt: float,
) -> bool:
    """Detect a persistent full-corridor blockage 1.2..3.2 m ahead while moving.

    Returns True (and stamps a blocked zone) only when the robot is actively
    advancing (not already front-blocked) and live obstacles occupy the
    reference centerline AND neither immediate lateral bypass is passable (live
    or static map), sustained for >= 0.8 s. Allows smooth non-blocking
    background A* replanning before the robot ever reaches or stops at the blockage.
    """
    eligible = (
        not at_goal
        and not was_recovering
        and not route.recovery
        and not route.replanning
        and not state.reactive.front_blocked
        and route.blocked_replans < 5
        and decision.status not in (policy_mod.BLIND, policy_mod.ARRIVED, policy_mod.FAILED)
        and decision.values is not None
        and decision.values[0] > 0.05
        and goal_dist > 1.85
    )
    if not eligible:
        route.proactive_block_s = 0.0
        route.proactive_block_xy = None
        return False

    pts = decision.place_body_points
    if pts is None or len(pts) < 3:
        route.proactive_block_s = max(0.0, route.proactive_block_s - max(0.0, dt))
        return False
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return False
    fx, fy = arr[:, 0], arr[:, 1]
    keep = np.isfinite(fx) & np.isfinite(fy) & (fx >= 0.90) & (fx <= 3.60) & (np.abs(fy) <= 2.40)
    if int(keep.sum()) < 3:
        route.proactive_block_s = max(0.0, route.proactive_block_s - max(0.0, dt))
        return False
    c, s = math.cos(yaw), math.sin(yaw)
    wx = x + c * fx[keep] - s * fy[keep]
    wy = y + s * fx[keep] + c * fy[keep]

    # Walk upcoming path segments and sample checkpoints at 0.30 m intervals in [1.2, 3.2] m.
    max_s = min(3.2, goal_dist - 0.65)
    if max_s < 1.2:
        return False
    nodes = [(x, y)] + list(route.path[route.index:])
    cum_s = 0.0
    next_sample = 1.2
    clear_r = config.half_width_m + max(0.05, config.clearance_margin_m)
    bypass_off = clear_r + config.half_width_m + 0.06
    grid = route.grid
    hit_xy = None

    for i in range(len(nodes) - 1):
        ax, ay = nodes[i]
        bx, by = nodes[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 1e-4:
            continue
        tx, ty = (bx - ax) / seg_len, (by - ay) / seg_len
        nx, ny = -ty, tx
        while next_sample <= cum_s + seg_len and next_sample <= max_s:
            f = (next_sample - cum_s) / seg_len
            px = ax + f * (bx - ax)
            py = ay + f * (by - ay)
            dpx = wx - px
            dpy = wy - py
            along = dpx * tx + dpy * ty
            near_slice = np.abs(along) <= 0.30
            if int(near_slice.sum()) >= 3:
                lat = dpx[near_slice] * nx + dpy[near_slice] * ny
                if int((np.abs(lat) <= clear_r).sum()) >= 3:
                    # Centerline is occupied; check whether left or right bypass is free.
                    left_live_ok = not np.any(np.abs(lat - bypass_off) <= clear_r)
                    right_live_ok = not np.any(np.abs(lat + bypass_off) <= clear_r)
                    left_static_ok = grid.has_margin((px + bypass_off * nx, py + bypass_off * ny), 0.0)
                    right_static_ok = grid.has_margin((px - bypass_off * nx, py - bypass_off * ny), 0.0)
                    if not ((left_live_ok and left_static_ok) or (right_live_ok and right_static_ok)):
                        hit_xy = (px, py)
                        break
            next_sample += 0.30
        if hit_xy is not None:
            break
        cum_s += seg_len
        if cum_s >= max_s:
            break

    if hit_xy is None:
        route.proactive_block_s = max(0.0, route.proactive_block_s - max(0.0, dt))
        if route.proactive_block_s <= 0.0:
            route.proactive_block_xy = None
        return False

    if (route.proactive_block_xy is None
            or math.hypot(hit_xy[0] - route.proactive_block_xy[0],
                          hit_xy[1] - route.proactive_block_xy[1]) > 0.65):
        route.proactive_block_xy = hit_xy
        route.proactive_block_s = max(0.0, dt)
        return False

    route.proactive_block_s += max(0.0, dt)
    if route.proactive_block_s < 0.80:
        return False

    zone_radius = max(0.42, config.half_width_m + max(0.08, config.clearance_margin_m))
    duplicate = any(
        math.hypot(hit_xy[0] - zx, hit_xy[1] - zy) < max(0.45, zone_radius)
        for zx, zy, _ in route.blocked_zones
    )
    if duplicate:
        route.proactive_block_s = 0.0
        return False
    route.blocked_zones.append((hit_xy[0], hit_xy[1], zone_radius))
    if len(route.blocked_zones) > 12:
        route.blocked_zones.pop(0)
    route.blocked_replans += 1
    route.proactive_block_s = 0.0
    route.proactive_block_xy = None
    log.info(
        "navi: proactive lookahead detected blocked corridor ahead at (%.2f, %.2f) (r=%.2fm); "
        "stamping blocked zone #%d and replanning in background",
        hit_xy[0], hit_xy[1], zone_radius, len(route.blocked_zones),
    )
    return True


@dataclass
class PlaceRoute:
    grid: NavigationMap
    path: list
    index: int = 1  # path[0] is the pose planning started from
    recovery: str = ""  # reconnect to the route after pose loss, or wait for a replacement plan
    goal_yaw: float | None = None
    align_s: float = 0.
    turn_sign: int = 0
    replan_failures: int = 0
    escape_s: float = 0.
    near_goal_best_m: float | None = None
    near_goal_stall_s: float = 0.
    last_goal_dist_m: float | None = None
    last_yaw_err_rad: float | None = None
    goal_position_locked: bool = False
    final_approach_min_m: float | None = None
    escape_turn_sign: int = 0
    blocked_zones: list = field(default_factory=list)
    route_block_s: float = 0.0
    route_block_anchor: tuple[float, float] | None = None
    proactive_block_s: float = 0.0
    proactive_block_xy: tuple[float, float] | None = None
    blocked_replans: int = 0
    replanning: bool = False
    local_esdf: LocalEsdf = field(default_factory=LocalEsdf)




class PlaceNavigationMixin:
    """Saved-map place navigation lifecycle, replanning, and control loop for NaviPlugin."""

    def _navigate_to_place(self, args):
        name = args.get("tag_name")
        if not isinstance(name, str) or not name.strip():
            return self._error("navigate_to_place 需要 tag_name")
        name = name.strip()
        with self._lock:
            if not self._running or self._starting:
                return self._error("请先在画布上启动导航卡片")
            snapshot = self._navigation_map
            if not snapshot:
                return self._error("等待所选地图")
            try:
                x, y, yaw = self._localized_xyyaw(snapshot, int(time.time() * 1000))
            except ValueError as error:
                return self._error(str(error))
            _, depth, _ = self.observation()
            lidar_ready = (
                depth is not None
                and bool(depth.get("depth_stale_lidar_guard"))
                and bool(depth.get("lidar_verified_mount"))
            )
            if depth is None or (depth.get("map") is None and not lidar_ready):
                return self._error("地点导航需要新鲜的完整深度图")
            previous_state, paused = self._state, self._paused
            half_width = self._config.half_width_m
            half_length = (
                self._config.reactive_rear_m / 2.
                if self._config.reactive_rear_m is not None
                else 1.5 * half_width
            )
            rect_radius = math.hypot(half_length, half_width)
            turn_radius = self._config.turn_radius_m
            # Only use the rounded disk-only envelope when no explicit chassis
            # length (`half_length`/`front`/`rear`) was declared; otherwise keep
            # the full rectangular swept-rear-corner check intact.
            if (self._config.reactive_rear_m is None
                    and turn_radius is not None
                    and half_width <= turn_radius < rect_radius):
                radius = turn_radius + .10 * half_width
                nav_half_length, nav_half_width = None, None
            else:
                radius = rect_radius + .10 * half_width
                nav_half_length, nav_half_width = half_length, half_width
            tracking_margin = self._config.clearance_margin_m
            cached = getattr(self, "_cached_nav_map", None)
        # Inflate and search outside the control lock. Cancellation and the
        # current action's command/stop timer remain responsive during A*.
        built_new_grid = False
        try:
            origin_d = snapshot.get("origin") if isinstance(snapshot.get("origin"), dict) else {}
            raw_cells = snapshot.get("cells")
            cells_digest = (
                hashlib.blake2b(raw_cells.encode("ascii"), digest_size=16).digest()
                if isinstance(raw_cells, str) else None
            )
            cache_key = (
                snapshot.get("map_id"), snapshot.get("revision"), snapshot.get("segment_id"),
                snapshot.get("frame_id"), snapshot.get("width"), snapshot.get("height"),
                snapshot.get("resolution_m"), origin_d.get("x"), origin_d.get("y"), origin_d.get("yaw"),
                cells_digest, radius, tracking_margin, nav_half_length, nav_half_width,
                self._config.vx_max, self._config.wz_max, self._config.use_lateral,
                json.dumps(snapshot.get("places"), sort_keys=True, ensure_ascii=False),
            )
            if cached is not None and cached[0] == cache_key:
                grid = cached[1]
            else:
                grid = NavigationMap(
                    snapshot, radius, tracking_margin_m=tracking_margin,
                    half_length_m=nav_half_length, half_width_m=nav_half_width,
                    vx_max=self._config.vx_max, wz_max=self._config.wz_max,
                    omnidirectional=self._config.use_lateral,
                )
                built_new_grid = True
            if name not in grid.places:
                available = ", ".join(repr(k) for k in sorted(grid.places))
                suffix = f"；当前可用地点：{available}" if available else "；当前地图暂无地点标记"
                raise ValueError(f"当前地图没有地点标记 {name!r}{suffix}")
            goal = grid.places[name]
            path, used_soft = grid.plan_reference((x, y), (goal["x"], goal["y"]), start_yaw=yaw)
            if used_soft:
                log.info("navi: using soft-guided reference trajectory to %r from (%.2f, %.2f) "
                         "under live sensor guard (%d waypoints)",
                         name, x, y, len(path))
        except ValueError as error:
            return self._error(str(error))
        with self._lock:
            if (not self._running or self._state is not previous_state or self._paused != paused
                    or self._navigation_map is not snapshot):
                return self._error("规划期间地图或导航动作已改变")
            if built_new_grid:
                self._cached_nav_map = (cache_key, grid)
            try:
                current = self._localized_xyyaw(snapshot, int(time.time() * 1000))
            except ValueError as error:
                return self._error(str(error))
            pending = self._state.pending_stop
            if self._acp_action_id:
                pending = self._brake_place("切换至地图地点")
                self._cancel_acp("切换至地图地点")
            self._state = policy_mod.State(target=name, pending_stop=pending)
            raw_yaw = goal.get("yaw")
            goal_yaw = float(raw_yaw) if type(raw_yaw) in (int, float) and math.isfinite(raw_yaw) else None
            self._place_route = PlaceRoute(
                grid, path, recovery="reconnect" if current != (x, y, yaw) else "",
                goal_yaw=goal_yaw,
            )
            self._last_decision = None
            self._last_tick = time.time()
            self._paused = False
            self._acp_action_id = f"navi_{uuid.uuid4().hex[:12]}"
            return {"state": "running", "action_id": self._acp_action_id,
                    "tag_name": name, "map_id": grid.map_id, "revision": grid.revision}

    def _map_pose_age_limits(self, *, monotonic_ages: bool = False):
        # Monotonic mode: pose_age <= 1500 ms ensures fresh live odometry propagation;
        # match_age <= 15000 ms aligns with Perception's _MAX_MATCH_BRIDGE_S (15 s) so
        # brief turns and scan-outage segments bridge on odometry without drifting unboundedly.
        # Wall-clock fallback: 5000 ms pose budget absorbs cross-container clock skew.
        obs_ms = int(self._config.max_obs_age_ms)
        if monotonic_ages:
            return max(1500, obs_ms), max(15000, obs_ms)
        return max(5000, obs_ms), max(15000, obs_ms)

    def _localized_xyyaw(self, snapshot, now_ms):
        pose = self._map_pose
        if not snapshot or not pose or pose.get("status") != "localized":
            raise ValueError("等待有效地图定位")
        if (pose.get("schema") != "motus.map_pose/1" or type(pose.get("revision")) is not int
                or any(pose.get(k) != snapshot.get(k)
                       for k in ("map_id", "revision", "frame_id", "segment_id"))):
            raise ValueError("定位与当前地图版本或坐标系不一致")
        stamp = pose.get("stamp_ms")
        match = pose.get("last_match_stamp_ms")
        if (type(stamp) is not int or type(match) is not int or not 0 < match <= stamp
                or not self._map_pose_received_ms <= now_ms):
            raise ValueError("地图定位时间无效或已过期")
        recv_elapsed = now_ms - self._map_pose_received_ms
        pose_age = pose.get("pose_age_ms")
        match_age = pose.get("match_age_ms")
        if type(pose_age) is int and type(match_age) is int and pose_age >= 0 and match_age >= 0:
            pose_max_age_ms, match_max_age_ms = self._map_pose_age_limits(monotonic_ages=True)
            if (recv_elapsed > pose_max_age_ms
                    or pose_age + recv_elapsed > pose_max_age_ms
                    or match_age + recv_elapsed > match_max_age_ms):
                raise ValueError("地图定位时间无效或已过期")
        else:
            pose_max_age_ms, match_max_age_ms = self._map_pose_age_limits(monotonic_ages=False)
            if (recv_elapsed > self._config.max_obs_age_ms
                    or stamp > self._map_pose_received_ms + 100
                    or now_ms - stamp > pose_max_age_ms
                    or now_ms - match > match_max_age_ms):
                raise ValueError("地图定位时间无效或已过期")
        xyz = tuple(pose.get(k) for k in ("x", "y", "yaw"))
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in xyz):
            raise ValueError("地图定位坐标无效")
        return xyz

    def _on_map_input(self, role, message, node):
        try:
            data = json.loads(message.data)
        except (TypeError, ValueError):
            data = None
        if not isinstance(data, dict):
            data = None
        with self._lock:
            if node is not self._node:
                return
            schema = data.get("schema") if isinstance(data, dict) else None
            if schema == "motus.map_pose/1":
                now_ms = int(time.time() * 1000)
                stamp = data.get("stamp_ms") if data else None
                identity = ("map_id", "revision", "segment_id", "frame_id")
                matching = (data and self._navigation_map and data.get("schema") == "motus.map_pose/1"
                            and type(data.get("revision")) is int
                            and all(data.get(k) == self._navigation_map.get(k) for k in identity))
                if matching and data.get("status") in ("lost", "searching"):
                    # A rejected scan can follow newer extrapolated odometry.
                    # Order its veto against verified scans, independently of odometry.
                    if type(stamp) is int and 0 < stamp <= now_ms:
                        if stamp < self._min_map_match_ms:
                            return
                        self._min_map_match_ms = stamp + 1
                    else:
                        self._min_map_match_ms = max(now_ms, self._map_pose_stamp_ms + 1,
                                                     self._min_map_match_ms)
                elif matching and data.get("status") == "localized" and type(stamp) is int:
                    match = data.get("last_match_stamp_ms")
                    if (stamp < self._map_pose_stamp_ms
                            or type(match) is int and match < self._min_map_match_ms):
                        return
                self._map_pose = data
                self._map_pose_received_ms = now_ms
                status_val = data.get("status") if isinstance(data, dict) else None
                if status_val == "localized":
                    self._reloc_lost_since = None
                elif status_val in ("searching", "lost"):
                    if getattr(self, "_reloc_lost_since", None) is None:
                        self._reloc_lost_since = time.monotonic()
                try:
                    self._localized_xyyaw(self._navigation_map, now_ms)
                except ValueError as error:
                    self._place_lost()
                    if self._place_route and any(self._published_twist):
                        self._brake_place(str(error))
                else:
                    self._map_pose_stamp_ms = stamp
                    self._min_map_match_ms = data["last_match_stamp_ms"]
                return
            previous = self._navigation_map
            if data and (data.get("schema") != "motus.navigation_map/1" or data.get("available") is False):
                data = None
            # Each `load_map` republishes `motus.navigation_map/1`. Allow a fresh
            # bounded head-scan cycle on every explicit load_map invocation.
            if data is not None and not (
                isinstance(self._map_pose, dict) and self._map_pose.get("status") == "localized"
            ):
                self._state._reloc_pan_done = False
                self._state._reloc_pan_elapsed_s = 0.0
                self._state._reloc_pan_idx = 0
                self._state._reloc_pan_dwell_s = 0.0
            if data == previous:
                return
            self._navigation_map = data
            if not previous or not data or any(previous.get(k) != data.get(k)
                                                for k in ("map_id", "revision", "frame_id", "segment_id")):
                self._map_pose = None
                self._map_pose_stamp_ms = self._min_map_match_ms = 0
            if self._place_route and not self._state.arrived:
                # Place edits can update the retained snapshot without changing
                # the SLAM revision. Only edits to this destination affect it.
                fields = ("map_id", "revision", "segment_id", "frame_id", "cells",
                          "width", "height", "origin", "resolution_m")
                goal = self._place_route.grid.places[self._state.target]
                places = data.get("places") if data else None
                if (not previous or not data or any(previous.get(k) != data.get(k) for k in fields)
                        or not isinstance(places, list)
                        or [p for p in places if isinstance(p, dict) and p.get("name") == self._state.target] != [goal]):
                    self._state.failed_reason = "所选地图、版本或目标标记已改变"
                    if any(self._published_twist):
                        self._brake_place(self._state.failed_reason)

    def _place_lost(self):
        route = self._place_route
        if route and not route.recovery:
            route.recovery = "reconnect"
        if route:
            route.near_goal_best_m = None
            route.near_goal_stall_s = 0.

    def _replan_place(self, route, pose, *, proactive: bool = False):
        reason = None
        zones = tuple(route.blocked_zones)
        try:
            path, used_soft = route.grid.plan_reference(
                pose[:2], route.path[-1], start_yaw=pose[2], blocked_zones=zones,
            )
            if used_soft:
                log.info("navi: replan using soft-guided reference trajectory from (%.2f, %.2f) (%d waypoints)",
                         pose[0], pose[1], len(path))
        except ValueError as error:
            path, reason = None, str(error)
        with self._lock:
            route.replanning = False
            if self._place_route is not route or self._state.failed_reason:
                return
            try:
                current = self._localized_xyyaw(self._navigation_map, int(time.time() * 1000))
            except ValueError:
                if not proactive:
                    route.recovery = "reconnect"
                return
            same_spot = (math.hypot(current[0] - pose[0], current[1] - pose[1]) < .05
                         and abs(math.remainder(current[2] - pose[2], 2. * math.pi)) < math.radians(5))
            if not proactive:
                route.recovery = "" if path is not None else ("reconnect" if not same_spot else "")
            if path is not None:
                route.path, route.index, route.replan_failures = path, 1, 0
                route.escape_s = 0.
                route.near_goal_best_m = None
                route.near_goal_stall_s = 0.
                route.goal_position_locked = False
                route.final_approach_min_m = None
                route.escape_turn_sign = 0
                route.route_block_s = 0.0
                route.route_block_anchor = None
                route.proactive_block_s = 0.0
                route.proactive_block_xy = None
                if not zones or not route.grid.path_enters_blocked_zones(path, zones):
                    self._state.blocked_for_s = 0.0
                    self._state.idle_for_s = 0.0
                    self._state.reverse_stuck_s = 0.0
                    self._state.reverse_escape_m = 0.0
                    self._state.reverse_escaping = False
                    self._state.reverse_cooldown_s = 0.0
                else:
                    log.info(
                        "navi: replan found no alternate corridor bypassing %d blocked zone(s); "
                        "retaining blocked timer",
                        len(zones),
                    )
            elif proactive:
                log.info("navi: proactive replan found no alternate corridor; continuing on current route")
            else:
                route.replan_failures += 1
                if same_spot or route.replan_failures >= 3:
                    self._state.failed_reason = reason

    def _step_origins(self, now):
        """Return every driver limiter baseline still reachable at `now`.

        Invariant: includes every prior post-limiter twist the downstream driver
        could still hold after a dropped/short-delivered packet, plus `(0, 0, 0)`
        once a watchdog timeout could have reset the sink to rest.
        """
        rest = (0., 0., 0.)
        if not self._limited_twists:
            # A fresh sink can accept the first tuple directly, or have been
            # explicitly initialized to zero by the chassis driver.
            return (None, rest)
        watchdog = (self._descriptor.get("rate") or {}).get("watchdog_ms")
        since_send = int(now * 1000) - (round(self._published_until_s * 1000) - self._ttl_ms)
        if type(watchdog) in (int, float) and 0. < watchdog <= since_send:
            # Receipt may lag publication by up to the packet TTL. Once even
            # the latest admissible receipt expired, a watchdog-rebased sink
            # starts at rest; a sink that retains its baseline follows [0].
            retained = self._limited_twists
            if since_send >= watchdog + self._ttl_ms and not self._uncertain_step:
                retained = retained[:1]
            return (*retained, rest)
        return self._limited_twists

    def _limited_step(self, twist, previous):
        limits = self._descriptor.get("limits") or {}
        steps = limits.get("max_delta_per_step")
        if previous is None or not isinstance(steps, (list, tuple)) or len(steps) != ACTION_DIM:
            return twist
        result = []
        for axis, want, prior in zip((0, 1, 5), twist, previous):
            step = steps[axis]
            if ((want == 0. and limits.get("zero_immediate") is True)
                    or type(step) not in (int, float) or not math.isfinite(step) or step <= 0.):
                result.append(want)
            else:
                result.append(max(prior-step, min(prior+step, want)))
        return tuple(result)

    def _next_limiter_steps(self, twist, now, short_delivery):
        """Advance the reachable driver limiter states after publishing `twist`.

        Invariant: preserves every twist the sink could hold whether the packet
        was applied or dropped; if branching exceeds `_MAX_LIMITER_STATES`,
        returns `(), True` so the caller brakes rather than skipping sweep checks.
        """
        origins = self._step_origins(now)
        reached = tuple(dict.fromkeys(self._limited_step(twist, prior) for prior in origins))
        if self._place_route is None or not (self._descriptor.get("limits") or {}).get("max_delta_per_step"):
            return reached, False
        if short_delivery and any(twist):
            reached = tuple(dict.fromkeys((*reached, *origins)))
        uncertain = (short_delivery or self._uncertain_step) and len(reached) > 1
        if uncertain and any(twist) and len(reached) > _MAX_LIMITER_STATES:
            # Brake instead of omitting a possible curvature or letting sweep
            # checks grow without bound during a string of short deliveries.
            return (), True
        return reached, uncertain

    def _limiter_transition(self, twist, ref_time, ttl_ms):
        """Compute reachable limiter states for `twist` at `ref_time` and `ttl_ms`."""
        short_delivery = self._place_route is not None and ttl_ms < self._ttl_ms
        return self._next_limiter_steps(twist, ref_time, short_delivery)

    def _place_decision(self, depth, odom, now, dt):
        stop = [0.] * ACTION_DIM

        def wait_for_route(reason):
            # The base may coast or be pushed after a brake. Its remembered
            # jambs must keep following body motion while map guidance waits.
            policy_mod.observe_place_obstacles(depth, odom, self._config, self._state, dt)
            return policy_mod.Decision(stop, policy_mod.BLIND, reason)

        if self._state.arrived:
            return policy_mod.Decision(None, policy_mod.ARRIVED, "已到达地图标记地点")
        if self._state.failed_reason:
            sent = bool(self._last_decision and self._last_decision.status == policy_mod.FAILED)
            return policy_mod.Decision(None if sent else stop, policy_mod.FAILED, self._state.failed_reason)
        try:
            x, y, yaw = self._localized_xyyaw(self._navigation_map, int(now * 1000))
        except ValueError as error:
            self._place_lost()
            return wait_for_route(str(error))
        lidar_bridge = (
            depth is not None
            and bool(depth.get("depth_stale_lidar_guard"))
            and bool(depth.get("lidar_verified_mount"))
        )
        if depth is None or (depth.get("map") is None and not lidar_bridge):
            return wait_for_route("地点导航需要新鲜的完整深度图")
        route = self._place_route
        if route.recovery == "planning":
            return wait_for_route("正在从恢复的定位重新规划路径")
        base_lookahead = max(self._config.obstacle_stop_m, self._config.vx_max * self._config.reactive_hold_s,
                             2. * self._config.half_width_m)
        speed_frac = max(0.0, min(1.0, float(self._published_twist[0]) / max(0.25, self._config.vx_max)))
        lookahead_m = base_lookahead + (max(base_lookahead, 1.05) - base_lookahead) * speed_frac
        target, route.index, cross_track = route.grid.lookahead_geometric(
            (x, y), route.path, route.index, lookahead_m,
        )
        if cross_track > 1.5:
            if route.recovery or cross_track > 2.5:
                # Post-loss recovery or large jump across a wall: pause briefly
                # while refreshing the global reference trajectory.
                route.replanning = True
                route.recovery = "planning"
                threading.Thread(target=self._replan_place, args=(route, (x, y, yaw)),
                                 daemon=True, name="navi_place_replan").start()
                return wait_for_route("偏离参考轨迹较远，正在重新规划路径")
            if not route.replanning:
                # Moderate local-avoidance detour (1.5..2.5 m): refresh reference
                # trajectory in background without hard-braking.
                route.replanning = True
                threading.Thread(target=self._replan_place, args=(route, (x, y, yaw)),
                                 daemon=True, name="navi_place_replan").start()
        was_recovering = bool(route.recovery)
        if was_recovering:
            route.near_goal_best_m = None
            route.near_goal_stall_s = 0.
        route.recovery = ""
        dx, dy = target[0] - x, target[1] - y
        distance = math.hypot(dx, dy)
        error = math.atan2(dy, dx) - yaw
        yaw_err = math.atan2(math.sin(error), math.cos(error))
        on_final_leg = target == route.path[-1]
        goal_dist = math.hypot(route.path[-1][0] - x, route.path[-1][1] - y)
        tol = self._config.place_arrival_tolerance_m
        unlock_m = max(tol + 0.30, 0.50)
        if on_final_leg and goal_dist <= unlock_m:
            route.final_approach_min_m = (
                goal_dist if route.final_approach_min_m is None
                else min(route.final_approach_min_m, goal_dist)
            )
        elif goal_dist > max(tol + 0.45, 0.65):
            route.final_approach_min_m = None
        overshot_goal = (
            on_final_leg
            and route.final_approach_min_m is not None
            and route.final_approach_min_m <= tol + 0.15
            and goal_dist <= tol + 0.20
            and abs(yaw_err) > math.radians(105)
        )
        if (on_final_leg and distance <= tol) or overshot_goal:
            route.goal_position_locked = True
        elif route.goal_position_locked and goal_dist > unlock_m:
            route.goal_position_locked = False
        at_goal = bool(on_final_leg and route.goal_position_locked)
        route.last_goal_dist_m = goal_dist
        route.last_yaw_err_rad = yaw_err
        near_goal_zone_m = max(1.0, self._config.obstacle_stop_m + .45)
        # Estimated (pending real-robot calibration): 12 s cap on final goal_yaw alignment.
        align_timeout_s = 12.0
        need_goal_align = False
        yaw_diff = 0.
        if at_goal and route.goal_yaw is not None and route.align_s < align_timeout_s:
            yaw_diff = math.atan2(math.sin(route.goal_yaw - yaw), math.cos(route.goal_yaw - yaw))
            need_goal_align = abs(yaw_diff) > math.radians(15)
        # Always run decide_command first so live depth/mount pairing, BLIND veto
        # and live obstacle points (`place_body_points`) govern every branch,
        # including goal_yaw alignment and final-step creep.
        waypoint = policy_mod.MapWaypoint(distance, yaw_err, at_goal and not need_goal_align)
        decision = policy_mod.decide_command(detections=None, depth=depth, odom=odom, config=self._config,
                                             state=self._state, dt=dt, control_limits=self._descriptor.get("limits"),
                                             waypoint=waypoint)
        if not at_goal and decision.publishes and decision.values[0] > 0.18:
            corner_cap = max(
                float(self._config.floor_vx),
                _corner_speed_cap(route.path, route.index, x, y, self._config.vx_max),
            )
            if decision.values[0] > corner_cap:
                scale = corner_cap / decision.values[0]
                decision.values[0] = corner_cap
                if decision.values[1] != 0.0:
                    scaled_vy = decision.values[1] * scale
                    if abs(scaled_vy) < float(self._config.floor_vy):
                        scaled_vy = math.copysign(float(self._config.floor_vy), decision.values[1])
                    decision.values[1] = scaled_vy
        pose = (x, y, yaw)
        hold = self._config.reactive_hold_s
        origins = self._step_origins(now)
        if odom:
            origins += tuple(tuple(odom[axis] if odom.get(axis) is not None else base
                                   for axis, base in zip(("vx", "vy", "wz"), prior or (0., 0., 0.)))
                             for prior in origins)

        def clear(twist, onward=None, *, static_map=True, body_points=None):
            # The requested curvature and the driver's per-axis limited
            # curvature can differ, even in sign during a reversal.
            pts = decision.place_body_points if body_points is None else body_points
            candidates = dict.fromkeys([twist] + [self._limited_step(twist, prior) for prior in origins])
            return all(route.grid.motion_clear(pose, candidate, hold, waypoint=onward,
                                               body_points=pts,
                                               static_map=static_map)
                       for candidate in candidates)

        live_near_pts = crop_near_body_points(decision.place_body_points)

        def clear_live(twist):
            # Fast live-sensor-only rear-corner/body-sweep guard (no static-map
            # veto). Crops to near-field points once per tick to keep 10 Hz fast.
            if live_near_pts is None or not len(live_near_pts):
                return True
            return clear(twist, onward=None, static_map=False, body_points=live_near_pts)

        if need_goal_align:
            if decision.status == policy_mod.BLIND:
                decision.values = stop
                return decision
            if abs(self._published_twist[0]) > .05 or abs(self._published_twist[1]) > .05:
                return policy_mod.Decision(stop, policy_mod.ALIGNING, "到达目标点，正在减速准备对齐朝向",
                                           distance_m=distance, bearing=0.)
            rate = min(self._config.wz_max, max(self._config.floor_wz, abs(yaw_diff)))
            pivot_wz = math.copysign(rate, yaw_diff)
            pivot_ok = clear_live((0., 0., pivot_wz))
            if pivot_ok:
                route.align_s += dt
                align_twist = [0.] * ACTION_DIM
                align_twist[5] = pivot_wz
                return policy_mod.Decision(align_twist, policy_mod.ALIGNING, "到达目标点，正在对齐标点朝向",
                                           distance_m=distance, bearing=0.)
            route.align_s += dt
            if route.align_s >= align_timeout_s:
                self._state.arrived = True
                return policy_mod.Decision(stop, policy_mod.ARRIVED, "已到达地图标记地点（终点朝向未完全对齐）",
                                           distance_m=distance, bearing=0.)
            return policy_mod.Decision(stop, policy_mod.AVOIDING, "终点朝向对齐受实时障碍限制，等待净空",
                                       distance_m=distance, bearing=0.)

        onward = route.path[route.index]
        decision = refine_place_decision(
            decision,
            route=route, config=self._config, state=self._state,
            depth=depth, odom=odom, published_twist=self._published_twist,
            live_near_pts=live_near_pts, distance=distance, yaw_err=yaw_err,
            on_final_leg=on_final_leg, at_goal=at_goal, onward=onward,
            now=now, dt=dt, depth_mount_required=self._depth_mount_required,
            clear_live=clear_live, clear_static=clear,
        )
        if update_blocked_zone(
            decision,
            route=route, config=self._config, state=self._state,
            x=x, y=y, yaw=yaw, dx=dx, dy=dy, distance=distance,
            yaw_err=yaw_err, goal_dist=goal_dist, at_goal=at_goal,
            was_recovering=was_recovering, dt=dt,
        ):
            route.replanning = True
            route.recovery = "planning"
            threading.Thread(target=self._replan_place, args=(route, (x, y, yaw)),
                             daemon=True, name="navi_place_replan").start()
            return wait_for_route("前方通道受阻，正在重新规划绕行路线")
        if detect_proactive_path_blockage(
            decision,
            route=route, config=self._config, state=self._state,
            x=x, y=y, yaw=yaw, goal_dist=goal_dist,
            at_goal=at_goal, was_recovering=was_recovering, dt=dt,
        ):
            route.replanning = True
            threading.Thread(
                target=self._replan_place, args=(route, (x, y, yaw)),
                kwargs={"proactive": True}, daemon=True, name="navi_place_proactive_replan",
            ).start()
        if not at_goal:
            if goal_dist > near_goal_zone_m + .15:
                route.near_goal_best_m = None
                route.near_goal_stall_s = 0.
            elif (goal_dist <= near_goal_zone_m
                  and not was_recovering and not route.recovery
                  and decision.status not in (policy_mod.BLIND, policy_mod.ARRIVED, policy_mod.FAILED)
                  and self._place_motion_fresh(depth, int(now * 1000))):
                if route.near_goal_best_m is None or goal_dist < route.near_goal_best_m - .08:
                    route.near_goal_best_m = goal_dist
                    route.near_goal_stall_s = 0.
                else:
                    route.near_goal_stall_s += dt
                    # Estimated (pending real-robot calibration): 10 s stall limit inside
                    # the near-goal zone before failing as goal occupied.
                    if route.near_goal_stall_s >= 10.0:
                        self._state.failed_reason = "目标点附近被障碍物占据，无法继续接近"
                        return policy_mod.Decision([0.] * ACTION_DIM, policy_mod.FAILED,
                                                   self._state.failed_reason,
                                                   distance_m=goal_dist, bearing=0.)
        return decision

