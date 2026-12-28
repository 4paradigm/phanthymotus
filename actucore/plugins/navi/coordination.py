"""Unified head-base coordination state machine for `navi`.

Replaces ad-hoc post-hoc head overrides with four explicit, non-conflicting
operating phases (plus a hard safety `recenter` override):

1. `SEARCH` — fast head sweep first (`±head_search_sweep_rad`); hands off
   immediately on sighting, or recenters to `0` when the chassis takes over a
   360-degree search.
2. `APPROACH` — head leads gently within the forward-corridor safety envelope
   while the chassis turns toward the body-frame target; measured-odom VOR
   unwinds `cam_yaw -> 0` smoothly as the chassis aligns.
3. `BYPASS` — while `reactive` is committed to bypassing an obstacle on one
   side (`state.reactive.side != 0`), use damped gaze (wider deadband, softer
   gain, reduced VOR) so the head keeps the target in view without whipping
   in opposition to every chassis steering adjustment.
4. `ALIGN_STOP` — inside the arrival band or during in-place arrival alignment
   (`decision.status == ALIGNING`), unwind head yaw to `0` and cancel pitch-down
   so the robot finishes facing the target squarely.
"""

from __future__ import annotations

import math


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _rotate_twist(wy: float, wz: float) -> list[float]:
    return [0.0, 0.0, 0.0, 0.0, wy, wz]


def _bounded_rate(raw: float, limit: float, floor: float = 0.0) -> float:
    """Clamp `raw` to `±limit` and lift non-zero motion to `floor`."""
    if limit <= 0.0 or raw == 0.0:
        return 0.0
    out = _clamp(raw, limit)
    if floor > 0.0 and 0.0 < abs(out) < floor:
        out = math.copysign(min(floor, limit), out)
    return out


def scan_head(state, cam_yaw, cam_pitch, config, dt: float):
    """Drive the head-first search sweep (`first -> second -> center -> body`)."""
    from . import policy as P

    scan = state.head_search
    dt = max(0.0, dt)
    scan.elapsed += dt
    if cam_yaw is not None:
        scan.yaw = cam_yaw
        scan.had_feedback = True
    elif not scan.had_feedback:
        # A summary-only camera has no FK. Integrate the previous head command,
        # including the return leg, in the same signed frame as live feedback.
        scan.yaw += scan.last_rate * dt

    limit = min(1.22, config.head_search_sweep_rad)
    tolerance = config.head_yaw_deadband_rad
    if scan.phase in ("first", "second"):
        side = scan.first_side if scan.phase == "first" else -scan.first_side
        if scan.elapsed >= config.search_timeout_s or (scan.had_feedback and cam_yaw is None):
            scan.phase = "center"
        elif side * scan.yaw >= limit - tolerance:
            scan.phase = "second" if scan.phase == "first" else "center"
        if scan.phase == "center":
            scan.elapsed = 0.0

    if scan.phase == "center":
        error = -scan.yaw
        feedback_ok = cam_yaw is not None or not scan.had_feedback
        if feedback_ok and abs(error) <= tolerance:
            scan.phase = "body"
            scan.last_rate = 0.0
            return P.HeadDecision(_rotate_twist(0.0, 0.0), "recenter", "头部已回正",
                                  cam_yaw, cam_pitch, 0.0)
        if scan.elapsed >= config.search_timeout_s:
            state.failed_reason = "头部未能回正，已停止搜索"
            return P.HeadDecision(_rotate_twist(0.0, 0.0), P.FAILED, state.failed_reason,
                                  cam_yaw, cam_pitch)
        mode, reason = "recenter", "等待头部回正后交由底盘搜索"
    else:
        side = scan.first_side if scan.phase == "first" else -scan.first_side
        error = side * limit - scan.yaw
        mode, reason = "scan", "头部优先左右扫视寻找目标"

    speed = min(config.head_search_rate, config.head_wz_max)
    # Crisp constant speed during travel, proportional ramp-down in the final
    # ~12 deg so the head neither crawls nor overshoots the sweep boundary.
    if abs(error) <= 0.22:
        raw_rate = max(config.head_k_yaw, 2.0) * error if abs(error) > tolerance else 0.0
    else:
        raw_rate = math.copysign(speed, error) if abs(error) > tolerance else 0.0
    rate = _bounded_rate(raw_rate, speed, config.head_floor_wz)
    # With interrupted FK we cannot tell whether we have crossed neutral.
    scan.last_rate = 0.0 if scan.had_feedback and cam_yaw is None else rate
    return P.HeadDecision(_rotate_twist(0.0, scan.last_rate), mode, reason, cam_yaw, cam_pitch)


def _search_head_decision(decision, detections, depth, config, state, cam_yaw, cam_pitch):
    """Handle head gaze/recenter while the chassis is in `SEARCHING`."""
    from . import policy as P

    state.head_obstacle_look = False
    objects = (detections or {}).get("objects") or []
    cand = P.select_target(objects, state.target, config)
    base_paused = not (decision.values and abs(decision.values[5]) > 1e-3)
    if cand is not None and base_paused and cam_yaw is not None:
        aim_x, aim_y = P._rotate_aim_point(cand)
        lidar_ok = P.lidar_mod.covers_forward(
            depth, half_width=P._keepout_m(config), stop_m=config.obstacle_stop_m)
        cand_env = (min(config.head_lidar_max_yaw_rad - 0.10, 0.78)
                    if lidar_ok else config.head_avoid_yaw_rad)
        desired_yaw = _clamp(cam_yaw - aim_x * config.half_fov_rad, cand_env)
        yaw_err = desired_yaw - cam_yaw
        wz = (_clamp(config.head_k_yaw * yaw_err, config.head_wz_max)
              if config.head_wz_max > 0.0 and abs(yaw_err) > config.head_yaw_deadband_rad else 0.0)
        wy = (_clamp(config.head_k_pitch * aim_y, config.head_wy_max)
              if aim_y is not None and config.head_wy_max > 0.0 and abs(aim_y) > config.pitch_align_tol else 0.0)
        return P.HeadDecision(_rotate_twist(wy, wz), "gaze",
                              "搜索发现候选目标，头部对准辅助确认",
                              cam_yaw, cam_pitch, desired_yaw)
    wz = (_clamp(-config.head_k_yaw * cam_yaw, config.head_wz_max)
          if cam_yaw is not None and abs(cam_yaw) > config.head_yaw_deadband_rad else 0.0)
    return P.HeadDecision(_rotate_twist(0.0, wz), "recenter", "底盘搜索时头部保持正前",
                          cam_yaw, cam_pitch, 0.0)


def _resolve_target_yaw(decision, detections, config, state, cam_yaw, max_avoid_yaw, lidar_covers_front,
                        *, place_mode: bool = False, route_yaw_error_rad: float | None = None):
    """Return `(target_yaw_body, aim_y, live_obj)` for active tracking/avoiding."""
    from . import policy as P

    if place_mode:
        # In saved-map place navigation, never match a place tag name against VOP
        # detections (which would chase a roadside object sharing the place name).
        # Without 2D LiDAR guarding the chassis shoulders, keep the head centered
        # straight forward so narrow-FOV RGB-D cameras never blind one doorframe.
        if (lidar_covers_front
                and route_yaw_error_rad is not None
                and math.isfinite(route_yaw_error_rad)):
            return route_yaw_error_rad, None, None
        return 0.0, None, None
    objects = (detections or {}).get("objects") or []
    if state.tracker.track is None:
        live_obj = P.select_target(objects, state.target, config)
    else:
        matched = state.tracker.matched_object
        live_obj = matched if any(o is matched for o in objects) else None
    if live_obj is not None:
        aim_x, aim_y = P._rotate_aim_point(live_obj)
        # aim_x > 0 is right of image center; cam_yaw > 0 is left in base_link.
        return cam_yaw - aim_x * config.half_fov_rad, aim_y, live_obj
    if state.tracker.track is not None:
        # Tracker bearing is right-positive in base_link -> negate for left-positive yaw.
        return -state.tracker.track.bearing_rad, None, None
    if (decision.status == P.AVOIDING
            and state.reactive.remaining > 0.0
            and state.reactive.target_heading is not None):
        return _clamp(state.reactive.target_heading, min(max_avoid_yaw, 0.38)), None, None
    if (not lidar_covers_front
            and decision.status == P.AVOIDING
            and state.reactive.front_blocked
            and not (decision.values and (abs(decision.values[0]) > 1e-3 or abs(decision.values[5]) > 1e-3))):
        peek_side = ((1.0 if state.reactive.last_heading > 0.0 else -1.0)
                     if abs(state.reactive.last_heading) > 0.05
                     else -state.last_seen_side)
        return peek_side * min(max_avoid_yaw, 0.38), None, None
    return 0.0, None, None

def _compute_yaw_rate(decision, config, odom, cam_yaw, target_yaw_body,
                      desired_yaw, envelope, live_obj, in_arrival_zone, bypassing) -> float:
    """Compute phase-tuned head yaw rate with measured-odom VOR feedforward."""
    from . import policy as P

    measured_wz = P._measured_yaw_rate(odom)
    cmd_wz = float(decision.values[5]) if decision.values else 0.0
    saturated = (abs(target_yaw_body) > envelope + 0.02
                 and target_yaw_body * cam_yaw > 0.0)
    vor_wz = 0.0
    if (live_obj is not None and abs(desired_yaw) > 0.05
            and not in_arrival_zone and not saturated):
        vor_wz = ((0.80 if bypassing else 1.00) * measured_wz
                  if measured_wz is not None
                  else (0.50 if bypassing else 0.65) * cmd_wz)

    yaw_err = desired_yaw - cam_yaw
    yaw_deadband = (max(config.head_yaw_deadband_rad, 0.08)
                    if bypassing else config.head_yaw_deadband_rad)
    k_yaw = (0.65 * config.head_k_yaw) if bypassing else config.head_k_yaw
    if config.head_wz_max <= 0.0 or (abs(yaw_err) <= yaw_deadband and abs(vor_wz) <= 0.05):
        return 0.0
    p_wz = k_yaw * yaw_err
    raw_wz = p_wz - vor_wz
    if abs(yaw_err) > 0.15 and raw_wz * yaw_err < 0.0:
        raw_wz = 0.0
    # Never let VOR feedforward push the head outside its allowed envelope.
    if (cam_yaw >= envelope - 0.02 and raw_wz > 0.0) or (
            cam_yaw <= -envelope + 0.02 and raw_wz < 0.0):
        raw_wz = p_wz
    return _bounded_rate(raw_wz, config.head_wz_max, config.head_floor_wz) if abs(raw_wz) > 0.02 else 0.0


def _recenter_level_decision(config, cam_yaw, cam_pitch, reason: str):
    """Smoothly recenter head yaw -> 0 and level pitch -> 0 within deadbands."""
    from . import policy as P

    wz = (_bounded_rate(-config.head_k_yaw * cam_yaw, config.head_wz_max, config.head_floor_wz)
          if cam_yaw is not None and config.head_wz_max > 0.0 and abs(cam_yaw) > config.head_yaw_deadband_rad
          else 0.0)
    wy = (_bounded_rate(config.head_k_pitch_rad * (0.0 - cam_pitch), config.head_wy_max, config.head_floor_wy)
          if cam_pitch is not None and config.head_wy_max > 0.0 and abs(cam_pitch) > config.head_pitch_deadband_rad
          else 0.0)
    if wz != 0.0 or wy != 0.0:
        return P.HeadDecision(_rotate_twist(wy, wz), "recenter", reason, cam_yaw, cam_pitch, 0.0)
    return None


def _compute_pitch_decision(decision, config, state, cam_yaw, cam_pitch, desired_yaw,
                            wz, aim_y, live_obj, target_dist, in_arrival_zone, lidar_covers_front,
                            *, place_mode: bool = False):
    """Apply dual-threshold obstacle-look pitch hysteresis or normal gaze pitch."""
    from . import policy as P

    if place_mode:
        # Saved-map navigation relies on horizontal RGB-D views of walls/landmarks
        # for continuous localization; never pitch down 43 deg at the floor, and
        # actively return head pitch to level if tilted down from a prior action.
        state.head_obstacle_look = False
        wy = 0.0
        if (cam_pitch is not None and config.head_wy_max > 0.0
                and abs(cam_pitch) > config.head_pitch_deadband_rad):
            wy = _bounded_rate(config.head_k_pitch_rad * (0.0 - cam_pitch),
                               config.head_wy_max, config.head_floor_wy)
        return P.HeadDecision(
            _rotate_twist(wy, wz), "gaze",
            f"地点导航保持头部平视 (cam_yaw={cam_yaw:+.2f}->{desired_yaw:+.2f}, pitch={cam_pitch:+.2f})"
            if cam_pitch is not None
            else f"地点导航保持头部平视 (cam_yaw={cam_yaw:+.2f}->{desired_yaw:+.2f})",
            cam_yaw, cam_pitch, desired_yaw,
        )

    enter_clear_m = min(config.slow_distance_m, config.obstacle_stop_m + 0.25)
    exit_clear_m = config.obstacle_stop_m + 0.40
    close_to_visible_target = (
        live_obj is not None
        and target_dist is not None
        and target_dist <= config.arrival_distance_m + 0.35
    )
    reacquiring_after_bypass = (
        state.reactive.target_heading is not None
        and state.reactive.remaining <= 0.0
    )
    if in_arrival_zone or close_to_visible_target or reacquiring_after_bypass:
        state.head_obstacle_look = False
    elif lidar_covers_front:
        if state.last_coverage < 0.25:
            state.head_obstacle_look = True
        elif state.last_coverage >= 0.40:
            state.head_obstacle_look = False
    elif state.head_obstacle_look:
        if (not state.reactive.front_blocked
                and (state.last_clearance is None or state.last_clearance > exit_clear_m)
                and state.last_coverage >= 0.35):
            state.head_obstacle_look = False
    elif (state.reactive.front_blocked
          or (state.last_clearance is not None and state.last_clearance < enter_clear_m)
          or state.last_coverage < 0.25):
        state.head_obstacle_look = True

    wy = 0.0
    if state.head_obstacle_look and cam_pitch is not None and config.head_wy_max > 0.0:
        pitch_err = config.head_obstacle_pitch_down_rad - cam_pitch
        if aim_y is not None and pitch_err > 0.0:
            if aim_y <= -0.50:
                pitch_err = 0.0
            elif aim_y < -0.20:
                pitch_err *= (aim_y + 0.50) / 0.30
        if abs(pitch_err) > config.head_pitch_deadband_rad:
            wy = _bounded_rate(config.head_k_pitch_rad * pitch_err,
                               config.head_wy_max, config.head_floor_wy)
        return P.HeadDecision(
            _rotate_twist(wy, wz), "obstacle_look",
            f"低头看近场障碍并安全角内注视目标 (yaw={cam_yaw:+.2f}->{desired_yaw:+.2f}, pitch={cam_pitch:+.2f})",
            cam_yaw, cam_pitch, desired_yaw,
        )

    if aim_y is not None and config.head_wy_max > 0.0 and abs(aim_y) > config.pitch_align_tol:
        wy = _clamp(config.head_k_pitch * aim_y, config.head_wy_max)
        if (cam_pitch is not None
                and cam_pitch > config.head_forward_max_pitch_down_rad - 0.08
                and wy > 0.0):
            wy = 0.0
    elif (cam_pitch is not None and config.head_wy_max > 0.0
          and abs(cam_pitch) > config.head_pitch_deadband_rad):
        wy = _bounded_rate(config.head_k_pitch_rad * (0.0 - cam_pitch),
                           config.head_wy_max, config.head_floor_wy)

    return P.HeadDecision(
        _rotate_twist(wy, wz), "gaze",
        f"安全角内注视目标 (cam_yaw={cam_yaw:+.2f}->{desired_yaw:+.2f})",
        cam_yaw, cam_pitch, desired_yaw,
    )


def step_head(*, decision, detections, depth, config, state, dt: float, odom=None,
              place_mode: bool = False, goal_distance_m: float | None = None,
              route_yaw_error_rad: float | None = None,
              relocalizing: bool = False):
    """Compute coordinated head angular velocity `[0, 0, 0, 0, wy, wz]`."""
    from . import policy as P

    if config.head_wz_max <= 0.0 and config.head_wy_max <= 0.0:
        return P.HeadDecision(None, "idle", "未连接头部协调执行器")

    stop = _rotate_twist(0.0, 0.0)
    cam_yaw, cam_pitch = P._live_camera_yaw_pitch(depth)

    # Active head step-and-dwell relocalization: when saved-map localization has
    # been searching/lost for >= 2.5 s, run one bounded (+limit -> -limit -> 0)
    # scan cycle (capped at 20 s total) with 2.0 s dwells for crisp PnP frames.
    # On completion or timeout, always recenter to 0 rad and stop panning.
    if relocalizing and config.head_wz_max > 0.0 and cam_yaw is not None:
        sweep_limit = min(0.65, max(0.35, config.head_search_sweep_rad))
        stops = (sweep_limit, -sweep_limit, 0.0)
        elapsed_s = float(getattr(state, "_reloc_pan_elapsed_s", 0.0)) + max(0.0, float(dt))
        state._reloc_pan_elapsed_s = elapsed_s
        if bool(getattr(state, "_reloc_pan_done", False)) or elapsed_s >= 20.0:
            state._reloc_pan_done = True
            recenter = _recenter_level_decision(
                config, cam_yaw, cam_pitch, "重定位扫视结束，头部回正并保持平视",
            )
            if recenter is not None:
                return recenter
            return P.HeadDecision(stop, "idle", "重定位扫视已完成，头部已回正", cam_yaw, cam_pitch, 0.0)
        idx = min(len(stops) - 1, max(0, int(getattr(state, "_reloc_pan_idx", 0))))
        dwell_s = float(getattr(state, "_reloc_pan_dwell_s", 0.0))
        target_yaw = stops[idx]
        yaw_err = target_yaw - cam_yaw
        wy = 0.0
        if (cam_pitch is not None and config.head_wy_max > 0.0
                and abs(cam_pitch) > config.head_pitch_deadband_rad):
            wy = _bounded_rate(config.head_k_pitch_rad * (0.0 - cam_pitch),
                               config.head_wy_max, config.head_floor_wy)
        if abs(yaw_err) <= 0.06:
            dwell_s += max(0.0, float(dt))
            if dwell_s >= 2.0:
                if idx + 1 >= len(stops):
                    state._reloc_pan_done = True
                    state._reloc_pan_dwell_s = 0.0
                    recenter = _recenter_level_decision(
                        config, cam_yaw, cam_pitch, "重定位扫视结束，头部回正并保持平视",
                    )
                    if recenter is not None:
                        return recenter
                    return P.HeadDecision(stop, "idle", "重定位扫视已完成，头部已回正", cam_yaw, cam_pitch, 0.0)
                idx += 1
                dwell_s = 0.0
            state._reloc_pan_idx = idx
            state._reloc_pan_dwell_s = dwell_s
            return P.HeadDecision(
                _rotate_twist(0.0, 0.0), "scan",
                f"主动头部停顿辅助重定位 (cam_yaw={cam_yaw:+.2f}, dwell={dwell_s:.1f}s)",
                cam_yaw, cam_pitch, target_yaw,
            )
        state._reloc_pan_idx = idx
        state._reloc_pan_dwell_s = 0.0
        speed = min(0.30, config.head_wz_max)
        wz = _bounded_rate(math.copysign(speed, yaw_err), speed, config.head_floor_wz)
        return P.HeadDecision(
            _rotate_twist(wy, wz), "scan",
            f"主动头部步进扫视重定位 (cam_yaw={cam_yaw:+.2f}->{target_yaw:+.2f})",
            cam_yaw, cam_pitch, target_yaw,
        )
    else:
        state._reloc_pan_idx = 0
        state._reloc_pan_dwell_s = 0.0
        state._reloc_pan_elapsed_s = 0.0
        state._reloc_pan_done = False

    if decision.status in (P.IDLE, P.ARRIVED, P.FAILED) or not state.target:
        state.head_obstacle_look = False
        state.head_avoid_stall_s = 0.0
        state.head_avoid_peek_phase = ""
        hold_head_target = (
            state.mode == "rotate"
            and state.rotate_actuator == "head"
            and decision.status == P.ARRIVED
        )
        hard_fault_no_live_mount = (
            decision.status == P.FAILED
            and not (isinstance(depth, dict) and depth.get("head_mount_ms"))
        )
        if not hold_head_target and not hard_fault_no_live_mount:
            recenter = _recenter_level_decision(
                config, cam_yaw, cam_pitch, "任务结束，头部回正并恢复平视",
            )
            if recenter is not None:
                return recenter
        return P.HeadDecision(stop, "idle", "无活动导航任务", cam_yaw, cam_pitch, 0.0)

    # Explicit `rotate_to` while both base and head_servo are wired.
    if state.mode == "rotate":
        if state.rotate_actuator == "head":
            return P.HeadDecision(decision.head_values, decision.status, decision.reason,
                                  cam_yaw, cam_pitch)
        wz = (_clamp(-config.head_k_yaw * cam_yaw, config.head_wz_max)
              if cam_yaw is not None and config.head_wz_max > 0.0 and abs(cam_yaw) > config.head_yaw_deadband_rad else 0.0)
        wy = decision.head_values[4] if decision.head_values is not None else 0.0
        reason = ("底盘旋转时头部保持正前" if state.rotate_actuator == "base"
                  else "底盘旋转时头部保持正前并微调俯仰")
        return P.HeadDecision(_rotate_twist(wy, wz), "recenter" if wz and not wy else "gaze",
                              reason, cam_yaw, cam_pitch, 0.0)

    # Phase 1: SEARCH
    if state.head_search.active:
        return scan_head(state, cam_yaw, cam_pitch, config, dt)
    if decision.status == P.SEARCHING:
        return _search_head_decision(decision, detections, depth, config, state, cam_yaw, cam_pitch)
    if cam_yaw is None:
        return P.HeadDecision(stop, "hold", "缺少 body_mount 外参，保持头部不动")

    lidar_covers_front = P._lidar_guards_front(depth, config, state)
    chassis_stopped_blocked = (
        not lidar_covers_front
        and decision.status == P.AVOIDING
        and state.reactive.front_blocked
        and (not decision.values or (abs(decision.values[0]) <= 0.02 and abs(decision.values[5]) <= 0.05))
    )
    if not chassis_stopped_blocked:
        state.head_avoid_stall_s = 0.0
        state.head_avoid_peek_phase = ""
    elif config.head_wz_max > 0.0 and cam_yaw is not None:
        state.head_avoid_stall_s += max(0.0, dt)
        if state.head_avoid_stall_s >= 0.8 - 1e-9 and state.head_avoid_peek_phase != "done":
            if state.head_avoid_peek_phase == "":
                state.head_avoid_peek_phase = "first"
                state.head_avoid_peek_dir = 1.0 if (route_yaw_error_rad or 0.0) >= 0.0 else -1.0
            peek_limit = min(0.60, max(0.35, config.head_search_sweep_rad * 0.5))
            tol = config.head_yaw_deadband_rad
            phase = state.head_avoid_peek_phase
            first_dir = state.head_avoid_peek_dir
            if phase == "first" and (first_dir * cam_yaw >= peek_limit - tol or state.head_avoid_stall_s >= 2.8):
                phase = "second"
            if phase == "second" and (-first_dir * cam_yaw >= peek_limit - tol or state.head_avoid_stall_s >= 5.2):
                phase = "center"
            if phase == "center" and abs(cam_yaw) <= tol:
                phase = "done"
            state.head_avoid_peek_phase = phase
            if phase != "done":
                wy = (_bounded_rate(config.head_k_pitch_rad * (0.0 - cam_pitch),
                                    config.head_wy_max, config.head_floor_wy)
                      if cam_pitch is not None and config.head_wy_max > 0.0
                      and abs(cam_pitch) > config.head_pitch_deadband_rad
                      else 0.0)
                if phase in ("first", "second"):
                    target_yaw = (first_dir if phase == "first" else -first_dir) * peek_limit
                    speed = min(0.45, config.head_wz_max)
                    err = target_yaw - cam_yaw
                    wz = (_bounded_rate(
                        max(config.head_k_yaw, 1.2) * err if abs(err) <= 0.18 else math.copysign(speed, err),
                        speed, config.head_floor_wz,
                    ) if abs(err) > tol else 0.0)
                    return P.HeadDecision(
                        _rotate_twist(wy, wz), "scan",
                        f"前方受阻静止：头部左右扫视探测开阔侧 (cam_yaw={cam_yaw:+.2f}->{target_yaw:+.2f})",
                        cam_yaw, cam_pitch, target_yaw,
                    )
                wz = (_bounded_rate(-config.head_k_yaw * cam_yaw, config.head_wz_max, config.head_floor_wz)
                      if abs(cam_yaw) > tol else 0.0)
                return P.HeadDecision(
                    _rotate_twist(wy, wz), "recenter",
                    "侧向探测完成，头部回正准备绕行",
                    cam_yaw, cam_pitch, 0.0,
                )

    if (not place_mode
            and not state.startup_ground_checked
            and not lidar_covers_front
            and config.head_wy_max > 0.0
            and cam_pitch is not None
            and cam_pitch < 0.42):
        wy = _bounded_rate(config.head_k_pitch_rad * (0.55 - cam_pitch),
                           config.head_wy_max, config.head_floor_wy)
        return P.HeadDecision(
            _rotate_twist(wy, 0.0), "obstacle_look",
            f"无雷达起步低头检查前方地面障碍 (pitch={cam_pitch:+.2f}->+0.55)",
            cam_yaw, cam_pitch, cam_yaw,
        )

    max_avoid_yaw = (min(config.head_lidar_max_yaw_rad - 0.10, 0.78)
                     if lidar_covers_front else config.head_avoid_yaw_rad)
    fov_safe_yaw = None
    if place_mode and not lidar_covers_front:
        shoulder_angle = math.atan2(P._keepout_m(config), max(0.35, config.obstacle_stop_m))
        fov_safe_yaw = max(0.0, config.half_fov_rad - shoulder_angle)
        max_avoid_yaw = min(max_avoid_yaw, fov_safe_yaw)

    # Hard safety override: off-envelope or BLIND -> recenter to restore forward coverage.
    pitch_out = (cam_pitch is not None
                 and (cam_pitch > config.head_forward_max_pitch_down_rad - 0.04
                      or cam_pitch < -0.10))
    recenter_yaw_limit = (min(config.head_lidar_max_yaw_rad - 0.05, max_avoid_yaw + 0.14)
                          if lidar_covers_front
                          else (max_avoid_yaw + 0.06 if place_mode else max_avoid_yaw + 0.08))
    if abs(cam_yaw) > recenter_yaw_limit or pitch_out or decision.status == P.BLIND:
        wz = (_clamp(-config.head_k_yaw * cam_yaw, config.head_wz_max)
              if config.head_wz_max > 0.0 and abs(cam_yaw) > config.head_yaw_deadband_rad else 0.0)
        recenter_pitch = 0.0 if place_mode else 0.52
        wy = (_clamp(config.head_k_pitch_rad * (recenter_pitch - cam_pitch), config.head_wy_max)
              if pitch_out and config.head_wy_max > 0.0 and cam_pitch is not None else 0.0)
        return P.HeadDecision(_rotate_twist(wy, wz), "recenter",
                              "头部回正以恢复车身前方视野", cam_yaw, cam_pitch, 0.0)

    target_yaw_body, aim_y, live_obj = _resolve_target_yaw(
        decision, detections, config, state, cam_yaw, max_avoid_yaw, lidar_covers_front,
        place_mode=place_mode, route_yaw_error_rad=route_yaw_error_rad)

    target_dist = goal_distance_m if place_mode else decision.distance_m
    if not place_mode and target_dist is None and state.tracker.track is not None and state.tracker.track.range_known:
        target_dist = state.tracker.track.range_m
    if place_mode:
        in_arrival_zone = (
            decision.status == P.ALIGNING
            or (decision.status != P.AVOIDING
                and target_dist is not None
                and target_dist <= 0.45)
        )
    else:
        in_arrival_zone = (
            decision.status == P.ALIGNING
            or (decision.status != P.AVOIDING
                and target_dist is not None
                and target_dist <= config.arrival_distance_m + 0.40)
        )
    bypassing = ((decision.status == P.AVOIDING and state.reactive.side != 0)
                 or (place_mode and lidar_covers_front))
    approach_envelope = (min(max_avoid_yaw, 0.45 if place_mode else 0.55)
                         if lidar_covers_front
                         else (min(config.head_approach_yaw_rad, fov_safe_yaw)
                               if fov_safe_yaw is not None else config.head_approach_yaw_rad))
    if in_arrival_zone:
        envelope = (min(approach_envelope, max(0.0, abs(target_yaw_body) - 0.65 * config.half_fov_rad))
                    if (live_obj is not None or state.tracker.track is not None) else 0.0)
    elif decision.status == P.AVOIDING:
        envelope = max_avoid_yaw
    else:
        envelope = approach_envelope

    desired_yaw = _clamp(target_yaw_body, envelope)
    wz = _compute_yaw_rate(decision, config, odom, cam_yaw, target_yaw_body,
                           desired_yaw, envelope, live_obj, in_arrival_zone, bypassing)
    return _compute_pitch_decision(decision, config, state, cam_yaw, cam_pitch, desired_yaw,
                                   wz, aim_y, live_obj, target_dist, in_arrival_zone, lidar_covers_front,
                                   place_mode=place_mode)
