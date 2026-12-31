"""Unified near-field reactive steering using ego-frame blind-zone memory
and instantaneous swept-footprint gap scoring.

Obstacle coordinates are (forward, right) in the robot nose frame (f=0 at nose,
f=-rear at tail, r>0 right). Yaw angles and angular rates are left-positive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from . import dwa as dwa_mod


@dataclass
class Avoidance:
    near_points: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=float))
    near_still_s: float = 0.
    last_heading: float = 0.
    last_vx: float = 0.
    last_vy: float = 0.
    last_wz: float = 0.
    side: int = 0
    remaining: float = 0.
    target_room: float = 0.
    target_heading: float | None = None
    target_pos: tuple[float, float] | None = None
    target_hue: str = ""
    side_limited: bool = False
    near_front: tuple[float, float] | None = None
    front_blocked: bool = False
    body_projection: bool = False
    last_target_yaw: float | None = None
    turn_clear: bool = False
    standstill_wz: float | None = None
    forward_below_floor: bool = False
    front_blocked_s: float = 0.
    detour_lost_s: float = 0.
    blind_detour_m: float = 0.
    blind_detour_s: float = 0.


def register_depth(obstacles, motion):
    """Express prior camera points in the current planar camera frame."""
    forward, left, yaw = motion
    f = obstacles[:, 0] - forward
    r = obstacles[:, 1] + left
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((c * f - s * r, s * f + c * r))


def braking_speed(room, braking, hold):
    return max(0., math.sqrt((braking * hold) ** 2 + 2. * braking * max(room, 0.))
               - braking * hold)


def passage_width(half_width):
    return 1.1 * half_width


def return_tolerance(yaw_floor):
    return max(.08, .24 * yaw_floor)


def pivot_safety_floor(stop_line):
    """Minimum frontal clearance required for safe in-place pivoting."""
    return max(.15, stop_line - .15)


def obstacles_from_bands(bands, half_fov_rad, *, exclude_band=None, target_range=None):
    """Project a 3-band depth summary (left/center/right) into 2D (forward, right) arc points."""
    if not bands or half_fov_rad <= 0.:
        return np.empty((0, 2), dtype=float)
    hf = min(1.2, float(half_fov_rad))
    sectors = (
        ("left", -hf, -hf / 3.),
        ("center", -hf / 3., hf / 3.),
        ("right", hf / 3., hf),
    )
    chunks = []
    for name, a0, a1 in sectors:
        dist = bands.get(name)
        if not isinstance(dist, (int, float)) or not math.isfinite(dist) or dist <= .17:
            continue
        if (exclude_band == name and target_range is not None
                and abs(float(dist) - float(target_range)) <= .35):
            continue
        angles = np.linspace(a0, a1, 7, dtype=float)
        chunks.append(np.column_stack((dist * np.cos(angles), dist * np.sin(angles))))
    return np.vstack(chunks) if chunks else np.empty((0, 2), dtype=float)


def turning_clear(points, near_front, *, front, rear, half_width, padding,
                  turn_radius=None):
    """Check the static turn circle in the nose reference frame."""
    centre = (rear - front) / 2.
    base_radius = (
        float(turn_radius)
        if (turn_radius is not None and float(turn_radius) >= half_width)
        else math.hypot((front + rear) / 2., half_width)
    )
    radius = base_radius + padding
    if not len(points):
        return False
    f, r = points.T
    if np.any((f + centre) ** 2 + r ** 2 <= radius ** 2):
        return False
    return near_front is None or math.hypot(near_front[0] + centre, near_front[1]) > radius


def advance_detour(state, measured, dt, rear, *, preserve_still=False):
    """Propagate short-lived blind-zone points and target heading by ego motion."""
    vx, vy, wz = measured
    turn = wz * dt
    c, s = math.cos(turn), math.sin(turn)
    moving = math.hypot(vx, vy) >= .04 or abs(wz) >= .05
    # While measured nearly stationary at a place, decay blind-zone points at a
    # reduced rate (0.05x -> ~30 s stationary ceiling against the 1.5 s still
    # budget) rather than freezing at 0, preserving unseen jambs through brief
    # re-localization pauses while preventing permanent corner deadlocks.
    age = 0.05 * max(0., dt) if preserve_still and not moving else max(0., dt)
    if len(state.near_points):
        pts = state.near_points
        f = pts[:, 0] + rear / 2. - vx * dt
        left = -pts[:, 1] - vy * dt
        nf = c * f + s * left - rear / 2.
        nl = c * left - s * f
        pts = np.column_stack((nf, -nl, pts[:, 2], pts[:, 3] + age))
        state.near_points = pts
    state.near_still_s = 0. if moving else state.near_still_s + age
    if state.target_pos is not None:
        tx, ty = state.target_pos
        dx, dy = tx - vx * dt, ty - vy * dt
        nx, ny = c * dx + s * dy, c * dy - s * dx
        state.target_pos = (nx, ny)
        if state.target_heading is not None and math.hypot(nx, ny) > 0.15:
            state.target_heading = math.atan2(ny, nx)
    elif state.target_heading is not None:
        state.target_heading = math.remainder(state.target_heading - turn, math.tau)


def _body_to_optical(f, left, z_h, mount, motion):
    """Map current body-frame points back to capture-frame optical coordinates."""
    if motion is not None:
        dx, dy, turn = motion
        c, s = math.cos(turn), math.sin(turn)
        f, left = dx + c * f - s * left, dy + s * f + c * left
    body = np.column_stack((f, left, z_h)) if np.ndim(f) else np.array([f, left, z_h], dtype=float)
    return (body - mount[:3, 3]) @ mount[:3, :3], f, left


def _prune_visibly_clear_3d(pts, view, rear):
    """Drop remembered points whose 3D projection sees strictly deeper valid depth."""
    if view is None or not len(pts):
        return pts
    depth, mount, horizontal, vertical, motion = view
    if mount is None or horizontal is None or vertical is None:
        return pts
    h, w = depth.shape
    cw, fx, cx = horizontal
    ch, fy, cy = vertical
    z_h = np.where(np.isfinite(pts[:, 2]), pts[:, 2], .35)
    opt, _, _ = _body_to_optical(pts[:, 0] + rear / 2., -pts[:, 1], z_h, mount, motion)
    z = opt[:, 2]
    in_front = z > .05
    keep = np.ones(len(pts), dtype=bool)
    if not in_front.any():
        return pts
    u = np.rint((fx * opt[in_front, 0] / z[in_front] + cx + .5) * w / cw - .5).astype(int)
    v = np.rint((fy * opt[in_front, 1] / z[in_front] + cy + .5) * h / ch - .5).astype(int)
    idxs = np.flatnonzero(in_front)
    for k, ui, vi, zi in zip(idxs, u, v, z[in_front]):
        if 4 <= ui < w - 4 and 4 <= vi < h - 4:
            patch = depth[vi - 1:vi + 2, ui - 1:ui + 2]
            valid = patch[np.isfinite(patch) & (patch > 0.)]
            if valid.size >= 5 and float(np.min(valid)) > zi + .12:
                keep[k] = False
    return pts[keep]


def _estimate_height(view, forward, left, rear):
    """Estimate body height of a close frontal obstacle point for vertical-FOV checks."""
    if view is None:
        return math.nan
    depth, mount, horizontal, vertical, motion = view
    if mount is None or horizontal is None or vertical is None:
        return math.nan
    h, w = depth.shape
    cw, fx, cx = horizontal
    ch, fy, cy = vertical
    us = []
    f_cap, l_cap = forward + rear / 2., left
    for probe_z in (.20, float(mount[2, 3])):
        opt, f_cap, l_cap = _body_to_optical(forward + rear / 2., left, probe_z, mount, motion)
        if opt[2] > .05:
            us.append(int(round((fx * opt[0] / opt[2] + cx + .5) * w / cw - .5)))
    if not us:
        return math.nan
    u0, u1 = max(0, min(us) - 6), min(w, max(us) + 7)
    if u0 >= u1:
        return math.nan
    row0 = int(h * .40)
    patch = depth[row0:h, u0:u1]
    valid = np.isfinite(patch) & (patch > 0.)
    if not valid.any():
        return math.nan
    iy, ix = np.nonzero(valid)
    z = patch[iy, ix]
    sx, sy = w / cw, h / ch
    tx = ((u0 + ix) - ((cx + .5) * sx - .5)) / (fx * sx)
    ty = ((row0 + iy) - ((cy + .5) * sy - .5)) / (fy * sy)
    body = np.column_stack((z * tx, z * ty, z)) @ mount[:3, :3].T + mount[:3, 3]
    match = ((body[:, 2] > .18)
             & (np.abs(body[:, 0] - f_cap) <= .12)
             & (np.abs(body[:, 1] - l_cap) <= .12))
    return float(np.median(body[match, 2])) if match.any() else math.nan


def update_blind_zone(obstacles, state, *, rear, half_width, stop_line,
                      depth_view=None, view_tangent=None, half_fov_rad=None,
                      goal_points=None):
    """Maintain a compact, short-lived ego-frame point set for near blind zones."""
    pts = state.near_points
    if len(pts):
        dist2 = pts[:, 0] ** 2 + pts[:, 1] ** 2
        alive = ((pts[:, 0] >= -rear - .22)
                 & (dist2 <= 1.55 ** 2)
                 & (pts[:, 3] <= 6.0)
                 & (state.near_still_s <= 1.5))
        pts = pts[alive]
        # Purge points matching a confirmed target person
        if goal_points is not None and len(goal_points) and len(pts):
            df = pts[:, 0:1] - goal_points[:, 0]
            dr = pts[:, 1:2] - goal_points[:, 1]
            on_person = np.any((df * df + dr * dr) <= .25 ** 2, axis=1)
            pts = pts[~on_person]
        # Immediately ray-clear points that are visibly open in current depth
        if depth_view is not None and depth_view[1] is not None:
            pts = _prune_visibly_clear_3d(pts, depth_view, rear)
        elif len(pts) and len(obstacles):
            eff_tan = view_tangent if view_tangent is not None else (
                math.tan(half_fov_rad) if half_fov_rad is not None else None)
            if eff_tan is not None:
                in_fov = (pts[:, 0] > .20) & (np.abs(pts[:, 1]) < .92 * pts[:, 0] * eff_tan)
                if in_fov.any():
                    of, or_ = obstacles.T
                    keep = np.ones(len(pts), dtype=bool)
                    for idx in np.flatnonzero(in_fov):
                        pf, pr = pts[idx, 0], pts[idx, 1]
                        # Match by angular ray (r/f) so a far wall at 3m clears a near 0.6m point
                        ray_r = or_ * (pf / np.maximum(of, .05))
                        same_ray = np.abs(ray_r - pr) <= .10
                        if same_ray.any() and float(np.min(of[same_ray])) > pf + .15:
                            keep[idx] = False
                    pts = pts[keep]

    # Ingest close non-goal observations (<= 1.35 m) into 5 cm deduplicated cells
    if len(obstacles):
        f, r = obstacles.T
        near_mask = (f >= -rear) & (f <= 1.35) & (np.abs(r) <= 1.15)
        if near_mask.any():
            nf, nr = f[near_mask], r[near_mask]
            nz = np.full(len(nf), math.nan, dtype=float)
            # Estimate height once for the closest frontal cluster when 3D mount is present
            if depth_view is not None and depth_view[1] is not None:
                front_m = (nf >= 0.) & (nf <= 1.25) & (np.abs(nr) <= half_width + .15)
                if front_m.any():
                    c_idx = int(np.argmin(np.where(front_m, nf, math.inf)))
                    h_est = _estimate_height(depth_view, float(nf[c_idx]), -float(nr[c_idx]), rear)
                    if math.isfinite(h_est):
                        close_cluster = front_m & (np.abs(nf - nf[c_idx]) <= .12)
                        nz[close_cluster] = h_est
            new_pts = np.column_stack((nf, nr, nz, np.zeros(len(nf), dtype=float)))
            pts = np.vstack((new_pts, pts)) if len(pts) else new_pts

    # Deduplicate to 5 cm cells, keeping the freshest entry (new_pts first)
    if len(pts):
        keys = np.round(pts[:, :2] / .05).astype(int)
        order = np.argsort(pts[:, 3], kind="mergesort")
        pts = pts[order]
        keys = keys[order]
        _, uniq = np.unique(keys, axis=0, return_index=True)
        pts = pts[np.sort(uniq)]
        if len(pts) > 96:
            pts = pts[np.argsort(pts[:, 0] ** 2 + pts[:, 1] ** 2)[:96]]

    state.near_points = pts
    # Update near_front compatibility point (closest remembered point in front stop strip)
    if len(pts):
        m = (pts[:, 0] >= -.05) & (pts[:, 0] <= stop_line) & (np.abs(pts[:, 1]) <= half_width * 1.1)
        if m.any():
            idx = int(np.argmin(np.where(m, pts[:, 0], math.inf)))
            state.near_front = (float(pts[idx, 0]), -float(pts[idx, 1]))
        else:
            state.near_front = None
    else:
        state.near_front = None
    return pts[:, :2] if len(pts) else np.empty((0, 2), dtype=float)


# Precomputed candidate heading grid in [-pi/2, +pi/2] (65 angles, ~2.8 deg step)
_BASE_ANGLES = np.linspace(-math.pi / 2., math.pi / 2., 65, dtype=float)


def _select_gap_heading(points, target_yaw, target_room, state, *,
                        front, rear, half_width, margin, cell, stop_line,
                        side_coverage, half_fov_rad=None):
    """Evaluate all candidate headings with one vectorized swept-footprint pass."""
    pivot = (rear - front) / 2.
    pass_w = max(passage_width(half_width), half_width + margin) + cell
    lookahead_max = min(2.5, max(1.4, target_room + .4))

    thetas = np.unique(np.concatenate((_BASE_ANGLES, np.array([0., target_yaw], dtype=float))))
    if not len(points):
        return target_yaw, lookahead_max, math.inf

    f, r = points.T
    x = f + pivot
    # Shape: (K, N)
    cos_t = np.cos(thetas)[:, None]
    sin_t = np.sin(thetas)[:, None]
    along = cos_t * x[None, :] - sin_t * r[None, :] - pivot
    across = sin_t * x[None, :] + cos_t * r[None, :]

    # 1. Forward swept corridor reach per candidate heading
    # Expand only the INNER side of a turn (theta * across < 0) in the near-body
    # flank zone (along in [-rear - 0.20, +0.85]) so the robot finishes clearing
    # an obstacle past its tail and front shoulder before turning back into it.
    inner_turn = (thetas[:, None] * across) < 0.
    flank_zone = (along >= -rear - .20) & (along <= .85)
    inner_pad = .14 * np.minimum(1., np.abs(thetas)[:, None] / .30)
    eff_w = np.where(inner_turn & flank_zone, pass_w + inner_pad, pass_w)
    # Points strictly behind the rear bumper (along < -rear) cannot block
    # forward travel; keep the extra rear-flank pad only for inner-side turns.
    in_strip = (
        ((along >= -rear) & (np.abs(across) < pass_w))
        | (inner_turn & flank_zone & (np.abs(across) >= pass_w) & (np.abs(across) < eff_w))
    )
    masked_along = np.where(in_strip, along, lookahead_max)
    reach = np.min(masked_along, axis=1)
    reach = np.clip(reach, 0., lookahead_max)

    # 2. Lateral clearance beside the swept corridor (strictly ahead of the front obstacle)
    beside = ((along >= -rear)
              & (along < np.minimum(reach[:, None] - .15, 1.5))
              & (np.abs(across) >= pass_w))
    lat_dist = np.where(beside, np.abs(across) - pass_w, .45)
    lat_clear = np.clip(np.min(lat_dist, axis=1), 0., .45)
    # Extra penalty when skimming within 12 cm of a side post or wall
    close_lat_pen = 3.0 * np.maximum(0., .12 - lat_clear)

    # 3. Untrusted blind-side depth coverage penalty
    cov_left, cov_right = side_coverage
    blind_pen = np.zeros_like(thetas)
    if cov_left < .85:
        blind_pen += (0.85 - cov_left) * 1.4 * np.maximum(0., thetas)
    if cov_right < .85:
        blind_pen += (0.85 - cov_right) * 1.4 * np.maximum(0., -thetas)

    # 4. Target-path blockage check with dual-threshold bypass hysteresis.
    # Once committed to bypassing on one side (`state.side != 0`), require a
    # wider, cleaner direct path (25 cm extra reach AND >= 10 cm flank margin)
    # before releasing side commitment — preventing left/right oscillation back
    # into the same obstacle after stepping partially past it.
    t_idx = int(np.argmin(np.abs(thetas - target_yaw)))
    enter_block = min(stop_line + .55, target_room + stop_line)
    exit_clear = min(stop_line + .80, target_room + stop_line + .15)
    if state.side != 0:
        direct_blocked = (reach[t_idx] < exit_clear) or (lat_clear[t_idx] < .10)
    else:
        direct_blocked = reach[t_idx] < enter_block
    commit_bonus = np.zeros_like(thetas)
    if direct_blocked and state.side != 0:
        commit_bonus = np.where(thetas * state.side > .05, .55, 0.)

    # 5. Unified continuous score
    # Cap rewarded reach at what is actually needed to reach the target so
    # empty space beyond the camera FOV edge never pulls off a clear straight path.
    need_reach = min(lookahead_max, max(stop_line + .55, target_room + front))
    score_reach = np.minimum(reach, need_reach)
    if half_fov_rad is not None and not direct_blocked:
        outside_fov = np.abs(thetas) > half_fov_rad
        score_reach = np.where(outside_fov, np.minimum(score_reach, reach[t_idx]), score_reach)
    drivable = reach >= stop_line + .08
    continuity_weight = 0.45 if (direct_blocked and state.side != 0) else 0.30
    score = (
        1.85 * score_reach
        + 1.35 * lat_clear
        - close_lat_pen
        - 1.45 * np.abs(thetas - target_yaw)
        - 0.20 * np.abs(thetas)
        - continuity_weight * np.abs(thetas - state.last_heading)
        - blind_pen
        + commit_bonus
        + np.where(drivable, .60, 0.)
    )

    best_idx = int(np.argmax(score))
    best_heading = float(thetas[best_idx])
    best_reach = float(reach[best_idx])
    best_lat = float(lat_clear[best_idx])

    # Update side commitment cleanly
    if direct_blocked:
        if abs(best_heading) > .12:
            state.side = 1 if best_heading > 0. else -1
    else:
        state.side = 0
    state.last_heading = best_heading
    return best_heading, best_reach, best_lat


def command(obstacles, target_yaw, target_room, state, *, front, rear, half_width, margin,
            speed, yaw_limit, braking, hold, forward_floor, yaw_floor, yaw_gain, measured,
            dt=.1, cell=0., standstill_floor=None, forward_stop=0., target_observed=True,
            front_clearance=None, turn_obstacles=None, side_coverage=(1., 1.),
            half_fov_rad=None, turn_radius=None, pivot_floor=None, use_dwa=False,
            vy_max=0., vy_floor=0.):
    """Compute safe (vx, wz) (and optional omnidirectional state.last_vy) via swept-footprint scoring."""
    state.last_vy = 0.
    nose = front + margin + cell
    stop_line = max(nose, forward_stop)
    width = half_width + margin + cell
    points = obstacles if turn_obstacles is None else turn_obstacles
    if len(state.near_points):
        turn_pts = (np.vstack((points, state.near_points[:, :2]))
                    if len(points) else state.near_points[:, :2])
    else:
        turn_pts = points
    state.turn_clear = turning_clear(turn_pts, state.near_front, front=front, rear=rear,
                                     half_width=half_width, padding=margin + cell,
                                     turn_radius=turn_radius)
    state.standstill_wz = None
    state.forward_below_floor = False

    # Combine live non-goal obstacles with remembered blind-zone points
    if len(state.near_points):
        combined = (np.vstack((obstacles, state.near_points[:, :2]))
                    if len(obstacles) else state.near_points[:, :2])
    else:
        combined = obstacles

    # Desired heading: live target_yaw when visible, else ego-propagated target_heading
    if target_observed:
        desired_yaw = max(-1.2, min(1.2, target_yaw))
    elif state.target_heading is not None:
        desired_yaw = max(-1.2, min(1.2, state.target_heading))
    else:
        desired_yaw = max(-1.2, min(1.2, target_yaw))

    best_heading, best_reach, _ = _select_gap_heading(
        combined, desired_yaw, target_room, state,
        front=front, rear=rear, half_width=half_width, margin=margin,
        cell=cell, stop_line=stop_line, side_coverage=side_coverage,
        half_fov_rad=half_fov_rad,
    )
    if target_room <= .05 and target_observed:
        # Already at standoff distance: align cleanly toward the target.
        best_heading = desired_yaw

    # Track whether we are actively bypassing an obstacle or finishing a narrow passage
    f_all, r_all = combined.T if len(combined) else (np.empty(0), np.empty(0))
    beside_body = (f_all >= -rear) & (f_all <= stop_line + .35)
    near_left = float(np.min(-r_all[beside_body & (r_all < 0.)], initial=math.inf))
    near_right = float(np.min(r_all[beside_body & (r_all >= 0.)], initial=math.inf))
    near_wall = min(near_left, near_right) <= width + .35
    between_walls = (near_left <= width + .35) and (near_right <= width + .35)
    drivable = best_reach > stop_line + .08
    bypassing = drivable and (abs(best_heading - desired_yaw) > .18 or state.side != 0)
    in_passage = (not state.turn_clear or between_walls) and best_reach > stop_line + .20 and abs(best_heading) <= .45
    if target_observed:
        state.blind_detour_m = 0.
        state.blind_detour_s = 0.
    elif bypassing or in_passage:
        step_dt = max(0., dt)
        state.blind_detour_s += step_dt
        state.blind_detour_m += max(0., measured[0]) * step_dt
    max_blind_m, max_blind_s = (2.0, 5.0) if in_passage else (1.5, 4.5)
    pivot_to_lost = (not target_observed and state.turn_clear
                     and not in_passage and not near_wall and abs(desired_yaw) > .55)
    blind_exhausted = (not target_observed
                       and (pivot_to_lost or state.blind_detour_m >= max_blind_m
                            or state.blind_detour_s >= max_blind_s))
    state.remaining = max(0., min(best_reach, 1.0)) if ((bypassing or in_passage) and not blind_exhausted) else 0.
    if bypassing or in_passage:
        if target_observed or state.target_heading is None:
            state.target_heading = desired_yaw
    elif target_observed:
        state.target_heading = None
        state.target_pos = None

    # Compute forward clearance along the straight strip and along the chosen heading
    tf, tr = points.T if len(points) else (np.empty(0), np.empty(0))
    if front_clearance is None:
        front_clearance = float(np.min(tf[(tf >= -rear) & (np.abs(tr) <= width)], initial=math.inf))
    if state.near_front is not None:
        front_clearance = min(front_clearance, state.near_front[0])

    # Post-bypass in-place turn-back toward the remembered target direction
    pivot_floor = pivot_safety_floor(stop_line) if pivot_floor is None else float(pivot_floor)
    if not target_observed and state.target_heading is not None and state.remaining <= 0.:
        floor = yaw_floor if standstill_floor is None else standstill_floor
        error = state.target_heading
        if abs(error) <= return_tolerance(floor) or floor > yaw_limit:
            state.standstill_wz = 0. if error else None
            return 0., 0.
        state.standstill_wz = math.copysign(min(yaw_limit, max(floor, 1.5 * yaw_gain * abs(error))), error)
        if measured[0] > .12 or front_clearance < pivot_floor - 1e-4:
            return 0., 0.
        return 0., state.standstill_wz if state.turn_clear else 0.

    # Straight strip room (for braking) and lateral shoulder speed scaling.
    # Only consider obstacles from the chassis centre forward (-rear/2) so
    # 360-deg LiDAR points already passed behind the centre do not keep
    # throttling forward speed after clearing an obstacle.
    lateral = np.abs(r_all) - width
    close_side = ((f_all >= -rear / 2.)
                  & (f_all <= stop_line + max(speed, measured[0]) * hold)
                  & (lateral >= 0.))
    side_room = float(np.min((lateral + .15 * np.maximum(f_all - stop_line, 0.))[close_side], initial=math.inf))
    side_buffer = .10
    if use_dwa and side_room >= .01:
        side_factor = min(1., max(.45, side_room / side_buffer))
    else:
        side_factor = min(1., side_room / side_buffer)
    side_speed = speed * side_factor
    state.side_limited = side_speed < speed
    speed = side_speed

    room = min(best_reach, front_clearance) - stop_line
    obstacle_cap = braking_speed(room, braking, hold)
    non_goal_cap = braking_speed(best_reach - stop_line, braking, hold)
    target_cap = braking_speed(target_room, braking, hold)
    cap = min(obstacle_cap, target_cap)

    # Controller ownership split (both share the fused obstacle set and
    # stop_line/cap clearance semantics computed above):
    # - `use_dwa=True` (saved-map `navigate_to_place`): owns the DWA arc rollout (`dwa.py`).
    # - `use_dwa=False` (visual `navigate_to`): owns the calibrated gap-heading / P-law / k_yaw path below.
    def _yaw_at_floor(floor, error):
        if abs(error) < max(.045, .24 * floor) or floor > yaw_limit:
            return 0.
        return math.copysign(min(yaw_limit, max(floor, abs(yaw_gain * error))), error)

    nom_corr = best_heading - .33 * measured[2]
    if best_heading * measured[2] < 0.:
        nom_corr = best_heading
    nom_w = _yaw_at_floor(yaw_floor, nom_corr) if nom_corr * best_heading > 0. else 0.
    nom_v = min(speed * max(0., math.cos(best_heading)), cap)
    dwa_v_max = min(speed, target_cap)
    if (use_dwa and state.side_limited and state.near_front is None
            and room >= .40 and side_room >= .01 and forward_floor <= cap):
        # Keep DWA's feasible window open at the chassis minimum speed when the
        # corridor ahead is clear and only a close side doorframe throttled `speed`.
        dwa_v_max = max(dwa_v_max, forward_floor)
    if (use_dwa and dwa_v_max > 0. and cap > 0. and target_room > .05 and abs(desired_yaw) <= 1.05
            and (front_clearance is None or front_clearance > stop_line + .02)):
        dwa_res = dwa_mod.solve(
            combined, desired_yaw, target_room,
            v_cur=measured[0] if abs(measured[0]) > 1e-3 else state.last_vx,
            w_cur=measured[2] if abs(measured[2]) > 1e-3 else state.last_wz,
            v_max=dwa_v_max, w_max=yaw_limit,
            vy_max=vy_max, vy_floor=vy_floor,
            v_floor=max(forward_floor, .03) if state.side_limited else forward_floor,
            w_floor=yaw_floor,
            half_width=half_width, rear=rear, margin=margin,
            braking=braking, hold=hold,
            stop_line=stop_line,
            nominal_v=nom_v, nominal_w=nom_w,
            side_coverage=side_coverage,
        )
        if dwa_res is not None:
            vx_out = min(dwa_res.vx, cap)
            vy_out = float(dwa_res.vy)
            min_fwd = max(forward_floor, .03) if state.side_limited else forward_floor
            if (vx_out >= min_fwd and vx_out > 0.) or (vy_max > 0. and abs(vy_out) >= max(vy_floor, .03)):
                static_floor = yaw_floor if standstill_floor is None else standstill_floor
                pivot_err = best_heading if abs(best_heading) >= abs(desired_yaw) else desired_yaw
                state.standstill_wz = _yaw_at_floor(static_floor, pivot_err) if pivot_err else None
                state.last_vx = vx_out
                state.last_vy = vy_out
                state.last_wz = dwa_res.wz
                state.forward_below_floor = False
                return vx_out, dwa_res.wz

    forward = min(speed * max(0., math.cos(best_heading)), cap)
    if (forward_floor > 0. and target_observed and not state.side_limited
            and abs(best_heading) <= .45 and target_room > .10 and room > .05
            and 0. < forward < forward_floor <= non_goal_cap
            and speed >= forward_floor):
        # High-deadband legged chassis (e.g. min_vx=0.25 m/s): when non-goal
        # obstacles are clear and only target proximity dipped speed below
        # forward_floor, take an executable minimum-gait step instead of stalling
        # short of arrival.
        forward = forward_floor
    if (state.side_limited and state.near_front is None
            and 0. < forward < forward_floor <= cap and room >= .40 and abs(best_heading) <= .75
            and side_room >= .01):
        # Clear straight ahead while a close side post/doorframe dipped forward speed
        # below forward_floor: creep out at the minimum executable forward speed
        # instead of zeroing vx and deadlocking beside the doorframe.
        forward = forward_floor
    min_forward = max(forward_floor, .03) if state.side_limited else forward_floor
    state.forward_below_floor = abs(best_heading) <= 1.05 and 0. < forward < min_forward
    if abs(best_heading) > 1.05 or state.forward_below_floor:
        forward = 0.
    if (not forward and not state.turn_clear and state.near_front is None
            and room >= .35 and target_room > .10
            and (not state.side_limited or side_room >= .02)):
        # Front corridor is open while a close rear/side obstacle blocks
        # stationary pivoting: arc forward gently to pull clear of the rear
        # obstacle instead of deadlocking at (0, 0).
        arc_speed = min(max(forward_floor, .12), speed, cap)
        if arc_speed >= min_forward and arc_speed > 0.:
            forward = arc_speed
            state.forward_below_floor = False

    # Yaw control with damping and motor floor quantization
    correction = best_heading - .33 * measured[2]
    if best_heading * measured[2] < 0.:
        correction = best_heading

    def yaw_at(floor, error):
        if abs(error) < max(.045, .24 * floor) or floor > yaw_limit:
            return 0.
        return math.copysign(min(yaw_limit, max(floor, abs(yaw_gain * error))), error)

    static_floor = yaw_floor if standstill_floor is None else standstill_floor
    if not forward and abs(desired_yaw) >= .90:
        # Large in-place turn / U-turn: pivot directly toward desired_yaw with
        # sign hysteresis across the +/-pi seam instead of letting noisy gap
        # headings flip the turn direction back and forth.
        turn_err = desired_yaw
        if abs(desired_yaw) >= 1.10 and state.last_wz:
            turn_err = math.copysign(abs(desired_yaw), state.last_wz)
        state.standstill_wz = yaw_at(static_floor, turn_err)
    elif not forward and not state.turn_clear and desired_yaw:
        state.standstill_wz = yaw_at(static_floor, desired_yaw)
    elif best_heading:
        state.standstill_wz = yaw_at(static_floor, best_heading) if correction * best_heading > 0. else 0.

    if not forward and state.turn_clear and not state.standstill_wz and desired_yaw:
        # Gap heading is zero/sub-floor while forward is blocked and the swept
        # turn circle is clear: pivot toward desired_yaw at the executable
        # standstill floor instead of deadlocking at (0, 0) until timeout.
        fallback_wz = yaw_at(static_floor, desired_yaw)
        if fallback_wz:
            state.standstill_wz = fallback_wz
            if front_clearance < pivot_floor - 1e-4:
                return 0., 0.
            return 0., fallback_wz

    if correction * best_heading <= 0.:
        state.last_vx, state.last_wz = forward, 0.
        return forward, 0.

    if forward:
        wz_out = yaw_at(yaw_floor, correction)
        state.last_vx, state.last_wz = forward, wz_out
        return forward, wz_out
    if front_clearance < pivot_floor - 1e-4:
        state.last_vx, state.last_wz = 0., 0.
        return 0., 0.
    wz_out = (state.standstill_wz or 0.) if state.turn_clear else 0.
    state.last_vx, state.last_wz = 0., wz_out
    return 0., wz_out
