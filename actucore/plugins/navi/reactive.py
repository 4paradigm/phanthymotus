"""Near-field steering experiment. Obstacle coordinates are forward, right."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class Avoidance:
    side: int = 0
    remaining: float = 0.
    axis: float = 0.
    edge: tuple[float, float] | None = None
    target_room: float = 0.
    target_heading: float | None = None
    target_hue: str = ""
    obstacle_depth: float = 0.
    flank_clear_depth: float | None = None
    edge_offset: float = 0.
    side_limited: bool = False
    near_front: tuple[float, float] | None = None
    near_front_elevation: float | None = None
    near_front_clear_s: float = 0.
    low_front: tuple[float, float, float] | None = None
    low_front_age_s: float = 0.
    low_front_still_s: float = 0.
    detour_lost_s: float = 0.
    front_blocked: bool = False
    opening_yaw: float = 0.
    body_projection: bool = False
    last_target_yaw: float | None = None
    opening: tuple[float, float, float] | None = None
    early_edge: bool = False
    blocked_edge: tuple[float, float] | None = None
    front_face: tuple[float, float] | None = None
    front_pass_side: int = 0
    turn_clear: bool = False
    # None means no turn requested. Zero means a steering request fell below
    # the stationary execution threshold. A nonzero rate still needs clearance.
    standstill_wz: float | None = None
    forward_below_floor: bool = False
    last_wz: float = 0.
    front_blocked_s: float = 0.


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
    # The general approach buffer also steers away from walls. A measured
    # doorway uses the footprint with a dedicated side clearance.
    return 1.1 * half_width


def turning_clear(points, near_front, *, front, rear, half_width, padding):
    """Check the existing static turn radius in the nose reference frame."""
    centre = (rear - front) / 2.
    radius = math.hypot((front + rear) / 2., half_width) + padding
    f, r = points.T
    if not len(points) or np.any((f + centre) ** 2 + r ** 2 <= radius ** 2):
        return False
    return near_front is None or math.hypot(near_front[0] + centre, near_front[1]) > radius


def flank_distance_from_pivot(state, centre):
    f, left = state.edge
    s, c = math.sin(state.axis), math.cos(state.axis)
    return -state.side * (c * left - s * (f + centre))


def can_look_from_flank(state, person, rear, half_width, padding):
    if state.edge is None or person is None:
        return False
    # An in-place look changes the body-frame x of an old corner. Measure
    # progress along the stationary flank from the pivot instead.
    c, s = math.cos(state.axis), math.sin(state.axis)
    if c * (state.edge[0] + rear / 2.) + s * state.edge[1] >= -rear / 2.:
        return False
    # Both distances are along the observed flank, relative to its leading
    # edge. A person beyond its far end still needs the normal bypass.
    dx = person[0] - rear / 2. - state.edge[0]
    dy = person[1] - state.edge[1]
    along = c * dx + s * dy
    return (along <= state.obstacle_depth and flank_distance_from_pivot(state, rear / 2.)
            > math.hypot(rear / 2., half_width) + padding)


def passage_obstacles(obstacles, state, half_width):
    if state.opening is None:
        return obstacles
    gate, left, gap = state.opening
    if gap < 2. * passage_width(half_width):
        return obstacles
    f, r = obstacles.T
    c, s = math.cos(state.opening_yaw), math.sin(state.opening_yaw)
    along = c * (f - gate) - s * (r + left)
    across = s * (f - gate) + c * (r + left)
    jamb = (abs(along) <= .22) & (abs(across) >= gap / 2. - .025)
    return obstacles[~jamb]


def advance_detour(state, measured, dt, rear):
    vx, vy, wz = measured
    turn = wz * dt
    c, s = math.cos(turn), math.sin(turn)

    def advance(point):
        # The depth columns use the nose as origin; yaw rotates about the body centre.
        f, left = point
        f += rear / 2. - vx * dt
        left -= vy * dt
        return c * f + s * left - rear / 2., c * left - s * f

    if state.near_front is not None:
        state.near_front = advance(state.near_front)
    if state.low_front is not None:
        lf, ll, lz = state.low_front
        nf, nl = advance((lf, ll))
        state.low_front = (nf, nl, lz)
    if state.blocked_edge is not None:
        state.blocked_edge = advance(state.blocked_edge)
    if state.front_face is not None:
        state.front_face = advance(state.front_face)
    if state.target_heading is not None:
        state.target_heading = math.remainder(state.target_heading - turn, math.tau)
        state.axis = math.remainder(state.axis - turn, math.tau)
        if state.edge is not None:
            state.edge = advance(state.edge)


def _near_front_elevation(view, near_front, rear, *, half_fov_rad=None, intrinsics=None):
    """Find the body height (with mount) or image row of a latched near_front return."""
    if view is None:
        return None
    distance, left = near_front
    depth, mount, horizontal, vertical, motion = view
    h, w = depth.shape
    row_start = int(h * 0.35)
    row_end = h if (mount is not None and horizontal is not None and vertical is not None) else int(h * 0.85)
    if mount is not None and horizontal is not None and vertical is not None:
        forward = distance + rear / 2.
        if motion is not None:
            dx, dy, turn = motion
            c, s = math.cos(turn), math.sin(turn)
            forward, left = dx + c * forward - s * left, dy + s * forward + c * left
        cw, fx, cx = horizontal
        ch, fy, cy = vertical
        us = []
        for probe_z in (.20, float(mount[2, 3]), 2.0):
            opt = (np.array([forward, left, probe_z], dtype=float) - mount[:3, 3]) @ mount[:3, :3]
            if opt[2] > .05:
                us.append(int(round((fx * opt[0] / opt[2] + cx + .5) * w / cw - .5)))
        if not us:
            return None
        u0 = max(0, min(us) - 8)
        u1 = min(w, max(us) + 9)
        if u0 >= u1:
            return None
        patch = depth[row_start:row_end, u0:u1]
        valid = np.isfinite(patch) & (patch > 0.)
        if not valid.any():
            return None
        iy, ix = np.nonzero(valid)
        z = patch[iy, ix]
        scale_x, scale_y = w / cw, h / ch
        tx = ((u0 + ix) - ((cx + .5) * scale_x - .5)) / (fx * scale_x)
        ty = ((row_start + iy) - ((cy + .5) * scale_y - .5)) / (fy * scale_y)
        optical = np.column_stack((z * tx, z * ty, z))
        body = optical @ mount[:3, :3].T + mount[:3, 3]
        match = ((body[:, 2] > .20)
                 & (np.abs(body[:, 0] - forward) <= .10)
                 & (np.abs(body[:, 1] - left) <= .10))
        return float(np.median(body[match, 2])) if match.any() else None

    forward = distance
    if motion is not None:
        dx, dy, turn = motion
        c, s = math.cos(turn), math.sin(turn)
        forward, left = dx + c * forward - s * left, dy + s * forward + c * left
    if forward <= .05:
        return None
    tangent = -left / forward
    if intrinsics is not None:
        cw, fx, cx = intrinsics
        scale = w / cw
        u = int(round(tangent * fx * scale + (cx + .5) * scale - .5))
    elif half_fov_rad is not None:
        cx = (w - 1.) / 2.
        step = 2. * math.tan(half_fov_rad) / w
        u = int(round(cx + tangent / step))
    else:
        return None
    if not (0 <= u < w):
        return None
    u0, u1 = max(0, u - 2), min(w, u + 3)
    patch = depth[row_start:row_end, u0:u1]
    match = np.isfinite(patch) & (patch > 0.) & (np.abs(patch - forward) <= .08)
    if not match.any():
        return None
    iy, _ = np.nonzero(match)
    return float(row_start + np.median(iy))


def _near_front_visibly_clear(view, near_front, elevation, rear, *,
                              half_fov_rad=None, intrinsics=None):
    """Return True only when current depth has valid readings strictly behind near_front."""
    if view is None or elevation is None:
        return False
    distance, left = near_front
    depth, mount, horizontal, vertical, motion = view
    h, w = depth.shape
    if mount is not None and horizontal is not None and vertical is not None:
        forward = distance + rear / 2.
        if motion is not None:
            dx, dy, turn = motion
            c, s = math.cos(turn), math.sin(turn)
            forward, left = dx + c * forward - s * left, dy + s * forward + c * left
        body = np.array([forward, left, elevation], dtype=float)
        optical = (body - mount[:3, 3]) @ mount[:3, :3]
        z = float(optical[2])
        if z <= .05:
            return False
        cw, fx, cx = horizontal
        ch, fy, cy = vertical
        u = int(round((fx * optical[0] / z + cx + .5) * w / cw - .5))
        v = int(round((fy * optical[1] / z + cy + .5) * h / ch - .5))
    else:
        forward = distance
        if motion is not None:
            dx, dy, turn = motion
            c, s = math.cos(turn), math.sin(turn)
            forward, left = dx + c * forward - s * left, dy + s * forward + c * left
        z = float(forward)
        if z <= .05:
            return False
        tangent = -left / z
        if intrinsics is not None:
            cw, fx, cx = intrinsics
            scale = w / cw
            u = int(round(tangent * fx * scale + (cx + .5) * scale - .5))
        elif half_fov_rad is not None:
            cx = (w - 1.) / 2.
            step = 2. * math.tan(half_fov_rad) / w
            u = int(round(cx + tangent / step))
        else:
            return False
        v = int(round(elevation))
    if not (0 <= u < w and 0 <= v < h):
        return False
    patch = depth[max(0, v - 1):min(h, v + 2), max(0, u - 1):min(w, u + 2)]
    valid = patch[np.isfinite(patch) & (patch > 0.)]
    return valid.size * 2 >= patch.size and float(np.min(valid)) > z + .12


def _project_body_point(view, forward, left, height):
    """Project a body-frame 3D point into the depth image; return (u, v, z) or None."""
    depth, mount, horizontal, vertical, motion = view
    if mount is None or horizontal is None or vertical is None:
        return None
    if motion is not None:
        dx, dy, turn = motion
        c, s = math.cos(turn), math.sin(turn)
        forward, left = dx + c * forward - s * left, dy + s * forward + c * left
    optical = (np.array([forward, left, height], dtype=float) - mount[:3, 3]) @ mount[:3, :3]
    z = float(optical[2])
    if z <= .05:
        return None
    h, w = depth.shape
    cw, fx, cx = horizontal
    ch, fy, cy = vertical
    u = int(round((fx * optical[0] / z + cx + .5) * w / cw - .5))
    v = int(round((fy * optical[1] / z + cy + .5) * h / ch - .5))
    return u, v, z


def update_low_front(obstacles, state, half_width, rear, depth_view, *,
                     dt: float = .1, measured=(0., 0., 0.)):
    """Remember a genuinely low frontal obstacle that exits below the head camera's vertical FOV."""
    if depth_view is None or state.opening is not None:
        state.low_front = None
        state.low_front_age_s = 0.
        state.low_front_still_s = 0.
        return None
    depth, mount, horizontal, vertical, _ = depth_view
    if mount is None or horizontal is None or vertical is None:
        state.low_front = None
        state.low_front_age_s = 0.
        state.low_front_still_s = 0.
        return None
    h, w = depth.shape
    if state.low_front is not None:
        lf, ll, lz = state.low_front
        state.low_front_age_s += max(0., dt)
        moving = math.hypot(measured[0], measured[1]) >= .04 or abs(measured[2]) >= .05
        state.low_front_still_s = 0. if moving else state.low_front_still_s + max(0., dt)
        if (lf < -rear or abs(ll) > half_width
                or state.low_front_age_s > 2.5 or state.low_front_still_s > 1.5
                or _near_front_visibly_clear(depth_view, (lf, ll), lz, rear)):
            state.low_front = None
            state.low_front_age_s = 0.
            state.low_front_still_s = 0.
    if len(obstacles):
        f, r = obstacles.T
        front = (f >= 0.) & (f <= 1.5) & (abs(r) <= half_width)
        closest = float(np.min(f[front], initial=math.inf))
        if math.isfinite(closest):
            face = front & (f <= closest + .08)
            left = -float(np.median(r[face]))
            elev = _near_front_elevation(depth_view, (closest, left), rear)
            if elev is not None and elev <= .75:
                proj = _project_body_point(depth_view, closest + rear / 2., left, elev)
                if (proj is not None and proj[1] >= int(h * 0.80)
                        and (state.low_front is None or closest < state.low_front[0])):
                    state.low_front = (closest, left, elev)
                    state.low_front_age_s = 0.
                    state.low_front_still_s = 0.
    if state.low_front is not None:
        lf, ll, lz = state.low_front
        proj = _project_body_point(depth_view, lf + rear / 2., ll, lz)
        if proj is None or proj[1] >= h - 4:
            return (lf, -ll)
        if proj[1] >= int(h * 0.95):
            seen = (len(obstacles) > 0
                    and np.any((np.abs(obstacles[:, 0] - lf) <= .15)
                               & (np.abs(obstacles[:, 1] + ll) <= .15)))
            if not seen:
                return (lf, -ll)
    return None


def retain_front_stop(obstacles, state, half_width, rear, stop_line, *,
                      depth_view=None, half_fov_rad=None, intrinsics=None, dt: float = .1):
    """Keep a close frontal return through a depth dropout during a detour."""
    f, r = obstacles.T
    front = (f >= -rear) & (abs(r) <= half_width)
    latch_front = front & (f >= -.05)
    closest = float(np.min(f[latch_front], initial=math.inf))
    if closest <= stop_line:
        face = latch_front & (f <= closest + .08)
        state.near_front = closest, -float(np.median(r[face]))
        state.near_front_elevation = _near_front_elevation(
            depth_view, state.near_front, rear,
            half_fov_rad=half_fov_rad, intrinsics=intrinsics,
        )
        state.near_front_clear_s = 0.
    elif state.near_front is not None:
        distance, left = state.near_front
        same_surface = front & (abs(r + left) <= .08) & (abs(f - distance) <= .15)
        visibly_clear = _near_front_visibly_clear(
            depth_view, state.near_front, state.near_front_elevation, rear,
            half_fov_rad=half_fov_rad, intrinsics=intrinsics,
        )
        if closest > stop_line + .25:
            state.near_front_clear_s += max(0., dt)
        else:
            state.near_front_clear_s = 0.
        if (distance < -rear or abs(left) > half_width or same_surface.any()
                or visibly_clear or state.near_front_clear_s >= 1.5):
            state.near_front = None
            state.near_front_elevation = None
            state.near_front_clear_s = 0.
    return state.near_front is not None


def return_tolerance(yaw_floor):
    return max(.08, .24 * yaw_floor)


def detour_sides(f, r, obstacle_range, body_length, view_tangent=None, *, extend_oblique=False):
    """Find the front obstacle's edges and the space beside each edge."""
    layer = (f >= obstacle_range - .10) & (f <= obstacle_range + .15)
    cols = np.sort(r[layer])
    if len(cols) == 0:
        return []
    central = np.argmin(abs(cols))
    separation = .08
    breaks = np.flatnonzero(np.diff(cols) > separation) + 1
    first = int(np.max(breaks[breaks <= central], initial=0))
    end = int(np.min(breaks[breaks > central], initial=len(cols)))
    edges = -float(cols[first]), float(cols[end - 1])
    band = (f >= -body_length) & (f <= obstacle_range + body_length)
    visible = math.inf if view_tangent is None else max(0., obstacle_range * view_tangent)
    has_beyond = bool(np.any(f > obstacle_range + .15))
    choices = []
    for side, edge, lateral in ((1, edges[0], -r), (-1, edges[1], r)):
        b_mask = band & (lateral > edge + separation)
        boundary = float(np.min(lateral[b_mask], initial=math.inf))
        if extend_oblique and boundary - edge < .25:
            # Only treat `boundary` as the obstacle's own receding oblique flank
            # when it lies strictly behind `layer` (f > obstacle_range + 0.15),
            # never when a real side wall/jamb sits at or ahead of the front face.
            at_boundary = b_mask & (lateral <= boundary + .02)
            front_pts = layer & (abs(lateral - edge) <= .02)
            if at_boundary.any() and np.all(f[at_boundary] > obstacle_range + .15) and front_pts.any():
                cur_f = float(np.max(f[front_pts]))
                cur_l = edge
                cand_mask = ((f > obstacle_range + .15)
                             & (f <= obstacle_range + body_length)
                             & (lateral > edge))
                if cand_mask.any():
                    cf, cl = f[cand_mask], lateral[cand_mask]
                    order = np.argsort(cl)
                    for pf, pl in zip(cf[order], cl[order]):
                        if pl - cur_l > .04:
                            break
                        if cur_f - .02 <= pf <= cur_f + .18:
                            cur_l = float(pl)
                            cur_f = max(cur_f, float(pf))
                    if cur_l > edge and cur_l - edge <= .12:
                        new_boundary = float(np.min(lateral[band & (lateral > cur_l + separation)], initial=math.inf))
                        new_gap = min(new_boundary, visible) - cur_l
                        if new_gap >= .70:
                            edge = cur_l
                            boundary = new_boundary
        bounded = math.isfinite(boundary) and boundary <= visible
        gap = min(boundary, visible) - edge
        # An unbounded void beside a wall with zero depth returns beyond the
        # obstacle is occlusion or sensor blind zone, not a passable corridor.
        if not bounded and has_beyond and not np.any((f > obstacle_range + .15) & (lateral > edge + separation)):
            gap = 0.
        # Visible span admits a local turn, but is not a measured side boundary.
        choices.append((side, edge, gap, bounded))
    return choices


def target_through_opening(gate, center, gap, yaw, distance, heading):
    c, s = math.cos(yaw), math.sin(yaw)
    along, across = c * gate + s * center, c * center - s * gate
    ray = heading - yaw
    target_along = distance * math.cos(ray)
    return (0. < along < target_along
            and abs(along * math.tan(ray) - across) < gap / 2.)


def gap_visible_beyond(points, origin, gate, edge, side, required):
    """Depth rays must cover the formerly blocked gap behind its measured face."""
    f, r = points.T
    camera_f, camera_r = origin
    in_view = f > camera_f
    if gate <= camera_f or not in_view.any():
        return False
    f, r = f[in_view], r[in_view]
    lateral = camera_r + (r - camera_r) * (gate - camera_f) / (f - camera_f)
    span = -side * lateral - edge
    if np.any((f <= gate + .15) & (span > 0.) & (span < required)):
        return False
    observed = np.sort(span[(f > gate + .15) & (span > 0.) & (span <= required + .08)])
    return (len(observed) >= 2 and observed[0] <= .08 and observed[-1] >= required
            and np.all(np.diff(observed) <= .08))


def recheck_detour_gap(f, r, raw_points, origin, state, *, body_length, width, margin,
                       view_tangent, aligned, velocity):
    """Stop on a measured closure. Reopen from geometry at the same face."""
    blocked = state.blocked_edge
    gate, lateral = blocked or state.edge
    face = (f >= gate - .10) & (f <= gate + .15)
    gaps = detour_sides(f[face], r[face], gate, body_length, view_tangent)
    selected = next((g for g in gaps if g[0] == state.side), None)
    required = 2. * width + (margin if blocked else 0.)
    tolerance = .08 if blocked else width
    same_edge = selected and abs(state.side * selected[1] - lateral) <= tolerance
    def try_opposite(*, require_bounded=False):
        alternatives = detour_sides(f, r, gate, body_length, view_tangent)
        alternative = next(
            (g for g in alternatives
             if g[0] == -state.side and g[2] >= 2. * width and (not require_bounded or g[3])),
            None,
        )
        corner_speed = abs(velocity[2]) * math.hypot(body_length / 2., width)
        if alternative is None or math.hypot(*velocity[:2]) + corner_speed > .04:
            return False
        state.side, edge, gap, _ = alternative
        state.edge = gate, state.side * edge
        state.axis = 0.
        state.edge_offset = min(width + .10, gap / 2.)
        state.obstacle_depth = 0.
        state.early_edge = False
        state.flank_clear_depth = None
        state.front_face = None
        return True

    if blocked and not (same_edge and selected[3]):
        if not gap_visible_beyond(raw_points, origin, gate, state.side * lateral, state.side, required):
            if not try_opposite(require_bounded=True):
                return False
    else:
        pinched = aligned and gaps and all(g[3] and g[2] < required for g in gaps)
        if selected and (same_edge or pinched) and selected[3] and selected[2] < required:
            if not blocked:
                state.blocked_edge = gate, state.side * selected[1]
                return False
            # The opposite side has no previous closure to debounce. Check
            # its full usable depth, including blockers ahead of the face.
            if not try_opposite():
                return False
    state.blocked_edge = None
    return True


def foreground_heading(state, f, r, heading, lane_heading, across, *, obstacle_range, stop_line,
                       lookahead, rear, width, margin, reversing, view_tangent, outer_bounded=False):
    """Steer past the observed face between the chassis and the locked flank."""
    nearest = obstacle_range
    contact = state.near_front
    prior = state.front_face
    # A tracked face crosses the centre line as the chassis turns past it.
    # Keep its chosen side while the near return still identifies that face.
    same_contact = contact is not None and prior is not None and math.dist(contact, prior) <= .15
    use_contact = contact is not None and (abs(contact[1]) > margin or same_contact)
    if use_contact:
        nearest = min(nearest, contact[0])

    retained = False
    if prior is not None and 0. < prior[0] < stop_line + lookahead and abs(prior[1]) <= state.edge_offset:
        # A face can leave the measured strip as the body rotates or backs
        # away. Its ego-compensated position still guides steering as it recedes.
        outside_view = view_tangent is not None and abs(prior[1]) + margin >= prior[0] * view_tangent
        retained = (prior[0] < stop_line and outside_view) or (reversing and obstacle_range > prior[0] + .15)
        if retained:
            nearest = min(nearest, prior[0])
    if nearest >= stop_line + lookahead:
        state.front_face = None
        return heading

    face = (f >= -rear) & (f <= nearest + .10) & (abs(r) <= width)
    left = -r[face]
    if use_contact and contact[0] <= nearest + .10:
        left = np.append(left, contact[1])
    if retained and prior[0] <= nearest + .10:
        left = np.append(left, prior[1])
    if not np.any(abs(left) > margin) and not (same_contact and contact[0] <= nearest + .10):
        return heading

    middle = float(np.median(left))
    if prior is None or abs(nearest - prior[0]) > .15 or abs(middle - prior[1]) > width:
        cross = math.cos(state.axis) * left - math.sin(state.axis) * nearest
        separate = np.all(state.side * (cross - across) > state.edge_offset + width)
        low = math.atan2(float(np.min(left)) - width, max(.10, nearest))
        high = math.atan2(float(np.max(left)) + width, max(.10, nearest))
        if lane_heading < low or lane_heading > high or separate:
            state.front_pass_side = 1 if lane_heading > (low + high) / 2. else -1
        elif outer_bounded and nearest < stop_line and state.side * middle > .05:
            state.front_pass_side = -state.side
        else:
            state.front_pass_side = state.side
    elif outer_bounded and nearest < stop_line and state.side * middle > .05 and state.front_pass_side == state.side:
        state.front_pass_side = -state.side
    state.front_face = nearest, middle
    pass_side = state.front_pass_side
    edge = float(np.max(pass_side * left))
    clearance = math.atan2(max(0., state.edge_offset + edge), max(.10, nearest))
    weight = min(1., (stop_line + lookahead - nearest) / lookahead)
    return heading + pass_side * weight * max(0., clearance - pass_side * heading)


def flank_returns(view, rear):
    """Project measured above-floor samples into the current nose frame."""
    depth, mount, horizontal, vertical, motion = view
    h, w = depth.shape
    # Sample the whole visible side and top. A single near percentile per
    # column represents the near face, losing the box extent behind it.
    stride = max(1, min(h, w) // 120)
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0.)
    cw, fx, cx = horizontal
    ch, fy, cy = vertical
    z = z[valid]
    x = z * (((u[valid] + .5) * cw / w - .5) - cx) / fx
    y = z * (((v[valid] + .5) * ch / h - .5) - cy) / fy
    points = np.column_stack((x, y, z)) @ mount[:3, :3].T + mount[:3, 3]
    points = points[points[:, 2] > .20, :2] * (1., -1.)
    if motion is not None:
        points = register_depth(points, motion)
    points[:, 0] -= rear / 2.
    return points


def clear_flank_section(view, distances, edge, axis, side, rear, margin):
    """Locate a visible gap behind the selected flank at obstacle height."""
    depth, mount, horizontal, vertical, motion = view
    # Probe just inside the observed edge. A ray to a high background
    # return can clear these points only if it actually passes below the top.
    along = distances[:, None]
    inside = -side * np.array([margin, margin, 2. * margin, 2. * margin])
    height = np.array([.21, .32, .21, .32])
    c, s = math.cos(axis), math.sin(axis)
    forward = edge[0] + rear / 2. + c * along - s * inside
    left = edge[1] + s * along + c * inside
    if motion is not None:
        dx, dy, turn = motion
        c, s = math.cos(turn), math.sin(turn)
        forward, left = dx + c * forward - s * left, dy + s * forward + c * left
    body = np.stack(np.broadcast_arrays(forward, left, height), axis=-1)
    optical = (body - mount[:3, 3]) @ mount[:3, :3]
    z = optical[:, :, 2]
    h, w = depth.shape
    cw, fx, cx = horizontal
    ch, fy, cy = vertical
    x = np.rint((fx * optical[:, :, 0] / np.maximum(z, .01) + cx + .5) * w / cw - .5).astype(int)
    y = np.rint((fy * optical[:, :, 1] / np.maximum(z, .01) + cy + .5) * h / ch - .5).astype(int)
    visible = (z > 0.) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    measured = depth[y.clip(0, h - 1), x.clip(0, w - 1)]
    clear = (np.ptp(y, axis=1) > 0) & np.all(visible & np.isfinite(measured)
                                              & (measured > z + 2. * margin), axis=1)
    return float(distances[np.flatnonzero(clear)[0]]) if clear.any() else None


def _side_pressure(vals) -> float:
    """Ignore a single noisy depth column glint when multiple columns exist,
    while preserving single-point synthetic obstacles and real posts/walls."""
    if len(vals) >= 3:
        return float(np.partition(vals, -2)[-2])
    return float(np.max(vals, initial=0.))


def _connected_extent(lengths, current: float, gap: float) -> float:
    """Extend a contiguous obstacle flank depth from `current`, stopping at a gap > `gap`."""
    ordered = np.sort(lengths[lengths >= current - .10])
    if len(ordered) and ordered[0] <= current + gap:
        breaks = np.flatnonzero(np.diff(ordered) > gap)
        end = breaks[0] if len(breaks) else -1
        return max(current, float(ordered[end]))
    return current


def command(obstacles, target_yaw, target_room, state, *, front, rear, half_width, margin,
            speed, yaw_limit, braking, hold, forward_floor, yaw_floor, yaw_gain, measured,
            dt, cell=0., standstill_floor=None, forward_stop=0., target_observed=True,
            view_tangent=None, front_clearance=None, turn_obstacles=None, view_origin=(0., 0.),
            flank_view=None, side_coverage=(1., 1.)):
    """Blend target attraction and bounded repulsion with forward braking."""
    nose = front + margin + cell
    stop_line = max(nose, forward_stop)
    width = half_width + margin + cell
    points = obstacles if turn_obstacles is None else turn_obstacles
    state.turn_clear = turning_clear(points, state.near_front, front=front, rear=rear,
                                     half_width=half_width, padding=margin + cell)
    state.standstill_wz = None
    state.forward_below_floor = False
    brake_lookahead = min(2.0, stop_line + speed * (hold + .25) + (speed * speed) / max(1e-6, 2. * braking))
    reach = min(max(1.15, brake_lookahead), target_room)
    f, r = obstacles.T
    relevant = (f >= -rear - margin) & (f <= nose + reach)
    left = relevant & (r < 0.)
    right = relevant & (r >= 0.)
    near_left = float(np.min(-r[left], initial=math.inf))
    near_right = float(np.min(r[right], initial=math.inf))
    obstacle_range = float(np.min(f[relevant & (np.abs(r) < width)], initial=math.inf))
    obstacle_ahead = obstacle_range <= nose + reach
    target_yaw = max(-.95, min(.95, target_yaw))

    body_length = max(.35, front + rear)

    def wall_span(mask, side, gap):
        longitudinal = f[mask & (abs(side - gap) <= .10)]
        return float(np.ptp(longitudinal)) if len(longitudinal) >= 2 else 0.

    # A narrow-FOV camera only sees corridor walls beyond `reach`; measure
    # wall continuity out to 2.5 m (bounded by target_room) so corridor
    # centering still engages instead of drifting on asymmetric far pressure.
    wall_band = (f >= -rear - margin) & (f <= nose + max(reach, min(2.5, target_room)))
    wall_left = wall_band & (r < 0.)
    wall_right = wall_band & (r >= 0.)
    wall_near_left = float(np.min(-r[wall_left], initial=math.inf))
    wall_near_right = float(np.min(r[wall_right], initial=math.inf))
    left_wall = wall_span(wall_left, -r, wall_near_left) >= body_length / 2.
    right_wall = wall_span(wall_right, r, wall_near_right) >= body_length / 2.
    corridor = (wall_near_left + wall_near_right < 2. * (width + body_length)
                and max(wall_near_left, wall_near_right) <= width + .85
                and left_wall and right_wall)

    travel = measured[0] * dt
    yaw_step = measured[2] * dt
    c, s = math.cos(yaw_step), math.sin(yaw_step)

    def advance(point):
        forward, lateral = point
        left = lateral - measured[1] * dt
        forward += (rear - front) / 2. - travel
        return c * forward + s * left - (rear - front) / 2., c * left - s * forward


    # A door can put a jamb inside the current straight footprint. First
    # check for opposing edges at the same depth with enough room between them.
    left_f = float(np.min(f[left & (-r <= near_left + .07)], initial=math.inf))
    right_f = float(np.min(f[right & (r <= near_right + .07)], initial=math.inf))
    paired = max(left_f, right_f) < math.inf and abs(left_f - right_f) <= .20
    gap = near_left + near_right
    opening = paired and width < gap < 2. * width + .55 and state.target_heading is None and not corridor
    if (opening and state.opening is None and (left_wall or right_wall)
            and gap >= 2. * passage_width(half_width)):
        # The near ends of longitudinal walls can line up at the camera's
        # field-of-view boundary. A jamb face extends sideways at the gate.
        opening = bool(np.any(left & (abs(f - left_f) <= .07) & (-r > near_left + .07))
                       or np.any(right & (abs(f - right_f) <= .07) & (r > near_right + .07)))
    if state.opening is not None:
        gate, lateral, gap_estimate = state.opening
        estimate = (*advance((gate, lateral)), gap_estimate)
        state.opening_yaw = math.remainder(state.opening_yaw - yaw_step, math.tau)
        cos_yaw, sin_yaw = math.cos(state.opening_yaw), math.sin(state.opening_yaw)
        plane = cos_yaw * estimate[0] + sin_yaw * estimate[1]
        rear_plane = min(-rear * cos_yaw, front * cos_yaw)
        tail = rear_plane - half_width * abs(sin_yaw)
        # The rear midpoint can clear the gate before the last corner does.
        # A new frontal stop may require turning here. Keep the whole pivot
        # circle between the remembered jambs as well as clear of fresh depth.
        pivot = (rear - front) / 2.
        cross = cos_yaw * estimate[1] - sin_yaw * (estimate[0] + pivot)
        turn_room = gap_estimate / 2. - abs(cross)
        turn_radius = math.hypot((rear + front) / 2., half_width) + margin + cell
        exit_blocked = (target_observed and state.front_blocked and plane < rear_plane
                        and obstacle_range <= stop_line and state.turn_clear and turn_room > turn_radius)
        state.opening = estimate if plane >= tail - .16 and not exit_blocked else None
        if state.opening is None and not target_observed:
            state.remaining = 0.
            return 0., 0.
        if (state.opening is not None and estimate[0] > .32 and target_observed
                and not target_through_opening(*estimate, state.opening_yaw, target_room, target_yaw)):
            state.opening = None
    if opening and target_observed:
        center = (near_left - near_right) / 2.
        gate = (left_f + right_f) / 2.
        measured_gap = math.hypot(gap, left_f - right_f)
        previous = state.opening
        fits = measured_gap >= 2. * passage_width(half_width)
        yaw = math.atan2(right_f - left_f, gap)
        if target_through_opening(gate, center, measured_gap, yaw, target_room, target_yaw) and (
                previous is None or (previous[0] > nose + .24
                and abs(gate - previous[0]) <= .20 and abs(center - previous[1]) <= .10
                and (fits or previous[2] < 2. * passage_width(half_width)))):
            state.opening = gate, center, measured_gap
            state.opening_yaw = yaw
    opening = state.opening is not None
    # Start steering away from visible surfaces before they enter the
    # detour window. Keep the strongest influence on each side so repeated
    # depth columns do not amplify a wall.
    steer = (f >= -rear - margin) & (f <= nose + target_room)
    steer_f, steer_r = f[steer], r[steer]
    span = max(width, nose + reach)
    side_buffer = .04 if corridor else .10
    pivot = (rear - front) / 2.
    cov_left, cov_right = side_coverage
    left_untrusted = cov_left < .85
    right_untrusted = cov_right < .85
    heading = target_yaw
    if target_observed and (left_wall or right_wall) and not obstacle_ahead:
        # Limit the requested heading to the tangent of the protected strip
        # on each side. A receding opposite wall cannot move that boundary.
        lateral = r[relevant]
        forward = np.maximum(body_length / 2., f[relevant] + pivot)
        radius = np.hypot(forward, lateral)
        tangent = np.arcsin(np.minimum(1., (width + .10) / radius)) - np.arctan2(abs(lateral), forward)
        right_limit = _side_pressure(np.maximum(0., tangent[lateral >= 0.] - target_yaw))
        left_limit = _side_pressure(np.maximum(0., tangent[lateral < 0.] + target_yaw))
        if left_untrusted and near_right >= width + .08:
            right_limit = 0.
        if right_untrusted and near_left >= width + .08:
            left_limit = 0.
        heading += right_limit - left_limit
    else:
        lateral_weight = np.clip((width + body_length - abs(steer_r)) / body_length, 0., 1.)
        pressure = (lateral_weight * (span / np.maximum(steer_f, span))) ** 2
        if target_observed and not obstacle_ahead:
            # Only a return near the current or requested footprint should
            # push the course. Fade its influence as lateral clearance grows.
            target_cross = math.cos(target_yaw) * steer_r + math.sin(target_yaw) * (steer_f + pivot)
            clearance = np.minimum(abs(steer_r), np.sign(steer_r) * target_cross) - width
            pressure *= np.where(steer_f > front, np.clip(1. - clearance / side_buffer, 0., 1.), 1.)
        difference = _side_pressure(pressure[steer_r >= 0.]) - _side_pressure(pressure[steer_r < 0.])
        if difference > 0. and left_untrusted and near_right >= width + .08:
            difference = 0.
        elif difference < 0. and right_untrusted and near_left >= width + .08:
            difference = 0.
        if abs(difference) >= .06:
            heading += .55 * difference
        if corridor and not obstacle_ahead:
            cl = near_left if math.isfinite(near_left) else wall_near_left
            cr = near_right if math.isfinite(near_right) else wall_near_right
            center = (cl - cr) / 2.
            if not ((center > 0. and left_untrusted) or (center < 0. and right_untrusted)):
                heading = math.atan2(center, max(.45, body_length)) + .10 * target_yaw
    if opening:
        gate, center, gap = state.opening
        yaw = state.opening_yaw
        cross = math.cos(yaw) * center - math.sin(yaw) * gate
        if gate > .16:
            heading = math.atan2(1.6 * center, max(.42, gate + .10))
        else:
            heading = yaw + math.atan2(cross, .65)
        heading = max(-.35, min(.35, heading))
        state.remaining = max(0., gate + rear + .16)
        obstacle_ahead = gap < 2. * passage_width(half_width)
    elif state.edge is None:
        state.remaining = 0.

    side_room = math.inf
    remembered_stop = False

    def proposed(angle, room, *, straight=False):
        cap = braking_speed(min(room, target_room), braking, hold)
        forward = min(speed * max(.0, math.cos(angle)), cap)
        if (not opening and not state.turn_clear and state.side_limited and not remembered_stop
                and forward < forward_floor <= cap and room >= .40 and abs(angle) <= .55
                and side_room >= .02):
            # Clear straight ahead while a close side post blocks stationary pivoting:
            # creep out at the minimum executable forward speed instead of deadlocking.
            forward = forward_floor
        min_forward = max(forward_floor, .03) if state.side_limited else forward_floor
        state.forward_below_floor = abs(angle) <= 1.05 and 0. < forward < min_forward
        if abs(angle) > 1.05 or state.forward_below_floor:
            forward = 0.
        if straight:
            state.last_wz = 0.
            return forward, 0.
        correction = angle - .33 * measured[2]
        if angle * measured[2] < 0.:
            # Damping can brake a turn. It cannot by itself justify starting
            # a chassis-sized correction in the opposite direction.
            correction = angle
        if correction * angle <= 0.:
            if not forward or opening or state.edge is not None:
                state.last_wz = 0.
            return forward, 0.

        def yaw_at(floor, error):
            if abs(error) < max(.045, .24 * floor) or floor > yaw_limit:
                return 0.
            return math.copysign(min(yaw_limit, max(floor, abs(yaw_gain * correction))), correction)

        # A final forward veto can turn this arc into a stationary turn.
        # Both modes decide from the steering error before yaw quantisation.
        static_floor = yaw_floor if standstill_floor is None else standstill_floor
        if angle:
            # Judge stationary alignment from the remaining geometric angle.
            # Measured rotation reduces the rate while it still helps alignment.
            state.standstill_wz = yaw_at(static_floor, angle) if correction * angle > 0. else 0.
        if forward:
            if not opening and state.edge is None and abs(angle) < .14:
                if state.last_wz * correction < 0. and angle * target_yaw <= 0.:
                    return forward, 0.
                # Unwind a measured wall turn without countersteering at a
                # visible person who is still inside the straight travel strip.
                if (target_observed and angle == target_yaw and (left.any() or right.any())
                        and angle * measured[2] < 0. and abs(measured[2]) >= max(.045, yaw_floor)
                        and abs(math.sin(angle)) * target_room <= width):
                    return forward, 0.
            wz = yaw_at(yaw_floor, correction)
            if wz:
                state.last_wz = wz if (not opening and state.edge is None) else 0.
            elif opening or state.edge is not None:
                state.last_wz = 0.
            return forward, wz
        state.last_wz = 0.
        return 0., (state.standstill_wz or 0.) if state.turn_clear else 0.

    if opening and obstacle_ahead:
        return proposed(0., gate - stop_line, straight=True)
    if opening:
        # Align while there is room to approach, then keep the jamb reference
        # until the rear passes. The target cannot pull yaw away mid-passage.
        fit = abs(center) + passage_width(half_width) <= gap / 2. * math.cos(state.opening_yaw)
        speed = min(speed, .25)
        if gate + abs(math.sin(yaw)) * gap / 2. < front and not fit:
            # Both jambs are behind the nose. Aim down the passage; turning
            # toward its old centre would steer back into the nearer wall.
            fwd, lateral = points.T
            ahead = (fwd >= front) & (abs(lateral) <= width)
            room = float(np.min(fwd[ahead], initial=math.inf)) - stop_line
            half_gap = gap / 2.
            jambs = np.array([(gate - side * math.sin(yaw) * half_gap,
                               -center - side * math.cos(yaw) * half_gap) for side in (-1, 1)])
            can_turn = state.turn_clear and turning_clear(
                jambs, None, front=front, rear=rear, half_width=half_width, padding=margin + cell)
            return proposed(yaw if can_turn else 0., room)
        if fit and gate <= .32:
            return proposed(0., math.inf, straight=True)
        return proposed(heading, math.inf if fit else gate - .16)
    tf, tr = points.T
    if front_clearance is None:
        front_clearance = float(np.min(tf[(tf >= -rear) & (abs(tr) <= width)], initial=math.inf))
    early_choices = []
    if not obstacle_ahead and state.target_heading is None and target_observed and not corridor:
        # A connected face across the forward strip and a measured side
        # boundary can justify choosing a side before normal detour entry.
        distant = float(np.min(steer_f[(steer_f > nose + reach) & (abs(steer_r) < width)],
                               initial=math.inf))
        if math.isfinite(distant):
            gaps = detour_sides(f, r, distant, body_length, view_tangent)
            if gaps and all(edge > margin for _, edge, _, _ in gaps):
                early_choices = [choice for choice in gaps if choice[3] and choice[2] >= 2. * width]
            if early_choices:
                obstacle_range = distant

    room = min(obstacle_range, front_clearance) - stop_line
    if (not obstacle_ahead and not corridor and not early_choices and state.target_heading is None
            and target_observed and flank_view is not None and target_yaw):
        # A side face can miss the straight footprint but intersect the route
        # to the person. Keep passing on the clear side when the face drops
        # below the camera, just as for a head-on obstacle.
        side = 1 if target_yaw < 0. else -1
        toward = side * r
        c, s = math.cos(target_yaw), abs(math.sin(target_yaw))
        centre = (rear - front) / 2.
        along = c * (f + centre) + s * toward - centre
        cross = c * toward - s * (f + centre)
        on_route = relevant & (f > 0.) & (along <= target_room) & (toward >= width) & (abs(cross) < width)
        if on_route.any():
            boundary = float(np.min(toward[on_route]))
            flank = np.sort(f[steer & (f > 0.) & (abs(toward - boundary) <= .08)])
            breaks = np.flatnonzero(np.diff(flank) > .12)
            end = flank[breaks[0]] if len(breaks) else flank[-1]
            gap = boundary + (near_left if side == 1 else near_right)
            if end - flank[0] >= body_length / 2. and gap >= 2. * width:
                obstacle_range = float(flank[0])
                early_choices = [(side, -boundary, gap, math.isfinite(gap))]

    remembered_stop = state.near_front is not None
    # Use measured side surfaces for slowing and keep normal yaw throughout.
    lateral = abs(r) - width
    lookahead = max(width, max(speed, abs(measured[0])) * hold)
    close_side = ((f >= -rear) & (f <= stop_line + max(speed, measured[0]) * hold)
                  & (lateral >= 0.))
    # A spot beside the forward stopping strip already constrains clearance.
    # Its longitudinal distance must not count as extra lateral space.
    shoulder = front if corridor else stop_line
    side_room = float(np.min((lateral + .15 * np.maximum(f - shoulder, 0.))[close_side], initial=math.inf))
    side_speed = speed * min(1., side_room / side_buffer)
    state.side_limited = side_speed < speed
    speed = side_speed

    if state.edge is not None:
        edge, axis, side = state.edge, state.axis, state.side
        ef, el = edge
        c, s = math.cos(axis), math.sin(axis)
        along, across = c * ef + s * el, -s * ef + c * el
        sample_along, sample_across = c * f - s * r, -s * f - c * r
        flank = ((abs(sample_across - across) <= .08) & (sample_along >= along - .10)
                 & (sample_along <= along + max(body_length, state.obstacle_depth) + .20))
        if measured[0] >= -.20:
            depth_cap = 3.5
            state.obstacle_depth = min(depth_cap, _connected_extent(sample_along[flank] - along, state.obstacle_depth, .15))
            if flank_view is not None:
                fx, rx = flank_returns(flank_view, rear).T
                length = c * fx - s * rx - along
                face_depth = side * (-s * fx - c * rx - across)
                supported = length[(face_depth >= -.15) & (face_depth <= .06)]
                state.obstacle_depth = min(depth_cap, _connected_extent(supported, state.obstacle_depth, .12))
        if state.flank_clear_depth is not None and state.flank_clear_depth < state.obstacle_depth:
            state.flank_clear_depth = None
        centre = (rear - front) / 2.
        flank_clearance = flank_distance_from_pivot(state, centre)
        if flank_view is not None and flank_clearance > 0.:
            distances = np.arange(state.obstacle_depth + 2. * margin,
                                  max(2. * body_length + stop_line, target_room + rear) - along, max(.05, margin))
            if state.flank_clear_depth is not None:
                distances = distances[distances < state.flank_clear_depth]
            if len(distances):
                bound = clear_flank_section(flank_view, distances, edge, axis, side, rear, margin)
                if bound is not None:
                    state.flank_clear_depth = bound
        tail = rear * max(0., c) + half_width * abs(s)
        pivot_radius = math.hypot(centre, half_width) + margin
        passed = state.flank_clear_depth is not None and along + state.flank_clear_depth + tail + margin <= 0.
        # The last visible surface point is a lower bound on box length.
        # A low, unobstructed cross-section supplies an upper bound.
        end = state.flank_clear_depth if state.flank_clear_depth is not None else state.obstacle_depth
        state.remaining = max(0., along + end + tail + 2. * margin)
        flank_far_behind = (state.turn_clear
                            and along + state.obstacle_depth + tail + body_length <= 0.)
        off_course = (not target_observed and state.turn_clear
                      and state.target_heading is not None and abs(state.target_heading) >= 1.35)
        stale_behind = (ef < -rear and abs(axis) >= 1.0
                        and (not target_observed or obstacle_range > stop_line + .30))
        new_front_obstacle = (
            target_observed and state.opening is None
            and obstacle_ahead and not remembered_stop
            and along < -rear - body_length and 0. < obstacle_range < stop_line + .50
            and abs(across) > width
        )
        direct_clear = False
        if (target_observed and state.turn_clear and state.opening is None
                and state.remaining <= margin
                and flank_clearance >= pivot_radius
                and target_room <= stop_line + body_length + .30):
            ct, st = math.cos(target_yaw), math.sin(target_yaw)
            t_along = ct * (f + centre) - st * r - centre
            t_cross = st * (f + centre) + ct * r
            direct_reach = min(target_room, stop_line + body_length)
            direct_clear = not np.any((t_along > 0.) & (t_along <= direct_reach) & (np.abs(t_cross) < width))
        # Check clearance on the return (inner) side so a corridor wall on the
        # outer side never blocks turning away from that wall after passing the obstacle.
        inner_close = close_side & (side * r >= 0.)
        return_side_room = float(np.min(
            (lateral + .15 * np.maximum(f - shoulder, 0.))[inner_close], initial=math.inf))
        can_return = passed or (flank_view is None and flank_clearance >= pivot_radius)
        if ((state.remaining <= margin and return_side_room >= .06 and can_return)
                or ((off_course or flank_far_behind) and (return_side_room >= .06 or state.turn_clear))
                or stale_behind or new_front_obstacle or direct_clear):
            state.edge = None
            state.side = 0
            state.blocked_edge = None
            state.front_face = None
            if (stale_behind and target_observed) or new_front_obstacle or direct_clear:
                state.target_heading = None
        else:
            if state.blocked_edge or (obstacle_ahead and along > stop_line and
                                      obstacle_range <= stop_line + max(speed, measured[0]) * hold):
                previous_side = state.side
                if not recheck_detour_gap(f, r, points, view_origin, state, body_length=body_length,
                                          width=width, margin=margin, view_tangent=view_tangent,
                                          aligned=abs(s) * body_length <= width, velocity=measured):
                    return 0., 0.
                if state.side != previous_side:
                    along, across = state.edge
                    room = 0.
            # A distant edge gives a direction into the measured gap. Use
            # the chassis centre progressively as the nose passes the face.
            nose_distance = -state.side * across
            centre_offset = state.side * math.sin(state.axis) * centre
            flank_distance = nose_distance + centre_offset
            blend = min(1., max(0., -along / body_length)) if state.early_edge else 1.
            distance = nose_distance + blend * centre_offset
            offset = max(0., state.edge_offset - distance)
            alignment_range = max(.25, along - stop_line)
            if flank_view is not None and along < 0. and flank_clearance > pivot_radius:
                desired = max(state.edge_offset, pivot_radius + margin)
                offset = desired - distance
                alignment_range = max(body_length, alignment_range)
            elif state.remaining <= margin:
                offset = max(offset, pivot_radius + margin - distance)
            lane_heading = state.axis + state.side * max(-.74, min(.74, math.atan2(offset, alignment_range)))
            # Release the approach's outward-only constraint over the
            # footprint padding as the nose and the flank both gain room.
            padding = max(margin + cell, passage_width(half_width) - half_width)
            align = min(1., max(0., min(-along, flank_distance - width) / padding))
            outward = state.side * lane_heading
            # A close observed return can still guide an outward escape
            # during the approach. Fade that demand before flank alignment.
            front_range = min(obstacle_range, front_clearance)
            if remembered_stop:
                front_range = min(front_range, state.near_front[0])
            outer_cov = cov_left if state.side > 0 else cov_right
            outer_bounded = (bool(np.any((f >= -rear) & (f <= stop_line + .25) & (-state.side * r >= width)))
                             or outer_cov < .50)
            outer_front = False
            if outer_bounded and front_range < stop_line:
                front_pts = (f >= -rear) & (f <= front_range + .10) & (np.abs(r) <= width)
                if front_pts.any():
                    front_r = float(np.median(r[front_pts]))
                    outer_front = -state.side * front_r > .05
                elif remembered_stop:
                    outer_front = state.side * state.near_front[1] > .05
            pressure = 0. if outer_front else min(1., max(0., (stop_line - front_range) / padding))
            approach = max(along / padding, (width - flank_distance) / width)
            escape = math.atan2(width, stop_line) * pressure * min(1., max(0., approach))
            heading = state.side * (max(outward, escape) + align * min(0., outward))
            if outer_front and state.side * heading > 0.:
                # Never keep turning outward into a close frontal wall on the outer side.
                heading = 0.
            # Apply repulsion from obstacles on the outer side of the detour so
            # the robot does not swing blindly into the opposite-side obstacle.
            outer_mask = (f >= -margin) & (f <= nose + reach) & (-state.side * r >= width)
            if outer_mask.any():
                outer_r = -state.side * r[outer_mask]
                outer_f = f[outer_mask]
                outer_lat = np.clip((width + body_length - outer_r) / body_length, 0., 1.)
                outer_push = _side_pressure((outer_lat * (span / np.maximum(outer_f, span))) ** 2)
                if outer_push >= .06:
                    cur_outward = state.side * heading
                    if cur_outward > 0.:
                        heading = state.side * max(0., cur_outward - .55 * outer_push)
            heading = foreground_heading(state, f, r, heading, lane_heading, across,
                                         obstacle_range=obstacle_range, stop_line=stop_line, lookahead=lookahead,
                                         rear=rear, width=width, margin=margin, reversing=measured[0] < 0.,
                                         view_tangent=view_tangent, outer_bounded=outer_bounded)
            if remembered_stop:
                room = 0.
    elif (obstacle_ahead or early_choices) and state.target_heading is None:
        choices = early_choices or [
            choice for choice in detour_sides(f, r, obstacle_range, body_length, view_tangent,
                                              extend_oblique=True)
            if choice[2] >= 2. * width
        ]
        if not choices:
            return proposed(0., room)
        candidates = []
        for side, edge, gap, bounded in choices:
            offset = min(width + .10, gap / 2.)
            turn = side * math.atan2(max(0., edge + offset), max(.35, obstacle_range))
            room_bonus = min(.15, max(0., gap - 2. * width) * .30) if bounded else .15
            cost = abs(turn) + .50 * abs(turn - target_yaw) - room_bonus
            candidates.append((cost, side, edge, offset, turn))
        _, state.side, edge, state.edge_offset, heading = min(candidates, key=lambda row: row[0])
        # The face normal provides a measured lane direction on an oblique
        # approach. Fit only its connected front surface at the selected edge.
        face_f, face_r = flank_returns(flank_view, rear).T if flank_view is not None else (f, r)
        face = (face_f >= obstacle_range - .10) & (face_f <= obstacle_range + .15)
        face &= (abs(face_r + state.side * edge) <= width)
        fr, ff = face_r[face], face_f[face]
        if len(fr):
            bins = np.round(fr / .025).astype(int)
            order = np.lexsort((ff, bins))
            nearest = order[np.r_[True, np.diff(bins[order]) != 0]]
            fr, ff = fr[nearest], ff[nearest]
            groups = np.cumsum(np.r_[False, np.diff(fr) > .08])
            connected = groups == groups[np.argmin(abs(fr + state.side * edge))]
            fr, ff = fr[connected], ff[connected]
        state.axis = 0.
        edge_f = obstacle_range
        if len(fr) >= 3 and np.ptp(fr) >= .10:
            lateral = fr - fr.mean()
            slope = float(lateral @ (ff - ff.mean()) / (lateral @ lateral))
            if abs(slope) <= .6 and np.max(abs(ff - ff.mean() - slope * lateral)) < .02:
                state.axis = math.atan(slope)
                edge_f = float(ff.mean() + slope * (-state.side * edge - fr.mean()))
        state.edge = edge_f, state.side * edge
        state.flank_clear_depth = None
        state.early_edge = bool(early_choices)
        state.obstacle_depth = 0.
        state.remaining = obstacle_range + rear + 2. * margin
        state.target_heading = target_yaw
        heading = max(-.57, min(.57, heading))

    if state.target_heading is not None and state.edge is None:
        floor = yaw_floor if standstill_floor is None else standstill_floor
        error = state.target_heading
        if abs(error) <= return_tolerance(floor) or floor > yaw_limit:
            state.standstill_wz = 0. if error else None
            return 0., 0.
        state.standstill_wz = math.copysign(min(yaw_limit, max(floor, 1.5 * yaw_gain * abs(error))), error)
        # Brake forward momentum before starting an in-place post-detour pivot.
        if measured[0] > .12:
            return 0., 0.
        return 0., state.standstill_wz if state.turn_clear else 0.
    return proposed(heading, room)
