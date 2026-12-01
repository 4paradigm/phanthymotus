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
    edge_offset: float = 0.
    side_limited: bool = False
    near_front: tuple[float, float] | None = None
    front_blocked: bool = False
    opening_yaw: float = 0.
    body_projection: bool = False
    last_target_yaw: float | None = None
    opening: tuple[float, float, float] | None = None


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
    if state.target_heading is not None:
        state.target_heading = math.remainder(state.target_heading - turn, math.tau)
        state.axis = math.remainder(state.axis - turn, math.tau)
        if state.edge is not None:
            state.edge = advance(state.edge)


def retain_front_stop(obstacles, state, half_width, rear, stop_line):
    """Keep a close frontal return through a depth dropout during a detour."""
    f, r = obstacles.T
    front = (f >= -rear) & (abs(r) <= half_width)
    closest = float(np.min(f[front], initial=math.inf))
    if closest <= stop_line:
        face = front & (f <= closest + .08)
        state.near_front = closest, -float(np.median(r[face]))
    elif state.near_front is not None:
        distance, left = state.near_front
        same_surface = front & (abs(r + left) <= .08) & (abs(f - distance) <= .15)
        if distance < -rear or abs(left) > half_width or same_surface.any():
            state.near_front = None
    return state.near_front is not None


def return_tolerance(yaw_floor):
    return max(.08, .24 * yaw_floor)


def detour_sides(f, r, obstacle_range, body_length, view_tangent=None):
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
    choices = []
    for side, edge, lateral in ((1, edges[0], -r), (-1, edges[1], r)):
        boundary = float(np.min(lateral[band & (lateral > edge + separation)], initial=math.inf))
        # Visible span admits a local turn, but is not a measured side boundary.
        choices.append((side, edge, min(boundary, visible) - edge,
                        math.isfinite(boundary) and boundary <= visible))
    return choices


def target_through_opening(gate, center, gap, yaw, distance, heading):
    c, s = math.cos(yaw), math.sin(yaw)
    along, across = c * gate + s * center, c * center - s * gate
    ray = heading - yaw
    target_along = distance * math.cos(ray)
    return (0. < along < target_along
            and abs(along * math.tan(ray) - across) < gap / 2.)


def command(obstacles, target_yaw, target_room, state, *, front, rear, half_width, margin,
            speed, yaw_limit, braking, hold, forward_floor, yaw_floor, yaw_gain, measured,
            dt, cell=0., standstill_floor=None, forward_stop=0., target_observed=True,
            view_tangent=None, front_clearance=None, turn_obstacles=None):
    """Blend target attraction and bounded repulsion with forward braking."""
    nose = front + margin + cell
    stop_line = max(nose, forward_stop)
    width = half_width + margin + cell
    reach = min(max(1.15, speed * hold + .4), target_room)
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

    corridor = (near_left + near_right < 2. * (width + body_length)
                and wall_span(left, -r, near_left) >= body_length / 2.
                and wall_span(right, r, near_right) >= body_length / 2.)

    travel = max(0., measured[0]) * dt
    yaw_step = measured[2] * dt
    c, s = math.cos(yaw_step), math.sin(yaw_step)

    def advance(point):
        forward, lateral = point
        left = lateral - measured[1] * dt
        return c * (forward - travel) + s * left, c * left - s * (forward - travel)


    # A door can put a jamb inside the current straight footprint. First
    # check for opposing edges at the same depth with enough room between them.
    left_f = float(np.min(f[left & (-r <= near_left + .07)], initial=math.inf))
    right_f = float(np.min(f[right & (r <= near_right + .07)], initial=math.inf))
    paired = max(left_f, right_f) < math.inf and abs(left_f - right_f) <= .20
    gap = near_left + near_right
    opening = paired and width < gap < 2. * width + .55 and state.target_heading is None and not corridor
    if state.opening is not None:
        gate, lateral, gap_estimate = state.opening
        estimate = (*advance((gate, lateral)), gap_estimate)
        state.opening = estimate if estimate[0] >= -rear - .16 else None
        state.opening_yaw -= yaw_step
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
    lateral_weight = np.clip((width + body_length - abs(steer_r)) / body_length, 0., 1.)
    pressure = (lateral_weight * (span / np.maximum(steer_f, span))) ** 2
    difference = (float(np.max(pressure[steer_r >= 0.], initial=0.))
                  - float(np.max(pressure[steer_r < 0.], initial=0.)))
    if abs(difference) < .06:
        difference = 0.
    heading = target_yaw + .55 * difference
    if corridor and not obstacle_ahead:
        center = (near_left - near_right) / 2.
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

    def proposed(angle, room):
        cap = braking_speed(min(room, target_room), braking, hold)
        forward = min(speed * max(.0, math.cos(angle)), cap)
        if abs(angle) > 1.05 or forward < forward_floor:
            forward = 0.
        correction = angle - .33 * measured[2]
        if state.edge is not None and correction * angle <= 0.:
            return forward, 0.
        yaw = min(yaw_limit, abs(yaw_gain * correction))
        floor = yaw_floor if forward or standstill_floor is None else standstill_floor
        threshold = max(.045, .24 * floor)
        if abs(correction) < threshold:
            yaw = 0.
        elif yaw < floor:
            yaw = floor if floor <= yaw_limit else 0.
        return forward, math.copysign(yaw, correction)

    if opening and obstacle_ahead:
        vx, _ = proposed(0., gate - stop_line)
        return vx, 0.
    if opening:
        # Align while there is room to approach, then keep the jamb reference
        # until the rear passes. The target cannot pull yaw away mid-passage.
        fit = abs(center) + passage_width(half_width) <= gap / 2. * math.cos(state.opening_yaw)
        speed = min(speed, .25)
        if fit and gate <= .32:
            vx, _ = proposed(0., math.inf)
            return vx, 0.
        return proposed(heading, math.inf if fit else gate - .16)
    points = obstacles if turn_obstacles is None else turn_obstacles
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

    remembered_stop = state.near_front is not None
    room = min(obstacle_range, front_clearance) - stop_line
    # Use measured side surfaces for slowing and keep normal yaw throughout.
    lateral = abs(r) - width
    close_side = ((f >= -rear) & (f <= stop_line + max(speed, measured[0]) * hold)
                  & (lateral >= 0.))
    side_room = float(np.min((lateral + .15 * np.maximum(f - front, 0.))[close_side], initial=math.inf))
    side_speed = speed * min(1., side_room / (.04 if corridor else .10))
    state.side_limited = side_speed < speed
    speed = side_speed

    def turning_clear():
        centre = (rear - front) / 2.
        radius = math.hypot((front + rear) / 2., half_width) + margin + cell
        if not len(points) or np.any((tf + centre) ** 2 + tr ** 2 <= radius ** 2):
            return False
        # An extrapolated box edge guides the detour; the last measured
        # close return can still veto a turn through a depth dropout.
        return (state.near_front is None
                or math.hypot(state.near_front[0] + centre, state.near_front[1]) > radius)

    if state.edge is not None:
        ef, el = state.edge
        c, s = math.cos(state.axis), math.sin(state.axis)
        along, across = c * ef + s * el, -s * ef + c * el
        sample_along, sample_across = c * f - s * r, -s * f - c * r
        flank = ((abs(sample_across - across) <= .08) & (sample_along >= along - .10)
                 & (sample_along <= along + max(body_length, state.obstacle_depth) + .20))
        state.obstacle_depth = max(state.obstacle_depth,
                                   float(np.max(sample_along[flank] - along, initial=0.)))
        tail = rear * max(0., c) + half_width * abs(s)
        state.remaining = max(0., along + state.obstacle_depth + tail + 2. * margin)
        if state.remaining == 0. and side_room >= .06:
            state.edge = None
            state.side = 0
        else:
            if obstacle_ahead and along > stop_line and obstacle_range <= stop_line + max(speed, measured[0]) * hold:
                # Recheck against the current foreground rather than the saved edge.
                gaps = detour_sides(f, r, obstacle_range, body_length, view_tangent)
                closed = any(side == state.side and bounded and gap < 2. * width
                             for side, _, gap, bounded in gaps)
                if closed:
                    room = 0.
                    alternative = next(((side, edge, gap) for side, edge, gap, _ in gaps
                                        if side == -state.side and gap >= 2. * width), None)
                    if alternative is not None and math.hypot(*measured[:2]) <= .04:
                        state.side, edge, gap = alternative
                        along, across = obstacle_range, state.side * edge
                        state.edge = along, across
                        state.axis = 0.
                        state.edge_offset = min(width + .10, gap / 2.)
                        state.obstacle_depth = 0.
            offset = max(0., state.side * across + state.edge_offset)
            heading = state.axis + state.side * min(.74, math.atan2(offset, max(.25, along - stop_line)))
            if along >= 0. and state.side * heading < 0.:
                heading = 0.
            # A raw close return can be absent from the surface slice. Use
            # the same veto in steering so braking doesn't strand the detour.
            if room <= 0. or remembered_stop:
                heading = state.side * max(state.side * heading, math.atan2(width, stop_line))
                room = 0.
    elif (obstacle_ahead or early_choices) and state.target_heading is None:
        choices = early_choices or [
            choice for choice in detour_sides(f, r, obstacle_range, body_length, view_tangent)
            if choice[2] >= 2. * width
        ]
        if not choices:
            return proposed(0., room)
        measured_gaps = [gap for _, _, gap, bounded in choices if bounded]
        best_measured = max(measured_gaps, default=0.)
        candidates = []
        for side, edge, gap, bounded in choices:
            if bounded and gap < best_measured - .10:
                continue
            offset = min(width + .10, gap / 2.)
            turn = side * math.atan2(max(0., edge + offset), max(.35, obstacle_range))
            candidates.append((abs(turn) + .35 * abs(turn - target_yaw), side, edge, offset, turn))
        _, state.side, edge, state.edge_offset, heading = min(candidates, key=lambda row: row[0])
        state.axis = 0.
        state.edge = obstacle_range, state.side * edge
        state.obstacle_depth = 0.
        state.remaining = obstacle_range + rear + 2. * margin
        state.target_heading = target_yaw
        heading = max(-.57, min(.57, heading))

    if state.target_heading is not None and state.edge is None:
        floor = yaw_floor if standstill_floor is None else standstill_floor
        error = state.target_heading
        if abs(error) <= return_tolerance(floor) or floor > yaw_limit or not turning_clear():
            return 0., 0.
        return 0., math.copysign(min(yaw_limit, max(floor, yaw_gain * abs(error))), error)
    if room <= 0. and not turning_clear():
        return 0., 0.
    return proposed(heading, room)
