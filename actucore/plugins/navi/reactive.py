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
    obstacle_depth: float = 0.
    edge_offset: float = 0.
    side_blocked: bool = False
    side_limited: bool = False
    target_heading: float | None = None
    target_hue: str = ""
    target_room: float = 0.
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
    if state.target_heading is None:
        return
    vx, vy, wz = measured
    turn = wz * dt
    state.target_heading = math.remainder(state.target_heading - turn, math.tau)
    state.target_room = max(0., state.target_room - max(0., vx) * dt)
    state.axis = math.remainder(state.axis - turn, math.tau)
    if state.edge is None:
        return
    # The depth columns use the nose as origin; yaw rotates about the body centre.
    f, left = state.edge
    f += rear / 2. - vx * dt
    left -= vy * dt
    c, s = math.cos(turn), math.sin(turn)
    state.edge = c * f + s * left - rear / 2., c * left - s * f


def return_tolerance(yaw_floor):
    return max(.08, .24 * yaw_floor)


def detour_sides(f, r, obstacle_range, body_length, seed=0.):
    """Find the front obstacle's edges and the space beside each edge."""
    layer = (f >= obstacle_range - .10) & (f <= obstacle_range + .32)
    cols = np.sort(r[layer])
    if len(cols) == 0:
        return []
    central = np.argmin(abs(cols - seed))
    separation = .08
    breaks = np.flatnonzero(np.diff(cols) > separation) + 1
    first = int(np.max(breaks[breaks <= central], initial=0))
    end = int(np.min(breaks[breaks > central], initial=len(cols)))
    edges = -float(cols[first]), float(cols[end - 1])
    band = abs(f - obstacle_range) <= body_length
    return [(side, edge, float(np.min(lateral[band & (lateral > edge + separation)],
                                     initial=math.inf)) - edge)
            for side, edge, lateral in ((1, edges[0], -r), (-1, edges[1], r))]


def command(obstacles, target_yaw, target_room, state, *, front, rear, half_width, margin,
            speed, yaw_limit, braking, hold, forward_floor, yaw_floor, yaw_gain, measured,
            dt, cell=0., standstill_floor=None, forward_stop=0.):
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
    state.side_limited = False

    def push(gap):
        # As in PR404, prefer clearance on the scale of the body length.
        return max(0., min(1., (width + body_length - gap) / body_length)) ** 2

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
    if opening:
        center = (near_left - near_right) / 2.
        gate = (left_f + right_f) / 2.
        measured_gap = math.hypot(gap, left_f - right_f)
        previous = state.opening
        fits = measured_gap >= 2. * passage_width(half_width)
        if previous is None or (previous[0] > nose + .24
                and abs(gate - previous[0]) <= .20 and abs(center - previous[1]) <= .10
                and (fits or previous[2] < 2. * passage_width(half_width))):
            state.opening = gate, center, measured_gap
            state.opening_yaw = math.atan2(right_f - left_f, gap)
    opening = state.opening is not None
    difference = push(near_right) - push(near_left)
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
        if state.target_heading is not None and correction * angle <= 0.:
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
    lateral_gap = abs(r) - half_width
    near_side = ((f >= -rear) & (f <= stop_line + max(speed, measured[0]) * hold)
                 & (lateral_gap >= margin))
    side_room = float(np.min((lateral_gap - margin + .15 * np.maximum(f - front, 0.))[near_side],
                             initial=math.inf))
    # A measured corridor already centres the chassis between its walls.
    slow_side_room = .04 if corridor else .10
    side_speed = speed * max(0., min(1., side_room / slow_side_room))
    state.side_limited = side_speed < speed
    speed = side_speed

    turning_back = state.target_heading is not None and state.edge is None
    if state.edge is not None:
        ef, el = state.edge
        c, s = math.cos(state.axis), math.sin(state.axis)
        along, across = c * ef + s * el, -s * ef + c * el
        point_along, point_across = c * f - s * r, -s * f - c * r
        flank = ((abs(point_across - across) <= .08)
                 & (point_along >= along - .10)
                 & (point_along <= along + state.obstacle_depth + .20))
        state.obstacle_depth = max(state.obstacle_depth,
                                   float(np.max(point_along[flank] - along, initial=0.)))
        rear_projection = rear * max(0., c) + half_width * abs(s)
        # Reserve the margin at both the observed edge and the tail.
        state.remaining = max(0., along + state.obstacle_depth + rear_projection + 2. * margin)
        if state.remaining == 0. and side_room >= .06:
            state.edge = None
            state.side = 0
            state.side_blocked = False
            turning_back = True
        else:
            on_side = state.side * (point_across - across)
            blocked = ((point_along >= along - body_length) & (point_along <= along + state.obstacle_depth)
                       & (f >= -rear) & (f <= stop_line + max(speed, measured[0]) * hold)
                       & (on_side >= width) & (on_side < 2. * width))
            if blocked.any():
                # Only consider changing sides once stopped, and while still
                # far enough in front of the original obstacle to realign.
                was_blocked = state.side_blocked
                state.side_blocked = True
                if not was_blocked or abs(measured[0]) > .04 or along <= stop_line + margin:
                    return 0., 0.
                choices = detour_sides(point_along, -point_across, along, body_length,
                                       seed=-across + state.side * .04)
                opposite = next(((other, edge, gap) for other, edge, gap in choices
                                 if other == -state.side and gap >= 2. * width), None)
                if opposite is None:
                    return 0., 0.
                state.side, edge, gap = opposite
                across = state.side * edge
                state.edge = c * along - s * across, s * along + c * across
                state.edge_offset = min(width + .10, gap / 2.)
            state.side_blocked = False
            offset = state.side * across + state.edge_offset
            turn = math.atan2(max(0., offset), max(.25, along - stop_line))
            heading = state.axis + state.side * min(.74, turn)
    elif obstacle_ahead and not turning_back:
        candidates = []
        for side, edge, gap in detour_sides(f, r, obstacle_range, body_length):
            if gap >= 2. * width:
                offset = min(edge + width + .10, edge + gap / 2.)
                turn = side * math.atan2(offset, max(.35, obstacle_range))
                candidates.append((side, edge, gap, turn))
        if not candidates:
            vx, _ = proposed(0., obstacle_range - stop_line)
            return vx, 0.
        best_gap = max(gap for _, _, gap, _ in candidates)
        comparable = [choice for choice in candidates if choice[2] >= best_gap - .10]
        side, edge, gap, heading = min(comparable, key=lambda choice: (
            abs(choice[3]) + .35 * abs(choice[3] - target_yaw)))
        state.side = side
        state.axis = 0.
        state.edge = obstacle_range, side * edge
        state.obstacle_depth = .45
        state.edge_offset = min(width + .10, gap / 2.)
        state.remaining = obstacle_range + rear + state.obstacle_depth
        state.target_heading = target_yaw
        heading = max(-.74, min(.74, heading))

    if turning_back:
        error = state.target_heading
        floor = yaw_floor if standstill_floor is None else standstill_floor
        if abs(error) <= return_tolerance(floor) or floor > yaw_limit:
            return 0., 0.
        yaw = min(yaw_limit, max(floor, yaw_gain * abs(error)))
        return 0., math.copysign(yaw, error)
    room = obstacle_range - stop_line if obstacle_ahead else math.inf
    return proposed(heading, room)
