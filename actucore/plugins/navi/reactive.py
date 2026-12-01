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
    front_blocked: bool = False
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

    def push(gap):
        return max(0., min(1., (width + .35 - gap) / .35))

    travel = max(0., measured[0]) * dt
    yaw_step = measured[2] * dt
    c, s = math.cos(yaw_step), math.sin(yaw_step)

    def advance(point):
        forward, lateral = point
        return c * (forward - travel) + s * lateral, c * lateral - s * (forward - travel)

    if state.edge is not None:
        state.axis = math.remainder(state.axis - yaw_step, math.tau)
        state.edge = advance(state.edge)
        along = math.cos(state.axis) * state.edge[0] + math.sin(state.axis) * state.edge[1]
        state.remaining = max(0., along + rear + .45)
        if state.remaining == 0.:
            state.edge = None
            state.side = 0
    # A door can put a jamb inside the current straight footprint. First
    # check for opposing edges at the same depth with enough room between them.
    left_f = float(np.min(f[left & (-r <= near_left + .07)], initial=math.inf))
    right_f = float(np.min(f[right & (r <= near_right + .07)], initial=math.inf))
    paired = max(left_f, right_f) < math.inf and abs(left_f - right_f) < .32
    gap = near_left + near_right
    opening = paired and width < gap < 2. * width + .55 and not state.side
    if state.opening is not None:
        gate, lateral, gap_estimate = state.opening
        estimate = (*advance((gate, lateral)), gap_estimate)
        state.opening = estimate if estimate[0] >= -rear - .16 else None
    if opening and (state.opening is None or state.opening[0] > nose + .24):
        center = (near_left - near_right) / 2.
        gate = (left_f + right_f) / 2.
        state.opening = (gate, center, gap)
    opening = state.opening is not None
    difference = push(near_right) - push(near_left)
    if abs(difference) < .06:
        difference = 0.
    heading = target_yaw + .55 * difference
    if opening:
        gate, center, gap = state.opening
        heading = max(-.24, min(.24, math.atan2(center, max(.55, gate + .16))))
        state.remaining = max(0., gate + rear + .16)
        obstacle_ahead = gap < 2. * width
    elif state.edge is None:
        state.remaining = 0.

    def proposed(angle, room):
        cap = braking_speed(min(room, target_room), braking, hold)
        forward = min(speed * max(.0, math.cos(angle)), cap)
        if abs(angle) > 1.05 or forward < forward_floor:
            forward = 0.
        correction = angle - .33 * measured[2]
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
    if state.edge is not None:
        ef, el = state.edge
        along = math.cos(state.axis) * ef + math.sin(state.axis) * el
        across = -math.sin(state.axis) * ef + math.cos(state.axis) * el
        offset = max(0., state.side * across + width + .16)
        heading = state.axis + state.side * min(.57, math.atan2(offset, max(.45, along - .20)))
    elif obstacle_ahead:
        row = (f >= obstacle_range - .10) & (f <= obstacle_range + .32)
        left_edge = float(np.min(r[row], initial=0.))
        right_edge = float(np.max(r[row], initial=0.))
        left_angle = math.atan2(-left_edge + width + .16, max(.35, obstacle_range))
        right_angle = -math.atan2(right_edge + width + .16, max(.35, obstacle_range))
        if abs(left_angle - target_yaw * .20) < abs(right_angle - target_yaw * .20):
            state.side, edge, heading = 1, left_edge, left_angle
        else:
            state.side, edge, heading = -1, right_edge, right_angle
        state.axis = 0.
        state.edge = (obstacle_range, -edge)
        state.remaining = obstacle_range + rear + .45
        heading = max(-.57, min(.57, heading))
    room = obstacle_range - stop_line if obstacle_ahead else math.inf
    return proposed(heading, room)
