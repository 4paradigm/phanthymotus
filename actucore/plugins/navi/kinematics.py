"""Shared planar motion limits and speed profiles in forward/right coordinates."""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass

Twist = tuple[float, float, float]
Point = tuple[float, float]


@dataclass(frozen=True)
class MotionCapabilities:
    limits: tuple = ((0., .35), (0., 0.), (-.6, .6))
    floors: tuple = (0., 0., 0., 0.)
    acceleration: Twist = (.5, .5, 1.)
    braking: Twist = (.45, .45, .8)
    previous: Twist = (0., 0., 0.)
    measured: Twist | None = None
    command_step: tuple | None = None
    control_dt: float = .1

    @property
    def can_lateral(self):
        return any(abs(v) >= self.floors[1] and v != 0. for v in self.limits[1])

    @property
    def initial_direction(self):
        twist = self.measured
        if twist is None or math.hypot(*twist[:2]) < 1e-6:
            twist = self.previous
        speed = math.hypot(*twist[:2])
        return (twist[0]/speed, -twist[1]/speed) if speed else (0., 0.)


@dataclass(frozen=True)
class ReferenceSample:
    position: Point
    arc_length: float
    tangent: Point
    heading: float
    curvature: float
    reference_twist: Twist


def _translation_axes(angle, heading):
    values = (math.cos(angle-heading), -math.sin(angle-heading))
    return tuple(value if abs(value) > 1e-9 else 0. for value in values)


def _heading_for_direction(angle, previous, motion):
    candidates = [angle, angle+math.pi]
    if motion.can_lateral:
        candidates = [previous, *candidates, angle+math.pi/2., angle-math.pi/2.]
    legal = []
    for heading in candidates:
        turn = math.remainder(heading-previous, math.tau)
        if abs(turn) > 1e-9:
            lo, hi = motion.limits[2]
            signed_limit = -lo if turn > 0. else hi
            if signed_limit <= 0. or signed_limit < min(motion.floors[2:]):
                continue
        axes = _translation_axes(angle, heading)
        if all(not ratio or (hi if ratio > 0. else -lo) >= max(floor, 1e-9)
               for ratio, (lo, hi), floor in zip(axes, motion.limits, motion.floors)):
            legal.append((abs(turn), previous+turn))
    return min(legal)[1] if legal else previous


def build_reference(points, motion, *, stop_at_end=False, initial_heading=0.):
    """Profile polyline vertices using directional axis limits and two speed passes.

    The profile's translational speed describes a feasible physical ramp. Its
    twist represents the executable request, including a driver's startup floor.
    """
    vertices = []
    for point in points:
        point = tuple(point)
        if not vertices or math.dist(vertices[-1], point) > 1e-8:
            vertices.append(point)
    if len(vertices) < 2:
        return ()

    edges = list(zip(vertices, vertices[1:]))
    lengths = [math.dist(start, end) for start, end in edges]
    angles = [math.atan2(end[1]-start[1], end[0]-start[0]) for start, end in edges]
    arc = 0.
    heading = initial_heading
    starting_angle = initial_heading
    if motion.limits[0][1] <= 0. and motion.limits[0][0] < 0.:
        starting_angle += math.pi
    descriptors, speeds, rates = [], [], []
    for i, point in enumerate(vertices):
        incoming = angles[max(0, i-1)] if i or motion.can_lateral else starting_angle
        outgoing = angles[min(i, len(angles)-1)]
        turn = math.remainder(outgoing - incoming, math.tau)
        angle = incoming + turn/2.
        curvature = 2.*turn / (lengths[max(0, i-1)] + lengths[min(i, len(lengths)-1)])
        prior_heading = heading
        heading = _heading_for_direction(angle, prior_heading, motion)
        body_curvature = (math.remainder(heading-prior_heading, math.tau)/lengths[max(0, i-1)]
                          if motion.can_lateral else curvature)
        axes = (*_translation_axes(angle, heading), -body_curvature)
        available = [((hi if ratio > 0. else -lo)/abs(ratio))
                     for ratio, (lo, hi) in zip(axes, motion.limits) if ratio]
        rates.append(tuple(min(value/abs(ratio) for value, ratio in zip(rate, axes) if ratio)
                           for rate in (motion.acceleration, motion.braking)))
        speeds.append(max(0., min(available)))
        descriptors.append((point, arc, (math.cos(angle), math.sin(angle)), heading, curvature, axes))
        if i < len(lengths):
            arc += lengths[i]

    source = motion.measured if motion.measured is not None else motion.previous
    speeds[0] = min(speeds[0], math.hypot(*source[:2]) + rates[0][0]*motion.control_dt)
    for i, length in enumerate(lengths):
        acceleration = min(rates[i][0], rates[i+1][0])
        speeds[i+1] = min(speeds[i+1], math.sqrt(speeds[i]**2 + 2.*acceleration*length))
    if stop_at_end:
        speeds[-1] = 0.
    for i in reversed(range(len(lengths))):
        braking = min(rates[i][1], rates[i+1][1])
        speeds[i] = min(speeds[i], math.sqrt(speeds[i+1]**2 + 2.*braking*lengths[i]))

    result = []
    for (point, arc, tangent, heading, curvature, axes), speed in zip(descriptors, speeds):
        floors = motion.floors[0], motion.floors[1], motion.floors[3]
        primary_axis = 0 if abs(axes[0]) >= abs(axes[1]) else 1
        twist = []
        for index, (ratio, floor, (lo, hi)) in enumerate(zip(axes, floors, motion.limits)):
            value = ratio*speed
            if 0. < abs(value) < floor:
                engage = index == primary_axis or abs(value) >= .5*floor
                minimum = math.copysign(floor, value)
                value = minimum if engage and lo <= minimum <= hi else 0.
            twist.append(value)
        result.append(ReferenceSample(point, arc, tangent, heading, curvature, tuple(twist)))
    return tuple(result)


def reference_speed(reference, arc_length, motion):
    """Reachable speed at an interior station, bounded independently from both ends."""
    index = bisect_left(reference, arc_length, key=lambda sample: sample.arc_length)
    if index == 0 or index == len(reference):
        sample = reference[0] if index == 0 else reference[-1]
        return math.hypot(*sample.reference_twist[:2])
    first, last = reference[index-1:index+1]
    length = last.arc_length - first.arc_length
    distance = arc_length - first.arc_length
    tangent = tuple((b-a)/length for a,b in zip(first.position,last.position))
    heading = first.heading
    direction = math.atan2(tangent[1], tangent[0])
    heading = _heading_for_direction(direction, heading, motion)
    ratios = _translation_axes(direction, heading)
    components = [(i, ratio) for i,ratio in enumerate(ratios) if abs(ratio) > 1e-9]
    cap = min((motion.limits[i][1] if ratio > 0. else -motion.limits[i][0])/abs(ratio)
              for i,ratio in components)
    accelerate = min(motion.acceleration[i]/abs(ratio) for i,ratio in components)
    brake = min(motion.braking[i]/abs(ratio) for i,ratio in components)
    start = math.hypot(*first.reference_twist[:2])
    end = math.hypot(*last.reference_twist[:2])
    return min(cap, math.sqrt(start*start + 2.*accelerate*distance),
               math.sqrt(end*end + 2.*brake*(length-distance)))



def adaptive_lookahead(reference, speed, available=None):
    if not reference:
        return 0.
    room = reference[-1].arc_length if available is None else min(available,reference[-1].arc_length)
    straight = .45 + .65*abs(speed)
    curvature = max((abs(p.curvature) for p in reference if p.arc_length <= straight), default=0.)
    # Keep lookahead stable across sub-cell variations in the estimated bend.
    distance = .05*round(straight/(1.+.35*curvature)/.05)
    return max(0., min(room, 1.1, max(.16, distance)))
