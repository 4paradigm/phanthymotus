"""DACH kinematics and offline collision preflight in base_Link, SI units.

Keep geometry and distance semantics in sync with Driver limx/tron2/safety_model
and common/control/collision_guard. This is not a substitute for its live guard.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np


# LimX SDK guide 3.6.1: left arm 7 then right arm 7 (radians), no head.
ARM_LOWER = (-3.1416, -.2618, -3.6652, -2.6180, -1.7453, -.7854, -1.5708,
             -3.1416, -3.1940, -1.4835, -2.6180, -1.3963, -.7854, -1.5708)
ARM_UPPER = (2.6005, 3.1940, 1.4835, .2618, 1.3963, .7854, 1.5708,
             2.6005, .2618, 3.6652, .2618, 1.7453, .7854, 1.5708)
HEAD_RAD_LIMITS = ((math.radians(-45), math.radians(60)), (-math.pi/2, math.pi/2))
SIDES = (("L", "left"), ("R", "right"))
# Historical TRON2 handeye.json and robot_model.py at d6e31601. D405
# optical (+right, +down, +forward) -> TCP, no renderer axis flip.
TCP_DEPTH = .131
HALF_OPENING = .0425
T_TCP_FROM_COLOR = {
    "L": np.array([
        [-.01867445521602858, -.9430689408284891, -.33207263899185513, .10118416701225558],
        [-.9998163480932521, .016184066836725724, .010263823171519871, .01262025037450529],
        [-.004305207063123804, .33220332452468776, -.943197973050668, .1116974805140112],
        [0, 0, 0, 1],
    ]),
    "R": np.array([
        [-.07551291, -.9623485, -.26111908, .10042839],
        [-.99641093, .08286922, -.01726103, .00611041],
        [.03824986, .25887848, -.96515226, .1096857],
        [0, 0, 0, 1],
    ]),
}


# From tron2_dach.urdf in traversal order. All origin rotations are identity.
# (parent, link, SDK slot, translation, axis, lower stop, upper stop).
_JOINTS = (
    ("base_Link", "base_2_Link", None, (0.00056, -9e-05, -0.07285), None, None, None),
    ("base_2_Link", "base_3_Link", None, (0.0, 0.0, -0.9295), None, None, None),
    ("base_Link", "head_base_Link", None, (0.04656, 9e-05, 0.26115), None, None, None),
    ("head_base_Link", "head_yaw_Link", 15, (0.0, 0.0, 0.008),
     (0.0, 0.0, 1.0), -1.5707963267948966, 1.5707963267948966),
    ("head_yaw_Link", "head_pitch_Link", 14, (0.051, 0.03, 0.097),
     (0.0, 1.0, 0.0), -0.7853981633974483, 1.0471975511965976),
    ("base_Link", "proximal_pitch_L_Link", 0, (-0.00044, 0.09178, 0.05474),
     (0.0, 0.9961947268929313, -0.0871554135479712), -3.141592653589793, 2.600540585471551),
    ("proximal_pitch_L_Link", "proximal_roll_L_Link", 1, (-0.032, 0.0758, -0.00663),
     (1.0, 0.0, 0.0), -0.2617993877991494, 3.193952531149623),
    ("proximal_roll_L_Link", "proximal_yaw_L_Link", 2, (0.032, 0.0, -0.1374),
     (0.0, 0.0, 1.0), -3.6651914291880923, 1.4835298641951802),
    ("proximal_yaw_L_Link", "elbow_L_Link", 3, (0.004, 0.02972, -0.2126),
     (0.0, 1.0, 0.0), -2.6179938779914944, 0.5235987755982988),
    ("elbow_L_Link", "wrist_yaw_L_Link", 4, (-0.004, -0.02972, -0.0685),
     (0.0, 0.0, 1.0), -1.7453292519943295, 1.3962634015954636),
    ("wrist_yaw_L_Link", "wrist_pitch_L_Link", 5, (0.0, 0.0367, -0.1743),
     (0.0, 1.0, 0.0), -0.7853981633974483, 0.7853981633974483),
    ("wrist_pitch_L_Link", "wrist_roll_L_Link", 6, (0.0317, -0.0367, 0.0),
     (1.0, 0.0, 0.0), -1.5707963267948966, 1.5707963267948966),
    ("wrist_roll_L_Link", "grasper_L_Link", None, (-0.0317, 0.0, -0.0812), None, None, None),
    ("base_Link", "proximal_pitch_R_Link", 7, (-0.00044, -0.09178, 0.05474),
     (0.0, 0.9961947268929313, 0.0871554135479712), -3.141592653589793, 2.600540585471551),
    ("proximal_pitch_R_Link", "proximal_roll_R_Link", 8, (-0.032, -0.0758, -0.00663),
     (1.0, 0.0, 0.0), -3.193952531149623, 0.2617993877991494),
    ("proximal_roll_R_Link", "proximal_yaw_R_Link", 9, (0.032, -0.0, -0.1374),
     (0.0, 0.0, 1.0), -1.4835298641951802, 3.6651914291880923),
    ("proximal_yaw_R_Link", "elbow_R_Link", 10, (0.004, -0.02972, -0.2126),
     (0.0, 1.0, 0.0), -2.6179938779914944, 0.5235987755982988),
    ("elbow_R_Link", "wrist_yaw_R_Link", 11, (-0.004, 0.02972, -0.0685),
     (0.0, 0.0, 1.0), -1.3962634015954636, 1.7453292519943295),
    ("wrist_yaw_R_Link", "wrist_pitch_R_Link", 12, (0.0, -0.0367, -0.1743),
     (0.0, 1.0, 0.0), -0.7853981633974483, 0.7853981633974483),
    ("wrist_pitch_R_Link", "wrist_roll_R_Link", 13, (0.0317, 0.0367, 0.0),
     (1.0, 0.0, 0.0), -1.5707963267948966, 1.5707963267948966),
    ("wrist_roll_R_Link", "grasper_R_Link", None, (-0.0317, -0.0, -0.0812), None, None, None),
)


class DachFK:
    """Compile the DACH joint tree once, including fixed collision mounts."""

    def __init__(self):
        self.lower = np.array((*ARM_LOWER, *(v[0] for v in HEAD_RAD_LIMITS)))
        self.upper = np.array((*ARM_UPPER, *(v[1] for v in HEAD_RAD_LIMITS)))
        # IK candidates must fit both exact URDF stops and rounded SDK bounds.
        self.ik_lower, self.ik_upper = self.lower.copy(), self.upper.copy()
        self.frames = []
        self.origin = np.tile(np.eye(4), (16, 1, 1))
        self.skew = np.zeros((16, 3, 3))
        # URDF traversal (yaw before pitch) differs from the SDK motor order.
        for parent, child, i, xyz, axis, lower, upper in _JOINTS:
            transform = np.eye(4)
            transform[:3, 3] = xyz
            if i is not None:
                self.origin[i] = transform
                self.ik_lower[i] = max(self.lower[i], lower)
                self.ik_upper[i] = min(self.upper[i], upper)
                x, y, z = axis
                self.skew[i] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
            self.frames.append((parent, child, i, transform))
        if not np.allclose(np.sum(self.skew**2, axis=(1, 2)), 2):
            raise ValueError("Missing or invalid DACH joint axes")
        self.square = self.skew @ self.skew

        for s, arm in SIDES:
            mount = f"grasper_{s}_Link"
            tcp = np.eye(4)
            tcp[2, 3] = -TCP_DEPTH
            self.frames.append((mount, arm + "_tcp", None, tcp))
            self.frames.append((arm + "_tcp", f"d405_{s}_Link", None, T_TCP_FROM_COLOR[s]))
            for jaw in "ab":
                self.frames.append((mount, f"finger_{s}_{jaw}_tip", None, np.eye(4)))

        # Cache constant transforms only. Every result must own fresh matrices.
        self._base = {"base_Link": np.eye(4)}
        self._moving = []
        for parent, child, i, fixed in self.frames:
            if i is None and parent in self._base:
                self._base[child] = self._base[parent] @ fixed
            else:
                # Identity jaw mounts only need a copy of the parent.
                if i is None and np.array_equal(fixed, np.eye(4)):
                    fixed = None
                self._moving.append((parent, child, i, fixed))

        self.capsules, self.ignore_pairs, self.held_ignore_links = _geometry(self)

    def __call__(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (16,) or not ((q >= self.lower) & (q <= self.upper)).all():
            raise ValueError("Expected 16 finite DACH positions within vendor limits")
        angles = q[:, None, None]
        local = self.origin.copy()
        local[:, :3, :3] += np.sin(angles) * self.skew + (1 - np.cos(angles)) * self.square
        world = {name: matrix.copy() for name, matrix in self._base.items()}
        for parent, child, i, fixed in self._moving:
            transform = fixed if i is None else local[i]
            world[child] = world[parent].copy() if transform is None else world[parent] @ transform
        return world

    def world_capsules(self, q16):
        frames = self(q16)
        result = []
        for cap in self.capsules:
            t = frames[cap.link_name]
            a, b = np.array([cap.p0, cap.p1]) @ t[:3, :3].T + t[:3, 3]
            result.append((cap.link_name, a, b, cap.radius, cap.is_finger_tip))
        return result


def _geometry(fk):
    """Use child joint offsets as segment endpoints in each parent frame."""
    offsets = {child: transform[:3, 3] for _, child, _, transform in fk.frames}
    body, column, neck, head = "base_Link", "base_2_Link", "head_yaw_Link", "head_pitch_Link"
    origin = (0., 0., 0.)
    capsules = [
        CapsuleSpec(body, (0, 0, -.040), (.025, 0, .172), .103),
        CapsuleSpec(column, origin, offsets["base_3_Link"], .060),
        CapsuleSpec(neck, origin, offsets[head], .061),
        CapsuleSpec(head, (0, -.082, 0), (0, .022, 0), .096),
    ]
    ignore = [(body, column), (body, neck), (body, head), (neck, head)]
    held_ignore = {}
    for s, arm in SIDES:
        pitch, roll, upper, elbow, forearm, bend, wrist, palm, camera = (
            f"{part}_{s}_Link" for part in ("proximal_pitch", "proximal_roll",
                "proximal_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll",
                "grasper", "d405"))
        tips = [f"finger_{s}_{jaw}_tip" for jaw in "ab"]
        chain = [pitch, roll, upper, elbow, forearm, bend, wrist, palm]
        for a, b, radius in zip(chain, chain[1:], (.058, .055, .052, .051, .045, .041, .041)):
            capsules.append(CapsuleSpec(a, origin, offsets[b], radius))
            ignore.append((a, b))
        # Color imager housing: enclose the 42x42x22 mm box extending
        # behind its optical center (-Z), including the mount to the palm.
        capsules.extend([
            CapsuleSpec(palm, origin, (0, 0, -.060), .038),
            CapsuleSpec(camera, (0, 0, -.001), (0, 0, -.023), .030),
            CapsuleSpec(palm, origin, T_TCP_FROM_COLOR[s][:3, 3] - (0, 0, TCP_DEPTH), .020),
        ])
        # No measured jaw opening in q16. Enclose the entire 85 mm stroke.
        # Proximal jaw roots remain non-contactable; only pads/tips exempt.
        for tip, sign in zip(tips, (1, -1)):
            y = sign * (HALF_OPENING + .012)
            capsules.append(CapsuleSpec(palm, (0, 0, -.094), (0, y, -.094), .012))
            for z in (-.126, -.164):
                capsules.append(CapsuleSpec(tip, (0, 0, z), (0, y, z), .017, True))
        # The shoulder socket, short elbow coupling and rigid wrist assembly
        # share material. Keep upper-arm vs wrist and all opposing links live.
        ignore.extend([(body, pitch), (body, roll), (column, pitch), (column, roll),
                       (upper, forearm), (forearm, wrist), (forearm, palm), (forearm, camera)])
        ignore.extend(combinations([bend, wrist, palm, camera, *tips], 2))
        held_ignore[arm] = [palm, *tips]
    return capsules, ignore, held_ignore


def _counter(center_xy, radius_m, z_m, angle_step_rad, segments, wall_radius_m,
             wall_z_m, wall_half_extents):
    """Enclose each historical scene_builder.py (d6e31601) wedge and front panel."""
    x, y = center_xy
    inner, outer = radius_m
    bottom, top = z_m
    step = angle_step_rad
    if (type(segments) is not int or not 1 <= segments <= 256 or not 0 < step < math.pi
            or not 0 < inner < outer or not bottom < top or not wall_radius_m > 0):
        raise ValueError("Invalid counter geometry")
    # Project an entire annular sector onto its radial and tangential axes.
    lo = inner * math.cos(step / 2)
    mid = (lo + outer) / 2
    half = ((outer - lo) / 2, outer * math.sin(step / 2), (top - bottom) / 2)
    for i in range(segments):
        theta = (i + .5 - segments / 2) * step
        c, s = math.cos(theta), math.sin(theta)
        rotation = ((c, -s, 0), (s, c, 0), (0, 0, 1))
        center = (x + mid * c, y + mid * s, (bottom + top) / 2)
        yield StaticObstacle(f"marble_overhang_{i}", center, half, rotation)
        wall = (x + wall_radius_m * c, y + wall_radius_m * s, wall_z_m)
        yield StaticObstacle(f"front_wall_{i}", wall, wall_half_extents, rotation)


def load_scene_obstacles(scene_path: str | None = None) -> list[StaticObstacle]:
    path = scene_path or os.getenv("TRON2_SAFETY_SCENE") or "/config/tron2/safety_scene_real.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("frame") != "base_Link" or not data.get("static_obstacles"):
        raise ValueError("Expected static obstacles in base_Link")
    obstacles = [StaticObstacle(**item) for item in data["static_obstacles"]]
    if "counter" in data:
        obstacles.extend(_counter(**data["counter"]))
    return obstacles


MAX_SAMPLES = 8000
DYNAMIC_MARGIN_M = .005
_CONTACT_MARGIN_M = .010


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _div(n, d):
    return n / np.where(d == 0, 1.0, d)


def segment_segment_distance(a, b, c, d):
    """Euclidean distance for broadcastable (..., 3) segment endpoints."""
    a, b, c, d = (np.asarray(x, dtype=float) for x in (a, b, c, d))
    u, v, w = b - a, d - c, c - a

    def point_segment(p, direction, norm2):
        t = np.clip(_div(_dot(p, direction), norm2), 0, 1)
        r = p - t[..., None] * direction
        return _dot(r, r)

    # Boundary minima, valid also for zero lengths or parallel lines.
    uu, vv = _dot(u, u), _dot(v, v)
    best = np.minimum(np.minimum(point_segment(w, u, uu), point_segment(w + v, u, uu)),
                      np.minimum(point_segment(-w, v, vv), point_segment(u - w, v, vv)))
    # Interior stationary point. Avoid cancellation in uu*vv - uv**2.
    def cross(p, q):
        # Last axis is always XYZ. Avoid three np.cross axis-dispatch passes.
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        a, b, c = q[..., 0], q[..., 1], q[..., 2]
        return np.stack((y*c - z*b, z*a - x*c, x*b - y*a), axis=-1)

    n = cross(u, v)
    nn = _dot(n, n)
    s, t = _dot(cross(w, v), n), _dot(cross(w, u), n)
    interior = (nn > 0) & (s >= 0) & (s <= nn) & (t >= 0) & (t <= nn)
    return np.sqrt(np.where(interior, np.minimum(best, _div(_dot(w, n)**2, nn)), best))


def segment_box_distance(a, b, center, half_extents, rotation_matrix=None):
    """Exact distance to a solid AABB or OBB; rotation maps box to world."""
    a, b = np.asarray(a, float) - center, np.asarray(b, float) - center
    if rotation_matrix is not None:
        a = np.einsum("...i,...ij->...j", a, rotation_matrix)
        b = np.einsum("...i,...ij->...j", b, rotation_matrix)
    a, b, h = np.broadcast_arrays(a, b, np.asarray(half_extents, float))
    v = b - a
    # Six slab crossings partition [0,1] into at most seven pieces. On
    # each, squared distance is quadratic on the axes outside the box.
    cuts = np.concatenate((_div(-h - a, v), _div(h - a, v)), axis=-1)
    ends = np.ones_like(cuts[..., :1])
    cuts = np.concatenate((ends - 1, np.sort(np.clip(cuts, 0, 1)), ends), axis=-1)
    lo, hi = cuts[..., :-1], cuts[..., 1:]
    a, v, h = (x[..., None, :] for x in (a, v, h))
    mid = a + (0.5 * (lo + hi))[..., None] * v
    active = np.where(np.abs(mid) > h, v, 0.0)
    t = np.clip(_div(_dot(np.copysign(h, mid) - a, active), _dot(active, active)), lo, hi)
    r = np.maximum(np.abs(a + t[..., None] * v) - h, 0.0)
    return np.sqrt(np.min(_dot(r, r), axis=-1))


def _edge_normal(mid, direction, h, r):
    """Closest-point residual for a segment in a Z-aligned cylinder frame."""
    x, y, z = mid
    dx, dy, dz = direction

    def residual(t):
        u, v, w = x + t * dx, y + t * dy, z + t * dz
        rho = math.hypot(u, v)
        scale = (rho - r) / rho if rho > r else 0.0
        return u * scale, v * scale, w - min(h, max(-h, w))

    def derivative(normal):
        return dx * normal[0] + dy * normal[1] + dz * normal[2]

    # Squared distance is convex; its half derivative is the residual
    # dotted with the segment direction, including at cap/rim transitions.
    lo, hi = -1., 1.
    start, end = residual(lo), residual(hi)
    if derivative(start) >= 0:
        return start
    if derivative(end) <= 0:
        return end
    for _ in range(55):
        t = (lo + hi) * .5
        if derivative(residual(t)) < 0:
            lo = t
        else:
            hi = t
    normal = residual((lo + hi) * .5)
    # An interior closest normal is perpendicular to the edge. Restore
    # that constraint before normalizing a potentially tiny residual.
    scale = derivative(normal) / (dx * dx + dy * dy + dz * dz)
    return normal[0] - dx * scale, normal[1] - dy * scale, normal[2] - dz * scale


# Midpoints in box coordinates: one coordinate free, two fixed at ±1.
_EDGE_MIDS = np.array([np.roll((0., a, b), i) for i in range(3)
                       for a in (-1., 1.) for b in (-1., 1.)])


def _box_edge_normals(center, edges, h, r):
    """Closest residuals for all twelve segments in the cylinder frame."""
    mid = center + _EDGE_MIDS @ edges
    direction = np.repeat(edges, 4, axis=0)
    x, y, z = mid.T
    dx, dy, dz = direction.T

    def residual(t):
        u, v, w = x + t * dx, y + t * dy, z + t * dz
        scale = 1. - r / np.maximum(r, np.hypot(u, v))
        return np.stack((u * scale, v * scale, w - np.clip(w, -h, h)), axis=1)

    start, end = residual(-1.), residual(1.)
    left = _dot(start, direction) >= 0
    right = _dot(end, direction) <= 0
    interior = ~(left | right)
    normals = np.where(left[:, None], start, end)
    if interior.any():
        # Only an edge minimum outside both the disk and the axial interval
        # needs a rim solve. Otherwise the radial minimum already attains it.
        t = -_div(x * dx + y * dy, dx * dx + dy * dy)
        t = np.clip(t, -1., 1.)
        rim = interior & (np.abs(z + t * dz) > h)
        if rim.any():
            # Bisect the monotone half-derivative for all rim cases together.
            # Keep precision for nearly tangent edges before normalizing.
            lo, hi = np.full_like(t, -1.), np.ones_like(t)
            slope, intercept = dx * dx + dy * dy, x * dx + y * dy
            for _ in range(44):
                s = (lo + hi) * .5
                rho = np.hypot(x + s * dx, y + s * dy)
                w = z + s * dz
                derivative = (slope * s + intercept) * (1. - r / np.maximum(r, rho))
                derivative += dz * (w - np.clip(w, -h, h))
                move = derivative < 0
                lo, hi = np.where(move, s, lo), np.where(move, hi, s)
            t = np.where(rim, (lo + hi) * .5, t)
        n = residual(t)
        n -= (_dot(n, direction) / _dot(direction, direction))[:, None] * direction
        normals[interior] = n[interior]
    return normals


def _cylinder_distance(axis, h, r, offset, generators):
    """Distance to a centred segment (one half-vector) or OBB (three).

    If disjoint, the closest box point is on a face interior, or belongs
    to an edge (including endpoints). Thus a separating normal attaining
    the distance is a face normal or a closest cylinder-edge residual.
    Evaluate *support gaps*, not primal distances: even an inaccurate
    candidate can only underestimate clearance, never certify a collision
    as clear. For overlapping solids every support gap is nonpositive.
    """
    u = np.array([-axis[1], axis[0], 0.]) if abs(axis[2]) < .9 else np.array([0., -axis[2], axis[1]])
    u /= np.linalg.norm(u)
    frame = np.stack((u, np.cross(axis, u), axis), axis=1)
    center = offset @ frame
    edges = generators @ frame
    if len(edges) == 1:
        normals = np.array([_edge_normal(center.tolist(), edges[0].tolist(), h, r)])
    else:
        # Dual axes are face normals even for rounded rotations. A positive
        # support gap attained inside the finite face is the exact distance.
        inverse = np.linalg.inv(edges)
        faces = inverse.T / np.linalg.norm(inverse.T, axis=1)[:, None]
        for i, n in enumerate(faces):
            d = n @ center
            radial = math.hypot(n[0], n[1])
            gap = abs(d) - sum(abs(edges @ n)) - h * abs(n[2]) - r * radial
            if gap <= 0:
                continue
            n = n if d >= 0 else -n
            scale = r / radial if radial else 0.
            point = np.array([n[0] * scale, n[1] * scale, h * np.sign(n[2])]) + gap * n
            coords = (point - center) @ inverse
            if abs(coords[i - 1]) < 1. and abs(coords[i - 2]) < 1.:
                return float(gap)
        normals = np.vstack((faces, _box_edge_normals(center, edges, h, r)))
    lengths = np.sqrt(_dot(normals, normals))
    gaps = np.abs(normals @ center) - np.abs(normals @ edges.T).sum(axis=1)
    gaps -= h * np.abs(normals[:, 2]) + r * np.hypot(normals[:, 0], normals[:, 1])
    distance = float(np.max(_div(gaps, lengths)))
    if not math.isfinite(distance):
        raise ValueError("invalid cylinder distance")
    return max(0., distance)


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty name")


def _number(x, *, zero=False):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError("expected a number")
    if not math.isfinite(x) or x < 0 or (x == 0 and not zero):
        raise ValueError("invalid dimension or limit")


def _array(x, shape):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite array of shape {shape}")
    return a.astype(float, copy=False)


def _rotation(r):
    if (not np.isfinite(r).all() or np.max(np.abs(r.swapaxes(-1, -2) @ r - np.eye(3))) > 1e-6
            or np.any(np.linalg.det(r) < 0)):
        raise ValueError("non-rigid rotation")


@dataclass(frozen=True)
class CapsuleSpec:
    link_name: str
    p0: tuple
    p1: tuple
    radius: float
    is_finger_tip: bool = False

    def __post_init__(self):
        _name(self.link_name)
        _number(self.radius)
        if not isinstance(self.is_finger_tip, bool):
            raise ValueError("invalid finger tip flag")
        for field in ("p0", "p1"):
            object.__setattr__(self, field, tuple(_array(getattr(self, field), (3,))))


@dataclass(frozen=True)
class StaticObstacle:
    name: str
    center: tuple
    half_extents: tuple
    rotation_matrix: tuple | None = None
    margin_m: float = 0.015

    def __post_init__(self):
        _name(self.name)
        _number(self.margin_m, zero=True)
        object.__setattr__(self, "center", tuple(_array(self.center, (3,))))
        h = _array(self.half_extents, (3,))
        if np.any(h <= 0):
            raise ValueError("invalid half extents")
        object.__setattr__(self, "half_extents", tuple(h))
        if self.rotation_matrix is not None:
            r = _array(self.rotation_matrix, (3, 3))
            _rotation(r)
            object.__setattr__(self, "rotation_matrix", tuple(map(tuple, r)))


@dataclass(frozen=True)
class ContactableObject:
    """Three box half-extents, or (radius, full height) enclosed by an AABB."""
    name: str
    center: tuple
    half_extents_or_radius_height: tuple
    approach_speed_scale: float = 0.35
    max_gripper_force: int = 40

    def __post_init__(self):
        _name(self.name)
        object.__setattr__(self, "center", tuple(_array(self.center, (3,))))
        dims = tuple(self.half_extents_or_radius_height)
        if len(dims) not in (2, 3) or self.approach_speed_scale > 1:
            raise ValueError("invalid shape or approach scale")
        if type(self.max_gripper_force) is not int or self.max_gripper_force <= 0:
            raise ValueError("max_gripper_force must be a positive integer")
        for x in (*dims, self.approach_speed_scale):
            _number(x)
        object.__setattr__(self, "half_extents_or_radius_height", dims)


def _unit_axis(value):
    axis = _array(value, (3,))
    if any(isinstance(x, (bool, np.bool_)) for x in value) or abs(np.linalg.norm(axis) - 1.0) > 1e-8:
        raise ValueError("held axis must be a unit vector")
    return axis


@dataclass(frozen=True)
class HeldObjectSpec:
    """TCP-centred offset and axial half-length; cylinder ends are flat."""
    arm: str
    offset_in_tcp: tuple
    half_length: float
    radius: float
    axis_in_tcp: tuple | None = None
    shape: str = "capsule"

    def __post_init__(self):
        _name(self.arm)
        if type(self.shape) is not str or self.shape not in ("capsule", "cylinder"):
            raise ValueError("held shape must be capsule or cylinder")
        _number(self.half_length, zero=True)
        _number(self.radius)
        object.__setattr__(self, "offset_in_tcp", tuple(_array(self.offset_in_tcp, (3,))))
        if self.axis_in_tcp is not None:
            object.__setattr__(self, "axis_in_tcp", tuple(_unit_axis(self.axis_in_tcp)))

    def half_axis(self, default_axis):
        """TCP-frame displacement from capsule centre to a segment endpoint."""
        axis = default_axis if self.axis_in_tcp is None else self.axis_in_tcp
        return np.asarray(axis) * self.half_length


@dataclass(frozen=True)
class SafetyCheckResult:
    safe: bool
    kind: str
    min_clearance_m: float = math.inf
    closest_pair: tuple[str, str] = ("", "")
    violating_step: int | None = None
    in_contactable_approach: bool = False
    recommended_speed_scale: float = 1.0
    max_gripper_force: int | None = None
    reason: str = ""

    def to_dict(self):
        data = asdict(self)
        if not math.isfinite(self.min_clearance_m):
            data["min_clearance_m"] = None
        return data


@dataclass
class _BufferRetreat:
    """Initial unloaded static-margin violations only. A cleared pair cannot return."""
    active: dict | None = None

    def apply(self, i, j, gap, margins, n):
        previous = self.active
        self.active = {}  # Also retire pairs culled by the broad phase.
        # Tiny and zero margins can leave an unsafe physical gap even when
        # the ordinary check passes. Apply the floor only to those rows.
        for k in np.flatnonzero((j < n) & (gap <= .0001 + 1e-12)):
            margin = margins[j[k]]
            raw = gap[k] + margin
            if raw <= .0001 + 1e-12:
                gap[k] = min(gap[k], raw - .0001)
                continue
            if gap[k] > 1e-10 or margin <= 0:
                continue
            pair = i[k], j[k]
            if previous is not None and pair not in previous:
                continue
            start, peak = (raw, raw) if previous is None else previous[pair]
            if raw + 1e-12 >= max(start - .0001, peak - .0005):
                self.active[pair] = start, max(peak, raw)
                gap[k] = raw


@dataclass
class _LiftOff:
    """Conditional trajectory admission. Never shared with another check."""
    held: HeldObjectSpec
    supports: tuple = ()
    top: float = 0.
    previous: float = 0.
    bottom: float = 0.
    start: float = 0.
    sign: float = 0.
    origin: np.ndarray | None = None
    axis0: np.ndarray | None = None
    horizontal: bool = False

    def observe(self, center, axis):
        self.bottom = (center[2] - self.held.half_length * abs(axis[2])
                       - self.held.radius * math.hypot(*axis[:2]))
        if not self.supports:
            self.origin = center
            self.axis0 = axis.copy()
            self.horizontal = abs(axis[2]) <= math.sin(math.radians(3))
            self.sign = math.copysign(1., axis[2])
            self.start = self.bottom
        elif (not self._aligned(axis)
              or np.linalg.norm(center[:2] - self.origin[:2]) > .006
              or self.bottom < max(self.start, self.previous) - .001
              or self.bottom - self.top <= 1e-10):
            return False
        self.previous = self.bottom
        return True

    def _aligned(self, axis):
        if self.horizontal:
            return (abs(axis[2]) <= math.sin(math.radians(3))
                    and abs(float(axis @ self.axis0)) >= math.cos(math.radians(3)))
        return self.sign * axis[2] >= math.cos(math.radians(3))

    def identify(self, axis, scene, rows, boxes, gap, static_count):
        """Anchor the lower cap or level cylinder centre on a top. Adjacent
        coplanar panels must overlap the cap or projected barrel footprint."""
        if not self._aligned(axis):
            return
        _, names, centers, half, rotations, outer, margins = scene
        delta = self.held.half_length * axis
        center = self.origin if self.horizontal else self.origin - self.sign * delta
        candidates = []
        anchor = None
        for k in rows:
            j = boxes[k]
            if j >= static_count or gap[k] > 1e-10 or gap[k] + margins[j] <= 1e-10:
                continue
            # Structural wings can be geometrically identical to tabletops.
            if any(tag in names[j].lower() for tag in ("wing", "wall", "skirt", "ceiling")):
                continue
            R, h = rotations[j], half[j]
            top = centers[j, 2] + outer[j, 2]
            if (abs(R[2, 2] - 1.) >= 1e-6 or min(h[:2]) < min(h[2], self.held.radius)
                    or not 1e-10 < self.bottom - top <= margins[j] + 1e-10):
                continue
            # Invert the projection of the top face, not the box AABB.
            offset = center[:2] - centers[j, :2] - R[:2, 2] * h[2]
            xy = np.linalg.solve(R[:2, :2], offset)
            if self.horizontal:
                # The closest point to a seam may be interior to the axis segment.
                d = np.linalg.solve(R[:2, :2], delta[:2])
                overlaps = segment_box_distance(xy - d, xy + d, 0., h[:2]) < self.held.radius
            else:
                nearest = R[:2, :2] @ np.clip(xy, -h[:2], h[:2])
                overlaps = np.linalg.norm(offset - nearest) < self.held.radius * abs(axis[2])
            if overlaps:
                candidates.append((k, top))
                if np.all(np.abs(xy) <= h[:2] + 1e-12):
                    anchor = top
        if anchor is not None:
            rows = [k for k, top in candidates if abs(top - anchor) <= 1e-10]
            self.supports = tuple(boxes[rows])
            self.top = max(centers[j, 2] + outer[j, 2] for j in self.supports)
            gap[rows] += margins[boxes[rows]]


def _spec(cls, value):
    return cls(**value) if isinstance(value, dict) else value


@lru_cache(maxsize=32)
def _scene_arrays(static, objects):
    """Cache immutable box arrays, never the per-trajectory exemptions."""
    boxes = list(static)
    static_names = {o.name for o in boxes}
    for o in objects:
        if not isinstance(o, ContactableObject) or o.name in static_names:
            raise ValueError("invalid contactable object or static name conflict")
        h = o.half_extents_or_radius_height
        if len(h) == 2:
            h = (h[0], h[0], h[1] / 2)
        boxes.append(StaticObstacle(o.name, o.center, h, margin_m=0.0))
    rotations = np.array([np.eye(3) if o.rotation_matrix is None else o.rotation_matrix
                          for o in boxes], float).reshape(-1, 3, 3)
    half = np.array([o.half_extents for o in boxes], float).reshape(-1, 3)
    outer = np.einsum("nij,nj->ni", np.abs(rotations), half)
    return (objects, tuple(o.name for o in boxes),
            np.array([o.center for o in boxes], float), half, rotations, outer,
            np.array([o.margin_m for o in boxes], float))


class LocalCollisionModel:
    """Pure queries: live scene changes and contact permissions are never shared."""

    def __init__(self, static_obstacles=(), fk=None):
        self.fk = fk if fk is not None else DachFK()
        self.capsules = tuple(self.fk.capsules)
        self.static_obstacles = tuple(_spec(StaticObstacle, o) for o in static_obstacles)
        self.tcp_links = dict(left="left_tcp", right="right_tcp")
        self.held_ignore_links = self.fk.held_ignore_links
        self.held_axis_in_tcp = np.array([1., 0., 0.])
        self._names = tuple(c.link_name for c in self.capsules)
        self._parked_rows = {
            arm: [i for i, name in enumerate(self._names) if opposite in name]
            for arm, opposite in (("left", "_R_"), ("right", "_L_"))
        }
        self._local = np.array([(c.p0, c.p1) for c in self.capsules])
        self._radius = np.array([c.radius for c in self.capsules], float)
        self._tips = np.array([c.is_finger_tip for c in self.capsules])
        self.ignore_pairs = frozenset(frozenset((a, b)) for a, b in self.fk.ignore_pairs)
        pairs = [(i, j) for i, a in enumerate(self._names) for j, b in enumerate(self._names[:i])
                 if a != b and {a, b} not in self.ignore_pairs]
        self._pairs = np.array(pairs, dtype=int).reshape(-1, 2).T

    def world_capsules(self, q16):
        return self.fk.world_capsules(q16)

    def _scene(self, contactable, dynamic_obstacles):
        # Only the calibrated static surfaces can grant lift-off or buffer retreat.
        dynamic = []
        for obj in dynamic_obstacles:
            box = _spec(StaticObstacle, obj)
            if box.margin_m != DYNAMIC_MARGIN_M:
                box = replace(box, margin_m=DYNAMIC_MARGIN_M)
            dynamic.append(box)
        objects = tuple(_spec(ContactableObject, o) for o in contactable)
        return _scene_arrays(self.static_obstacles + tuple(dynamic), objects)

    def release_blocker(self, center, radius, height, gap, dynamic_obstacles=()):
        """Check the upright cylinder swept from the last held pose to its settled pose."""
        _, labels, centers, half, rotations, outer, margins = self._scene((), dynamic_obstacles)
        axis = np.array([0., 0., 1.])
        mid = np.asarray(center) + .5 * gap * axis
        h = .5 * (height + gap)
        for j, label in enumerate(labels):
            # A static supporting surface can touch the bottom, never penetrate it.
            if j < len(self.static_obstacles) and centers[j, 2] + outer[j, 2] <= mid[2] - h + 1e-6:
                continue
            delta = centers[j] - mid
            if np.any(abs(delta) > outer[j] + [radius, radius, h] + margins[j]):
                continue
            edges = rotations[j].T * half[j, :, None]
            if _cylinder_distance(axis, h, radius, delta, edges) <= margins[j]:
                return label
        return None


    def check_pose(self, q16, *, holding=None, contactable=(), dynamic_obstacles=(),
                   active_arm: str | None = None):
        scene = self._scene(contactable, dynamic_obstacles)
        held = _spec(HeldObjectSpec, holding) if holding is not None else None
        return self._check_pose(q16, held, scene, active_arm)

    def _check_pose(self, q, held, scene, active_arm, lift=None, final=False, retreat=None):
        if active_arm not in (None, "left", "right"):
            raise ValueError("invalid active arm")
        q = _array(q, (16,))
        names, radius, local = self._names, self._radius, self._local
        cylinder = False
        links = names
        left, right = self._pairs
        if held is not None:
            if not isinstance(held, HeldObjectSpec) or held.arm not in self.tcp_links:
                raise ValueError("unknown held object")
            links += (self.tcp_links[held.arm],)
            names += ("held_object",)
            radius = np.append(radius, held.radius)
            cylinder = held.shape == "cylinder"
            if not cylinder:
                delta = held.half_axis(self.held_axis_in_tcp)
                ends = [held.offset_in_tcp - delta, held.offset_in_tcp + delta]
                local = np.concatenate((local, [ends]))
            adjacent = self.held_ignore_links.get(held.arm, ())
            other = np.array([i for i, link in enumerate(self._names) if link not in adjacent], int)
            left = np.concatenate((left, np.full_like(other, len(self._names))))
            right = np.concatenate((right, other))

        frames = self.fk(q)
        transforms = _array([frames[name] for name in links], (len(links), 4, 4))
        rotation = transforms[:, :3, :3]
        _rotation(rotation)
        if np.any(np.abs(transforms[:, 3] - (0, 0, 0, 1)) > 1e-8):
            raise ValueError("invalid FK transform")
        world = np.empty((len(links), 2, 3))
        count = len(local)
        np.matmul(local, rotation[:count].swapaxes(1, 2), out=world[:count])
        world[:count] += transforms[:count, None, :3, 3]
        a, b = world[:, 0], world[:, 1]
        if cylinder:
            axis = rotation[-1] @ (held.axis_in_tcp or self.held_axis_in_tcp)
            axis /= np.linalg.norm(axis)
            center = rotation[-1] @ held.offset_in_tcp + transforms[-1, :3, 3]
            a[-1], b[-1] = center - axis * held.half_length, center + axis * held.half_length
            if lift is not None and not lift.observe(center, axis):
                pair = ("held_object", self.static_obstacles[lift.supports[0]].name)
                return SafetyCheckResult(False, "held_object_collision", 0., pair,
                                         reason="lift-off must remain upright, vertical and rising")
        best, pair, kind = math.inf, ("", ""), "safe"
        if left.size:
            gap = segment_segment_distance(a[left], b[left], a[right], b[right])
            gap -= radius[left] + radius[right]
            if not np.isfinite(gap).all():
                raise ValueError("invalid link distance")
            if cylinder:
                # The enclosing capsule gives a lower bound, not a verdict.
                # Only compare it with fully resolved (robot-only) pairs.
                cutoff = np.min(gap[:self._pairs.shape[1]], initial=math.inf)
                for k in np.flatnonzero((left == len(self._names)) & (gap <= cutoff + 1e-10)):
                    j = right[k]
                    offset = (a[j] + b[j]) * .5 - center
                    edge = (b[j] - a[j]) * .5
                    gap[k] = _cylinder_distance(axis, held.half_length, held.radius,
                                                offset, edge[None]) - radius[j]
            k = np.argmin(gap)
            best, i, j = float(gap[k]), left[k], right[k]
            pair = (names[i], names[j])
            kind = "held_object_collision" if i == len(self._names) else "self_collision"

        speed, force = 1.0, None
        objects, labels, centers, half, rotations, outer, margins = scene
        if labels:
            # World AABBs lower-bound distance. Cull only when a box cannot
            # improve the exact minimum or affect fingertip slowdown.
            span = np.abs(a - b) * 0.5
            mid = (a + b) * .5
            # Axiswise 2-D arrays avoid materializing a links × boxes × 3 tensor.
            def lower_axis(k):
                return np.abs(mid[:, k, None] - centers[:, k]) - span[:, k, None] - outer[:, k]

            lower = np.maximum(np.maximum(lower_axis(0), lower_axis(1)), lower_axis(2))
            lower -= radius[:, None] + margins
            n = len(labels) - len(objects)
            if objects:
                lower[:, n:] -= _CONTACT_MARGIN_M
            cutoff = max(best, 0.05 if objects else 0.0)
            if retreat is not None:
                cutoff = max(cutoff, .0001)
            candidates = lower <= cutoff + 1e-10
            # Columns are static, dynamic, then contactable. Never skip the held-object row.
            if active_arm is not None and n > len(self.static_obstacles):
                candidates[self._parked_rows[active_arm], len(self.static_obstacles):n] = False
            if held is not None and not cylinder:
                candidates[-1, n:] = False
            i, j = np.nonzero(candidates)
            if retreat is not None and (not len(i) or held is not None):
                retreat.active = {}
            if len(i):
                gap = segment_box_distance(a[i], b[i], centers[j], half[j], rotations[j])
                gap -= radius[i] + margins[j]
                if not np.isfinite(gap).all():
                    raise ValueError("invalid obstacle distance")
                if retreat is not None and held is None:
                    retreat.apply(i, j, gap, margins, len(self.static_obstacles))
                    if retreat.active:
                        speed = .35
                for k in np.flatnonzero(j >= n):
                    if i[k] < len(self._names) and self._tips[i[k]]:
                        if gap[k] <= 0.05:
                            obj = objects[j[k] - n]
                            speed = min(speed, float(obj.approach_speed_scale))
                            force = min(force or math.inf, obj.max_gripper_force)
                        gap[k] = math.inf
                    else:
                        gap[k] -= _CONTACT_MARGIN_M
                if cylinder:
                    cutoff = np.min(gap[i < len(self._names)], initial=best)
                    # R.T is only approximately inverse for rounded OBBs.
                    # ||R.T R-I|| <= 3e-6 by _rotation, so an actual distance
                    # d maps to at most (1+3e-6)d + 3e-6*||half|| in box space.
                    rows = np.flatnonzero(i == len(self._names))
                    for k in rows:
                        box = j[k]
                        margin = margins[box] if box < n else _CONTACT_MARGIN_M
                        slack = 3e-6 * (max(cutoff, 0.) + held.radius + margin + sum(half[box]))
                        if gap[k] > cutoff + slack + 1e-10:
                            continue
                        if lift is not None and not final and box in lift.supports:
                            margin = 0.
                        edges = rotations[box].T * half[box, :, None]
                        gap[k] = _cylinder_distance(axis, held.half_length, held.radius,
                                                    centers[box] - center, edges) - margin
                    if lift is not None and not lift.supports and cutoff > 1e-10:
                        lift.identify(axis, scene, rows, j, gap, len(self.static_obstacles))
                k = np.argmin(gap)
                if gap[k] < best:
                    best, pair = float(gap[k]), (names[i[k]], labels[j[k]])
                    kind = ("held_object_collision" if i[k] == len(self._names)
                            else "external_collision")
        safe = best > 1e-10
        return SafetyCheckResult(safe, "safe" if safe else kind, best, pair,
                                 in_contactable_approach=force is not None,
                                 recommended_speed_scale=speed, max_gripper_force=force,
                                 reason="" if safe else f"{kind}: {pair[0]} vs {pair[1]} ({best:.6g} m)")

    def check_trajectory(self, waypoints, *, max_step_rad=.05, holding=None, contactable=(),
                         dynamic_obstacles=(), active_arm: str | None = None):
        """Sample by L1 joint travel. violating_step is a zero-based sample index."""
        _number(max_step_rad)
        step = min(max_step_rad, 0.05)
        path = np.asarray(waypoints)
        if path.ndim != 2 or not path.size or path.shape[1] != 16:
            raise ValueError("expected a nonempty matrix of waypoints")
        if len(path) > MAX_SAMPLES:
            raise ValueError("trajectory sampling budget exceeded")
        # Include one initial sample, then at least one per edge (even repeats).
        # Check the exact counts before integer conversion or any FK evaluation.
        with np.errstate(over="ignore", invalid="ignore"):
            path = _array(path, path.shape)
            travel = np.abs(np.diff(path, axis=0, prepend=path[:1])).sum(axis=1)
            counts = np.maximum(1, np.ceil(travel / step))
            budget = counts.sum()
        if not math.isfinite(budget) or budget > MAX_SAMPLES:
            raise ValueError("trajectory sampling budget exceeded")
        if active_arm in ("left", "right") and len(path) > 1:
            parked = slice(7, 14) if active_arm == "left" else slice(0, 7)
            if np.any(path[:, parked] != path[0, parked]):
                active_arm = None  # A moving arm cannot claim the parked-arm exemption.
        best = None
        count, speed, force = 0, 1.0, None
        scene = self._scene(contactable, dynamic_obstacles)
        held = _spec(HeldObjectSpec, holding) if holding is not None else None
        lift = None
        if len(path) > 1 and isinstance(held, HeldObjectSpec) and held.shape == "cylinder":
            lift = _LiftOff(held)
        retreat = None
        if len(path) > 1 and held is None and self.static_obstacles:
            retreat = _BufferRetreat()
        start = path[0]
        for end, steps in zip(path, counts.astype(int).tolist()):
            for k in range(1, steps + 1):
                q = end if k == steps else start + (end - start) * (k / steps)
                if retreat is not None and count + 1 < budget:
                    result = self._check_pose(q, held, scene, active_arm, retreat=retreat)
                    if not retreat.active:
                        retreat = None
                elif lift is None:
                    result = self._check_pose(q, held, scene, active_arm)
                else:
                    result = self._check_pose(q, held, scene, active_arm, lift, count + 1 == budget)
                    if not lift.supports:
                        lift = None  # No new support exemptions after sample zero.
                speed = min(speed, result.recommended_speed_scale)
                if not result.safe:
                    return replace(result, violating_step=count, recommended_speed_scale=speed)
                count += 1
                if best is None or result.min_clearance_m < best.min_clearance_m:
                    best = result
                if result.in_contactable_approach:
                    force = min(force or math.inf, result.max_gripper_force)
            start = end
        return replace(best, in_contactable_approach=force is not None,
                       recommended_speed_scale=speed, max_gripper_force=force)


def upright_rot(yaw):
    """TCP +X vertical, -Z approaching along yaw in the base XY plane."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[0., -s, -c], [0., c, -s], [1., 0., 0.]])


def top_down_rot(yaw):
    """TCP -Z down, +X parallel to the horizontal object."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _rotation_error(delta):
    # World-frame rotation vector. The antisymmetric part vanishes at pi.
    v = np.array([delta[2, 1]-delta[1, 2], delta[0, 2]-delta[2, 0], delta[1, 0]-delta[0, 1]])
    sine = .5 * np.linalg.norm(v)
    cosine = .5 * (delta.trace() - 1.)
    if sine > 1e-7:
        return v * (.5 * math.atan2(sine, cosine) / sine)
    if cosine > 0:
        return .5 * v
    axis = np.linalg.eigh(delta + delta.T)[1][:, -1]
    return axis * (-math.pi if axis @ v < 0. else math.pi)


def solve_ik_arm(fk, arm, center, rot_target, q_seed, q_base, *,
                 offset=(0., 0., -.041), iters=80, wrist_limit=1.45):
    """Solve a tool-relative point and TCP orientation; collision checks remain separate."""
    if arm not in ("left", "right"):
        raise ValueError("Expected left or right arm")
    start = 0 if arm == "left" else 7
    sl = slice(start, start + 7)
    base = np.array(q_base, dtype=float, copy=True)
    q = np.asarray(q_seed, dtype=float)
    center, offset, target = (np.asarray(x, dtype=float) for x in (center, offset, rot_target))
    if (base.shape != (16,) or q.shape != (7,) or center.shape != (3,) or offset.shape != (3,)
            or target.shape != (3, 3) or not np.isfinite(wrist_limit) or wrist_limit <= 0
            or not ((base >= fk.lower) & (base <= fk.upper)).all()
            or not all(np.isfinite(x).all() for x in (q, center, offset, target))
            or np.linalg.norm(target.T @ target - np.eye(3)) > 1e-5 or np.linalg.det(target) < 0.):
        return None
    wrist_limit = min(wrist_limit, 1.45)
    lo, hi = fk.ik_lower[sl] + .04, fk.ik_upper[sl] - .04
    q = np.clip(q, lo, hi)
    links = {i: child for _, child, i, _ in fk.frames if i is not None}
    names = [links[i] for i in range(start, start + 7)]
    local = fk.skew[sl][:, (2, 0, 1), (1, 2, 0)]  # Extract the three axis components.
    damping = .0001 * np.eye(6)
    for _ in range(iters):
        base[sl] = q
        world = fk(base)
        tcp = world[arm + "_tcp"]
        rot = tcp[:3, :3]
        point = tcp[:3, 3] + rot @ offset
        dp = center - point
        if (np.linalg.norm(dp) < .00002 and np.linalg.norm(rot - target) < .0001
                and abs(q[5]) + abs(q[6]) <= wrist_limit):
            return q
        # A revolute joint leaves its own axis invariant in the child frame.
        frames = np.array([world[name] for name in names])
        axes = np.einsum("ijk,ik->ij", frames[:, :3, :3], local)
        jac = np.vstack((np.cross(axes, point - frames[:, :3, 3]).T, .25 * axes.T))
        error = np.concatenate((dp, .25 * _rotation_error(target @ rot.T)))
        # Project a wrist-unloading step into the redundant DOF. Correct any
        # residual Cartesian drift on the next iteration, never waive the limit.
        bias = np.zeros(7)
        excess = abs(q[5]) + abs(q[6]) - wrist_limit
        if excess > 0.:
            bias[5:] = -min(.6, .08 + 3*excess) * np.sign(q[5:])
        step = bias + jac.T @ np.linalg.solve(jac @ jac.T + damping, error - jac @ bias)
        # A saturated joint cannot contribute more outward travel. Re-solve
        # for the other columns to avoid stalling at a single wrist stop.
        blocked = ((q == lo) & (step < 0)) | ((q == hi) & (step > 0))
        if blocked.any():
            jac[:, blocked] = 0.
            bias[blocked] = 0.
            step = bias + jac.T @ np.linalg.solve(jac @ jac.T + damping, error - jac @ bias)
        trial = np.clip(q + step * min(1., .25 / max(abs(step).max(), 1e-12)), lo, hi)
        if abs(trial - q).max() < 1e-9:
            break
        q = trial
    return None
