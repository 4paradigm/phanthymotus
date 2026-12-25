"""Offline single-arm planning. Each emitted MoveJ chord has a matching dense sweep."""
import math
import time

import numpy as np

from .tron2_kinematics import (DYNAMIC_MARGIN_M, LocalCollisionModel, StaticObstacle,
                               _cylinder_distance, solve_ik_arm, top_down_rot, upright_rot)


def _xyz(item):
    p = np.asarray(item["center_m"])
    if p.shape != (3,) or p.dtype.kind not in "iuf" or not np.isfinite(p).all():
        raise ValueError("Invalid object center")
    return p.astype(float)


def _dims(obj):
    horizontal = obj.get("orientation", "upright") == "horizontal"
    r = obj["radius_m"]
    length = obj["length_m"] if horizontal else obj["height_m"]
    yaw = obj["yaw_rad"] if horizontal else 0.
    if (obj.get("orientation", "upright") not in ("upright", "horizontal")
            or not all(type(x) in (int, float) and math.isfinite(x) for x in (r, length, yaw))
            or min(r, length) <= 0):
        raise ValueError("Invalid object geometry")
    return horizontal, r, length, yaw


def _horizontal_release_blocker(model, dest, r, length, place_yaw, gap, boxes):
    """Check the full drop, not just the last held pose and the settled cylinder."""
    _, labels, centers, half, rotations, outer, margins = model._scene((), boxes)
    rotation = top_down_rot(place_yaw)
    rise = np.array([0., 0., gap/2])
    mid = np.asarray(dest) + rise
    bounds = abs(rotation) @ [length/2, r, r + gap/2]
    for j, label in enumerate(labels):
        if j < len(model.static_obstacles) and centers[j, 2] + outer[j, 2] <= dest[2] - r + 1e-6:
            continue
        delta = centers[j] - mid
        if np.any(abs(delta) > outer[j] + bounds + margins[j] + 1e-10):
            continue
        # Sweep the box in the opposite direction. Its local bounding box is
        # exact for yaw-only rotations and conservative for tilted obstacles.
        swept = half[j] + abs(np.linalg.solve(rotations[j], rise))
        edges = rotations[j].T * swept[:, None]
        if _cylinder_distance(rotation[:, 0], length/2, r, delta, edges) <= margins[j] + 1e-10:
            return label
    return None


def _obstacle(obj, index):
    horizontal, r, length, yaw = _dims(obj)
    half = [length/2, r, r] if horizontal else [r, r, length/2]
    return StaticObstacle(str(obj.get("id", f"obstacle_{index}")), _xyz(obj).tolist(), half,
                          rotation_matrix=top_down_rot(yaw).tolist(), margin_m=DYNAMIC_MARGIN_M)


def _pitched_horizontal_rot(yaw_rad, beta_rad, invert_roll=False):
    """Pair a horizontal grasp frame with the directed cylinder axis in that frame."""
    if beta_rad == math.pi/2 and not invert_roll:
        return top_down_rot(yaw_rad), np.array([1., 0., 0.])
    d = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.])
    z = -math.cos(beta_rad)*d + [0., 0., math.sin(beta_rad)]
    y = np.array([-d[1], d[0], 0.])
    if invert_roll:
        y = -y
    rot = np.column_stack((np.cross(y, z), y, z))
    axis = rot.T @ d
    return rot, axis / np.linalg.norm(axis)


def _orientations(horizontal, yaw, place_horizontal, place_yaw, allow_flip):
    # None leaves upright approach yaw free. Each pair shares a rigid tool axis.
    if horizontal and place_horizontal:
        for degrees, invert in ((90, False), (55, True), (50, True), (60, True),
                                (45, True), (55, False), (45, False)):
            beta = math.radians(degrees)
            grasp, axis = _pitched_horizontal_rot(yaw, beta, invert)
            drop, _ = _pitched_horizontal_rot(place_yaw, beta, invert)
            yield grasp, drop, axis.tolist()
    else:
        axis = [1., 0., 0.]
        grasp = top_down_rot(yaw) if horizontal else None
        drop = top_down_rot(place_yaw) if place_horizontal else None
        yield grasp, drop, axis
        if horizontal and allow_flip:
            yield top_down_rot(yaw + math.pi), None, axis


def _bounds(horizontal, yaw, r, length):
    if not horizontal:
        return [r, length]
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return [c*length/2+s*r, s*length/2+c*r, r]


class _Stop(Exception):
    pass


class _Search:
    def __init__(self, model, home, arm, overlays, obstacles, rng, deadline):
        self.model, self.home, self.arm = model, home, arm
        self.overlays, self.obstacles = overlays, obstacles
        self.rng, self.deadline = rng, deadline
        self.sl = slice(0, 7) if arm == "left" else slice(7, 14)
        s = self.sign = 1 if arm == "left" else -1
        self.fold = np.array([.50, .65*s, 0., -2.05, 0., -.25, 0.])
        self.high = np.array([-1.28, .56*s, -.54*s, -1.14, .79*s, .61, -1.12*s])
        self.pair, self.gap, self.cache = [], math.inf, {}

    def time_left(self):
        if time.monotonic() >= self.deadline:
            raise _Stop("no_collision_free_path")

    def full(self, q):
        row = self.home.copy()
        row[self.sl] = q
        return row

    def ik(self, p, rot, seed, iters=50):
        self.time_left()
        return solve_ik_arm(self.model.fk, self.arm, p, rot, seed, self.home, iters=iters)

    def check(self, phase, rows):
        self.time_left()
        result = self.model.check_trajectory(rows, **self.overlays[phase], dynamic_obstacles=self.obstacles,
                                             active_arm=self.arm)
        if not result.safe and result.min_clearance_m < self.gap:
            self.pair = list(result.closest_pair or ())
            self.gap = result.min_clearance_m
        return result

    def edge(self, a, b, phase):
        if a is None or b is None or max(abs(a[5:]).sum(), abs(b[5:]).sum()) > 1.45:
            return False
        key = (phase, a.tobytes(), b.tobytes())
        if key not in self.cache:
            self.cache[key] = self.check(phase, [self.full(a), self.full(b)])
        return self.cache[key].safe

    def escape(self, q, phase, entering):
        # Probe the space above the actual endpoint, not a configured shelf.
        offset = self.overlays["carry"]["holding"]["offset_in_tcp"]
        frame = self.model.fk(self.full(q))[self.arm + "_tcp"]
        rot = frame[:3, :3]
        p = frame[:3, 3] + rot @ offset
        above = self.ik(p + [0, 0, .14], rot, q, 18)
        if self.edge(q, above, phase):
            return [q]
        # First try the shortest pull leaving a clear vertical corridor.
        fallback = [q]
        for d in (.12, .18, .24):
            for angle in (0., math.radians(20), math.radians(-20)):
                xy = [-d*math.cos(angle), d*math.sin(angle)]
                for dz in (.015, 0.):
                    end = p + [*xy, dz]
                    out = self.ik(end, rot, q, 24)
                    if not (self.edge(out, q, phase) if entering else self.edge(q, out, phase)):
                        continue
                    fallback = [q, out]
                    probe = self.ik(end + [0, 0, .14], rot, out, 18)
                    if self.edge(out, probe, phase):
                        return fallback
                    break
        return fallback

    def endpoint(self, center, phase, fixed_rot):
        picking = phase == "pick"
        if fixed_rot is not None:
            rotations = [fixed_rot]
        else:
            angles = [0., *(sign*a for a in (.15, .30, .45, .65, .85, 1.05) for sign in (-1, 1))]
            radial = math.atan2(center[1] - .16758*self.sign, center[0])
            rotations = [upright_rot(y) for y in sorted(angles, key=lambda y: abs(y-radial))]
        reachable = False
        for seed in (self.home[self.sl], self.fold, self.high):
            for rot in rotations:
                q = self.ik(center, rot, seed)
                if q is None:
                    continue
                reachable = True
                away = self.ik(center + .085*rot[:, 2], rot, q)
                if not (self.edge(away, q, phase) if picking else self.edge(q, away, phase)):
                    continue
                heights = (.045, .026) if fixed_rot is not None else (.045,)
                if not picking:
                    heights += (.010,)
                for dz in heights:
                    lift = self.ik(center + [0, 0, dz], rot, q)
                    if picking and self.edge(q, lift, "carry"):
                        return away, q, lift
                    if not picking and self.edge(lift, q, "carry"):
                        return lift, q, away
        raise _Stop("blocked_by" if reachable and self.pair else "unreachable_for_arm")

    def rrt(self, start, goal, phase):
        fk, rng = self.model.fk, self.rng
        lo, hi = fk.ik_lower[self.sl]+.04, fk.ik_upper[self.sl]-.04
        frames = [fk(self.full(q))[self.arm + "_tcp"] for q in (start, goal)]
        points = np.array([f[:3, 3] - .041*f[:3, 2] for f in frames])
        lower = points.min(axis=0) - [.16, .14, .03]
        upper = points.max(axis=0) + [.06, .14, .15]
        trees = [([start], [-1]), ([goal], [-1])]

        def extend(side, target, connect=False):
            nodes, parents = trees[side]
            parent = int(np.argmin(np.linalg.norm(np.asarray(nodes)-target, axis=1)))
            while True:
                q = nodes[parent]
                distance = np.linalg.norm(target-q)
                new = target if distance <= .46 else q + .46*(target-q)/distance
                if not (self.edge(new, q, phase) if side else self.edge(q, new, phase)):
                    return None
                parents.append(parent)
                parent = len(nodes)
                nodes.append(new)
                if not connect or new is target:
                    return parent

        def branch(side, i):
            nodes, parents = trees[side]
            path = []
            while i != -1:
                path.append(nodes[i])
                i = parents[i]
            return path

        for iteration in range(800):
            self.time_left()
            side = iteration % 2
            if rng.random() < .65:
                p = rng.uniform(lower, upper)
                rot = upright_rot(rng.uniform(-1.15, .4)*self.sign)
                target = self.ik(p, rot, trees[side][0][0], 20)
                if target is None:
                    continue
            else:
                target = rng.uniform(lo, hi)
                if abs(target[5:]).sum() > 1.45:
                    continue
            i = extend(side, target)
            if i is None:
                continue
            j = extend(1-side, trees[side][0][i], True)
            if j is not None:
                a, b = (j, i) if side else (i, j)
                return branch(0, a)[::-1] + branch(1, b)[1:]
        raise _Stop("no_collision_free_path")

    def transfer(self, a, b, phase):
        def bridge(start, goal):
            if self.edge(start, goal, phase):
                return [start, goal]
            if self.edge(start, self.fold, phase) and self.edge(self.fold, goal, phase):
                return [start, self.fold, goal]
            return None

        path = bridge(a, b)
        if path is not None:
            return path
        left = self.escape(a, phase, False) if phase != "pick" else [a]
        right = self.escape(b, phase, True) if phase != "place" else [b]
        mid = bridge(left[-1], right[-1]) or self.rrt(left[-1], right[-1], phase)
        path = left[:-1] + mid + right[-2::-1]
        for _ in range(60):
            if len(path) <= 2:
                break
            i, j = sorted(self.rng.integers(len(path), size=2))
            if j > i+1 and self.edge(path[i], path[j], phase):
                del path[i+1:j]
        short = [path[0]]
        while len(path) > 1:
            j = next(j for j in range(len(path)-1, 0, -1) if self.edge(path[0], path[j], phase))
            short.append(path[j])
            path = path[j:]
        return short

    def build(self, pick, place, pick_rot, place_rot):
        pre, grasp, lift = self.endpoint(pick, "pick", pick_rot)
        hover, drop, retreat = self.endpoint(place, "place", place_rot)
        home = self.home[self.sl]
        steps = []
        clearance = math.inf

        def emit(action, phase, path):
            nonlocal clearance
            for start, end in zip(path, path[1:]):
                # Split at joint-space interpolants, not unverified Cartesian shortcuts.
                count = max(1, math.ceil(max(abs(start-end))/.075))
                rows = np.linspace(self.full(start), self.full(end), count+1)
                for i in range(0, count, 63):
                    segment = rows[i:i+64]
                    a, b = segment[0, self.sl], segment[-1, self.sl]
                    if not self.edge(a, b, phase):
                        raise _Stop("no_collision_free_path")
                    dense = self.check(phase, segment)
                    if not dense.safe:
                        raise _Stop("no_collision_free_path")
                    sparse = self.cache[phase, a.tobytes(), b.tobytes()]
                    clearance = min(clearance, dense.min_clearance_m, sparse.min_clearance_m)
                    points = segment.tolist()
                    steps.append(dict(action=action, q_waypoints=points, via_waypoints=[points[-1]]))

        emit("approach", "pick", self.transfer(home, pre, "pick"))
        emit("grasp", "pick", [pre, grasp])
        emit("carry", "carry", [grasp, lift])
        emit("carry", "carry", self.transfer(lift, hover, "carry"))
        emit("carry", "carry", [hover, drop])
        emit("retreat", "place", [drop, retreat])
        emit("retreat", "place", self.transfer(retreat, home, "place"))
        self.time_left()
        return steps, float(clearance) if math.isfinite(clearance) else None


def plan_pick_and_place(model: LocalCollisionModel, q_start, *, pick: dict, place: dict, obstacles=(),
                        arm: str = "auto", seed: int = 42, timeout_s: float = 4.0) -> dict:
    """Plan a cylinder transfer without changing the scene."""
    start = time.monotonic()
    home = np.asarray(q_start)
    if (home.shape != (16,) or home.dtype.kind not in "iuf" or not np.isfinite(home).all()
            or np.any(home < model.fk.lower) or np.any(home > model.fk.upper)
            or any(abs(home[i:i+2]).sum() > 1.45 for i in (5, 12))):
        raise ValueError("Invalid Home joints")
    if arm not in ("auto", "left", "right") or not 0 < timeout_s < math.inf:
        raise ValueError("Invalid arm or timeout")
    source, dest = _xyz(pick), _xyz(place)
    horizontal, r, length, yaw = _dims(pick)
    gap = place.get("release_clearance_m", .030)
    place_horizontal = place.get("orientation") == "horizontal"
    place_yaw = place.get("yaw_rad", pick.get("yaw_rad", 0.)) if place_horizontal else 0.
    if (type(gap) not in (float, int) or not 0 < gap <= .10 or not .010 < r <= .038
            or place.get("orientation", "upright") not in ("upright", "horizontal")
            or type(place_yaw) not in (float, int) or not math.isfinite(place_yaw)):
        raise ValueError("Unsupported gripper or release geometry")
    boxes = tuple(_obstacle(o, i) for i, o in enumerate(obstacles))
    name = str(pick.get("id", "payload"))
    if not name.strip():
        raise ValueError("Missing payload name")
    blocker = (_horizontal_release_blocker(model, dest, r, length, place_yaw, gap, boxes)
               if place_horizontal else model.release_blocker(dest, r, length, gap, boxes))
    if blocker is not None:
        return dict(ok=False, reason="blocked_by", blocked_by=[name, blocker], arm_errors={},
                    planning_ms=round((time.monotonic()-start)*1000, 1))
    contact = dict(name=name, center=source.tolist(),
                   half_extents_or_radius_height=_bounds(horizontal, yaw, r, length),
                   approach_speed_scale=.35, max_gripper_force=40)
    placed = dict(contact, center=dest.tolist(),
                  half_extents_or_radius_height=_bounds(place_horizontal, place_yaw, r, length))
    arms = ["left", "right"] if source[1]+dest[1] >= 0 else ["right", "left"]
    errors, pair = {}, []
    rng = np.random.default_rng(seed)
    for side in arms if arm == "auto" else [arm]:
        deadline = start + timeout_s*(.80 if arm == "auto" and not errors else 1.)
        for pick_rot, place_rot, axis in _orientations(horizontal, yaw, place_horizontal, place_yaw,
                                                       pick.get("allow_flip") is True):
            held = dict(arm=side, shape="cylinder", offset_in_tcp=[0., 0., -.041],
                        axis_in_tcp=axis, half_length=length/2, radius=r)
            overlays = {"pick": dict(contactable=[contact]), "place": dict(contactable=[placed]),
                        "carry": dict(holding=held)}
            # Different axes invalidate the motion cache, never the deadline.
            planner = _Search(model, home.astype(float), side, overlays, boxes, rng, deadline)
            try:
                steps, clearance = planner.build(source + [0, 0, .00035], dest + [0, 0, gap], pick_rot, place_rot)
            except _Stop as exc:
                if errors.get(side) != "blocked_by":
                    errors[side] = str(exc)
                pair = pair or planner.pair
                if time.monotonic() >= deadline:
                    break
                continue
            return dict(ok=True, arm=side, pick=pick, place=place, contactable_pick=contact,
                        contactable_place=placed, held_object=held, steps=steps, min_clearance_m=clearance,
                        planning_ms=round((time.monotonic()-start)*1000, 1))
    reason = "blocked_by" if "blocked_by" in errors.values() else next(iter(errors.values()))
    return dict(ok=False, reason=reason, blocked_by=pair, arm_errors=errors,
                planning_ms=round((time.monotonic()-start)*1000, 1))
