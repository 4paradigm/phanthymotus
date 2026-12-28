"""Offline left-arm bottle transfer, SI units in base_Link. Requires a separate collision sweep."""
import math

import numpy as np

# DACH TRON2A: tron2_dach.urdf, SDK stop intersection, grasper + TCP + bottle.
_ORIGIN = np.array([[-.00044, .09178, .05474], [-.032, .0758, -.00663],
                    [.032, 0, -.1374], [.004, .02972, -.2126], [-.004, -.02972, -.0685],
                    [0, .0367, -.1743], [.0317, -.0367, 0]])
_AXIS = np.array([[0, .9961947268929313, -.0871554135479712], [1, 0, 0], [0, 0, 1],
                  [0, 1, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
_LO = np.array([-math.pi, -math.pi/12, -7*math.pi/6, -5*math.pi/6, -1.7453, -math.pi/4, -math.pi/2,
                -math.pi, -math.radians(183), -1.4835, -5*math.pi/6, -math.radians(80),
                -math.pi/4, -math.pi/2, -math.pi/4, -math.pi/2])
_HI = np.array([2.6005, math.radians(183), 1.4835, .2618, math.radians(80), math.pi/4, math.pi/2,
                2.6005, math.pi/12, 7*math.pi/6, .2618, 1.7453, math.pi/4, math.pi/2,
                math.pi/3, math.pi/2])
# Keep commanded left-arm angles inside the vendor stops, including wrist pitch.
_IK_LO, _IK_HI = _LO[:7] + .04, _HI[:7] - .04
_K = np.cross(_AXIS[:, None, :], np.eye(3)).transpose(0, 2, 1)
_K2 = _K @ _K
_OFFSET = [0., 0., -.041]
# PR #1032 side-grasp TCP stand-off. Keep the nominal support pose and full
# cylinder dimensions; never turn numerical support penetration into a waiver.
_PICK_STANDOFF = .00035
_RAISED_LIFT = .057
_TIP_OFF = [0., 0., -.050]
_FOLDED = np.array([1.15, .25, 0., -2.15, 0., -.45, 0.])
_FOLDED_HI = np.array([.50, .65, 0., -2.05, 0., -.25, 0.])
_HIGH_SEED = np.array([-1.28, .56, -.54, -1.14, .79, .61, -1.12])
# Compensate high-slot sag only. Never move the nominal support or pickup.
_HIGH_RELEASE = [0., 0., .030]


def _fk(q):
    angles = q[:7, None, None]
    rotations = np.eye(3) + np.sin(angles)*_K + (1 - np.cos(angles))*_K2
    rot = np.eye(3)
    joints, axes = [], []
    p = np.zeros(3)
    for origin, axis, rotation in zip(_ORIGIN, _AXIS, rotations):
        p = p + rot @ origin
        joints.append(p)
        axes.append(rot @ axis)
        rot = rot @ rotation
    tcp = p + rot @ [-.0317, 0., -.2122]
    return tcp, rot, np.array(joints), np.array(axes)


def _upright(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[0., -s, -c], [0., c, -s], [1., 0., 0.]])


def _ik(q, center, yaw):
    return _ik_rot(q, center, _upright(yaw))


def _ik_rot(q, center, target, offset=_OFFSET, *, iters=80, rot_w=.25, pos_tol=.00002, rot_tol=.0001):
    q = np.clip(q, _IK_LO, _IK_HI)
    for _ in range(iters):
        tcp, rot, joints, axes = _fk(q)
        p = tcp + rot @ offset
        dp = center - p
        dr = .5 * np.cross(rot.T, target.T).sum(axis=0)
        if np.linalg.norm(dp) < pos_tol and np.linalg.norm(rot - target) < rot_tol:
            return q
        jac = np.vstack((np.cross(axes, p - joints).T, rot_w*axes.T))
        error = np.concatenate((dp, rot_w*dr))
        step = jac.T @ np.linalg.solve(jac @ jac.T + .0001*np.eye(6), error)
        q = np.clip(q + step * min(1., .25 / max(abs(step).max(), 1e-12)), _IK_LO, _IK_HI)
    raise ValueError(f"Unreachable bottle pose: {center}")


def _line(q, start, end):
    a, ya = start
    b, yb = end
    n = max(1, math.ceil(np.linalg.norm(b-a)/.012), math.ceil(abs(yb-ya)/.055))
    rows = [q]
    for t in np.linspace(0, 1, n+1)[1:]:
        q = _ik(q, a + t*(b-a), ya + t*(yb-ya))
        if max(abs(q - rows[-1])) > .14:
            raise ValueError("IK discontinuity")
        rows.append(q)
    return rows


def _waypoints(rows, home):
    # Joint interpolation cannot exceed the maximum endpoint L1 wrist sum.
    if any(_wrist_sum(q) > _WRIST_LIMIT for q in rows):
        raise ValueError("Unsafe differential wrist load")
    result = [rows[0].tolist() + home[7:].tolist()]
    for a, b in zip(rows, rows[1:]):
        n = max(1, math.ceil(max(abs(b-a))/.08))
        for q in np.linspace(a, b, n+1)[1:]:
            result.append(q.tolist() + home[7:].tolist())
    if len(result) > 64:
        raise ValueError("Path exceeds check_safety waypoint budget")
    return result


def _carry_via(rows, *, raised_pull=False):
    n = len(rows) - 1
    # At full reach the first MoveJ chord sags most. Shorten it over the
    # neighbor, then split the remaining pull within the same three commands.
    if raised_pull and n >= 5:
        return [rows[round(n/5)], rows[round(3*n/5)], rows[-1]]
    return [rows[round(i*n/3)] for i in (1, 2, 3)] if n >= 3 else rows[1:]


def _plan(nodes, segments, home, returning, *, raised_pull=False):
    steps = []
    # Folding behind the table skirt avoids sweeping a low wrist through the
    # table. Use the clear-side high waypoint before entering/leaving the lip.
    folded = _FOLDED
    bridge = segments[2][-1]

    def move(action, rows, node=None, center=None):
        step = {"action": action}
        if node is not None:
            p, yaw = node
            step["pose"] = (p - _upright(yaw) @ _OFFSET).tolist()
            step["center"] = (p if center is None else center).tolist()
        if home is not None:
            step["q_waypoints"] = _waypoints(rows, home)
            if action in ("pre_grasp", "home"):
                # The sparse list includes the endpoint, never the incoming pose.
                step["via_waypoints"] = [q.tolist() + home[7:].tolist() for q in rows[1:]]
            elif not returning and action in ("grasp", "pull_out_clear"):
                via = _carry_via(rows, raised_pull=raised_pull and action == "pull_out_clear")
                step["via_waypoints"] = [q.tolist() + home[7:].tolist() for q in via]
            elif action in ("lift_above_counter", "lower_clear") and len(rows) > 2:
                # Keep the executed MoveJ chords close to the Cartesian lift around the lip.
                step["via_waypoints"] = [q.tolist() + home[7:].tolist() for q in (rows[len(rows)//2], rows[-1])]
        steps.append(step)

    def withdraw(q, node, rise=0.):
        p, yaw = node
        away = (p + .07*_upright(yaw)[:, 2] + [0, 0, rise], yaw)
        return away, _line(q, node, away)

    # Same upright IK branch in either direction. The first two segments lift
    # through the opposite direction’s release point, not a duplicate grasp.
    if returning:
        actions = ("lift_above_counter", "pull_out_clear", "lower_clear", "push_under_overhang", "lower_place")
    else:
        nodes = nodes[::-1]
        segments = [rows[::-1] for rows in segments[::-1]]
        actions = ("lift_under_overhang", "pull_out_clear", "lift_above_counter", "cross_to_place", "lower_place")
    pre, approach = withdraw(segments[0][0], nodes[0], 0. if returning else .010)
    start = home[:7] if home is not None else None
    ingress = [start, folded, bridge] if returning else [start, folded]
    move("pre_grasp", [*ingress, approach[-1]], pre, nodes[0][0])
    move("grasp", approach[::-1], nodes[0])
    steps.append({"action": "verify_grasp"})
    lift = segments[0] + segments[1][1:]
    for action, rows, node in zip(actions, [lift, *segments[2:-1]], nodes[2:-1]):
        move(action, rows, node)
    steps.append({"action": "release"})
    retreat, exit_rows = withdraw(segments[-2][-1], nodes[-2])
    move("retreat", exit_rows, retreat, nodes[-1][0])
    egress = [folded, start] if returning else [bridge, folded, start]
    move("home", [exit_rows[-1], *egress])
    return steps


def _number(v):
    if type(v) not in (float, int) or not -1e6 < v < 1e6:
        raise ValueError("Expected finite scene or joint value")
    return float(v)


def _vector(v, n):
    if not isinstance(v, list) or len(v) != n:
        raise ValueError(f"Expected {n} numbers")
    return np.array([_number(x) for x in v])


def _make_R(z, x):
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, z), y, z))


def _motion(action, rows, home, center=None, rotation=None, offset=_OFFSET, via=None):
    step = {"action": action}
    if center is not None:
        step["pose"] = (center - rotation @ offset).tolist()
        step["center"] = center.tolist()
    if home is not None:
        step["q_waypoints"] = _waypoints(rows, home)
        targets = rows[1:] if via is None else via
        step["via_waypoints"] = [q.tolist() + home[7:].tolist() for q in targets]
    return step


def _pitched(beta, yaw):
    z = [-math.cos(beta)*math.cos(yaw), -math.cos(beta)*math.sin(yaw), math.sin(beta)]
    return _make_R(z, [0., 0., 1.])


def _bottle_gap(q, low, axis, half, radius):
    """Minimum surface gap between the closed rake and the fallen bottle capsule."""
    tcp, rot, *_ = _fk(q)
    offset, z = tcp - low, rot[:, 2]
    a, b, c = offset @ z, offset @ axis, z @ axis
    # Sample the ends, radius change and all possible interior minima: nearest
    # points to each bottle end and the common perpendicular of the two axes.
    samples = [-.050, .020, .220, -a - c*half, -a + c*half]
    if abs(c) < 1.:
        samples.append((b*c - a) / (1. - c*c))
    zg = np.clip(samples, -.050, .220)
    p = offset + zg[:, None]*z
    delta = p - np.clip(p @ axis, -half, half)[:, None]*axis
    return np.min(np.linalg.norm(delta, axis=1) - radius - np.where(zg < .020, .018, .033))


# DACH optical center and housing direction in left TCP coordinates.
_D405_OFFSET = np.array([.101184167, .012620250, .111697481])
_D405_AXIS = np.array([-.33207264, .01026382, -.94319797])


def _hook_clear(rows, table, lip, edge):
    """Screen wrist and hand capsules against the table and inner counter corner.
    The runner still preflights the whole scene and self-collisions with CollisionGuard.
    """
    tcp, rot, joints, _ = map(np.array, zip(*map(_fk, rows)))
    z, jaw = rot[:, :, 2], .0545*rot[:, :, 1]
    palm = tcp + .131*z
    cam = tcp + rot @ _D405_OFFSET
    optical = rot @ _D405_AXIS
    corners = ((.240, table, -1.), (min(edge, .560) - .002, lip, 1.))

    def clear(a, b, radius):
        # XZ obstacles beyond the surveyed table edge and above the marble lip.
        # The closest point is an endpoint or the projection of the corner.
        for x, height, sign in corners:
            u = (a[:, ::2] - [x, height])*[1., sign]
            v = (b[:, ::2] - [x, height])*[1., sign]
            d = v - u
            t = np.clip(-np.sum(u*d, axis=1) / np.maximum(np.sum(d*d, axis=1), 1e-12), 0., 1.)
            for p in (u, v, u + t[:, None]*d):
                if np.any(np.sum(np.minimum(p, 0.)**2, axis=1) < (radius + .016)**2):
                    return False
        return True

    if not (clear(joints[:, 4], joints[:, 5], .045)
            and clear(joints[:, 5], joints[:, 6], .041)
            and clear(joints[:, 6], palm, .041)
            and clear(palm, tcp + .071*z, .038)
            and clear(cam - .001*optical, cam - .023*optical, .030)
            and clear(palm, cam, .020)):
        return False
    for depth, radius in ((.037, .012), (.005, .017), (-.033, .017)):
        p = tcp + depth*z
        if not clear(p - jaw, p + jaw, radius):
            return False
    return True


def _rim_clear(rows, low, axis, r, h):
    # The rounded bottle proxy misses the flat ends. Test the full cylinder
    # against the closed rake and even the guard's fully open fingertip span.
    tcp, rot, _, _ = map(np.array, zip(*map(_fk, rows)))
    jaw, z = .0545*rot[:, :, 1], rot[:, :, 2]
    origin = tcp - low

    def clear(a, b, radius):
        # If a segment meets the cylinder, a sample is within the hypotenuse
        # of the capsule radius and half the axial sampling interval.
        n = 16
        d = np.max(np.linalg.norm(b - a, axis=1))/(2*n)
        p = np.linspace(a, b, n+1)
        along = p @ axis
        radial = np.linalg.norm(p - along[:, :, None]*axis, axis=2)
        gap2 = np.maximum(abs(along) - h/2, 0.)**2 + np.maximum(radial - r, 0.)**2
        return gap2.min() > (radius + .002)**2 + d*d

    if not (clear(origin - .050*z, origin + .020*z, .018)
            and clear(origin + .020*z, origin + .220*z, .033)):
        return False
    for depth, radius in ((-.033, .017), (.005, .017), (.037, .012)):
        p = origin + depth*z
        if not clear(p - jaw, p + jaw, radius):
            return False
    return True


def _hook_line(low, axis, r, h, hook_y=None):
    """Intersect a -X pull ray with the actual oriented footprint."""
    x, y = low[:2]
    c, s = axis[:2] if axis[0] >= 0. else -axis[:2]
    # Crosswise: use the exposed side of the body, clear of the -Y queue.
    # Otherwise aim behind the rear end, not across the neck.
    if hook_y is None:
        yh = min(y + h/4, max(y, .035)) if abs(s) >= .55 else y + s*h/2
    else:
        yh = hook_y
    dy = yh - y
    end = (h/2 - s*dy)/c if c > 1e-8 else math.inf
    side = (r + math.copysign(1., s)*c*dy)/abs(s) if abs(s) > 1e-8 else math.inf
    if hook_y is not None and (min(end, side) <= -r or abs(dy) > abs(s)*h/2 + c*r):
        raise ValueError("Hook line outside bottle footprint")
    rear = x + min(end, side)
    xe = min(.690, max(.575, rear + (.060 if hook_y is None else .045)))
    if xe - rear < .020:
        raise ValueError("Unreachable extraction pose: insufficient rear clearance")
    return xe, yh, rear


def _inverted_hook(xe, y, rear, table, r, high, *, y_end=None):
    # Invert about the approach axis to tuck the camera underneath the wrist.
    # Flatten the approach as reach increases to stay below the counter.
    t = (xe - .575)/.115
    yaw = math.degrees(math.atan2(y - .09, xe))
    # Keep the selected lane through the latch, then converge toward the bottle.
    adaptive = y_end is not None
    if not adaptive:
        y_end = y
    latch = max(xe - .036, rear + .018)
    stop = .435
    nodes = [
        (stop, y, .115, 55, -43), (.497, y, .118, 42, -36),
        (xe - .005, y, .112, 36 - 11*t, -30 + 18*t + .35*yaw),
        (xe, y, max(.083, 2*r+.017), 41 - 6*t, -26 + 16*t + .50*yaw),
        (xe, y, 2*r + (.010 if high else -.007), 48 - 4*t - 5*high, -21 + 15*t + .75*yaw),
        (latch, y, r + (.002 if adaptive else .006), 49 - 2*t - 5*high, -25 + 11*t + .55*yaw),
        ((latch+stop)/2, (y+y_end)/2, r + (.002 if adaptive else .005), 50, -31 + .55*yaw),
        (stop, y_end, r+.002, 54, -39),
    ]
    qs, points, rotations = [], [], []
    # Seed a consistent redundant elbow branch for every point and the return.
    seed = [-1.05, .3, -2.5, -1.4, -.75, -.04, -.6]
    ik = dict(offset=_TIP_OFF, iters=70, rot_w=.35, pos_tol=.00005, rot_tol=.0004)
    for x, node_y, dz, pitch, angle in nodes:
        point = np.array([x, node_y, table + dz])
        rotation = _pitched(math.radians(pitch), math.radians(angle)) @ np.diag([-1., -1., 1.])
        q = _ik_rot(seed, point, rotation, **ik)
        q = _relax_wrist(q, point, rotation, ik_kw=ik)
        if _wrist_sum(q) > _WRIST_LIMIT or q[3] > -.15:
            raise ValueError("Insufficient wrist or elbow reserve")
        qs.append(q)
        points.append(point)
        rotations.append(rotation)
    return qs, points, rotations


def _chords(path):
    return np.vstack([np.linspace(a, b, max(17, math.ceil(max(abs(b-a))/.02)+1))
                      for a, b in zip(path, path[1:])])


def _extract(low, phi, table, lip, home, r, h, edge=.560, *, hook_y=None):
    x, y = low[:2]
    if not (x <= .635 and -.02 <= y <= .24):
        raise ValueError("Unreachable extraction pose: outside workspace")
    axis = np.array([math.cos(phi), math.sin(phi), 0.])
    xe, yh, rear = _hook_line(low, axis, r, h, hook_y)
    y_end = None
    if hook_y is not None:
        if yh > y + .035:
            y_end = max(.025, min(yh, y + .035))
        elif yh < y - .035:
            y_end = min(.22, max(yh, y - .035))
        else:
            y_end = yh
    start = home[:7] if home is not None else _FOLDED
    if _wrist_sum(start) > _WRIST_LIMIT:
        raise ValueError("Invalid extraction Home wrist")
    # Below-table stows must fold inboard first; a raised Home can go straight
    # to the high bridge without dipping through the near edge of the bottle.
    bridge = [start, _FOLDED_HI] if _fk(start)[0][2] >= table else [start, _FOLDED, _FOLDED_HI]
    tcp, rot, *_ = _fk(_FOLDED_HI)
    # If the low catch clips a rim, lower from above the rim during the pull.
    # Both candidates must clear the entire approach. Never fall back to a blind rake.
    for high in (False, True):
        try:
            qs, pts, rots = _inverted_hook(xe, yh, rear, table, r, high, y_end=y_end)
            entry, mid, reach, above, hook, latch, pull, out = qs
            approach = _chords(bridge + qs[:5])
            if any(_bottle_gap(q, low, axis, h/2-r, r) < .0055 for q in approach):
                continue
            if not _rim_clear(approach, low, axis, r, h):
                continue
            if not _hook_clear(_chords([*bridge, *qs, entry]), table, lip, edge):
                continue
            return [
                _motion("extract_entry", bridge, home, tcp + rot @ _TIP_OFF, rot, _TIP_OFF),
                _motion("extract_reach", [_FOLDED_HI, entry, mid, reach], home, pts[2], rots[2], _TIP_OFF),
                _motion("extract_engage", [reach, above, hook], home, pts[4], rots[4], _TIP_OFF),
                _motion("extract_pull", [hook, latch, pull, out], home, pts[7], rots[7], _TIP_OFF),
                _motion("extract_clear", [out, entry, _FOLDED_HI], home, tcp + rot @ _TIP_OFF, rot, _TIP_OFF),
                _motion("home", bridge[::-1], home),
            ]
        except ValueError:
            continue
    raise ValueError("Unreachable extraction pose: no clear inverted hook")


_WRIST_LIMIT = 1.45


def _wrist_sum(q):
    return abs(q[5]) + abs(q[6])


def _relax_wrist(q, center, target, *, ik_kw, limit=_WRIST_LIMIT, steps=25, max_step=.12):
    """Move the redundant joint away from the differential wrist limit at fixed pose."""
    for _ in range(steps):
        current = _wrist_sum(q)
        if current <= limit - .08:
            break
        tcp, rot, joints, axes = _fk(q)
        p = tcp + rot @ ik_kw.get("offset", _OFFSET)
        jac = np.vstack((np.cross(axes, p - joints).T, axes.T))
        grad = np.zeros(7)
        grad[5:] = np.sign(q[5:])
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6*np.eye(6), jac @ grad) - grad
        step *= min(1., max_step / max(abs(step).max(), 1e-12))
        trial = np.clip(q + step, _IK_LO, _IK_HI)
        trial[1] = min(trial[1], 1.6)
        try:
            trial = _ik_rot(trial, center, target, **ik_kw)
        except ValueError:
            break
        if trial[1] > 1.6 or _wrist_sum(trial) >= current - 1e-6:
            break
        q = trial
    return q


def _pinch_carry_clear(path, axis, table, lip, r, h):
    # MoveJ interpolates joints, not Cartesian poses. Screen the entire flat
    # cylinder, including the ends swept while yawing toward the drop point.
    for q in _chords(path):
        tcp, rot, *_ = _fk(q)
        center = (tcp + rot @ _OFFSET)[2]
        tilt = abs((rot @ axis)[2])
        extent = h/2*tilt + r*math.sqrt(max(0., 1. - tilt**2))
        if tilt > math.sin(math.radians(3)) or not table+.015 < center-extent <= center+extent < lip-.015:
            return False
    return True


def _pinch_extract(low, phi, table, lip, home, r, h, edge):
    """Pick level at mid-body, move into the open zone, then release for a fresh scan."""
    x, y = low[:2]
    start = home[:7] if home is not None else _FOLDED_HI
    if not (.460 < x <= .640 and -.02 <= y <= .24 and _wrist_sum(start) <= _WRIST_LIMIT):
        raise ValueError("Unreachable extraction pose: outside pinch workspace")
    axis = np.array([math.cos(phi), math.sin(phi), 0.])
    # Point the TCP back toward the robot, including when the cap faces -X.
    yaw = math.atan2(axis[1], axis[0])
    if axis[0] < 0.:
        yaw = math.atan2(-axis[1], -axis[0])
    drop_yaw = math.radians(-30)
    pick = low + [0., 0., _PICK_STANDOFF]
    lift = pick + [0., 0., .035]
    pull = np.array([.415, np.clip(y, .04, .16), table+.085])
    drop = np.array([*pull[:2], table+r+.028])
    seed = [-1.05, .3, -2.5, -1.4, -.75, -.04, -.6]
    ik = dict(rot_w=.35, iters=72)

    def solve_at(point, rotation, q=seed):
        q = _ik_rot(q, point, rotation, **ik)
        q = _relax_wrist(q, point, rotation, ik_kw=ik)
        if _wrist_sum(q) > _WRIST_LIMIT or q[3] > -.15 or q[1] > 1.6:
            raise ValueError("Insufficient pinch joint reserve")
        return q

    # Keep pitch fixed through release: yaw about world Z cannot tip the carried axis.
    for degrees in (50, 52, 48, 54, 45):
        beta = math.radians(degrees)
        # The first non-contactable knuckle is 78 mm from the bottle center.
        # Clear the top of its AABB by the 12 mm capsule plus 10 mm contact margin.
        if .078*math.sin(beta) + _PICK_STANDOFF <= r + .022:
            continue
        try:
            def inverted(angle):
                return _pitched(beta, angle) @ np.diag([-1., -1., 1.])

            grasp, release = inverted(yaw), inverted(drop_yaw)
            in_tcp = grasp.T @ axis
            pre = pick + .060*grasp[:, 2]
            entry = np.array([.450, pre[1], table+.120])
            retreat = drop + .080*release[:, 2]
            q_entry = solve_at(entry, inverted(drop_yaw))
            q_pre = solve_at(pre, grasp, q_entry)
            q_pick = solve_at(pick, grasp)
            q_lift = solve_at(lift, grasp, q_pick)
            carry = [q_lift]
            for t in (1/3, 2/3, 1.):
                pose = lift + t*(pull-lift)
                carry.append(solve_at(pose, inverted(yaw + t*(drop_yaw-yaw))))
            q_drop = solve_at(drop, release, carry[-1])
            q_out = solve_at(retreat, release, q_drop)
            entry_path = [start, _FOLDED_HI, q_entry, q_pre]
            home_path = [q_out, _FOLDED_HI, start]
            rows = _chords([*entry_path, q_pick, *carry, q_drop, *home_path])
            if not _pinch_carry_clear([*carry, q_drop], in_tcp, table, lip, r, h):
                continue
            if not _hook_clear(rows, table, lip, edge):
                continue
            steps = [
                _motion("pre_grasp", entry_path, home, pre, grasp),
                _motion("grasp", [q_pre, q_pick], home, pick, grasp),
                {"action": "verify_grasp"},
                _motion("lift_under_overhang", [q_pick, q_lift], home, lift, grasp),
                _motion("pull_out_clear", carry, home, pull, release),
                _motion("lower_place", [carry[-1], q_drop], home, drop, release),
                {"action": "release"},
                _motion("retreat", [q_drop, q_out], home, retreat, release),
                _motion("home", home_path, home),
            ]
            return steps, np.round(in_tcp, 6).tolist()
        except ValueError:
            continue
    raise ValueError("Unreachable extraction pose: no clear pinch")


def _top_grasp(low, phi, home, pull, q_inside, *, turn=None):
    pick = low + [0, 0, _PICK_STANDOFF]
    lift = pick + [0, 0, .045]
    pre = low + [0, 0, .080]
    start = home[:7] if home is not None else None
    # Only the top-down solve needs more iterations near the wrist-pitch limit.
    ik = dict(iters=140, rot_w=.35, pos_tol=.0002, rot_tol=.002)
    # The raised pull can converge slowly at the wrist limit on the near-left corner.
    pull_ik = dict(ik, iters=320)
    seeds = [q_inside, [-.5, .5, -.3, -1.5, .2, .3, 0.], [-.5, .5, -.3, -1.5, -.5, .3, -1.],
             [-.2, .7, -.6, -1.6, .8, .4, 1.], [-1.3, .3, -2., -1.5, -.7, -.6, -.7]]
    best, best_cost = None, (math.inf, math.inf)
    for a in (phi, phi + math.pi):
        rotation = _make_R([0., 0., 1.], [math.cos(a), math.sin(a), 0.])
        for seed in seeds:
            try:
                q_pick = _ik_rot(seed, pick, rotation, **ik)
                q_pick = _relax_wrist(q_pick, pick, rotation, ik_kw=ik)
                if q_pick[1] > 1.6:
                    continue
                # Follow the elbow-down branch from contact through the vertical lift.
                lifting = [q_pick]
                for p in np.linspace(pick, lift, 6)[1:]:
                    q = _ik_rot(lifting[-1], p, rotation, **ik)
                    # One small correction per lift step keeps the elbow branch continuous.
                    q = _relax_wrist(q, p, rotation, ik_kw=ik, steps=1, max_step=.035)
                    if abs(q - lifting[-1]).max() > .08:
                        raise ValueError("Discontinuous vertical IK")
                    lifting.append(q)
                q_pull = _ik_rot(lifting[-1], pull, rotation, **pull_ik)
                q_pull = _relax_wrist(q_pull, pull, rotation, ik_kw=pull_ik)
                q_pre = _ik_rot(q_pick, pre, rotation, **ik)
                q_pre = _relax_wrist(q_pre, pre, rotation, ik_kw=ik)
                branch = [q_pre, *lifting, q_pull]
                peak = max(map(_wrist_sum, branch))
                if peak > _WRIST_LIMIT or any(q[1] > 1.6 for q in branch):
                    continue
                pull_travel = abs(q_pull - lifting[-1]).max()
                # Reject an IK branch jump on the raised pull, before MoveJ interpolation.
                if pull_travel > .8:
                    continue
                travel = max(pull_travel, abs(q_pull - q_inside).max(), abs(_FOLDED_HI - q_pull).max())
                cost = (max(0., peak - 1.35), travel)
                if cost >= best_cost:
                    continue
                if turn is None:
                    clear = _motion("pull_out_clear", [lifting[-1], q_pull], home, pull, rotation)
                else:
                    tcp, rot, *_ = _fk(q_inside)
                    clear = _motion("pull_out_clear", [lifting[-1], q_pull, *turn], home, tcp + rot @ _OFFSET,
                                    rot, via=[q_pull, turn[0], q_inside])
                candidate = [
                    _motion("pre_grasp", [start, _FOLDED_HI, q_pull, q_pre], home, pre, rotation),
                    _motion("grasp", [q_pre, q_pick], home, pick, rotation),
                    {"action": "verify_grasp"},
                    _motion("lift_under_overhang", lifting, home, lift, rotation, via=[lifting[-1]]),
                    clear,
                ]
            except ValueError:
                continue
            best, best_cost = (candidate, q_pull), cost
    if best is None:
        raise ValueError("No continuous top-grasp IK branch")
    return best


def _transfer(low, high, phi, home):
    place = high + _HIGH_RELEASE
    hover = high + [0, 0, .060]
    inside = np.array([.395, .12, hover[2]])
    pull = np.array([min(.395, low[0]), .12, -.23])
    stand, upright = _upright(-1.15), _upright(-.90)
    retreat = place + .07*upright[:, 2]
    q_place = _ik_rot(_HIGH_SEED, place, upright)
    q_hover = _ik_rot(q_place, hover, upright)
    q_inside = _line(q_hover, (hover, -.90), (inside, -1.15))[-1]
    q_retreat = _ik_rot(q_place, retreat, upright)
    start = home[:7] if home is not None else None
    approach, q_pull = _top_grasp(low, phi, home, pull, q_inside)
    return approach + [
        _motion("lift_above_counter", [q_pull, q_inside], home, inside, stand),
        _motion("cross_to_place", [q_inside, q_hover], home, hover, upright),
        _motion("lower_place", [q_hover, q_place], home, place, upright),
        {"action": "release"},
        _motion("retreat", [q_place, q_retreat], home, retreat, upright),
        _motion("home", [q_retreat, q_inside, _FOLDED, start], home),
    ]


def _row_plan(low, high, phi, home, lift):
    """Place upright on the low table, turning in the open area before the push."""
    start = home[:7] if home is not None else None
    clear = min(.395 if phi is not None else .415, low[0])
    dest = math.atan2(high[1] - .16758, high[0])
    radial = math.atan2(low[1] - .16758, low[0]) if phi is None else dest
    inward = np.array([clear, .12, high[2] + lift])
    aligned = np.array([clear, np.clip(high[1], .0, .20), inward[2]])
    raised = high + [0, 0, lift]
    # Match the upper-counter release to allow for ~15 mm of measured loaded-arm droop.
    place = high + [0, 0, .030]
    upright = _upright(dest)
    retreat = place + .070*upright[:, 2]
    q_inward = _ik([.2, .25, -.25, -1.8, .1, 0., .2], inward, radial)
    align = _line(q_inward, (inward, radial), (aligned, dest))
    push = _line(align[-1], (aligned, dest), (raised, dest))
    lower = _line(push[-1], (raised, dest), (place, dest))
    withdraw = _line(lower[-1], (place, dest), (retreat, dest))

    def move(name, rows, p, yaw):
        via = _carry_via(rows, raised_pull=lift == _RAISED_LIFT and name == "pull_out_clear")
        return _motion(name, rows, home, p, _upright(yaw), via=via)

    if phi is None:
        pick = low + [0, 0, _PICK_STANDOFF]
        pre = pick + .070*_upright(radial)[:, 2] + [0, 0, .010]
        up = low + [0, 0, lift]
        back = _line(q_inward, (inward, radial), (up, radial))
        down = _line(back[-1], (up, radial), (pick, radial))
        reach = _line(down[-1], (pick, radial), (pre, radial))
        steps = [
            _motion("pre_grasp", [start, _FOLDED, reach[-1]], home, pre, _upright(radial)),
            move("grasp", reach[::-1], pick, radial),
            {"action": "verify_grasp"},
            move("lift_under_overhang", down[::-1], up, radial),
            move("pull_out_clear", back[::-1], inward, radial),
        ]
    else:
        pull = np.array([clear, .12, -.23])
        # Build backwards from the constrained elbow branch. Stand up at the
        # raised pivot before rotating the already upright bottle into the row.
        turn = _line(q_inward, (inward, radial), (pull, -1.15))[::-1]
        steps, _ = _top_grasp(low, phi, home, pull, q_inward, turn=turn)
    return steps + [
        move("align_slot", align, aligned, dest),
        move("push_under_overhang", push, raised, dest),
        move("lower_place", lower, place, dest),
        {"action": "release"},
        move("retreat", withdraw, retreat, dest),
        _motion("home", [withdraw[-1], _FOLDED, start], home),
    ]


def _solve_left(data):
    r = _number(data.get("bottle_radius_m"))
    h = _number(data.get("bottle_height_m"))
    if not (.026 <= r <= .036 and .155 <= h <= .245):
        raise ValueError("Unsupported bottle dimensions")
    low = _vector(data.get("target_pose"), 3)
    high = _vector(data.get("place_pose"), 3)
    table = _number(data.get("table_z_m", -.440))
    upper = _number(data.get("upper_z_m", -.175))
    edge = _number(data.get("overhang_x_m", .560))
    lip = _number(data.get("overhang_bottom_z_m", -.191))
    if not (-1 < table < lip < upper < 1 and .30 <= edge):
        raise ValueError("Invalid overhang geometry")
    under = abs(high[2] - table - h/2) <= 1e-6
    surface = data.get("place_surface", "low" if under else "upper")
    lift = .035 + _PICK_STANDOFF
    # Match the locator's higher carry over low clutter only with measured headroom.
    if data.get("pose_type", "upright") == "upright" and h < .19 and table+h+_RAISED_LIFT+.015 < lip-1e-9:
        lift = _RAISED_LIFT
    if surface == "low":
        if not (under and .45 <= high[0] <= .66 and -.10 <= high[1] <= .30 and np.any(low[:2] != high[:2])):
            raise ValueError("Invalid low row slot")
        if high[0]+r+.01 >= edge and (h >= .21 or table+h+lift+.01 >= lip-1e-9):
            raise ValueError("Insufficient row clearance under lip")
    elif not (surface == "upper" and edge+r+.01 <= high[0] <= .70 and -.10 <= high[1] <= .30
              and abs(high[2]-upper-h/2) <= 1e-6):
        raise ValueError("Invalid high bottle center")
    home = None
    if "q_start" in data:
        home = _vector(data["q_start"], 16)
        if np.any((home < _LO) | (home > _HI)):
            raise ValueError("Initial joint limit violation")
        if np.any((home[:7] < _IK_LO) | (home[:7] > _IK_HI)):
            raise ValueError("Home outside left-arm joint reserve")

    result = {
        "target_pose": low.tolist(), "place_pose": high.tolist(),
        "bottle_radius_m": r, "bottle_height_m": h,
    }
    if under:
        result["place_surface"] = "low"
    payload = {
        "contactable_object": {"name": "transfer_bottle", "center": low.tolist(),
                               "half_extents_or_radius_height": [r, h],
                               "approach_speed_scale": .35, "max_gripper_force": 40},
        "held_object": {"arm": "left", "shape": "cylinder", "offset_in_tcp": _OFFSET.copy(),
                        "axis_in_tcp": [1., 0., 0.], "radius": r, "half_length": h/2},
    }
    pose_type = data.get("pose_type", "upright")
    if pose_type == "fallen":
        phi = _number(data.get("bottle_yaw_rad"))
        if not (.35 <= low[0] and -.05 <= low[1] <= .30 and abs(low[2]-table-r) <= 1e-6):
            raise ValueError("Invalid fallen bottle center")
        result.update(pose_type="fallen", bottle_yaw_rad=phi)
        hook_y = data.get("hook_y_m")
        if hook_y is not None:
            hook_y = _number(hook_y)
            if not -.02 <= hook_y <= .24 or low[0] <= .460:
                raise ValueError("Invalid extraction hook Y")
        if low[0] > .460:
            try:
                steps = _extract(low, phi, table, lip, home, r, h, edge, hook_y=hook_y)
            except ValueError:
                if hook_y is not None:
                    # A clear dive pocket does not establish pinch clearance.
                    raise
                steps, axis = _pinch_extract(low, phi, table, lip, home, r, h, edge)
                payload["held_object"]["axis_in_tcp"] = axis
                result.update(mode="extract", extract_strategy="pinch", extract_plan=steps)
            else:
                return dict(result, mode="extract", extract_plan=steps)
        else:
            plan = _row_plan(low, high, phi, home, lift) if under else _transfer(low, high, phi, home)
            result.update(mode="transfer", plan=plan)
        result.update(payload)
        c, s = abs(math.cos(phi)), abs(math.sin(phi))
        result["contactable_object"]["half_extents_or_radius_height"] = [
            round(c*h/2 + s*r, 5), round(s*h/2 + c*r, 5), r]
        return result
    if pose_type != "upright":
        raise ValueError("Unsupported pose_type")
    if not (.30 <= low[0] <= .66 and -.05 <= low[1] <= .30 and abs(low[2]-table-h/2) <= 1e-6):
        raise ValueError("Invalid low bottle center")
    if low[0]+r+.01 >= edge and (h >= .21 or table+h+lift+.01 >= lip-1e-9):
        raise ValueError("Insufficient under-lip clearance")
    if under:
        return dict(result, **payload, plan=_row_plan(low, high, None, home, lift))

    # Solve from the constrained high wrist; the seed itself is never a command.
    radial = math.atan2(low[1] - .16758, low[0])
    clear = min(.415, edge-r-.025, low[0])
    hover = high + [0, 0, .060]
    inside = np.array([clear, .12, hover[2]])
    inward = np.array([clear, .12, low[2] + lift])
    standoff = [0, 0, _PICK_STANDOFF]
    nodes = [(high + standoff, -.90), (high + _HIGH_RELEASE, -.90), (hover, -.90),
             (inside, -1.15), (inward, radial), (low + [0, 0, lift], radial),
             (low + [0, 0, .016], radial), (low + standoff, radial)]
    q = _ik(_HIGH_SEED, *nodes[0])
    segments = []
    for a, b in zip(nodes, nodes[1:]):
        rows = _line(q, a, b)
        segments.append(rows)
        q = rows[-1]

    return dict(result, **payload, plan=_plan(nodes, segments, home, False, raised_pull=lift == _RAISED_LIFT),
                reverse=_plan(nodes, segments, home, True))


_MIRROR_SIGNS = np.array([1., -1., -1., 1., -1., 1., -1.])


def _mirror_joints(q):
    # Swap arms as well as reflecting the axes. Head joints stay in the base frame.
    return [*(q[7:14]*_MIRROR_SIGNS).tolist(), *(q[:7]*_MIRROR_SIGNS).tolist(), *q[14:]]


def solve(data):
    arm = data.get("arm", "left")
    if arm not in ("left", "right"):
        raise ValueError("Invalid arm")
    if arm == "left":
        return dict(_solve_left(data), arm=arm)

    # Keep all geometry, IK and clearance tests in one canonical left workspace.
    local = dict(data)
    for key in ("target_pose", "place_pose"):
        x, y, z = _vector(data.get(key), 3)
        local[key] = [float(x), -float(y), float(z)]
    if "q_start" in data:
        local["q_start"] = _mirror_joints(_vector(data["q_start"], 16).tolist())
    if data.get("pose_type") == "fallen":
        phi = _number(data.get("bottle_yaw_rad"))
        local["bottle_yaw_rad"] = (math.pi - phi) % math.pi
        if data.get("hook_y_m") is not None:
            local["hook_y_m"] = -_number(data["hook_y_m"])

    result = dict(_solve_left(local), arm=arm)
    for key in ("target_pose", "place_pose"):
        result[key][1] *= -1
    if "bottle_yaw_rad" in result:
        result["bottle_yaw_rad"] = phi
    if "held_object" in result:
        result["contactable_object"]["center"] = result["target_pose"].copy()
        held = result["held_object"]
        held["arm"] = arm
        held["axis_in_tcp"][1] *= -1
    for name in ("plan", "reverse", "extract_plan"):
        for step in result.get(name, ()):
            for key in ("center", "pose"):
                if key in step:
                    step[key][1] *= -1
            for key in ("q_waypoints", "via_waypoints"):
                if key in step:
                    step[key] = [_mirror_joints(q) for q in step[key]]
    return result
