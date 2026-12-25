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
_TIP_OFF = [0., 0., -.050]
_FOLDED = np.array([1.15, .25, 0., -2.15, 0., -.45, 0.])
_FOLDED_HI = np.array([.50, .65, 0., -2.05, 0., -.25, 0.])
_HIGH_SEED = np.array([-1.28, .56, -.54, -1.14, .79, .61, -1.12])
# Compensate high-slot sag only. Never move the nominal support or pickup.
_HIGH_RELEASE = [0., 0., .034]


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
    result = [rows[0].tolist() + home[7:].tolist()]
    for a, b in zip(rows, rows[1:]):
        n = max(1, math.ceil(max(abs(b-a))/.08))
        for q in np.linspace(a, b, n+1)[1:]:
            result.append(q.tolist() + home[7:].tolist())
    if len(result) > 64:
        raise ValueError("Path exceeds check_safety waypoint budget")
    return result


def _plan(nodes, segments, home, returning):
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
            elif action in ("lift_above_counter", "lower_clear") and len(rows) > 2:
                # Keep the executed MoveJ chords close to the Cartesian lift around the lip.
                step["via_waypoints"] = [q.tolist() + home[7:].tolist() for q in (rows[len(rows)//2], rows[-1])]
        steps.append(step)

    def withdraw(q, node):
        p, yaw = node
        away = (p + .07*_upright(yaw)[:, 2], yaw)
        return away, _line(q, node, away)

    # Same upright IK branch in either direction. The first two segments lift
    # through the opposite direction’s release point, not a duplicate grasp.
    if returning:
        actions = ("lift_above_counter", "pull_out_clear", "lower_clear", "push_under_overhang", "lower_place")
    else:
        nodes = nodes[::-1]
        segments = [rows[::-1] for rows in segments[::-1]]
        actions = ("lift_under_overhang", "pull_out_clear", "lift_above_counter", "cross_to_place", "lower_place")
    pre, approach = withdraw(segments[0][0], nodes[0])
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


def _rake_ik(points, rotations):
    q = [-.6, .5, -.3, -1.2, .2, .1, 0.]
    qs = []
    for point, rotation in zip(points, rotations):
        q = _ik_rot(q, point, rotation, _TIP_OFF, iters=160, rot_w=.35, pos_tol=.0002, rot_tol=.002)
        qs.append(q)
    return qs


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


# sh-tron2 left D405 optical center expressed in the TCP frame.
_D405_OFFSET = [.101184167, .012620250, .111697481]


def _flank_clear(points, table, lip):
    # MoveJ interpolates the joint angles, not the Cartesian endpoints.
    for a, b in zip(points, points[1:]):
        for q in np.linspace(a, b, 33):
            tcp, rot, *_ = _fk(q)
            # Lowest fully open fingertip in the DACH guard: 17 mm radius + 15 mm table margin.
            tip_z = tcp[2] - .033*rot[2, 2] - .0545*abs(rot[2, 1])
            if tip_z <= table + .032 or tcp[2] + rot[2] @ _D405_OFFSET > lip - .070:
                return False
    return True


def _flank_sweep(low, phi, table, lip, home, r, h):
    x, y = low[:2]
    axis = np.array([math.cos(phi), math.sin(phi), 0.])
    dy_b = abs(axis[1])*(h/2) + r
    offset = max(.080, dy_b + .035)
    plus, minus = min(y + offset, .295), max(y - offset, -.015)
    hi = min(table + .072, lip - .186)
    z_eng = min(table + .032, lip - .222)
    z_out = min(table + .034, lip - .220)
    stop, y_out = .380, .110
    clear_z = min(table + .095, lip - .170)
    x_back = x + abs(axis[0])*(h/2) + r
    xe_base = min(max(x_back + .015, x + .080), .655)
    y_hook = min(max(y, .00), .24)
    start = home[:7] if home is not None else None
    # Prefer +Y away from the upright queue, unless the bottle is already far left.
    for yf in ((plus, minus) if y <= .16 else (minus, plus)):
        if abs(yf - y) < dy_b + .020:
            continue
        for dx in (0., -.010, .015, -.020):
            xe = min(xe_base + dx, .655)
            if xe < max(x_back - .005, x + .040):
                continue
            yaw = math.atan2(yf - .16758, xe)
            r_hi = _pitched(math.radians(5), yaw)
            # Yaw the palm out toward the flank: moving the tip behind the end
            # alone still sweeps the housing through an X-aligned bottle.
            side = math.copysign(1., yf-y)
            r_lo = _pitched(math.radians(18), -side*math.radians(41))
            points = np.array([[.415, yf, hi], [(.415 + xe)/2, yf, hi], [xe, yf, hi],
                               [xe, yf, z_eng], [xe, y_hook, z_eng],
                               [(xe + stop)/2, (y_hook + y_out)/2, z_out],
                               [stop, y_out, z_out], [stop, y_out, clear_z]])
            rotations = (r_hi, r_hi, r_hi, r_lo, r_lo, r_lo, r_lo, r_hi)
            try:
                qs = _rake_ik(points, rotations)
                entry, reach_mid, reach, contact, hook, mid, out, clear = qs
                if max(reach[3], contact[3]) > -.175 or max(map(_wrist_sum, qs)) > _WRIST_LIMIT:
                    continue
                # Even a clear descent can be preceded by an inward arc on the reach.
                if any(_bottle_gap(q, low, axis, h/2-r, r) < .015
                       for a, b in zip(qs[:3], qs[1:4]) for q in np.linspace(a, b, 17)):
                    continue
                # Complete the lateral crossing behind the bottle before pulling toward -X.
                tcp, rot, *_ = _fk(hook)
                if (tcp + rot @ _TIP_OFF)[0] < x_back:
                    continue
                if any(_bottle_gap(q, low, axis, h/2-r, r) < 0.
                       for q in np.linspace(contact, hook, 17)):
                    continue
                if not _flank_clear(qs[:-1], table, lip):
                    continue
                return [
                    _motion("extract_entry", [start, _FOLDED, entry], home, points[0], r_hi, _TIP_OFF),
                    _motion("extract_reach", [entry, reach_mid, reach], home, points[2], r_hi, _TIP_OFF),
                    _motion("extract_engage", [reach, contact], home, points[3], r_lo, _TIP_OFF),
                    _motion("extract_pull", [contact, hook, mid, out], home, points[6], r_lo, _TIP_OFF),
                    _motion("extract_clear", [out, clear], home, points[7], r_hi, _TIP_OFF),
                    _motion("home", [clear, _FOLDED, start], home),
                ]
            except ValueError:
                # IK or a stage over the 64-waypoint budget rejects the whole candidate.
                continue
    return None


def _extract(low, phi, table, lip, home, r, h):
    x, y = low[:2]
    if not (x <= .700 and -.02 <= y <= .24):
        raise ValueError("Invalid extraction workspace")
    if x <= .610:
        sweep = _flank_sweep(low, phi, table, lip, home, r, h)
        if sweep is not None:
            return sweep

    # Fall back to the v10 behind-bottle path when neither flank is feasible.
    shift = .025 * abs(math.sin(phi)) if x > .62 and y < .09 else 0.
    y_h = min(max(y + shift, -.02), .24)
    # In front of the lip, fly high enough for blade thickness and arm sag.
    front = x <= .590
    if front:
        x_eng = min(x + .115, .665)
        hi = table + .115
        beta_lo = 20. if x_eng <= .655 else 18.
    else:
        x_eng = min(x + .120, .696)
        hi = min(table + .085, lip - .180)
        beta_lo = 18.
    z_eng = min(table + .040, lip - .222)
    z_mid = min(table + .042, lip - .220)
    z_out = min(table + .040, lip - .222)
    stop, clear_z = .435, min(table + .095, lip - .170)
    # Drop before pitching forward so the D405 crosses the lip only after descending.
    z_eng_mid = z_eng + .022 if front else min((hi + z_eng) / 2, lip - .202)
    beta_mid = 5. if front else (3. + beta_lo) / 2

    # Prefer the deepest gap hook. Retry the whole chain, never a partial plan.
    for dx in (0., -.006, -.012, -.020, -.030):
        xe = x_eng + dx
        if xe < x - .008:
            continue
        yaw = math.atan2(y_h - .16758, min(xe, .67))
        r_hi = _pitched(math.radians(3), yaw)
        r_eng_mid = _pitched(math.radians(beta_mid), yaw)
        r_lo = _pitched(math.radians(beta_lo), yaw)
        # Split both MoveJ chords: keep the tip above the bottle and the D405 below the lip.
        reach_mid = [(.415 + xe)/2, y_h, hi]
        engage_mid = [xe, y_h, z_eng_mid]
        points = np.array([[.415, y_h, hi], reach_mid, [xe, y_h, hi], engage_mid, [xe, y_h, z_eng],
                           [(xe + stop)/2, (y_h + .10)/2, z_mid], [stop, .10, z_out], [stop, .10, clear_z]])
        rotations = (r_hi, r_hi, r_hi, r_eng_mid, r_lo, r_lo, r_lo, r_hi)
        try:
            qs = _rake_ik(points, rotations)
        except ValueError:
            continue
        entry, reach_mid_q, reach, engage_mid_q, contact, mid, out, clear = qs
        if reach[3] > -.175:  # Keep at least 10 degrees of elbow bend at full reach.
            continue
        break
    else:
        raise ValueError("Unreachable extraction pose")
    start = home[:7] if home is not None else None
    return [
        _motion("extract_entry", [start, _FOLDED, entry], home, points[0], r_hi, _TIP_OFF),
        _motion("extract_reach", [entry, reach_mid_q, reach], home, points[2], r_hi, _TIP_OFF),
        _motion("extract_engage", [reach, engage_mid_q, contact], home, points[4], r_lo, _TIP_OFF),
        _motion("extract_pull", [contact, mid, out], home, points[6], r_lo, _TIP_OFF),
        _motion("extract_clear", [out, clear], home, points[7], r_hi, _TIP_OFF),
        _motion("home", [clear, _FOLDED, start], home),
    ]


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
        p = tcp + rot @ _OFFSET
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


def _top_grasp(low, phi, home, pull, q_inside):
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
                candidate = [
                    _motion("pre_grasp", [start, _FOLDED_HI, q_pull, q_pre], home, pre, rotation),
                    _motion("grasp", [q_pre, q_pick], home, pick, rotation),
                    {"action": "verify_grasp"},
                    _motion("lift_under_overhang", lifting, home, lift, rotation, via=[lifting[-1]]),
                    _motion("pull_out_clear", [lifting[-1], q_pull], home, pull, rotation),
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


def solve(data):
    if data.get("arm", "left") != "left":
        raise ValueError("Left arm only")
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
    if not (edge+r+.01 <= high[0] <= .70 and -.10 <= high[1] <= .30 and abs(high[2]-upper-h/2) <= 1e-6):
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
        if low[0] > .430:
            return dict(result, mode="extract", extract_plan=_extract(low, phi, table, lip, home, r, h))
        result.update(payload)
        c, s = abs(math.cos(phi)), abs(math.sin(phi))
        result["contactable_object"]["half_extents_or_radius_height"] = [
            round(c*h/2 + s*r, 5), round(s*h/2 + c*r, 5), r]
        return dict(result, mode="transfer", plan=_transfer(low, high, phi, home))
    if pose_type != "upright":
        raise ValueError("Unsupported pose_type")
    if not (.30 <= low[0] <= .66 and -.05 <= low[1] <= .30 and abs(low[2]-table-h/2) <= 1e-6):
        raise ValueError("Invalid low bottle center")
    lift = .035 + _PICK_STANDOFF
    if low[0]+r+.01 >= edge and (h >= .21 or table+h+lift+.01 >= lip-1e-9):
        raise ValueError("Insufficient under-lip clearance")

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

    return dict(result, **payload, plan=_plan(nodes, segments, home, False),
                reverse=_plan(nodes, segments, home, True))
