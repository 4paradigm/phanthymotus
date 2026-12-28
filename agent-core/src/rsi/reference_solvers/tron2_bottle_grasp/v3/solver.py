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
    target = _upright(yaw)
    q = np.clip(q, _IK_LO, _IK_HI)
    for _ in range(80):
        tcp, rot, joints, axes = _fk(q)
        p = tcp + rot @ _OFFSET
        dp = center - p
        dr = .5 * np.cross(rot.T, target.T).sum(axis=0)
        if np.linalg.norm(dp) < .00002 and np.linalg.norm(rot - target) < .0001:
            return q
        jac = np.vstack((np.cross(axes, p - joints).T, .25*axes.T))
        error = np.concatenate((dp, .25*dr))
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
    folded = np.array([1.15, .25, 0., -2.15, 0., -.45, 0.])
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
    if not (.30 <= low[0] <= .66 and -.05 <= low[1] <= .30 and abs(low[2]-table-h/2) <= 1e-6):
        raise ValueError("Invalid low bottle center")
    if not (edge+r+.01 <= high[0] <= .70 and -.10 <= high[1] <= .30 and abs(high[2]-upper-h/2) <= 1e-6):
        raise ValueError("Invalid high bottle center")
    lift = .035 + _PICK_STANDOFF
    if low[0]+r+.01 >= edge and (h >= .21 or table+h+lift+.01 >= lip-1e-9):
        raise ValueError("Insufficient under-lip clearance")
    home = None
    if "q_start" in data:
        home = _vector(data["q_start"], 16)
        if np.any((home < _LO) | (home > _HI)):
            raise ValueError("Initial joint limit violation")
        if np.any((home[:7] < _IK_LO) | (home[:7] > _IK_HI)):
            raise ValueError("Home outside left-arm joint reserve")

    # Solve from the constrained high wrist; the seed itself is never a command.
    radial = math.atan2(low[1] - .16758, low[0])
    clear = min(.415, edge-r-.025, low[0])
    hover = high + [0, 0, .060]
    inside = np.array([clear, .12, hover[2]])
    inward = np.array([clear, .12, low[2] + lift])
    standoff = [0, 0, _PICK_STANDOFF]
    nodes = [(high + standoff, -.90), (high + [0, 0, .016], -.90), (hover, -.90),
             (inside, -1.15), (inward, radial), (low + [0, 0, lift], radial),
             (low + [0, 0, .016], radial), (low + standoff, radial)]
    q = _ik(np.array([-1.28, .56, -.54, -1.14, .79, .61, -1.12]), *nodes[0])
    segments = []
    for a, b in zip(nodes, nodes[1:]):
        rows = _line(q, a, b)
        segments.append(rows)
        q = rows[-1]

    return {
        "plan": _plan(nodes, segments, home, False),
        "reverse": _plan(nodes, segments, home, True),
        "target_pose": low.tolist(), "place_pose": high.tolist(),
        "bottle_radius_m": r, "bottle_height_m": h,
        "contactable_object": {"name": "transfer_bottle", "center": low.tolist(),
                               "half_extents_or_radius_height": [r, h],
                               "approach_speed_scale": .35, "max_gripper_force": 40},
        "held_object": {"arm": "left", "shape": "cylinder", "offset_in_tcp": _OFFSET.copy(),
                        "axis_in_tcp": [1., 0., 0.], "radius": r, "half_length": h/2},
    }
