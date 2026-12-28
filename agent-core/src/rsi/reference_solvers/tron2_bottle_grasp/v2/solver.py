"""Route 2 v3 pick, carry, place and physical return in base_Link (metres)."""
import math

TABLE, UPPER, EDGE = -.435, -.1445, .558
RADIUS, HEIGHT = .032, .2315
STANDOFF, GRIP_HEIGHT = .0315, .1476


def solve(data):
    if data.get("arm") != "left":
        raise ValueError("left arm only")
    pick, place = data["target_pose"], data["place_pose"]
    if any(len(p) != 3 or not all(type(v) in (int, float) and math.isfinite(v) for v in p)
           for p in (pick, place)):
        raise ValueError("invalid pose")
    if not (abs(data["bottle_height_m"] - HEIGHT) <= .012 and abs(data["bottle_radius_m"] - RADIUS) <= .005):
        raise ValueError("unexpected bottle")
    if not (.33 <= pick[0] <= .48 and -.01 <= pick[1] <= .23 and abs(pick[2] - TABLE - HEIGHT/2) < .013):
        raise ValueError("unsafe pick")
    if not (.63 <= place[0] <= .68 and .08 <= place[1] <= .14 and abs(place[2] - UPPER - HEIGHT/2) < .003):
        raise ValueError("unsafe placement")

    theta = max(.09, .43633 - 2.9 * max(0., pick[1] - .136))
    c, s = math.cos(theta), math.sin(theta)

    def point(p, z, distance=STANDOFF):
        return [p[0] - distance*c, p[1] + distance*s, z]

    def go(action, pose, frames):
        return {"action": action, "pose": pose, "frames": frames}

    lo, hi = TABLE + GRIP_HEIGHT, UPPER + GRIP_HEIGHT
    pre = point(pick, lo, .110)
    hover = point(place, .056)
    # Clear the inner edge vertically before crossing; reverse the same corridor on return.
    outbound = [
        go("pre_grasp", pre, 24), go("approach", point(pick, lo), 24),
        {"action": "close"}, {"action": "verify_grasp"},
        go("lift", point(pick, -.180), 32), go("carry", [.462, .11, -.085], 45),
        go("carry", [.462, .11, .056], 52), go("cross", hover, 62),
        go("lower", point(place, .005), 47), go("place", point(place, hi - .0015), 12),
        {"action": "release"}, go("retreat", point(place, .006, .112), 32),
    ]
    back = [
        go("approach", point(place, hi), 26), {"action": "close"}, {"action": "verify_grasp"},
        go("lift", hover, 38), go("cross", [.462, .11, .056], 62),
        go("carry", [.462, .11, -.085], 52), go("carry", point(pick, -.180), 45),
        go("lower", point(pick, lo + .003), 44), go("place", point(pick, lo - .0015), 12),
        {"action": "release"}, go("retreat", pre, 30), {"action": "home"},
    ]

    # Express the upright, flat-ended cylinder and its centre offset in the pitched TCP.
    cp, sp = math.cos(.122), math.sin(.122)
    h = HEIGHT/2 - GRIP_HEIGHT
    held = {"arm": "left", "shape": "cylinder", "half_length": HEIGHT/2, "radius": RADIUS,
            "offset_in_tcp": [-sp*STANDOFF + cp*h, 0., -cp*STANDOFF - sp*h],
            "axis_in_tcp": [cp, 0., -sp]}
    contact = {"name": "Baisuishan", "center": [pick[0], pick[1], TABLE + HEIGHT/2],
               "half_extents_or_radius_height": [RADIUS, HEIGHT],
               "approach_speed_scale": .35, "max_gripper_force": 40}
    return {"plan": outbound, "reverse": back, "target": pick, "destination": place,
            "yaw": theta, "contactable_object": contact, "held_object": held}
