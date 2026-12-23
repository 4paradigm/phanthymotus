"""Left-arm center grasp in base_Link. Declarative only; requires driver preflight."""
import math


def solve(data):
    arm = data["arm"]
    pick, place = data["target_pose"], data["place_pose"]
    radius, height = data["bottle_radius_m"], data["bottle_height_m"]
    obs = data.get("gripper_obs")
    if (arm != "left" or len(pick) != 3 or len(place) != 3
            or not all(math.isfinite(v) for v in [*pick, *place, height, radius])
            or not .015 <= radius <= .065 or not .11 <= height <= .4 or height <= 2*radius
            or (obs is not None and not 0 <= obs <= 1)):
        raise ValueError("invalid left-arm target, bottle dimensions or gripper feedback")
    x, y, z = pick
    px, py, pz = place
    # TRON2 DACH URDF: proximal_pitch_L_Joint Y = +0.09178 m in base_Link.
    yaw = math.atan2(y - .09178, x)
    contact = {"name": "bottle", "center": pick, "half_extents_or_radius_height": [radius, height],
               "approach_speed_scale": .35, "max_gripper_force": 40}
    empty = obs is not None and obs < .25
    # Match arm_ik.py: the segment spans both rims; end caps extend beyond them.
    held = {"arm": arm, "radius": radius, "half_length": height/2,
            "offset_in_tcp": [0, 0, 0], "axis_in_tcp": [1, 0, 0]}
    if empty:
        plan = [{"action": "retry_localize_and_grasp"}]
    else:
        # Shanghai front desk in base_Link. The inner edge is an arc, not a
        # constant X. Keep the entire object inside that edge during the lift.
        center_x, inner, underside, surface = -1.57, 2.08, -.14, -.09
        clear_radius = inner * math.cos(.048/2) - radius - .04
        if abs(y) >= clear_radius or x <= 0:
            raise ValueError("target outside the front desk approach")
        lift_x = min(x, center_x + math.sqrt(clear_radius**2 - y**2))
        if lift_x <= 0 or (math.hypot(px - center_x, py) > clear_radius and pz - height/2 < surface - 1e-6):
            raise ValueError("no clear vertical path at the counter")
        over = max(z, pz, surface + height/2) + radius + .05
        reach = radius + .08
        pre = [x - reach * math.cos(yaw), y - reach * math.sin(yaw), z]
        plan = [{"action": "pre_grasp", "pose": pre},
                {"action": "approach", "pose": pick, "speed_scale": .35},
                {"action": "close", "max_gripper_force": 40},
                {"action": "verify_grasp", "min_opening": .25, "on_failure": "retry_localize_and_grasp"}]
        if lift_x < x and z - height/2 < surface:
            low = z + .015  # unweight before withdrawing, without raising into the lip
            if low + height/2 > underside - .01 or math.hypot(x - center_x, y) + radius >= 2.34 - .028:
                raise ValueError("insufficient clearance under the counter")
            plan.extend([{"action": "unweight", "pose": [x, y, low]},
                         {"action": "retract_under_lip", "pose": [lift_x, y, low]}])
        else:
            lift_x = x
        plan.extend([{"action": "lift", "pose": [lift_x, y, over]},
                     {"action": "over_lip", "pose": [px, py, over]},
                     {"action": "place", "pose": place},
                     {"action": "release"},
                     {"action": "retreat", "pose": [px, py, over]}])
    return {"plan": plan, "target": pick, "adaptive_yaw_rad": yaw, "contactable_object": contact,
            "held_object": None if empty else held, "empty_grasp_detected": empty}
