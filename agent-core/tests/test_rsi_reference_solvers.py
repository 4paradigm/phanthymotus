"""Cross-version regressions for the TRON2 reference grasp solver."""
import math
import runpy
from pathlib import Path

import numpy as np
import pytest


GRASP = Path(__file__).resolve().parents[1] / "src/rsi/reference_solvers/tron2_bottle_grasp"
V6 = runpy.run_path(str(GRASP / "v6/solver.py"))["solve"]
V7 = runpy.run_path(str(GRASP / "v7/solver.py"))["solve"]
V8 = runpy.run_path(str(GRASP / "v8/solver.py"))
V9 = runpy.run_path(str(GRASP / "v9/solver.py"))
V10 = runpy.run_path(str(GRASP / "v10/solver.py"))
V11 = runpy.run_path(str(GRASP / "v11/solver.py"))
V12 = runpy.run_path(str(GRASP / "v12/solver.py"))
V13 = runpy.run_path(str(GRASP / "v13/solver.py"))
V14 = runpy.run_path(str(GRASP / "v14/solver.py"))
V15 = runpy.run_path(str(GRASP / "v15/solver.py"))
V16 = runpy.run_path(str(GRASP / "v16/solver.py"))
V18 = runpy.run_path(str(GRASP / "v18/solver.py"))
V19 = runpy.run_path(str(GRASP / "v19/solver.py"))
V20 = runpy.run_path(str(GRASP / "v20/solver.py"))
V21 = runpy.run_path(str(GRASP / "v21/solver.py"))
LOCATOR_V9 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v9/solver.py"))
LOCATOR_V10 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v10/solver.py"))
LOCATOR_V11 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v11/solver.py"))
LOCATOR_V12 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v12/solver.py"))
LOCATOR_V13 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v13/solver.py"))
LOCATOR_V14 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v14/solver.py"))
LOCATOR_V15 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v15/solver.py"))
LOCATOR_V16 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v16/solver.py"))
LOCATOR_V17 = runpy.run_path(str(GRASP.parent / "tron2_bottle_locator/v17/solver.py"))
# Left D405 optical center in the TCP frame from the sh-tron2 safety model.
D405_OFFSET = [.101184167, .012620250, .111697481]


def fallen(x, y, yaw):
    return dict(pose_type="fallen", bottle_yaw_rad=yaw, target_pose=[x, y, -.440+.031],
                bottle_radius_m=.031, bottle_height_m=.178, table_z_m=-.440,
                upper_z_m=-.158, overhang_bottom_z_m=-.185, overhang_x_m=.563,
                place_pose=[.675, .105, -.158+.089],
                q_start=[.12, .25, 0., -2.35, 0., -.45, 0.] + [.10]*9)


@pytest.mark.parametrize("x, y, reach", [
    (.658, -.020, .688), (.658, 0., .694), (.695, .020, .699), (.695, .100, .703),
])
def test_gap_hook_uses_first_reachable_depth_for_the_whole_path(x, y, reach):
    data = fallen(x, y, 0.)
    path = V7(data)["extract_plan"]
    assert path[1]["center"] == pytest.approx([reach, y, -.440+.095])
    assert path[2]["center"] == pytest.approx([reach, y, -.440+.042])
    assert path[-1]["q_waypoints"][-1] == data["q_start"]


def test_gap_hook_never_retries_in_front_of_the_detected_center():
    with pytest.raises(ValueError, match="Unreachable extraction pose"):
        V7(fallen(.695, -.02, 0.))


@pytest.mark.parametrize("x, y, yaw, hook_y", [
    (.658, .055, 0., .055), (.658, .055, math.pi/2, .080), (.658, .055, -math.pi/2, .080),
    (.620, .055, math.pi/2, .055), (.658, .090, math.pi/2, .090),
])
def test_hook_shift_is_only_for_deep_sideways_bottles(x, y, yaw, hook_y):
    path = V7(fallen(x, y, yaw))["extract_plan"]
    for step in path[:3]:
        assert step["center"][1] == pytest.approx(hook_y)


@pytest.mark.parametrize("degrees", range(0, 180, 30))
def test_open_zone_stand_up_is_identical_to_v6(degrees):
    data = fallen(.40, .10, math.radians(degrees))
    assert V10["solve"](data) == V9["solve"](data) == V8["solve"](data) == V7(data) == V6(data)


def test_upright_transfer_and_return_are_identical_to_v6():
    data = fallen(.40, .10, 0.)
    data.update(pose_type="upright", target_pose=[.40, .10, -.440+.089])
    del data["bottle_yaw_rad"]
    assert V7(data) == V6(data)
    assert V10["solve"](data) == V9["solve"](data) == V8["solve"](data)


@pytest.mark.parametrize("x, y, yaw", [
    (.580, .100, 1.57), (.600, .100, 1.57), (.655, .059, 2.02), (.658, .055, 1.55),
    (.677, .084, 1.96), (.695, .100, 1.57), (.450, .080, 1.57), (.580, .060, 0.),
])
def test_v8_reach_chords_stay_above_bottle_with_bent_elbow(x, y, yaw):
    table = -.450
    data = fallen(x, y, yaw)
    data.update(table_z_m=table, target_pose=[x, y, table+.031])
    entry, reach, engage = V8["solve"](data)["extract_plan"][:3]
    start = entry["q_waypoints"][-1]
    mid, end = reach["via_waypoints"]
    assert end == reach["q_waypoints"][-1] and end[3] <= -.175
    assert x - .008 <= reach["center"][0] <= min(x + .044, .696)
    assert reach["center"][:2] == engage["center"][:2]
    # Check what MoveJ actually interpolates, not only the solved Cartesian endpoints.
    for a, b in ((start, mid), (mid, end)):
        for q in np.linspace(a, b, 201):
            tcp, rot, *_ = V8["_fk"](q)
            assert tcp[2] - .050*rot[2, 2] >= table + .065


def test_v8_s0_return_splits_only_the_reverse_lower_clear_chord():
    data = dict(target_pose=[.580, .120, -.450+.089], place_pose=[.665, .200, -.163+.089],
                pose_type="upright", bottle_radius_m=.031, bottle_height_m=.178,
                table_z_m=-.450, upper_z_m=-.163, overhang_bottom_z_m=-.185,
                q_start=[.12, .25, 0., -2.35, 0., -.45, 0.] + [.10]*9)
    result = V8["solve"](data)
    assert V10["solve"](data) == V9["solve"](data) == result
    lower = next(step for step in result["reverse"] if step["action"] == "lower_clear")
    mid, end = lower.pop("via_waypoints")
    assert mid in lower["q_waypoints"][1:-1] and end == lower["q_waypoints"][-1]
    assert result == V7(data)


def test_v9_blade_clears_the_roof_in_episode_993b69d6():
    data = fallen(.523, .115, 1.53)
    roof = data["table_z_m"] + 2*data["bottle_radius_m"]

    def projected_clearance(solver):
        engage = solver["solve"](data)["extract_plan"][2]
        tcp, rot, *_ = solver["_fk"](np.array(engage["via_waypoints"][-1]))
        tip = tcp - .050*rot[:, 2]
        pitch = math.asin(rot[2, 2])
        # Project the underside 12 mm below the blade axis at the measured bottle center.
        underside = tip[2] + (tip[0] - .525)*math.tan(pitch) - .012
        return tip, underside - roof

    _, before = projected_clearance(V8)
    tip, after = projected_clearance(V9)
    assert tip == pytest.approx([.643, .115, -.407], abs=.0002)
    assert before < -.018 and after == pytest.approx(.00195, abs=.00025)


def test_v9_d405_stays_below_lip_between_engagement_targets():
    path = V9["solve"](fallen(.523, .115, 1.53))["extract_plan"]
    mid, end = path[2]["via_waypoints"]
    heights = []
    for q in np.linspace(mid, end, 201):
        tcp, rot, *_ = V9["_fk"](q)
        x, _, z = tcp + rot @ D405_OFFSET
        if x >= .510:
            heights.append(z)
    assert heights and max(heights) <= -.255


@pytest.mark.parametrize("table, lip, hi, low, clear", [
    (-.440, -.185, -.365, -.407, -.355), (-.450, -.185, -.365, -.410, -.355),
    (-.440, -.191, -.371, -.413, -.361), (-.450, -.180, -.365, -.410, -.355),
])
def test_v9_limits_extraction_heights_by_both_table_and_lip(table, lip, hi, low, clear):
    data = fallen(.523, .115, 1.53)
    data.update(table_z_m=table, overhang_bottom_z_m=lip, target_pose=[.523, .115, table+.031])
    entry, reach, engage, pull, lift, _ = V9["solve"](data)["extract_plan"]
    assert entry["center"][2] == reach["center"][2] == pytest.approx(hi)
    assert engage["center"][2] == pull["center"][2] == pytest.approx(low)
    tcp, rot, *_ = V9["_fk"](np.array(pull["via_waypoints"][0]))
    assert tcp[2] - .050*rot[2, 2] == pytest.approx(low+.002, abs=.0002)
    assert lift["center"][2] == pytest.approx(clear)


@pytest.mark.parametrize("x, reach, beta", [(.530, .650, 20.), (.531, .651, 18.), (.680, .690, 18.)])
def test_v9_pitch_changes_at_650_mm_nominal_reach(x, reach, beta):
    path = V9["solve"](fallen(x, .100, 1.57))["extract_plan"]
    assert path[1]["center"][0] == pytest.approx(reach)
    assert path[1]["via_waypoints"][-1][3] <= -.175
    for q, pitch in zip(path[2]["via_waypoints"], ((3. + beta)/2, beta), strict=True):
        _, rot, *_ = V9["_fk"](np.array(q))
        assert rot[2, 2] == pytest.approx(math.sin(math.radians(pitch)), abs=.002)


@pytest.mark.parametrize("table", [-.440, -.450])
@pytest.mark.parametrize("x, y, yaw", [
    (.450, .100, 1.57), (.500, .110, 1.57), (.530, .115, 1.53),
    (.545, .115, 1.57), (.560, .115, 1.57), (.585, .153, 2.04), (.590, .100, 1.57),
])
def test_v10_front_reach_clears_bottle_along_both_movej_chords(table, x, y, yaw):
    data = fallen(x, y, yaw)
    data.update(table_z_m=table, target_pose=[x, y, table+.031])
    entry, reach, engage = V10["solve"](data)["extract_plan"][:3]
    assert entry["center"][2] == reach["center"][2] == pytest.approx(table+.115)
    assert reach["center"][0] == pytest.approx(min(x+.115, .665))
    assert engage["center"][:2] == reach["center"][:2]
    start = entry["q_waypoints"][-1]
    mid, end = reach["via_waypoints"]
    assert end[3] <= -.175
    # A pair of high Cartesian endpoints alone does not bound the MoveJ dip.
    for a, b in ((start, mid), (mid, end)):
        for q in np.linspace(a, b, 201):
            tcp, rot, *_ = V10["_fk"](q)
            assert tcp[2] - .050*rot[2, 2] >= table + .105


@pytest.mark.parametrize("table", [-.440, -.450])
@pytest.mark.parametrize("x, y, yaw", [(.530, .115, 1.53), (.560, .115, 1.57), (.585, .153, 2.04)])
def test_v10_drops_before_pitching_across_the_lip(table, x, y, yaw):
    data = fallen(x, y, yaw)
    data.update(table_z_m=table, target_pose=[x, y, table+.031])
    engage = V10["solve"](data)["extract_plan"][2]
    mid, end = engage["via_waypoints"]
    tcp, rot, *_ = V10["_fk"](np.array(mid))
    assert tcp[2] - .050*rot[2, 2] == pytest.approx(engage["center"][2] + .022, abs=.0002)
    assert rot[2, 2] == pytest.approx(math.sin(math.radians(5)), abs=.002)

    heights = []
    for a, b in ((engage["q_waypoints"][0], mid), (mid, end)):
        for q in np.linspace(a, b, 201):
            tcp, rot, *_ = V10["_fk"](q)
            cam_x, _, cam_z = tcp + rot @ D405_OFFSET
            if cam_x >= .520:
                heights.append(cam_z)
    assert heights and max(heights) <= -.255


@pytest.mark.parametrize("table", [-.440, -.450])
@pytest.mark.parametrize("x, y, yaw", [
    (.590001, .115, 1.57), (.600, .100, 1.57), (.625, .080, 1.57), (.658, .055, 1.55),
])
def test_v10_deep_reach_preserves_v9_under_lip(table, x, y, yaw):
    data = fallen(x, y, yaw)
    data.update(table_z_m=table, target_pose=[x, y, table+.031])
    result = V10["solve"](data)
    assert result == V9["solve"](data)
    hi = min(table+.085, data["overhang_bottom_z_m"]-.180)
    assert result["extract_plan"][1]["center"][2] == pytest.approx(hi)


@pytest.mark.parametrize("table", [-.440, -.450])
def test_v11_live_05f5bf5c_descends_beside_the_bottle(table):
    data = fallen(.5419, .1236, 2.22)
    data.update(table_z_m=table, target_pose=[.5419, .1236, table+.031])
    path = V11["solve"](data)["extract_plan"]
    _, reach, engage, pull, clear, _ = path
    assert [len(step["via_waypoints"]) for step in path] == [2, 2, 1, 3, 1, 2]
    yf = .1236 + abs(math.sin(2.22))*.089 + .031 + .042
    assert reach["center"] == pytest.approx([.6219, yf, min(table+.072, -.371)])
    assert engage["center"] == pytest.approx([.6219, yf, min(table+.036, -.407)])
    assert pull["center"] == pytest.approx([.395, .10, min(table+.038, -.405)])
    assert clear["center"] == pytest.approx([.395, .10, -.355])
    for q in np.linspace(reach["q_waypoints"][-1], engage["q_waypoints"][-1], 101):
        tcp, rot, *_ = V11["_fk"](q)
        assert (tcp + rot @ D405_OFFSET)[2] <= -.255


@pytest.mark.parametrize("x, y, yaw", [
    (.610001, .10, 0.), (.625, .08, 1.57), (.658, .055, 1.55), (.695, .10, 1.57),
])
def test_v11_deep_extraction_matches_v10(x, y, yaw):
    data = fallen(x, y, yaw)
    assert V11["solve"](data) == V10["solve"](data)


def test_v11_changed_fold_does_not_affect_upright_motion():
    data = fallen(.40, .10, 0.)
    data.update(pose_type="upright", target_pose=[.40, .10, -.440+.089])
    del data["bottle_yaw_rad"]
    assert V11["solve"](data) == V10["solve"](data)


@pytest.mark.parametrize("table", [-.440, -.450])
def test_v12_dach_wrist_limit_on_bottle_3(table):
    data = fallen(.4217, .0482, .9726)
    data.update(table_z_m=table, target_pose=[.4217, .0482, table+.031],
                upper_z_m=-.163, place_pose=[.675, .105, -.163+.089])

    def peak(solver):
        path = solver["solve"](data)["plan"]
        return max(abs(q[5]) + abs(q[6]) for step in path
                   for key in ("q_waypoints", "via_waypoints") for q in step.get(key, []))

    assert peak(V11) > 1.45
    assert peak(V12) <= 1.45


@pytest.mark.parametrize("table", [-.440, -.450])
def test_v12_bottle_1_crosses_behind_the_back_before_pulling(table):
    x, y, phi = .4374, .0946, 2.83
    data = fallen(x, y, phi)
    data.update(table_z_m=table, target_pose=[x, y, table+.031])
    _, reach, contact, pull, clear, _ = V12["solve"](data)["extract_plan"]
    xe, yf, z = contact["center"]
    hook, mid, out = pull["via_waypoints"]
    assert xe >= x + abs(math.cos(phi))*.089 + .031
    assert z == pytest.approx(table+.032)
    assert reach["center"][:2] == pytest.approx([xe, yf])
    assert pull["center"] == pytest.approx([.380, .110, table+.034])
    assert clear["center"][:2] == pytest.approx([.380, .110])
    tcp, rot, *_ = V12["_fk"](np.array(hook))
    assert tcp - .050*rot[:, 2] == pytest.approx([xe, y, z], abs=.0002)
    axis = np.array([math.cos(phi), math.sin(phi), 0.])
    approach = [reach["q_waypoints"][0], *reach["via_waypoints"], contact["q_waypoints"][-1]]
    for a, b in zip(approach, approach[1:]):
        for q in np.linspace(a, b, 101):
            assert V12["_bottle_gap"](q, data["target_pose"], axis, .058, .031) >= .015
    for q in np.linspace(contact["q_waypoints"][-1], hook, 101):
        assert V12["_bottle_gap"](q, data["target_pose"], axis, .058, .031) >= 0.
    for step in (reach, contact, pull):
        for q in step["q_waypoints"]:
            tcp, rot, *_ = V12["_fk"](np.array(q))
            assert (tcp + rot @ D405_OFFSET)[2] <= data["overhang_bottom_z_m"] - .070


@pytest.mark.parametrize("slot", [(.665, .200), (.675, .105), (.675, .010), (.665, -.080)])
def test_v13_loaded_release_margin_after_episode_9f4d7ae3(slot):
    data = fallen(.4206, .0477, 1.0022)
    data.update(upper_z_m=-.163, place_pose=[*slot, -.163+.089])
    for solver, release in ((V12, .026), (V13, .034)):
        result = solver["solve"](data)
        lower = next(step for step in result["plan"] if step["action"] == "lower_place")
        assert lower["center"] == pytest.approx([*slot, data["place_pose"][2] + release])
        held = result["held_object"]
        # Vertical extent of the held cylinder, including tilt along the lowering chord.
        for q in lower["q_waypoints"]:
            tcp, rot, *_ = solver["_fk"](np.array(q))
            center = tcp + rot @ held["offset_in_tcp"]
            axis = rot @ held["axis_in_tcp"]
            bottom = center[2] - abs(axis[2])*held["half_length"] - np.linalg.norm(axis[:2])*held["radius"]
            margin = bottom - .011 - data["upper_z_m"] - .015
            if solver is V13:
                assert margin > .0079
        assert margin == pytest.approx(release - .026, abs=.00003)


@pytest.mark.parametrize("x, extract", [(.4458, False), (.454, False), (.460, False), (.460001, True), (.465, True)])
def test_v9_locator_and_v14_grasp_agree_after_episode_8776e980(x, extract):
    phi = 2.6006
    # Center the fitted red label and cap pair on the observed diagonal bottle.
    axis = np.array([math.cos(phi), math.sin(phi)])
    offsets = np.r_[np.linspace(-.038, -.008, 41), np.linspace(.070, .084, 15)]
    xy = [x, .0163] + offsets[:, None]*axis
    xyz = np.column_stack((xy, np.repeat([-.380, -.408], [41, 15])))
    rgb = np.tile(np.array([190, 26, 35], dtype=np.uint8), (1, len(xyz), 1))
    cloud = xyz, np.zeros(len(xyz), dtype=int), np.arange(len(xyz))
    target, = LOCATOR_V9["_fallen_bottles"](rgb, cloud, -.440, -.185, .560, [])
    assert target["target_pose"] == pytest.approx([x, .0163, -.409])
    assert target["isolated"] and target["needs_extract"] is extract
    data = fallen(x, .0163, target["bottle_yaw_rad"])
    data.update(target_pose=target["target_pose"], upper_z_m=-.163, place_pose=[.665, .20, -.163+.089])
    result = V14["solve"](data)
    assert result["mode"] == ("extract" if extract else "transfer")
    if not extract:
        assert max(abs(q[5]) + abs(q[6]) for step in result["plan"]
                   for q in step.get("q_waypoints", [])) <= 1.45


@pytest.mark.parametrize("body_color", [(190, 26, 35), (110, 110, 110)])
def test_v10_rolled_bottle_to_v15_mid_body_pick(body_color):
    phi = math.radians(151.5)
    axis = np.array([math.cos(phi), math.sin(phi)])
    offsets = np.r_[np.repeat(np.linspace(-.065, .005, 21), 5), np.linspace(.072, .086, 15)]
    xy = [.445, .018] + offsets[:, None]*axis
    xyz = np.column_stack((xy, np.repeat([-.380, -.408], [105, 15])))
    rgb = np.full((1, len(xy), 3), body_color, dtype=np.uint8)
    rgb[0, -15:] = [190, 26, 35]
    cloud = xyz, np.zeros(len(xy), dtype=int), np.arange(len(xy))
    target, = LOCATOR_V10["_fallen_bottles"](rgb, cloud, -.440, -.185, .560, [])
    assert target["target_pose"] == pytest.approx([.445, .018, -.409])
    assert target["isolated"] and not target["needs_extract"]
    data = fallen(*target["target_pose"][:2], target["bottle_yaw_rad"])
    path = V15["solve"](data)["plan"]
    assert path[1]["center"][:2] == pytest.approx([.445, .018])
    assert path[7]["center"][2] == pytest.approx(data["place_pose"][2] + .030)


def fallen_cloud(x, y, degrees, clutter=None):
    phi = math.radians(degrees)
    axis = np.array([math.cos(phi), math.sin(phi)])
    offsets = np.r_[np.repeat(np.linspace(-.070, .032, 35), 5), np.linspace(.072, .086, 15)]
    xy = [x, y] + offsets[:, None]*axis
    xyz = np.column_stack((xy, np.repeat([-.380, -.408], [175, 15])))
    if clutter is not None:
        xyz = np.vstack((xyz, clutter))
    rgb = np.full((1, len(xyz), 3), 110, dtype=np.uint8)
    rgb[0, np.flatnonzero((offsets < -.034) | (offsets > .070))] = [190, 26, 35]
    cloud = xyz, np.zeros(len(xyz), dtype=int), np.arange(len(xyz))
    return rgb, cloud, -.440, -.185, .563, []


@pytest.mark.parametrize("locator, grasp", [
    (LOCATOR_V11, V16), (LOCATOR_V12, V16), (LOCATOR_V13, V16), (LOCATOR_V14, V18),
    (LOCATOR_V15, V19), (LOCATOR_V16, V20), (LOCATOR_V17, V20), (LOCATOR_V17, V21),
], ids=["v11-v16", "v12-v16", "v13-v16", "v14-v18", "v15-v19", "v16-v20", "v17-v20", "v17-v21"])
@pytest.mark.parametrize("x, y, degrees, strategy", [
    (.585, -.018, 63., "rake"), (.617, .111, 22.5, "pinch"),
])
def test_fallen_bottle_to_extraction(locator, grasp, x, y, degrees, strategy):
    target, = locator["_fallen_bottles"](*fallen_cloud(x, y, degrees))
    assert target["target_pose"] == pytest.approx([x, y, -.409])
    assert target["isolated"] and target["reachable"] and target["needs_extract"]
    assert "hook_y_m" not in target
    plan = grasp["solve"](fallen(*target["target_pose"][:2], target["bottle_yaw_rad"]))
    assert plan["mode"] == "extract" and plan.get("extract_strategy", "rake") == strategy


@pytest.mark.parametrize("locator, grasp, stop", [
    (LOCATOR_V14, V18, .390), (LOCATOR_V15, V19, .435), (LOCATOR_V16, V20, .435),
    (LOCATOR_V17, V20, .435), (LOCATOR_V17, V21, .435),
])
def test_exposed_end_handoff(locator, grasp, stop):
    # Neighbor returns close the center lanes but leave +70 mm clear.
    clutter = np.repeat([[.624, .009, -.340], [.624, .027, -.340]], 10, axis=0)
    inputs = fallen_cloud(.5515, -.0057, 74.9, clutter)
    old, = LOCATOR_V13["_fallen_bottles"](*inputs)
    target, = locator["_fallen_bottles"](*inputs)
    assert not old["isolated"] and target["isolated"] and target["hook_y_m"] == .0643
    data = fallen(*target["target_pose"][:2], target["bottle_yaw_rad"])
    path = grasp["solve"](dict(data, hook_y_m=target["hook_y_m"]))["extract_plan"]
    assert path[2]["center"][1] == target["hook_y_m"]
    assert path[3]["center"][:2] == pytest.approx([stop, .0293])
