"""Offline RGB-D, trajectory and mocked MCP tests for the two atomic primitives."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import auth
from api import rsi as rsi_api
from rsi.frontdesk_frames import Frame
from rsi.frontdesk_motion import FrontdeskMotion
from rsi.motion_planner import plan_pick_and_place
from rsi.perceive_3d import estimate_3d_objects
from rsi.tron2_kinematics import DachFK, LocalCollisionModel, load_scene_obstacles, solve_ik_arm
from test_frontdesk_motion import Driver, HOME, OTHER
from test_rsi_frontdesk_runner import Desk, jpeg


def _object_view(support, horizontal=False, dropout=False):
    """Analytic optical-Z of a finite cylinder and its support; no RGB or labels."""
    k = np.array([[225., 0., 120.], [0., 225., 96.], [0., 0., 1.]])
    c, s = np.cos(.6), np.sin(.6)
    t = np.array([[0, -s, c, 0], [-1, 0, 0, 0], [0, -c, -s, support+.48], [0, 0, 0, 1]])
    v, u = np.indices((192, 240))
    pixels = np.stack((u, v, np.ones_like(u))).reshape(3, -1)
    dx, dy, dz = (t[:3, :3] @ np.linalg.inv(k) @ pixels).reshape(3, 192, 240)
    depth = -.48/dz
    # Upright axis Z or horizontal axis Y; radius 30mm, length 200mm.
    dr, shift = (dz, .45) if horizontal else (dy, 0.)
    a, b = dx**2 + dr**2, -.56*dx + shift*dr
    disc = b*b - a*(.56**2 + shift**2 - .03**2)
    near = (-b - np.sqrt(np.maximum(0, disc))) / a
    if not horizontal:
        near = np.maximum(near, -.28/dz)
    hit = (disc >= 0) & (near < depth) & (a*near+b <= np.sqrt(np.maximum(0, disc)) + 1e-8)
    if horizontal:
        hit &= np.abs(dy*near) <= .1
    depth[hit] = near[hit]
    y, x = np.nonzero(hit)
    box = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
    if dropout:
        depth[hit & (v < box[1]+.42*(box[3]-box[1]))] = np.nan
    return depth, {"K": k.tolist(), "T_base_from_cam": t.tolist()}, box


class _FingerFK:
    def __init__(self, support, y):
        self.z, self.y = support, y

    def world_capsules(self, q16):
        assert len(q16) == 16
        p = np.array([.54, self.y, self.z])
        return [("finger", p, p+[0., 0., .2], .021, True)]


def _estimate(support, *, horizontal=False, dropout=False, finger_y=1.):
    depth, calibration, box = _object_view(support, horizontal, dropout)
    det = dict(name="Sample", bbox=box, confidence=.87)
    hits = estimate_3d_objects([dict(det, confidence=.2), dict(det, name="other"), det],
                               depth, calibration, [0.]*16, _FingerFK(support, finger_y), classes=["sample"])
    json.dumps(hits, allow_nan=False)
    return hits


@pytest.mark.parametrize("support,dropout", [(-.325, False), (.045, False), (-.275, True)])
def test_estimate_upright_on_observed_plane(support, dropout):
    obj, = _estimate(support, dropout=dropout)
    assert obj["id"] == "obj_0" and obj["class_name"] == "Sample"
    assert obj["orientation"] == "upright"
    assert obj["support_z_m"] == pytest.approx(support, abs=.008)
    assert obj["height_m"] == pytest.approx(.2, abs=.025)
    assert obj["length_m"] == pytest.approx(obj["height_m"])
    assert obj["radius_m"] == pytest.approx(.03, abs=.009)
    assert obj["center_m"] == pytest.approx([.56, 0, support+.10], abs=.018)


def test_estimate_horizontal_axis_and_length():
    obj, = _estimate(-.23, horizontal=True)
    assert obj["orientation"] == "horizontal"
    assert abs(np.sin(obj["yaw_rad"])) > .98  # PCA sign is arbitrary
    assert obj["length_m"] == pytest.approx(.20, abs=.035)
    assert obj["support_z_m"] == pytest.approx(-.23, abs=.01)
    x, y, z = obj["center_m"]
    assert .56-.030 <= x <= .56  # horizontal XY median lies on the visible half, not the axis
    assert [y, z] == pytest.approx([0., -.20], abs=.006)


def test_fk_excludes_gripper_but_keeps_partial_overlap():
    partial, = _estimate(-.3, finger_y=.054)
    assert .03 < partial["self_masked_fraction"] < .65
    assert partial["orientation"] == "upright"
    assert _estimate(-.3, finger_y=0.) == []


def test_estimate_image_order_and_invalid_depth():
    depth, cal, (l, t, r, b) = _object_view(-.325)
    # Clone a patch along the image row; the support plane is constant along U.
    depth[:, l+54:r+54] = depth[:, l:r]
    boxes = [[l+54, t, r+54, b], [l, t, r, b]]
    detections = [dict(name="generic", bbox=box, confidence=.91) for box in boxes]
    fk = _FingerFK(-.325, 1.)
    objs = estimate_3d_objects(detections, depth, cal, [0.]*16, fk)
    assert [(o["id"], o["bbox_px"]) for o in objs] == [("obj_0", boxes[1]), ("obj_1", boxes[0])]
    depth[:] = np.nan
    assert estimate_3d_objects(detections, depth, cal, [0.]*16, fk) == []


@pytest.mark.parametrize("frame,box,shape,support", [
    ("desk_6bottles_now", [222, 324, 259, 386], "upright", -.44),
    ("desk_6bottles_now", [421, 184, 477, 281], "upright", -.16),
    ("b3_miss", [262, 360, 346, 397], "horizontal", -.44),
])
def test_measured_depth_from_audit(frame, box, shape, support):
    root = Path("/tmp/rsi-v5-audit")
    paths = [root / name for name in (frame+".npy", "head_calibration.json", "home.json")]
    if not all(p.is_file() for p in paths):
        pytest.skip("optional local audit frames not installed")

    depth = np.load(paths[0], allow_pickle=False)
    calibration = json.loads(paths[1].read_text())
    q = json.loads(paths[2].read_text())["target_q"] + [-.783827, 0.]
    # Hand-marked XYXY boxes from matching RGB frames; no colour or model priors.
    det = dict(name="unknown", bbox=box, confidence=.9)
    obj, = estimate_3d_objects([det], depth, calibration, q, DachFK())
    assert obj["orientation"] == shape
    assert obj["support_z_m"] == pytest.approx(support, abs=.035)
    assert .13 < obj["length_m"] < .28


def test_scene_counter_from_configured_file(tmp_path, monkeypatch):
    scene = dict(frame="base_Link", static_obstacles=[dict(name="bench", center=[.5, 0, -.4],
                                                         half_extents=[.3, .6, .03])],
                 counter=dict(center_xy=[0, 0], radius_m=[.52, .67], z_m=[-.2, -.16], angle_step_rad=.1,
                              segments=3, wall_radius_m=.7, wall_z_m=-.3, wall_half_extents=[.02, .04, .14]))
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(scene))
    monkeypatch.setenv("TRON2_SAFETY_SCENE", str(path))
    boxes = load_scene_obstacles()
    assert len(boxes) == 7 and boxes[0].name == "bench"
    assert boxes[3].center == pytest.approx([(.52*np.cos(.05)+.67)/2, 0., -.18])
    assert boxes[4].center == pytest.approx([.7, 0., -.3])
    assert boxes[1].rotation_matrix[1][0] == pytest.approx(np.sin(-.1))


# Measured DACH arms at Home; head stays parked throughout transfers.
_Q_HOME = [-.6843, 1.0382, -1.0475, -1.0402, .526085, -.5214, -.5249,
           -.6919, -1.038, 1.0546, -1.0505, -.5177, -.5199, .5189, -.783827, 0.]
_LOW, _HIGH = [.4, .16, -.361], [.62, .16, -.074]
_NEAR = [.4, .03, -.361]


@pytest.fixture
def two_levels():
    return LocalCollisionModel(static_obstacles=[
        dict(name="desk", center=[.5, 0, -.47], half_extents=[.26, .55, .02], margin_m=.015),
        dict(name="shelf", center=[.72, 0, -.174], half_extents=[.16, .54, .011], margin_m=.015),
    ])


def test_home_fk_and_dynamic_obstacle_isolation(two_levels):
    m = two_levels
    poses = m.fk(_Q_HOME)
    left = poses["left_tcp"][:3, 3]
    np.testing.assert_allclose(left, [.46876318, .37412015, -.28066283], atol=1e-7)
    np.testing.assert_allclose(poses["right_tcp"][:3, 3], [.46977108, -.37038169, -.27872413], atol=1e-7)
    assert len(m.world_capsules(_Q_HOME)) == 36
    box = dict(name="intruder", center=left.tolist(), half_extents=[.03]*3, margin_m=.005)
    hit = m.check_pose(_Q_HOME, dynamic_obstacles=[box])
    assert not hit.safe and hit.min_clearance_m < 0 and "intruder" in hit.closest_pair
    assert m.check_pose(_Q_HOME).safe


@pytest.mark.parametrize("arm,i,sign", [("left", 0, 1), ("right", 7, -1)])
def test_wrist_relaxation_keeps_tcp(arm, i, sign):
    fk = DachFK()
    q = np.array(_Q_HOME)
    q[i+5:i+7] = [-.55, sign*1.05]  # Start outside the coupled-wrist limit.
    tcp = fk(q)[arm + "_tcp"]
    center = tcp[:3, 3] - .041*tcp[:3, 2]
    solution = solve_ik_arm(fk, arm, center, tcp[:3, :3], q[i:i+7], q)
    assert solution is not None and abs(solution[5:]).sum() <= 1.45
    q[i:i+7] = solution
    np.testing.assert_allclose(fk(q)[arm + "_tcp"], tcp, atol=1e-5)


def test_only_contactable_fingertips_get_exemption(two_levels):
    tips = [c for c in two_levels.world_capsules(_Q_HOME) if c[-1]]
    point = tips[1][2].tolist()
    target = dict(name="target", center=point, half_extents_or_radius_height=[.002]*3)
    allowed = two_levels.check_pose(_Q_HOME, contactable=[target])
    assert allowed.safe and allowed.recommended_speed_scale == .35 and allowed.max_gripper_force == 40
    obstacle = dict(name="box", center=point, half_extents=[.002]*3, margin_m=0.)
    veto = two_levels.check_pose(_Q_HOME, dynamic_obstacles=[obstacle])
    assert not veto.safe and veto.min_clearance_m == pytest.approx(-.017 - .005)


# Independent DACH joint fixtures: 0.35 mm support gap, then 45 mm vertical lift.
@pytest.mark.parametrize("q0,q1", [
    pytest.param([-.02870086, .50367837, -.98948127, -1.55553052, .32070064, -.41238619, .90963218],
                 [-.02928618, .55703728, -.97462607, -1.76083088, .33805358, -.25582894, .95220443],
                 id="upright"),
    pytest.param([-1.5031565, .33389856, -2.43348088, -1.45386784, -1.38918333, -.74539816, -.13640038],
                 [-1.64219549, .3255911, -2.49368923, -1.55551322, -1.29555802, -.74539816, -.1473121],
                 id="horizontal"),
])
def test_support_exception_only_for_clearing_lift(two_levels, q0, q1):
    held = dict(arm="left", shape="cylinder", axis_in_tcp=[1, 0, 0], offset_in_tcp=[0, 0, -.041],
                radius=.031, half_length=.089)
    a, b = q0 + _Q_HOME[7:], q1 + _Q_HOME[7:]
    start = two_levels.check_pose(a, holding=held)
    assert not start.safe and start.kind == "held_object_collision" and "desk" in start.closest_pair
    assert start.min_clearance_m == pytest.approx(-.01465, abs=.0001)
    lift = two_levels.check_trajectory([a, b], holding=held)
    assert lift.safe and lift.min_clearance_m > 0
    for path in ([a, a], [b, a], [a, b, a, b]):
        assert not two_levels.check_trajectory(path, holding=held).safe


def _item(center, flat=False, name="target"):
    height = .062 if flat else .178
    return dict(id=name, class_name="bottle", confidence=.95, center_m=list(center),
                support_z_m=center[2]-height/2, height_m=height, radius_m=.031, length_m=.178,
                orientation="horizontal" if flat else "upright", yaw_rad=2.2 if flat else 0.,
                bbox_px=[10, 20, 60, 90], self_masked_fraction=0.)


def test_parked_finger_exemption_is_dynamic_and_arm_specific(two_levels):
    point = [.582, -.393, -.351]  # Inside the 5 mm buffer at the parked right fingertip.
    box = dict(name="parked", center=point, half_extents=[.031, .031, .089])
    hit = two_levels.check_pose(_Q_HOME, dynamic_obstacles=[box])
    assert not hit.safe and hit.closest_pair == ("finger_R_b_tip", "parked")
    assert not two_levels.check_pose(_Q_HOME, dynamic_obstacles=[box], active_arm="right").safe
    assert two_levels.check_pose(_Q_HOME, dynamic_obstacles=[box], active_arm="left").safe
    fixed = LocalCollisionModel([*two_levels.static_obstacles, box])
    assert not fixed.check_pose(_Q_HOME, active_arm="left").safe
    moved = _Q_HOME.copy()
    moved[7] += .01
    assert not two_levels.check_trajectory([_Q_HOME, moved], active_arm="left", dynamic_obstacles=[box]).safe

    plan = plan_pick_and_place(two_levels, _Q_HOME, arm="left", pick=dict(_item(_LOW), radius_m=.038),
                               place={"center_m": _NEAR}, obstacles=[_item(point, name="parked")])
    assert plan["ok"] and plan["min_clearance_m"] > 0, plan


def test_occupied_destination_rejected(two_levels):
    result = plan_pick_and_place(two_levels, _Q_HOME.copy(), pick=_item(_LOW), place={"center_m": _NEAR},
                                 obstacles=[_item(_NEAR, name="occupied")])
    assert result["ok"] is False and result["reason"] == "blocked_by"
    assert result["blocked_by"] and not result.get("steps")


def test_static_obstruction_below_release_height(two_levels):
    # The held object clears the lip by 25 mm, but the released object would intersect it.
    lip = dict(name="lip", center=[.4, .03, -.4475], half_extents=[.009, .009, .0025])
    model = LocalCollisionModel([*two_levels.static_obstacles, lip])
    result = plan_pick_and_place(model, _Q_HOME, pick=_item(_LOW), place={"center_m": _NEAR})
    assert not result["ok"] and result["reason"] == "blocked_by" and "lip" in result["blocked_by"]


@pytest.mark.parametrize("source,dest,flat,neighbor", [
    pytest.param(_LOW, _NEAR, False, [.4, -.18, -.361], id="neighbors"),
    pytest.param(_HIGH, _LOW, False, None, id="upper-low"),
    pytest.param(_LOW, _HIGH, False, None, id="low-upper"),
    pytest.param([.53, -.398, -.361], [.4, -.16, -.361], False, None, id="far-right"),
    pytest.param([.4, .16, -.419], _NEAR, True, None, id="horizontal-upright"),
])
def test_general_transfer_sweeps(two_levels, source, dest, flat, neighbor):
    m = two_levels
    obstacles = [_item(neighbor, name="nearby")] if neighbor else []
    dynamic = [dict(name="nearby", center=neighbor, half_extents=[.031, .031, .089],
                    margin_m=.005)] if neighbor else []
    plan = plan_pick_and_place(m, _Q_HOME.copy(), pick=_item(source, flat),
                               place={"center_m": list(dest)}, obstacles=obstacles)
    json.dumps(plan, allow_nan=False)
    assert plan["ok"] is True, plan
    assert plan["min_clearance_m"] > 0
    arm = plan["arm"]
    assert arm == ("right" if source[1] < 0 else "left")
    held = plan["held_object"]
    assert held["arm"] == arm and held["shape"] == "cylinder"
    assert held["half_length"] == pytest.approx(.089) and held["radius"] == pytest.approx(.031)
    i = 0 if arm == "left" else 7
    previous = _Q_HOME
    assert plan["contactable_pick"]["center"] == pytest.approx(source)
    assert plan["contactable_place"]["center"] == pytest.approx(dest)
    assert held["axis_in_tcp"] == [1, 0, 0] and held["offset_in_tcp"] == [0, 0, -.041]
    phases = []
    for step in plan["steps"]:
        stage = step["action"]
        if not phases or phases[-1] != stage or stage == "grasp":
            phases.append(stage)
        rows, via = step["q_waypoints"], step["via_waypoints"]
        assert 2 <= len(rows) <= 64 and rows[0] == previous
        assert 1 <= len(via) <= 3 and via[-1] == rows[-1]
        remaining = iter(rows[1:])
        assert all(q in remaining for q in via)
        q = np.asarray(rows)
        assert q.shape == (len(rows), 16) and np.max(abs(np.diff(q, axis=0))) <= .0750001
        assert np.all(abs(q[:, i+5]) + abs(q[:, i+6]) <= 1.450001)
        assert all(r[:i] + r[i+7:] == _Q_HOME[:i] + _Q_HOME[i+7:] for r in rows)
        if stage == "carry":
            overlay = {"holding": held}
            release = m.fk(rows[-1])[arm + "_tcp"]
        else:
            key = "contactable_place" if stage == "retreat" else "contactable_pick"
            overlay = {"contactable": [plan[key]]}
        for path in (rows, [previous, *via]):
            result = m.check_trajectory(path, dynamic_obstacles=dynamic, **overlay)
            assert result.safe and result.min_clearance_m > 0, (stage, result)
        previous = rows[-1]
        if stage == "grasp":
            grasp = m.fk(previous)[arm + "_tcp"]
    assert phases == ["approach", "grasp", "carry", "retreat"] and previous == _Q_HOME
    for tcp, point in [(grasp, source), (release, np.add(dest, [0, 0, .030]))]:
        np.testing.assert_allclose(tcp[:3, 3] - .041*tcp[:3, 2], point, atol=.001)
    assert abs(grasp[2, 0]) == pytest.approx(0. if flat else 1., abs=.005)
    if flat:
        assert grasp[:2, 0] @ [np.cos(2.2), np.sin(2.2)] > .999
    assert release[2, 0] == pytest.approx(1., abs=.005)


@pytest.mark.parametrize("stand_up", [False, True], ids=["inverted-pull", "cap-up"])
def test_directed_horizontal_transfer(two_levels, stand_up):
    # Match the measured support height without depending on a recorded scene.
    model = LocalCollisionModel([
        dict(name="desk", center=[.5, 0., -.46], half_extents=[.26, .55, .02], margin_m=.015),
        two_levels.static_obstacles[1],
    ])
    under, clear = [.6057, .0498, -.4093], [.430, .080, -.4093]
    source, yaw = (clear, -1.5708) if stand_up else (under, -.5469)
    pick = dict(_item(source, flat=True), yaw_rad=yaw, radius_m=.0307, length_m=.168,
                height_m=.0614, support_z_m=-.44)
    place = (dict(center_m=[.580, .160, -.356]) if stand_up else
             dict(center_m=clear, orientation="horizontal", yaw_rad=-1.5708))
    plan = plan_pick_and_place(model, _Q_HOME, pick=pick, place=place)
    assert plan["ok"] and plan["min_clearance_m"] > 0, plan
    held = plan["held_object"]
    axis = held["axis_in_tcp"]
    assert np.linalg.norm(axis) == pytest.approx(1., abs=1e-8)
    if stand_up:
        assert axis == pytest.approx([1., 0., 0.])
    else:
        assert axis[0] < 0 and axis[2] < -.4  # Inverted roll and a nonvertical approach.
        assert plan["contactable_place"]["half_extents_or_radius_height"] == pytest.approx(
            [.0307, .084, .0307], abs=1e-6)
    for step in plan["steps"]:
        stage, rows = step["action"], step["q_waypoints"]
        if stage == "carry":
            overlay = {"holding": held}
            release = model.fk(rows[-1])[plan["arm"] + "_tcp"]
        else:
            key = "contactable_place" if stage == "retreat" else "contactable_pick"
            overlay = {"contactable": [plan[key]]}
        if stage == "grasp":
            grasp = model.fk(rows[-1])[plan["arm"] + "_tcp"]
        for path in (rows, [rows[0], *step["via_waypoints"]]):
            assert model.check_trajectory(path, **overlay).safe
    # A flipped cylinder is geometrically identical, but its cap points down.
    assert (grasp[:3, :3] @ axis) @ [np.cos(yaw), np.sin(yaw), 0.] > .999
    assert (release[:3, :3] @ axis) @ ([0., 0., 1.] if stand_up else [0., -1., 0.]) > .999
    for tcp, point in [(grasp, source), (release, np.add(place["center_m"], [0., 0., .030]))]:
        np.testing.assert_allclose(tcp[:3, 3] + tcp[:3, :3] @ held["offset_in_tcp"], point, atol=.001)


def test_horizontal_to_upright_requires_explicit_flip(two_levels):
    # With this end directed the other way, the left arm can only reach a reversed grasp.
    pick = dict(_item([.430, .080, -.4093], flat=True), yaw_rad=np.pi-1.5708, radius_m=.0307, length_m=.168)
    place = dict(center_m=[.580, .160, -.356])
    assert not plan_pick_and_place(two_levels, _Q_HOME, arm="left", pick=pick, place=place)["ok"]
    flipped = plan_pick_and_place(two_levels, _Q_HOME, arm="left", pick=dict(pick, allow_flip=True), place=place)
    assert flipped["ok"], flipped


def test_horizontal_drop_checks_swept_volume(two_levels):
    dest = [.430, .080, -.4193]
    # The pin clears the 5 mm buffer at both endpoints but not halfway down.
    pin = dict(id="pin", center_m=[.4662, .08, -.4043], radius_m=.001, height_m=.002)
    plan = plan_pick_and_place(two_levels, _Q_HOME, pick=dict(_item([.6057, .0498, -.4193], flat=True),
                               yaw_rad=-.5469, radius_m=.0307, length_m=.168),
                               place=dict(center_m=dest, orientation="horizontal", yaw_rad=-np.pi/2),
                               obstacles=[pin])
    assert not plan["ok"] and "pin" in plan["blocked_by"]


# Online boundary: real executor and router, fake MCP admission and ACP receipts.
def _execution_plan(arm="right", radius=.031, horizontal=False):
    # Two approaches and a split first MoveJ exercise both dense and sparse guard checks.
    steps, previous = [], HOME.copy()
    actions = ["approach"] * 2 + ["grasp"] + ["carry"] * 4 + ["retreat"] * 2
    for i, action in enumerate(actions, 1):
        q = HOME.copy()
        q[0 if arm == "left" else 7] = .01 * min(i, len(actions) - i)
        rows = [previous, [(a+b)/2 for a, b in zip(previous, q)], q]
        steps.append(dict(action=action, q_waypoints=rows, via_waypoints=rows[1:] if i == 1 else [q]))
        previous = q
    length = .18
    h = 2*radius if horizontal else length
    pick = dict(id="obj_0", class_name="container", confidence=.94, support_z_m=-.32,
                center_m=[.43, -.10, -.32+h/2], radius_m=radius, height_m=h, length_m=length,
                orientation="horizontal" if horizontal else "upright", yaw_rad=0.,
                bbox_px=[85, 32, 119, 147], self_masked_fraction=0.)
    place = dict(center_m=[.51, .04, -.29], release_clearance_m=.030)
    dest = dict(name=pick["id"], center=place["center_m"].copy(), max_gripper_force=40,
                approach_speed_scale=.35, half_extents_or_radius_height=[radius, length])
    source = dict(dest, center=pick["center_m"].copy())
    if horizontal:
        source["half_extents_or_radius_height"] = [length/2, radius, radius]
    held = dict(arm=arm, shape="cylinder", radius=radius, half_length=length/2,
                offset_in_tcp=[0., 0., -.041], axis_in_tcp=[1., 0., 0.])
    return dict(ok=True, arm=arm, pick=pick, place=place, contactable_pick=source,
                contactable_place=dest, held_object=held, steps=steps, min_clearance_m=.02, planning_ms=1.)


@pytest.mark.parametrize("fault", [None, "axis", "bounds"])
async def test_general_pitched_horizontal_release(fault):
    d, plan = Driver(), _execution_plan(horizontal=True)
    d.arm = plan["arm"]
    plan["place"].update(orientation="horizontal", yaw_rad=-np.pi/2)
    # Within the executor tolerance but outside the Driver tolerance until normalized.
    plan["held_object"]["axis_in_tcp"] = [-.8 * 1.0000005, 0., -.6 * 1.0000005]
    dest = plan["contactable_place"]
    dest["half_extents_or_radius_height"] = [.031, .09, .031]
    if fault:
        if fault == "axis":
            plan["held_object"]["axis_in_tcp"][2] = -.5
        else:
            dest["half_extents_or_radius_height"] = [.09, .031, .031]
        with pytest.raises(RuntimeError):
            await d.motion.execute_general(plan, dry_run=False, telemetry=d.telemetry)
        assert not d.motors and not d.checks
        return
    await d.motion.execute_general(plan, dry_run=False, telemetry=d.telemetry)
    assert d.telemetry["gripper_trajectory"]["released_at_end"] and d.q == HOME
    sent = next(c["holding"] for c in d.checks if c.get("holding"))
    assert sent["axis_in_tcp"] == pytest.approx([-.8, 0., -.6], rel=0., abs=1e-12)
    assert any(c.get("objects") == [dest] for c in d.checks)


async def test_general_preflight_only_checks_each_dense_path_and_movej_chord():
    d, plan = Driver(), _execution_plan(horizontal=True)
    d.arm = "right"
    await d.motion.execute_general(plan, dry_run=True, telemetry=d.telemetry)
    assert not d.motors and all(a in ("status", "info", "check_safety") for _, a in d.calls)
    assert [len(c["q_waypoints"]) for c in d.checks] == [3, 2, 2] + [3, 2]*8
    assert all(c["objects"] == [plan["contactable_pick"]] for c in d.checks[:7])
    assert all(c["holding"] == plan["held_object"] for c in d.checks[7:15])
    assert all(c["objects"] == [plan["contactable_place"]] for c in d.checks[15:])


@pytest.mark.parametrize("fault", ["collision", "parked", "head", "via", "arm", "payload", "order", "home", "loaded"])
async def test_general_rejects_before_any_scene_change_or_command(fault):
    d, plan = Driver(fault), _execution_plan()
    d.arm = "right"
    step = plan["steps"][3]
    if fault in ("parked", "head"):
        step["q_waypoints"][1][0 if fault == "parked" else 14] += .01
    elif fault == "via":
        step["via_waypoints"] = [step["q_waypoints"][1]]
    elif fault == "arm":
        plan["held_object"]["arm"] = "left"
    elif fault == "payload":
        plan["contactable_place"]["center"][0] += .1
    elif fault == "order":
        step["action"] = "grasp"
    elif fault == "home":
        plan["steps"][-1]["q_waypoints"][-1][7] += .01
    elif fault == "loaded":
        d.gap = 44.
    with pytest.raises(RuntimeError):
        await d.motion.execute_general(plan, dry_run=False, telemetry=d.telemetry)
    assert not d.motors and all(a in ("status", "info", "check_safety") for _, a in d.calls)
    if fault == "collision":  # Fake vetoes check 9: the first loaded MoveJ, not the dense path.
        assert len(d.checks) == 9 and len(d.checks[-1]["q_waypoints"]) == 2
        assert d.telemetry["safety_aborts"][0]["kind"] == "external_collision"


@pytest.mark.parametrize("arm,radius,close,band", [("left", .026, 16, [20, 58]), ("right", .031, 22, [26, 68])])
async def test_general_verified_grip_and_release(arm, radius, close, band):
    d = Driver()
    d.arm, d.held_gap = arm, 34.362
    plan = _execution_plan(arm, radius, horizontal=arm == "left")
    await d.motion.execute_general(plan, dry_run=False, telemetry=d.telemetry)
    assert [(s, a["side"], a["opening_mm"], a["hold_band_mm"]) for s, t, a in d.motors if t == "gripper"][-2:] == [
        ("grasp", arm, close, band), ("release", arm, 76., [73., 79.])]
    trajectory = d.telemetry["gripper_trajectory"]
    assert trajectory["lift_samples"] == pytest.approx([.034362]*4) and trajectory["released_at_end"]
    assert not d.telemetry["operator_required"] and not d.telemetry["safety_aborts"]
    assert d.status["holding"] is None and d.status["contactable"] == [OTHER] and d.q == HOME


async def test_general_stuck_release_retains_holding_and_stops():
    d = Driver()
    d.arm, d.gap = "right", 76.
    d.held_gap = d.open_gap = 74.  # Inside both bands: the jaw never opened.
    with pytest.raises(RuntimeError, match="jaw did not open"):
        await d.motion.execute_general(_execution_plan(radius=.038), dry_run=False, telemetry=d.telemetry)
    assert d.motors[-1][:2] == ("release", "gripper") and d.status["holding"] is not None
    assert d.telemetry["operator_required"] and not d.telemetry["gripper_trajectory"]["released_at_end"]


async def test_general_detects_slip_before_the_next_carry_command():
    d = Driver()
    d.arm = "right"

    async def slip(tool, **args):
        reply = await d.call(tool, **args)
        if tool == "arm_control" and args.get("action") == "move" and d.status["holding"]:
            d.gap += 5.  # Still in the commanded band, but no longer at the verified width.
        return reply

    d.motion.call = slip
    with pytest.raises(RuntimeError, match="slipped"):
        await d.motion.execute_general(_execution_plan(), dry_run=False, telemetry=d.telemetry)
    assert [s for s, _, _ in d.motors if s == "carry"] == ["carry"]
    assert d.telemetry["operator_required"] and d.status["holding"] is not None


_PERCEIVE = "/api/rsi/perceive"
_PICK_PLACE = "/api/rsi/pick-and-place"


@pytest.fixture
def primitive_api(tmp_path, monkeypatch):
    from rsi import motion_planner, tron2_kinematics

    desk = Desk(tmp_path)
    driver, runtime = desk.driver, desk.runtime
    driver.arm, driver.gap, driver.held_gap = "right", 76., 34.362
    # No active solver or remote peer is needed for either primitive.
    desk.registry.pop("vis")
    desk.registry.pop("act")
    desk.registry["camera"] = dict(online=True, tools=["vop"])
    desk.registry["peer"] = dict(online=True, tools=["vop"], transport="peer")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "core.db"))
    monkeypatch.setenv("RSI_FRAME_ROOT", str(tmp_path))
    monkeypatch.setenv("RSI_FRONTDESK_HOME_FILE", str(desk.home))
    monkeypatch.setattr(auth, "_auth_enabled", True)
    monkeypatch.setattr(auth, "_token", "primitive-test")
    monkeypatch.setattr(rsi_api, "get_runtime", lambda: runtime)
    monkeypatch.setattr(tron2_kinematics, "load_scene_obstacles", lambda: [])
    plan = _execution_plan()
    body = dict(pick=plan["pick"], place=plan["place"], arm="right", obstacles=[])

    def planned(model, q_start, **request):
        assert list(q_start) == HOME and request == body
        return _execution_plan()

    monkeypatch.setattr(motion_planner, "plan_pick_and_place", planned)
    # Expose the real executor telemetry to the fake ACP driver outside a desk episode.
    execute = FrontdeskMotion.execute_general

    async def observe(motion, plan, *, dry_run, telemetry):
        driver.telemetry = telemetry
        await execute(motion, plan, dry_run=dry_run, telemetry=telemetry)

    async def mcp(mid, tool, args):
        if tool == "vop":
            assert mid == "camera" and args["action"] == "recognize_by_photo" and args["confidence"] == .55
            desk.calls.append((mid, tool, args["action"]))
            return dict(ok=True, objects=[], latency_ms=7, image_size=[320, 240])
        if driver.telemetry.get("stages"):
            driver.stage = driver.telemetry["stages"][-1]
        return await desk.call(mid, tool, args)

    monkeypatch.setattr(FrontdeskMotion, "execute_general", observe)
    runtime.loader.call = mcp
    app = FastAPI()
    app.middleware("http")(auth.auth_middleware)
    app.include_router(rsi_api.router, prefix="/api")
    try:
        with TestClient(app, headers={"Authorization": "Bearer primitive-test"}) as client:
            yield client, desk, body
    finally:
        desk.ledger.close()


def test_primitive_api_auth_confirmation_and_lock(primitive_api, monkeypatch):
    client, desk, body = primitive_api
    token = client.headers.pop("Authorization")
    assert client.post(_PERCEIVE, json={}).status_code == 401
    assert client.post(_PICK_PLACE, json=body).status_code == 401
    client.headers["Authorization"] = token
    live = dict(body, dry_run=False)
    for patch in ({"dry_run": False}, {"confirm_operator_present": "yes"}, {"dry_run": 0}, {"arm": "both"}, {"steps": []}):
        assert client.post(_PICK_PLACE, json={**body, **patch}).status_code == 422
    with client.portal.wrap_async_context_manager(desk.runtime._mutating):
        assert client.post(_PICK_PLACE, json=body).status_code == 409
        assert client.post(_PERCEIVE, json={}).status_code == 409
    monkeypatch.setattr(auth, "_auth_enabled", False)
    assert client.post(_PICK_PLACE, json=dict(live, confirm_operator_present=True)).status_code == 409
    assert not desk.calls


def test_perceive_api_uses_live_bindings_and_one_rgbd_frame(primitive_api):
    client, desk, _ = primitive_api
    depth = io.BytesIO()
    np.save(depth, np.full((240, 320), .8, dtype=np.float32))
    cal = dict(K=[[260., 0, 160], [0, 260., 120], [0, 0, 1]],
               T_base_from_cam=[[1, 0, 0, .46], [0, -1, 0, .1], [0, 0, -1, .48], [0, 0, 0, 1]])
    frame = Frame(jpeg(Image.new("RGB", (320, 240))), depth.getvalue(), cal)
    desk.runtime.frame_provider = lambda label: desk.captures.append(label) or frame
    assert client.post(_PERCEIVE, json={"confidence": 1.1}).status_code == 422
    reply = client.post(_PERCEIVE, json={"classes": ["container"], "confidence": .55})
    assert reply.status_code == 200, reply.text
    data = reply.json()
    assert data["objects"] == [] and data["frame_size"] == [320, 240] and data["vop_latency_ms"] == 7
    assert data["joints_q"] == HOME and len(desk.captures) == 1 and not desk.driver.motors
    assert desk.calls.count(("camera", "vop", "recognize_by_photo")) == 1
    desk.registry["extra"] = dict(online=True, tools=["vop"])
    assert client.post(_PERCEIVE, json={}).status_code == 502


def test_pick_place_api_defaults_to_preflight_then_confirms_home_and_motion(primitive_api):
    client, desk, body = primitive_api
    preview = client.post(_PICK_PLACE, json=body).json()
    assert preview["ok"] and preview["dry_run"] and not preview["telemetry"]["mutated"]
    assert len(desk.driver.checks) == 19 and not desk.driver.motors
    reply = client.post(_PICK_PLACE, json=dict(body, dry_run=False, confirm_operator_present=True))
    assert reply.status_code == 200, reply.text
    done = reply.json()
    assert done["ok"] and not done["dry_run"] and done["telemetry"]["mutated"]
    assert done["telemetry"]["gripper_trajectory"]["released_at_end"]
    assert desk.driver.q == HOME and not desk.runtime._operator_pause


@pytest.mark.parametrize("fault", ["digest", "drift", "calibration", "hard_latch", "miss"])
def test_pick_place_api_refuses_unsafe_start_or_pauses_after_fault(primitive_api, fault):
    client, desk, body = primitive_api
    d = desk.driver
    if fault == "digest":
        desk.home_digest = "0"*64
    elif fault == "drift":
        d.q = [.04, *HOME[1:]]
    elif fault == "calibration":
        d.status["calibration_verified"] = False
    elif fault == "hard_latch":
        d.status.update(recovery="hard_latch", manual_unload_required=True)
    else:
        d.held_gap = 25.9
    assert client.post(_PICK_PLACE, json=dict(body, dry_run=False, confirm_operator_present=True)).status_code == 409
    if fault == "miss":
        assert d.motors[-1][:2] == ("grasp", "gripper") and d.status["holding"] is None
    else:
        assert not d.motors
    if fault in ("miss", "hard_latch"):
        assert desk.runtime._operator_pause
        assert client.post(_PICK_PLACE, json=body).status_code == 409


def test_rejected_plan_does_not_start_execution(primitive_api, monkeypatch):
    client, desk, body = primitive_api
    monkeypatch.setattr("rsi.motion_planner.plan_pick_and_place", lambda *a, **k: dict(ok=False, reason="blocked"))
    reply = client.post(_PICK_PLACE, json=dict(body, dry_run=False, confirm_operator_present=True)).json()
    assert not reply["ok"] and not reply["telemetry"]["mutated"]
    assert not desk.driver.motors and not desk.driver.checks
