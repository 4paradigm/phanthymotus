"""CPU-only pinhole fixtures: independent calibrated ray/solid intersections."""
import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from solver import solve


LOW, HIGH = -.440, -.175
RED = (190, 26, 35)
BLUE = (18, 65, 179)
GRAY = (82, 82, 82)
SMALL = (.410, .17, LOW, .18, .030, RED)
BIG = (.43, .005, LOW, .23, .032, BLUE)
SLOT = [.64, .105]


def render(tmp_path, *objects, shelf=True, hole=False):
    k = np.array([[390., 0, 320], [0, 390., 240], [0, 0, 1.]])
    c, s = math.cos(.82), math.sin(.82)
    t = np.array([[0, -s, c, .13], [-1, 0, 0, .03], [0, -c, -s, .31], [0, 0, 0, 1]])
    v, u = np.indices((480, 640))
    rays = t[:3, :3] @ np.linalg.inv(k)
    dx, dy, dz = (r[0]*u + r[1]*v + r[2] for r in rays)
    ox, oy, oz = t[:3, 3]
    z = (LOW-oz) / dz
    color = np.full((*z.shape, 3), 130, dtype=np.uint8)
    plane = (HIGH-oz) / dz
    if shelf:
        mask = (ox + plane*dx >= .56)
        z[mask] = plane[mask]
        color[mask] = 210
    for x, y, table, height, radius, fill in objects:
        a = dx*dx + dy*dy
        b = dx*(ox-x) + dy*(oy-y)
        for r, top in [(radius, .72*height), (.024, .83*height), (.015, height)]:
            disc = b*b - a*((ox-x)**2 + (oy-y)**2 - r*r)
            near = (-b-np.sqrt(np.maximum(disc, 0))) / a
            far = (-b+np.sqrt(np.maximum(disc, 0))) / a
            hit = np.maximum(near, (table + top - oz) / dz)
            mask = (disc >= 0) & (hit < z) & (hit <= far)
            z[mask] = hit[mask]
            color[mask] = fill
    if hole:
        z[np.hypot(ox+plane*dx-SLOT[0], oy+plane*dy-SLOT[1]) < .035] = np.nan
    rng = np.random.default_rng(11)
    z += rng.normal(0, .00045, z.shape)
    z[rng.random(z.shape) < .016] = np.nan
    path, depth = tmp_path / "frame.png", tmp_path / "depth.npy"
    Image.fromarray(color).save(path)
    np.save(depth, z.astype("f"))
    return {"frame": {"path": str(path), "depth_path": str(depth)},
            "calibration": {"K": k.tolist(), "T_base_from_cam": t.tolist()}}


def check(data, **updates):
    result = solve(dict(data, **updates))
    json.dumps(result, allow_nan=False)
    return result


def test_mixed_targets_occupied_and_reserved(tmp_path):
    full = (.63, .20, HIGH, .23, .032, GRAY)
    data = render(tmp_path, SMALL, BIG, full)
    result = check(data, reserved_slots_xy_m=[[.64, .102]])
    assert len(result["candidates"]) == 2
    assert result["occupied_slots"] == [[.63, .2], SLOT]
    assert result["place_pose"][:2] == [.64, .01]
    assert result["place_pose"][2] == HIGH + result["bottle_height_m"]/2
    for c, obj in zip(sorted(result["candidates"], key=lambda c: c["bottle_height_m"]), [SMALL, BIG]):
        x, y, table, h, r, _ = obj
        assert c["target_pose"] == pytest.approx([x, y, table+h/2], abs=.0025)
        assert c["bottle_radius_m"] == pytest.approx(r, abs=.002)
        assert c["bottle_height_m"] == pytest.approx(h, abs=.003)


@pytest.mark.parametrize("obj", [SMALL, BIG, (.64, .105, HIGH, .23, .032, GRAY)])
def test_post_check_measured_not_echoed(tmp_path, obj):
    x, y, table, h, r, _ = obj
    args = dict(render(tmp_path, obj), mode="verify", bottle_height_m=h, bottle_radius_m=r)
    result = check(args, verify_pose=[x+.015, y, table+h/2])
    assert result["status"] == "verified" and result["upright"]
    assert result["target_pose"] == pytest.approx([x, y, table+h/2], abs=.003)
    result = check(args, verify_pose=[x+.05, y, table+h/2])
    assert result["status"] == "not_verified" and result["target_pose"] is None


@pytest.mark.parametrize("clutter", [False, True])
def test_reverse_needs_visible_empty_low_spot(tmp_path, clutter):
    placed = (.64, .105, HIGH, .18, .03, RED)
    data = render(tmp_path, placed, *([SMALL] if clutter else []))
    result = check(data, mode="verify", verify_pose=[.64, .105, HIGH+.09],
                   bottle_height_m=.18, bottle_radius_m=.03, return_xy_m=[.41, .17])
    assert result["upright"] and result["return_free"] is not clutter


@pytest.mark.parametrize("case", ["missing", "hole", "outside", "obstacle", "reserved"])
def test_no_blind_placement(tmp_path, case):
    objects = [SMALL]
    if case == "obstacle":
        objects.append((.64, .105, HIGH, .05, .04, GRAY))
    data = render(tmp_path, *objects, shelf=case != "missing", hole=case == "hole")
    result = check(data, slots_xy_m=[[.65, 1.5] if case == "outside" else SLOT],
                   reserved_slots_xy_m=[[.65, .07]] if case == "reserved" else [])
    assert result["status"] == "no_slot" and result["target_pose"] is None
    assert result["occupied_slots"] or result["unknown_slots"]


def test_fallen_and_clutter(tmp_path):
    fallen = [(.38+i*.02, .1, LOW, .063, .031, BLUE) for i in range(9)]
    result = check(render(tmp_path, *fallen, (.43, -.02, LOW, .175, .03, (193, 126, 45))))
    assert result["status"] == "no_target" and not result["candidates"]
    result = check(render(tmp_path, SMALL, (.41, .10, LOW, .06, .028, GRAY)))
    assert result["status"] == "blocked" and not result["candidates"][0]["isolated"]


def test_lip_requires_strict_clearance_and_no_tall_pull(tmp_path):
    data = render(tmp_path, SMALL)
    assert check(data, overhang_x_m=.44)["target_pose"]
    assert check(data, overhang_x_m=.44, overhang_bottom_z_m=-.215)["status"] == "blocked"
    assert check(render(tmp_path, BIG), overhang_x_m=.46)["status"] == "blocked"


def test_invalid_depth_does_not_silently_downgrade(tmp_path):
    data = render(tmp_path, SMALL)
    np.save(data["frame"]["depth_path"], np.ones((40, 40)))
    with pytest.raises(ValueError, match="aligned"):
        solve(data)
    data["calibration"]["T_base_from_cam"][1][0] = 1
    with pytest.raises(ValueError, match="transform"):
        solve(data)


def outline(tmp_path, height, fill):
    data = render(tmp_path)
    del data["frame"]["depth_path"]
    k = np.array(data["calibration"]["K"])
    t = np.array(data["calibration"]["T_base_from_cam"])
    def pixel(z):
        p = k @ t[:3, :3].T @ ([.47, .03, z] - t[:3, 3])
        return [round(float(x / p[2])) for x in p[:2]]
    image = Image.open(data["frame"]["path"])
    draw = ImageDraw.Draw(image)
    u, base = pixel(LOW)
    v, top = pixel(LOW+height)
    draw.polygon([(u-15, base), (u+15, base), (v+15, top+12), (v+8, top),
                  (v-8, top), (v-15, top+12)], outline="#333333", width=3)
    if fill:
        draw.rectangle((v-8, top, v+8, top+9), fill=fill)
        draw.rectangle((v-15, top+27, v+15, top+38), fill=fill)
    image.save(data["frame"]["path"])
    return data


@pytest.mark.parametrize("height,fill", [(.18, RED), (.23, BLUE), (.23, None)])
def test_rgb_cap_label_or_clear_outline(tmp_path, height, fill):
    result = check(outline(tmp_path, height, fill))
    assert result["method"] == "rgb_plane"
    assert result["target_pose"] == pytest.approx([.47, .03, LOW+height/2], abs=.004)
    assert result["place_pose"][:2] == [.63, .2]


@pytest.mark.parametrize("obj", [SMALL, BIG])
def test_rgb_tangent_correction_but_no_assumed_shelf(tmp_path, obj):
    args = render(tmp_path, obj, shelf=False)
    del args["frame"]["depth_path"]
    result = check(args)
    assert result["status"] == "no_slot" and len(result["unknown_slots"]) == 4
    candidate, = result["candidates"]
    assert candidate["target_pose"] == pytest.approx([*obj[:2], LOW+obj[3]/2], abs=.005)


def test_rgb_upper_occupied_and_post_check(tmp_path):
    obj = (.64, .105, HIGH, .23, .032, BLUE)
    args = render(tmp_path, SMALL, obj)
    del args["frame"]["depth_path"]
    result = check(args, slots_xy_m=[SLOT])
    assert result["status"] == "no_slot" and result["occupied_slots"] == [SLOT]
    result = check(args, mode="verify", verify_pose=[*SLOT, HIGH+.115], bottle_height_m=.23, bottle_radius_m=.032)
    assert result["upright"] and SLOT in result["occupied_slots"]


def test_visible_obstruction_despite_background_depth(tmp_path):
    args = render(tmp_path, SMALL)
    depth = np.load(args["frame"]["depth_path"])
    args = render(tmp_path, SMALL, (*SLOT, HIGH, .23, .032, BLUE))
    np.save(args["frame"]["depth_path"], depth)
    result = check(args, slots_xy_m=[SLOT])
    assert result["status"] == "no_slot" and result["unknown_slots"] == [SLOT]


@pytest.mark.parametrize("h,r,fill", [(.155, .026, RED), (.2, .035, RED), (.21, .028, BLUE), (.245, .036, GRAY)])
def test_bottle_envelopes(tmp_path, h, r, fill):
    result = check(render(tmp_path, (.42, .1, LOW, h, r, fill)))
    assert result["bottle_height_m"] == pytest.approx(h, abs=.001)
    assert result["bottle_radius_m"] == pytest.approx(r, abs=.002)


def test_fallen_does_not_verify_and_unreachable_does_not_win(tmp_path):
    data = render(tmp_path, (.42, .1, LOW, .06, .03, RED))
    result = check(data, mode="verify", verify_pose=[.42, .1, LOW+.09], bottle_height_m=.18, bottle_radius_m=.03)
    assert not result["upright"] and result["status"] == "not_verified"
    result = check(render(tmp_path, SMALL, (.45, -.13, LOW, .23, .032, BLUE)))
    assert len(result["candidates"]) == 2
    assert result["target_pose"][:2] == pytest.approx(SMALL[:2], abs=.003)


def test_rgb_clutter_blocks_flank(tmp_path):
    args = render(tmp_path, SMALL, (.41, .097, LOW, .06, .03, GRAY))
    del args["frame"]["depth_path"]
    result = check(args)
    assert result["status"] == "blocked" and not result["candidates"][0]["isolated"]


def test_noisy_depth_without_rgb_support_or_valid_plane(tmp_path):
    args = render(tmp_path, SMALL)
    Image.new("RGB", (640, 480), "white").save(args["frame"]["path"])
    assert check(args)["status"] == "no_target"
    np.save(args["frame"]["depth_path"], np.full((480, 640), np.nan))
    result = check(args)
    assert result["status"] == "no_target" and len(result["unknown_slots"]) == 4
