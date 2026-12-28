"""CPU-only pinhole fixtures: independent calibrated ray/solid intersections."""
import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

import solver


LOW, HIGH = -.440, -.175
RED = (190, 26, 35)
BLUE = (18, 65, 179)
GRAY = (82, 82, 82)
SMALL = (.410, .17, LOW, .18, .030, RED)
BIG = (.43, .005, LOW, .23, .032, BLUE)
SLOT = [.64, .105]


def render(tmp_path, *objects, shelf=True, hole=False, pet=False, veins=False):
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
    if pet:
        # Remove optical returns through the water, not just the label colour.
        height = oz + z*dz
        colored = color[:, :, 0] != color[:, :, 1]
        for table in (LOW, HIGH):
            h = height - table
            z[colored & (h >= .085) & (h <= .145)] = np.nan
            neck = np.where(color[:, :, 2] > color[:, :, 0], .210, .155)
            color[colored & (h > .085) & (h < neck)] = GRAY
    if veins:
        slab = (color == 210).all(axis=2)
        color[slab & ((u+v) % 19 < 5)] = 145
        z[slab] += .012*np.sin(.13*u[slab] + .07*v[slab]) / dz[slab]
    z[rng.random(z.shape) < .016] = np.nan
    path, depth = tmp_path / "frame.png", tmp_path / "depth.npy"
    Image.fromarray(color).save(path)
    np.save(depth, z.astype("f"))
    return {"frame": {"path": str(path), "depth_path": str(depth)},
            "calibration": {"K": k.tolist(), "T_base_from_cam": t.tolist()}}


def check(data, **updates):
    result = solver.solve(dict(data, arm="left", **updates))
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
    fallen = [(.41+i*.02, .1, LOW, .063, .031, BLUE) for i in range(9)]
    result = check(render(tmp_path, *fallen, (.43, -.02, LOW, .175, .03, (193, 126, 45))))
    # Its own long body must not veto the pull. The separate clutter lies off the path.
    candidate, = result["candidates"]
    assert candidate["pose_type"] == "fallen" and candidate["needs_extract"]
    assert candidate["isolated"] and result["target_pose"] == candidate["target_pose"]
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
        solver.solve(data)
    data["calibration"]["T_base_from_cam"][1][0] = 1
    with pytest.raises(ValueError, match="transform"):
        solver.solve(data)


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


DIM_RED = (52, 10, 20)
DIM_BLUE = (12, 23, 48)
B1 = (.556, .013, LOW, .1768, .031, DIM_RED)
B2 = (.585, -.062, LOW, .1758, .031, DIM_RED)


def test_dim_lobby_clear_water_four_upright_one_fallen(tmp_path):
    bottles = [B1, B2, (.552, -.185, LOW, .1767, .031, DIM_RED),
               (.466, -.28, LOW, .1757, .031, DIM_RED)]
    fallen = [(.38+i*.02, .27, LOW, .0533, .03, DIM_RED) for i in range(8)]
    data = render(tmp_path, *bottles, *fallen, pet=True, veins=True)
    result = check(data, overhang_x_m=.563)
    assert len(result["candidates"]) == 4
    for x, y, table, h, radius, _ in bottles:
        match, = [c for c in result["candidates"] if math.dist(c["target_pose"][:2], [x, y]) < .01]
        assert match["method"] == "rgbd_cap_body" and .86 <= match["confidence"] <= 1
        assert match["bottle_height_m"] == pytest.approx(h, abs=.003)
        assert match["bottle_radius_m"] == pytest.approx(radius, abs=.003)
    assert result["target_pose"][:2] == pytest.approx(B1[:2], abs=.008)
    assert result["isolated"] and result["reachable"] and result["clearance_ok"]
    assert result["place_pose"][:2] == [.63, .2]
    assert not result["occupied_slots"] and not result["unknown_slots"]


@pytest.fixture
def veined_slot(tmp_path):
    data = render(tmp_path, veins=True)
    rgb = np.asarray(Image.open(data["frame"]["path"]))
    depth = np.load(data["frame"]["depth_path"])
    camera = np.array(data["calibration"]["T_base_from_cam"])
    projection = np.array(data["calibration"]["K"]) @ camera[:3, :3].T
    return rgb, depth, camera[:3, 3], projection


@pytest.mark.parametrize("stride,z,expected", [(14, 0., "free"), (5, 0., "unknown"),
                                               (5, 3., "unknown"), (14, .4, "unknown")])
def test_slot_volume_no_return_vs_foreground(veined_slot, stride, z, expected):
    rgb, depth, origin, projection = veined_slot
    # Rows above the footprint cover 58/896 (6.5%) or 141/896 (15.7%) volume
    # probes at these strides. A valid 0.4 m foreground return must still block.
    depth[:200, ::stride] = z
    assert solver._slot_state(SLOT, HIGH, .563, .18, rgb, depth, None, origin, projection) == expected


@pytest.mark.parametrize("count,occupied", [(7, False), (8, True)])
def test_raised_returns_in_veined_slot(veined_slot, count, occupied):
    rgb, depth, origin, projection = veined_slot
    points = np.tile([*SLOT, HIGH+.021], (count, 1))
    points[:, 0] += np.arange(count)*.002
    state = solver._slot_state(SLOT, HIGH, .563, .18, rgb, depth, (points,), origin, projection)
    assert state == ("occupied" if occupied else "free")


def test_blue_clear_pet_locates_and_verifies_on_low_table(tmp_path):
    data = render(tmp_path, (.425, .10, LOW, .23, .032, DIM_BLUE), pet=True, veins=True)
    result = check(data)
    assert result["method"] == "rgbd_cap_body" and result["table_z_m"] == LOW
    assert result["target_pose"] == pytest.approx([.425, .10, LOW+.115], abs=.003)
    assert check(data, mode="verify", verify_pose=[.425, .10, LOW+.115],
                 bottle_height_m=.23, bottle_radius_m=.032)["upright"]


@pytest.mark.parametrize("fill,h,r", [(DIM_RED, .177, .031), (DIM_BLUE, .23, .032)])
def test_clear_pet_on_veined_marble_locates_occupancy_and_verifies(tmp_path, fill, h, r):
    placed = (*SLOT, HIGH, h, r, fill)
    data = render(tmp_path, SMALL, placed, pet=True, veins=True)
    result = check(data, slots_xy_m=[SLOT])
    assert result["status"] == "no_slot" and result["occupied_slots"] == [SLOT]
    args = dict(mode="verify", verify_pose=[*SLOT, HIGH+h/2], bottle_height_m=h+.004, bottle_radius_m=r)
    verified = check(data, **args)
    assert verified["status"] == "verified" and verified["upright"]
    assert verified["occupied_slots"] == [SLOT]
    assert verified["candidates"][0]["method"] == "rgbd_cap_body"
    assert verified["target_pose"] == pytest.approx([*SLOT, HIGH+h/2], abs=.010)


@pytest.mark.parametrize("fill,h", [(DIM_RED, .18), (DIM_BLUE, .23)])
def test_dim_color_with_intact_wall_prefers_cylinder_or_rgb_plane(tmp_path, fill, h):
    result = check(render(tmp_path, (.42, .10, LOW, h, .031, fill)))
    assert len(result["candidates"]) == 1 and result["method"] == "rgbd_cylinder"
    assert check(outline(tmp_path, h, fill))["method"] == "rgb_plane"


# Mirrored 80.4 mm pair, staggered rear rim, and a sub-63 mm gap.
@pytest.mark.parametrize("xy,isolated", [(B2[:2], True), ((.527, .088), False),
                                        ((.583, -.050), True), ((.570, -.048), False)])
def test_directional_clearance_behind_front_and_too_close(tmp_path, xy, isolated):
    neighbor = (*xy, *B2[2:])
    result = check(render(tmp_path, B1, neighbor, pet=True))
    assert len(result["candidates"]) == 2
    target, = [c for c in result["candidates"] if math.dist(c["target_pose"][:2], B1[:2]) < .01]
    assert target["isolated"] is isolated


def test_calibrated_staggered_neighbor_requires_rear_and_lateral_clearance(tmp_path):
    xy = np.array([.608, .002])
    radial = xy - [0., .16758]
    radial /= np.linalg.norm(radial)
    lateral = np.array([-radial[1], radial[0]])

    def isolated(*neighbors, points=None):
        candidates = [dict(target_pose=[*p, LOW+.088], bottle_height_m=.176, bottle_radius_m=.031,
                           confidence=.95) for p in (xy, *neighbors)]
        cloud = (points if points is not None else np.empty((0, 3)),)
        solver._select(candidates, cloud, LOW, -.191, .563, None, None, None)
        return candidates[0]["isolated"]

    # Use the calibrated centers with every valid depth return, including the rear rim.
    rear = [.629, -.059]
    data = render(tmp_path, (*xy, *B1[2:]), (*rear, *B2[2:]))
    camera = np.array(data["calibration"]["T_base_from_cam"])
    rays = camera[:3, :3] @ np.linalg.inv(data["calibration"]["K"])
    xyz, _, _ = solver._cloud(np.load(data["frame"]["depth_path"]), camera[:3, 3], rays)
    assert isolated(rear, points=xyz)
    # Eight returns in front of the centerline, outside the pull-out corridor.
    front = xy - .020*radial - .0484*lateral
    clutter = [[*front, LOW+z] for z in np.linspace(.03, .08, 8)]
    assert not isolated(rear, points=np.vstack((xyz, clutter)))

    side = xy + .0666*lateral
    assert not isolated(side)
    assert not isolated(rear, side)
    assert not isolated(xy + .031*radial - .054*lateral)  # below 63 mm
    assert not isolated(xy + .049*radial - .046*lateral)  # not far enough sideways


@pytest.mark.parametrize("xy", [(.488, .032), (.422, .113)])
def test_unclassified_clutter_in_approach_or_pull_blocks(tmp_path, xy):
    result = check(render(tmp_path, B1, (*xy, LOW, .06, .018, GRAY), pet=True))
    assert result["status"] == "blocked" and not result["candidates"][0]["isolated"]


@pytest.mark.parametrize("offset,dh,dr,ok", [(.024, .015, .006, True), (.026, .004, 0, False),
                                           (0, .016, 0, False), (0, .004, .0065, False)])
def test_verification_tolerances(offset, dh, dr, ok):
    observed = dict(target_pose=[.64, .10, -.086], bottle_height_m=.178, bottle_radius_m=.032, confidence=.9)
    request = dict(verify_pose=[.64, .10+offset, -.086], bottle_height_m=.178+dh, bottle_radius_m=.032-dr)
    assert solver._verify(request, [observed])["upright"] is ok


def sparse_cap(counts, cap_n, height, *, width=.010, fill=DIM_RED):
    """Reconstruct the measured height bins with a partial label and front cap."""
    # D455 bin edges in metres: .01, .04, .08, .12, .16, .20.
    h = np.repeat([.025, .0533, .082, .139, height], counts)
    xyz = np.column_stack((np.full(h.size, .525), np.linspace(-.008, .008, h.size), LOW+h))
    xyz[-cap_n:, 0] = .548
    xyz[-cap_n:, 1] = np.linspace(-width, width, cap_n)
    rgb = np.full((1, h.size, 3), GRAY, dtype=np.uint8)
    rgb[0, -cap_n:] = fill
    cloud = xyz, np.zeros(h.size, dtype=int), np.arange(h.size)
    return list(solver._cap_anchored_bottles(rgb, cloud, LOW, np.array([.13, 0, .31])))


@pytest.mark.parametrize("counts,n,height", [
    ([179, 188, 14, 31, 190], 150, .1768), ([143, 141, 0, 28, 131], 125, .1758),
    ([159, 208, 10, 111, 137], 133, .1767), ([207, 246, 15, 3, 149], 87, .1757),
    ([194, 479, 0, 0, 0], 154, .0533),
])
def test_sh_tron2_height_histograms(counts, n, height):
    hits = sparse_cap(counts, n, height)
    if height < .145:
        assert not hits
        return
    hit, = hits
    assert hit["target_pose"][:2] == pytest.approx([.556, 0], abs=.0001)
    assert hit["bottle_height_m"] == pytest.approx(height, abs=.0006)
    assert hit["bottle_radius_m"] == .031


def test_require_compact_cap_and_matching_lower_body():
    assert not sparse_cap([20, 19, 0, 0, 70], 70, .177)  # only 39 label returns
    assert not sparse_cap([60, 20, 0, 0, 14], 14, .177)  # isolated red glare
    assert not sparse_cap([60, 20, 0, 0, 70], 70, .177, width=.06)  # spread-out sign
    assert not sparse_cap([60, 20, 0, 0, 70], 70, .177, fill=DIM_BLUE)
    assert not sparse_cap([60, 20, 0, 0, 70], 70, .177, fill=(34, 5, 10))
    assert sparse_cap([20, 20, 0, 0, 15], 15, .177)


def lying_scene(tmp_path, x=.41, upright=False):
    """Ray intersections with a dim red cylinder resting along the table Y axis."""
    objects = [(.408, .235, LOW, .23, .032, BLUE)] if upright else []
    data = render(tmp_path, *objects)
    depth = np.load(data["frame"]["depth_path"])
    rgb = np.array(Image.open(data["frame"]["path"]))
    camera = np.array(data["calibration"]["T_base_from_cam"])
    v, u = np.indices(depth.shape)
    rays = camera[:3, :3] @ np.linalg.inv(data["calibration"]["K"])
    dx, dy, dz = (r[0]*u + r[1]*v + r[2] for r in rays)
    ox, oy, oz = camera[:3, 3] - [x, .06, LOW+.031]
    a = dx**2 + dz**2
    b = ox*dx + oz*dz
    disc = b**2 - a*(ox**2 + oz**2 - .031**2)
    distance = (-b - np.sqrt(np.maximum(disc, 0))) / a
    hit = (disc >= 0) & (np.abs(oy + dy*distance) <= .089) & (distance < depth)
    rgb[hit], depth[hit] = DIM_RED, distance[hit]
    Image.fromarray(rgb).save(data["frame"]["path"])
    np.save(data["frame"]["depth_path"], depth)
    return data


@pytest.mark.parametrize("x,extract", [(.41, False), (.50, True)])
def test_horizontal_bottle_targets_low_axis_and_places_upright(tmp_path, x, extract):
    data = lying_scene(tmp_path, x)
    result = check(data, slots_xy_m=[SLOT])
    assert result["pose_type"] == "fallen" and result["method"] == "rgbd_fallen_cluster"
    # The visible ridge is biased toward the oblique camera.
    assert result["target_pose"] == pytest.approx([x, .06, LOW+.031], abs=.013)
    assert result["place_pose"] == pytest.approx([*SLOT, HIGH+.089])
    assert result["bottle_yaw_rad"] == pytest.approx(math.pi/2, abs=.05)
    assert result["needs_extract"] is extract and result["isolated"]
    assert result["bottle_height_m"] == .178 and result["bottle_radius_m"] == .031
    assert check(data, slots_xy_m=[SLOT], reserved_slots_xy_m=[SLOT])["status"] == "no_slot"


def test_direct_recovery_precedes_an_eligible_pull(tmp_path):
    objects = [(x, y+i*.02, LOW, .061, .031, fill)
               for x, y, fill in ((.505, .20, RED), (.402, .045, BLUE)) for i in range(-3, 4)]
    result = check(render(tmp_path, *objects))
    assert {c["needs_extract"] for c in result["candidates"] if c["isolated"]} == {True, False}
    assert not result["needs_extract"] and result["bottle_height_m"] == .220
    assert result["place_pose"][2] == HIGH+.110


def test_upright_first_and_no_fallen_verification(tmp_path):
    result = check(lying_scene(tmp_path, .50, upright=True))
    assert result["pose_type"] == "upright" and len(result["candidates"]) == 1
    result = check(lying_scene(tmp_path, .41, upright=True))
    assert not result["candidates"][0]["isolated"] and result["pose_type"] == "fallen"
    data = lying_scene(tmp_path)
    result = check(data, mode="verify", verify_pose=[.41, .06, LOW+.089],
                   bottle_height_m=.178, bottle_radius_m=.031, return_xy_m=[.41, .06])
    assert result["status"] == "not_verified" and not result["candidates"]
    assert not result["return_free"]
    del data["frame"]["depth_path"]
    assert not check(data)["candidates"]


def test_measured_front_label_and_cap_in_merged_footprint():
    # Synthetic support around the measured front label and cap, with a rear label.
    x, y = np.mgrid[.6495:.7455:25j, .079:.131:14j]
    label = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, LOW+.055)))
    cap = np.column_stack((np.full(18, .713), np.linspace(-.011, .009, 18), np.full(18, LOW+.034)))
    bridge = np.column_stack((np.linspace(.690, .702, 5), np.full(5, .052), np.full(5, LOW+.050)))
    xyz = np.vstack((label, bridge, cap))
    rgb = np.full((1, len(xyz), 3), DIM_RED, dtype=np.uint8)
    rgb[0, len(label):-len(cap)] = GRAY
    cloud = xyz, np.zeros(len(xyz), dtype=int), np.arange(len(xyz))
    target, = solver._fallen_bottles(rgb, cloud, LOW, -.185, .56, [])
    assert target["target_pose"] == pytest.approx([.687, .073, LOW+.031], abs=.003)
    assert 96 <= math.degrees(target["bottle_yaw_rad"]) <= 110
    assert target["needs_extract"] and target["reachable"]
    assert not target["isolated"]  # The rear label occupies the open-jaw flank.


def test_rolled_body_needs_red_cap_not_blue_led_tint():
    x, y = np.mgrid[.632:.672:11j, .02:.124:27j]
    body = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, LOW+.062)))
    cap = np.column_stack((np.full(18, .698), np.linspace(-.038, -.020, 18), np.full(18, LOW+.039)))
    xyz = np.vstack((body, cap))
    rgb = np.full((1, len(xyz), 3), (12, 23, 48), dtype=np.uint8)
    cloud = xyz, np.zeros(len(xyz), dtype=int), np.arange(len(xyz))
    assert not solver._fallen_bottles(rgb, cloud, LOW, -.185, .56, [])
    rgb[0, len(body):] = DIM_RED
    target, = solver._fallen_bottles(rgb, cloud, LOW, -.185, .56, [])
    assert target["target_pose"] == pytest.approx([.665256, .042895, LOW+.031], abs=1e-6)
    assert target["bottle_height_m"] == .178 and target["isolated"]


def test_open_zone_ignores_d435i_bleed_but_blocks_a_tall_neighbor():
    center = np.array([.4217, .0482])
    axis = np.array([math.cos(.9726), math.sin(.9726)])
    lateral = np.array([-axis[1], axis[0]])
    xy = center + np.linspace(.043, .048, 20)[:, None]*lateral
    bleed = np.column_stack((xy, np.linspace(.012, .020, 20)))
    assert solver._fallen_isolated(bleed, center, axis, .031, .178, False)
    neighbor = np.tile([*(center + .060*lateral), .050], (10, 1))
    assert solver._fallen_isolated(np.vstack((bleed, neighbor[:9])), center, axis, .031, .178, False)
    assert not solver._fallen_isolated(np.vstack((bleed, neighbor)), center, axis, .031, .178, False)
    neighbor[:, 2] = .024
    assert solver._fallen_isolated(neighbor, center, axis, .031, .178, False)


def test_x_aligned_bottle_does_not_block_its_own_pull():
    center = np.array([.4374, .0946])
    axis = np.array([math.cos(2.83), math.sin(2.83)])
    xy = center + np.linspace(-.089, .089, 401)[:, None]*axis
    own = np.column_stack((xy, np.full(len(xy), .050)))
    assert solver._fallen_isolated(own, center, axis, .031, .178, True)
    obstacle = np.tile([.400, .041, .050], (15, 1))
    assert solver._fallen_isolated(np.vstack((own, obstacle[:14])), center, axis, .031, .178, True)
    assert not solver._fallen_isolated(np.vstack((own, obstacle)), center, axis, .031, .178, True)


def test_pull_footprint_uses_measured_bottle_length():
    center = np.array([.56, .10])
    axis = np.array([1., 0.])
    points = np.tile([.44, .10, .045], (15, 1))
    assert solver._fallen_isolated(points, center, axis, .032, .220, True)
    assert not solver._fallen_isolated(points, center, axis, .031, .178, True)


@pytest.mark.parametrize("x, extract", [(.4458, False), (.460, False), (.460001, True), (.465, True)])
def test_direct_recovery_after_episode_8776e980(x, extract):
    phi = 2.6006
    axis = np.array([math.cos(phi), math.sin(phi)])
    # Keep a 100 mm separation while the red cap anchors the center at 79 mm.
    center = np.array([x, .0163])
    label = center - .021*axis + np.linspace(-.016, .016, 41)[:, None]*axis
    cap = center + .079*axis + np.linspace(-.007, .007, 15)[:, None]*axis
    bridge = center + np.linspace(.024, .034, 5)[:, None]*axis
    xy = np.vstack((label, bridge, cap))
    xyz = np.column_stack((xy, LOW + np.repeat([.060, .050, .032], [41, 5, 15])))
    rgb = np.tile(np.array(RED, dtype=np.uint8), (1, len(xyz), 1))
    rgb[0, len(label):-len(cap)] = GRAY
    cloud = xyz, np.zeros(len(xyz), dtype=int), np.arange(len(xyz))
    target, = solver._fallen_bottles(rgb, cloud, LOW, -.185, .560, [])
    assert target["target_pose"] == pytest.approx([x, .0163, -.409])
    assert target["bottle_yaw_rad"] == pytest.approx(phi)
    assert target["isolated"] and target["needs_extract"] is extract


@pytest.mark.parametrize("body_color", [RED, GRAY])
def test_diagonal_center_independent_of_label_roll(body_color):
    # Episode 36df38e6-1 orientation; visible body median 30 mm toward the base.
    phi = math.radians(151.5)
    axis = np.array([math.cos(phi), math.sin(phi)])
    side = np.array([-axis[1], axis[0]])
    center = np.array([.445, .018])
    a, b = np.mgrid[-.065:.005:15j, -.010:.010:7j]
    body = center + a.reshape(-1, 1)*axis + b.reshape(-1, 1)*side
    cap = center + .079*axis + np.linspace(-.007, .007, 15)[:, None]*side
    xy = np.vstack((body, cap))
    xyz = np.column_stack((xy, LOW + np.repeat([.060, .032], [len(body), len(cap)])))
    rgb = np.full((1, len(xy), 3), body_color, dtype=np.uint8)
    rgb[0, len(body):] = RED
    cloud = xyz, np.zeros(len(xy), dtype=int), np.arange(len(xy))
    target, = solver._fallen_bottles(rgb, cloud, LOW, -.185, .560, [])
    assert target["target_pose"] == pytest.approx([*center, LOW+.031])
    assert target["bottle_yaw_rad"] == pytest.approx(phi)
    assert target["isolated"] and not target["needs_extract"]


def test_dual_arm_selection_and_slot_compatibility(tmp_path):
    data = render(tmp_path, (.41, -.17, LOW, .18, .03, RED))
    result = solver.solve(data)
    assert result["arm"] == "right" and result["place_pose"][:2] == [.63, -.08]
    assert result["target_pose"][:2] == pytest.approx([.41, -.17], abs=.003)
    assert solver.solve(dict(data, arm="left"))["status"] == "blocked"
    assert solver.solve(dict(data, slots_xy_m=[[.63, .20]]))["status"] == "no_slot"
    for bad in ({"arm": "both"}, {"place_surface": "floor"}):
        with pytest.raises(ValueError):
            solver.solve(dict(data, **bad))


def test_tidy_support_reservation_and_verification(tmp_path):
    data = render(tmp_path, (.41, -.17, LOW, .18, .03, RED))
    data.update(place_surface="low", slots_xy_m=[[.58, -.20], [.58, -.12]], reserved_slots_xy_m=[[.58, -.20]])
    result = solver.solve(data)
    assert result["arm"] == "right" and result["place_surface"] == "low"
    assert result["place_pose"] == [.58, -.12, LOW+result["bottle_height_m"]/2]
    placed = render(tmp_path, (.58, -.12, LOW, .18, .03, RED))
    assert solver.solve(dict(placed, place_surface="low"))["status"] == "no_target"
    post = solver.solve(dict(placed, mode="verify", verify_pose=[.58, -.12, LOW+.09],
                             bottle_height_m=.18, bottle_radius_m=.03, place_surface="low"))
    assert post["upright"] and post["status"] == "verified"


def test_tidy_cannot_drop_on_the_pickup(tmp_path):
    data = render(tmp_path, (.50, .12, LOW, .18, .03, RED))
    result = solver.solve(dict(data, slots_xy_m=[[.58, .12]], place_surface="low"))
    assert result["status"] == "no_slot"
