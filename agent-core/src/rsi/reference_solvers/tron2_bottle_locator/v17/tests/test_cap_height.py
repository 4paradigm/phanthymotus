"""Fallen-bottle and clutter regressions outside the three-file native bundle."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


spec = importlib.util.spec_from_file_location("locator_v17", Path(__file__).parents[1] / "solver.py")
solver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solver)

LOW = -.440
RED, BLUE, GRAY = (52, 10, 20), (40, 70, 150), (80, 80, 80)


def patch(x, y, *, nx=11, ny=31, dx=.05, dy=.15, h=.060, color=BLUE):
    xx, yy = np.meshgrid(x + np.linspace(-dx/2, dx/2, nx), y + np.linspace(-dy/2, dy/2, ny))
    points = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, LOW+h)))
    return points, np.tile(color, (xx.size, 1))


def detect(*parts, upright=()):
    xyz = np.vstack([p for p, _ in parts])
    rgb = np.vstack([c for _, c in parts]).astype(np.uint8)[None, :, :]
    cloud = xyz, np.zeros(len(xyz), dtype=int), np.arange(len(xyz))
    return solver._fallen_bottles(rgb, cloud, LOW, -.185, .56, upright)


def label_cap(n=15, distance=.10, color=RED, support=5):
    label = patch(.407, .125, nx=8, ny=5, dx=.035, dy=.020, color=RED)
    cap = patch(.407, .125-distance, nx=n, ny=1, dx=.018, dy=0, h=.032, color=color)
    bridge = patch(.407, .125-distance/2, nx=support, ny=1, dx=.016, dy=0, color=GRAY)
    return label, cap, bridge


def test_adjacent_label_cannot_claim_a_cap_across_empty_air():
    # The inferred grip touches the label, but the midpoint needs its own depth.
    assert not detect(*label_cap(support=0))
    assert not detect(*label_cap(support=4))
    target, = detect(*label_cap())
    assert target["target_pose"] == pytest.approx([.407, .104, LOW+.031])
    assert target["bottle_yaw_rad"] == pytest.approx(math.pi/2)
    assert not target["needs_extract"] and target["isolated"]
    assert target["confidence"] == pytest.approx(.86+.05*.55+.05*.275)


def test_pair_rejects_mismatch_speckle_distance_and_upright_footprints():
    assert not detect(*label_cap(color=BLUE))
    assert not detect(*label_cap(n=14))
    assert not detect(*label_cap(distance=.065))
    assert not detect(*label_cap(distance=.15))
    assert not detect(*label_cap(), upright=[(.407, .125)])


def test_five_high_returns_veto_even_without_an_upright_fit():
    def high(n, h):
        return patch(.407, .125, nx=n, ny=1, dx=.002, dy=0, h=h, color=GRAY)
    assert detect(*label_cap(), high(4, .16))
    assert not detect(*label_cap(), high(5, .16))
    assert detect(*label_cap(), high(5, .26))


def test_spatial_bins_match_exact_radius_across_cells_and_batches():
    rng = np.random.default_rng(17)
    low = rng.uniform([.30, -.05], [.75, .30], (200, 2))
    high = rng.uniform([.30, -.05], [.75, .30], (100, 2))
    low = np.vstack((low, np.tile([.401, .01], (145, 1))))
    high = np.vstack((high, np.tile([.4465, .01], (550, 1))))
    expected = [np.count_nonzero(np.linalg.norm(high-p, axis=1) <= .045) >= 5 for p in low]
    np.testing.assert_array_equal(solver._under_upright(low, high), expected)


@pytest.mark.parametrize("x,n,bx", [(.409, 10, .354), (.50, 15, .391)])
def test_exact_flank_and_pull_blocker_counts(x, n, bx):
    # Keep the sampling pitch below 5 mm so grid rounding cannot skip a bin.
    bottle = patch(x, .09, nx=15, ny=41)
    for count in (n-1, n):
        # Outside the bottle band but still in the fingers or extraction path.
        blocker = patch(bx, .09, nx=count, ny=1, dx=.002, dy=0, h=.10, color=GRAY)
        target, = detect(bottle, blocker)
        assert target["isolated"] is (count < n)
        assert target["needs_extract"] is (x > .460)
        assert target["bottle_height_m"] == .220 and target["bottle_radius_m"] == .032
        assert target["target_pose"] == pytest.approx([x, .09, LOW+.032])
        assert target["confidence"] == .96


def test_roll_corridor_ignores_overhead_counter_not_lower_obstructions():
    bottle = patch(.6782, .085, color=RED)
    slab = patch(.580, .085, h=-.158-LOW, color=GRAY)
    underside = patch(.580, .085, h=-.185-LOW, color=GRAY)
    target, = detect(bottle, slab, underside)
    assert target["target_pose"] == pytest.approx([.6782, .085, -.409])
    assert target["needs_extract"] and target["isolated"]
    blocker = patch(.580, .085, h=.10, color=GRAY)
    blocked, = detect(bottle, slab, underside, blocker)
    assert not blocked["isolated"]


def test_low_ridge_robust_to_incomplete_side_and_diagonal_axis():
    xyz, color = patch(.406, .10)
    xyz[xyz[:, 0] < .394, 2] = LOW+.024
    angle = math.radians(32)
    c, s = math.cos(angle), math.sin(angle)
    xy = xyz[:, :2] - [.406, .10]
    xyz[:, :2] = xy @ [[c, s], [-s, c]] + [.406, .10]
    target, = detect((xyz, color))
    assert target["target_pose"][:2] == pytest.approx([.406+.0075*c, .10+.0075*s])
    assert target["bottle_yaw_rad"] == pytest.approx(angle+math.pi/2)


def test_oversized_foreground_uses_front_slice_not_middle_of_pile():
    target, = detect(patch(.63, .10, nx=25, dx=.120))
    assert target["target_pose"] == pytest.approx([.60, .10, LOW+.032])
    assert target["bottle_yaw_rad"] == pytest.approx(math.pi/2)
    assert target["needs_extract"] and not target["isolated"]  # Rear half fills the dive pocket.
    alone, = detect(patch(.60, .10, nx=13, dx=.060))
    assert alone["target_pose"] == pytest.approx(target["target_pose"]) and alone["isolated"]


def test_merged_cap_and_foreground_only_produce_one_target():
    body = patch(.407, .09, color=GRAY)
    target, = detect(body, *label_cap())
    assert target["target_pose"] == pytest.approx([.407, .104, LOW+.031])


def test_no_guess_from_uncolored_squat_or_unreachable_geometry():
    assert not detect(patch(.41, .10, color=GRAY))
    assert not detect(patch(.41, .10, h=.045))
    assert not detect(patch(.41, .10, dy=.075))
    assert not detect(patch(.41, .10, dx=.03))
    target, = detect(patch(.72, .10))
    assert not target["reachable"]


DIM_BLUE = (12, 23, 48)


def rolled_pair():
    # Two disconnected foreground bodies. The rear tint is a larger false label;
    # the 80 blue-lit returns on the front body used to be its false cap.
    front = patch(.652, .072, nx=25, ny=35, dx=.044, dy=.120, h=.0618, color=GRAY)
    colors = front[1].reshape(35, 25, 3)
    colors[14:22, 7:17] = DIM_BLUE
    colors[8:11, 8:17] = RED
    cap = patch(.698, -.029, nx=53, ny=1, dx=.024, dy=0, h=.039, color=RED)
    rear = patch(.726, .163, nx=21, ny=43, dx=.040, dy=.126, color=GRAY)
    rear[1].reshape(43, 21, 3)[5:16, 6:17] = DIM_BLUE
    return front, cap, rear


def test_white_back_label_and_red_cap_in_blue_lobby_light():
    front, cap, rear = rolled_pair()
    red, dim = solver._color_masks(*front[1].T)
    assert (len(front[0]), red.sum(), dim.sum(), len(cap[0])) == (875, 27, 80, 53)
    for scene in ((front, cap, rear), (rear, cap, front)):
        target, = detect(*scene)
        assert target["target_pose"] == pytest.approx([.665256, .042895, LOW+.031], abs=1e-6)
        assert target["bottle_yaw_rad"] == pytest.approx(math.atan2(-.101, .046) % math.pi)
        assert target["bottle_height_m"] == .178 and target["bottle_radius_m"] == .031
        assert target["reachable"] and target["needs_extract"] and not target["isolated"]
    alone, = detect(front, cap)
    assert alone["target_pose"] == target["target_pose"] and alone["isolated"]


def test_saturated_blue_survives_but_ambient_blue_is_not_a_bottle():
    assert not detect(patch(.41, .10, color=DIM_BLUE))
    target, = detect(patch(.41, .10, color=(40, 70, 150)))
    assert target["bottle_radius_m"] == .032 and target["bottle_height_m"] == .220
    assert target["isolated"] and not target["needs_extract"]


def test_red_body_threshold_overrides_tint_without_a_visible_cap():
    xyz, colors = patch(.41, .10, color=DIM_BLUE)
    colors[:14] = RED
    assert not detect((xyz, colors))
    colors[14] = RED
    target, = detect((xyz, colors))
    assert target["bottle_height_m"] == .178 and target["bottle_radius_m"] == .031


def test_loose_red_cap_used_only_once_even_with_two_colorless_bodies():
    cap = patch(.574, .001, nx=15, ny=1, dx=.015, dy=0, h=.035, color=RED)
    front = patch(.530, .10, color=GRAY)
    rear = patch(.620, .10, color=GRAY)
    target, = detect(front, rear, cap)
    assert target["target_pose"] == pytest.approx([.541915, .073191, LOW+.031], abs=1e-6)


@pytest.mark.parametrize("color", [RED, BLUE])
def test_colored_patch_on_another_body_is_not_a_cap(color):
    left, right = patch(.53, .10, color=GRAY), patch(.63, .10, color=GRAY)
    left[1].reshape(31, 11, 3)[13:18, 1:10] = color
    right[1].reshape(31, 11, 3)[13:18, 4:7] = color
    targets = detect(left, right)
    assert [t["target_pose"][0] for t in targets] == pytest.approx([.53, .63] if color == RED else [.53])


@pytest.mark.parametrize("rear_weighted", [False, True])
def test_merged_bottles_ignore_rear_cap_before_fitting_front_ridge(rear_weighted):
    # Raw extent: front [.641, .695], rear [.700, .758], combined Y [.017, .228].
    if rear_weighted:
        front = patch(.668, .056, nx=14, ny=52, dx=.054, dy=.078, color=GRAY)
        rear = patch(.729, .1225, nx=19, ny=48, dx=.058, dy=.211, color=GRAY)
    else:
        front = patch(.668, .080, nx=14, ny=60, dx=.054, dy=.126, color=GRAY)
        rear = patch(.729, .150, nx=16, ny=50, dx=.058, dy=.156, color=GRAY)
    front[1].reshape(-1, 14, 3)[24:27, 3:12] = RED
    cap = patch(.730, .140, nx=22, ny=1, dx=.018, dy=0, h=.039, color=RED)
    xy = np.vstack([part[0][:, :2] for part in (front, rear, cap)])
    assert len(xy) == 1662
    # With denser rear returns v6 paired the combined median and aimed at x=.7036.
    local = xy[xy[:, 0] <= .701]
    base = np.median(local, axis=0)
    target, = detect(front, rear, cap)
    assert target["target_pose"] == pytest.approx([*base, LOW+.031])
    assert target["target_pose"][0] < .68
    assert target["reachable"] and target["needs_extract"]
    assert not target["isolated"]  # The rear body, not just its cap, blocks a jaw.
    assert target["bottle_yaw_rad"] == pytest.approx(detect(front, rear)[0]["bottle_yaw_rad"])


@pytest.mark.parametrize("merged, cap_x", [(True, .655), (False, .670)])
def test_front_cap_limit_applies_only_to_merged_bodies(merged, cap_x):
    body = (patch(.63, .10, nx=25, dx=.120, color=GRAY) if merged
            else patch(.60, .10, color=GRAY))
    cap = patch(cap_x, .00, nx=15, ny=1, dx=.014, dy=0, h=.035, color=RED)
    target, = detect(body, cap)
    xy = [.616928, .069221] if merged else [.624696, .064719]
    assert target["target_pose"] == pytest.approx([*xy, LOW+.031], abs=1e-6)


def test_front_edge_not_median_gets_first_claim_on_a_shared_cap():
    front = patch(.55, .20, nx=25, dx=.120, dy=.11, color=GRAY)
    rear = patch(.54, .01, dx=.04, dy=.10, color=GRAY)
    cap = patch(.54, .10, nx=15, ny=1, dx=.014, dy=0, h=.035, color=RED)
    target, = detect(rear, cap, front)
    assert target["target_pose"] == pytest.approx([.524507, .177466, LOW+.031], abs=1e-6)


@pytest.mark.parametrize("color, offset, radius", [(RED, .079, .031), (BLUE, .100, .032)])
def test_same_cap_position_uses_bottle_length(color, offset, radius):
    body = patch(.41, .13, nx=15, dy=.060, color=color)
    cap = patch(.41, .03, nx=15, ny=1, dx=.018, dy=0, h=.032, color=color)
    bridge = patch(.41, .08, nx=5, ny=1, dx=.015, dy=0, color=GRAY)
    target, = detect(body, bridge, cap)
    assert target["target_pose"] == pytest.approx([.41, .03+offset, LOW+radius])


@pytest.mark.parametrize("color", [RED, BLUE, GRAY])
def test_reject_cap_anchor_outside_visible_body(color):
    body = patch(.41, .13, dy=.030, color=color)
    cap = patch(.41, -.005, nx=15, ny=1, dx=.018, dy=0, h=.032, color=BLUE if color == BLUE else RED)
    bridge = patch(.41, .0625, nx=5, ny=1, dx=.015, dy=0, color=GRAY)
    assert not detect(body, bridge, cap)


def clutter_scene(tmp_path, bottles, *, mirrored=False):
    """Downward pinhole view with a clear slot on the raised shelf."""
    rows, cols = np.mgrid[-200:200, -200:200]
    depth = np.ones(rows.shape, dtype=np.float32)
    depth[:120] = .735
    rgb = np.full((*rows.shape, 3), GRAY, dtype=np.uint8)
    for x, y, degrees in bottles:
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        dx, dy = .59 + cols*.940/500 - x, .08 - rows*.940/500 - y
        along, across = dx*c + dy*s, dy*c - dx*s
        body = (abs(along) <= .075) & (abs(across) < .014)
        depth[body] = .940
        # The diagonal label reaches y=-.089, well past the old crop.
        rgb[body & (along >= -.073) & (along <= -.034)] = RED
        dx, dy = .59 + cols*.967/500 - x, .08 - rows*.967/500 - y
        cap = (dx-.079*c)**2 + (dy-.079*s)**2 <= .012**2
        depth[cap], rgb[cap] = .967, RED
    image, zmap = tmp_path / "clutter.png", tmp_path / "depth.npy"
    if mirrored:
        rgb, depth = rgb[::-1], depth[::-1]
    Image.fromarray(rgb).save(image)
    np.save(zmap, depth)
    return solver.solve({
        "frame": {"path": str(image), "depth_path": str(zmap)}, "slots_xy_m": [[.655, -.24 if mirrored else .24]],
        "calibration": {"K": [[500, 0, 200], [0, 500, 199 if mirrored else 200], [0, 0, 1]],
                        "T_base_from_cam": [[1, 0, 0, .59], [0, -1, 0, -.08 if mirrored else .08],
                                            [0, 0, -1, .56], [0, 0, 0, 1]]}})


DIAGONAL = (.585, -.018, 63.)
DEEP = (.617, .111, 22.5)


def test_border_label_keeps_its_full_axis(tmp_path):
    result = clutter_scene(tmp_path, [DIAGONAL])
    assert result["target_pose"] == pytest.approx([.585, -.018, LOW+.031], abs=.001)
    assert math.degrees(result["bottle_yaw_rad"]) == pytest.approx(63., abs=.5)
    assert result["reachable"] and result["isolated"] and result["needs_extract"]


def test_clear_diagonal_before_opening_the_deep_jaws(tmp_path):
    first = clutter_scene(tmp_path, [DEEP, DIAGONAL])
    assert first["target_pose"][:2] == pytest.approx(DIAGONAL[:2], abs=.001)
    diagonal, deep = sorted(first["candidates"], key=lambda c: c["target_pose"][0])
    assert diagonal["isolated"] and diagonal["needs_extract"]
    assert deep["target_pose"][:2] == pytest.approx(DEEP[:2], abs=.001)
    assert deep["reachable"] and deep["needs_extract"] and not deep["isolated"]
    second = clutter_scene(tmp_path, [DEEP])
    assert second["target_pose"] == deep["target_pose"]
    assert second["isolated"] and second["needs_extract"]


@pytest.mark.parametrize("rear_size, winner", [(45, .431), (55, .589)])
def test_larger_then_frontmost_label_gets_shared_cap_in_either_order(rear_size, winner):
    # Exactly representable offsets give both labels the same distance score.
    front = patch(.51 - .078125, .10, nx=9, ny=5, dx=.020, dy=.016, color=RED)
    rear = patch(.51 + .078125, .10, nx=rear_size//5, ny=5, dx=.020, dy=.016, color=RED)
    cap = patch(.51, .10, nx=15, ny=1, dx=.014, dy=0, h=.035, color=RED)
    bridges = [patch(x, .10, nx=5, ny=1, dx=.010, dy=0, color=GRAY) for x in (.47, .55)]
    for labels in ((front, rear), (rear, front)):
        target, = detect(*labels, cap, *bridges)
        assert target["target_pose"] == pytest.approx([winner, .10, LOW+.031])


@pytest.mark.parametrize("color, rows", [(RED, 5), (GRAY, 10)])
def test_unsupported_grip_leaves_cap_for_next_label_or_body(color, rows):
    # The front patch has midpoint support but ends short of the cap-anchored grip.
    front = patch(.385, .10, nx=11, ny=rows, dx=.020, dy=.016, color=color)
    rear = patch(.599, .10, nx=10, ny=rows, dx=.020, dy=.016, color=color)
    cap = patch(.520, .10, nx=15, ny=1, dx=.014, dy=0, h=.035, color=RED)
    bridges = [patch(x, .10, nx=5, ny=1, dx=.010, dy=0, color=GRAY) for x in (.4525, .5595)]
    target, = detect(front, rear, cap, *bridges)
    assert target["target_pose"] == pytest.approx([.599, .10, LOW+.031])


def test_only_pinch_reach_checks_both_jaw_flanks():
    for x, hook in ((.675-.089, True), (.675-.089+.0001, False)):
        center = np.array([x, .10])
        for side in (-1, 1):
            # At the grasp X, these points are not in the -X pull corridor.
            neighbor = np.tile([x, .10+side*.060, .04], (10, 1))
            args = center, np.array([-1., 0.]), .031, .178, True
            assert solver._fallen_isolated(neighbor[:9], *args)
            assert bool(solver._fallen_isolated(neighbor, *args)) is hook


def test_clear_pet_gap_separates_neighbor_label_without_splitting_noisy_cap():
    label = patch(.5995, -.039, nx=13, ny=9, dx=.036, dy=.024, color=RED)
    cap = patch(.5995, .061, nx=7, ny=7, dx=.018, dy=.018, h=.032, color=RED)
    bridge = patch(.5995, .011, nx=5, ny=1, dx=.012, dy=0, color=GRAY)
    target, = detect(label, bridge, cap)
    assert target["target_pose"] == pytest.approx([.5995, -.018, LOW+.031])
    assert target["reachable"] and target["isolated"] and target["needs_extract"]

    # Alternate 2 mm offsets (4 mm peak to peak) on the stereo returns.
    for points, _ in (label, cap):
        points[::3, 1] -= .002
        points[2::3, 1] += .002
    assert detect(label, bridge, cap) == [target]

    neighbor = patch(.5615, .061, nx=13, ny=9, dx=.036, dy=.024, color=RED)
    assert cap[0][:, 0].min() - neighbor[0][:, 0].max() == pytest.approx(.011)
    assert detect(label, bridge, cap, neighbor) == [target]


def test_low_cap_can_outnumber_a_turned_label_by_two_pixels():
    label = patch(.551, -.016, nx=10, ny=12, dx=.0185, dy=.0356, h=.0606, color=RED)
    label = tuple(a[1:-1] for a in label)  # 118 pixels after clipping opposite corners
    cap = patch(.551, .102, nx=10, ny=12, dx=.0173, dy=.0176, h=.0418, color=RED)
    # Sparse PET returns support the true grip, not a reversed label-to-cap match.
    bridge = patch(.551, .043, nx=1, ny=13, dx=0, dy=.108, color=GRAY)
    grip = patch(.551, .023, nx=2, ny=1, dx=.009, dy=0, color=GRAY)
    target, = detect(label, bridge, grip, cap)
    assert target["target_pose"] == pytest.approx([.551, .023, LOW+.031])
    assert target["bottle_yaw_rad"] == pytest.approx(math.pi/2)
    assert target["isolated"] and target["needs_extract"]

    # A second full-height label must not become the smaller label's cap.
    cap[0][:, 2] = LOW+.0606
    assert not detect(label, bridge, grip, cap)


def paired_bottle(x, y, degrees, spacing, n, *, attached):
    angle = math.radians(degrees)
    axis = np.array([math.cos(angle), math.sin(angle)])
    tip = [x, y] + .079*axis
    base = tip - spacing*axis
    label = patch(*base, nx=n//2, ny=2, dx=.028, dy=.004, color=RED)
    cap = patch(*tip, nx=7, ny=5, dx=.018, dy=.012, h=.034, color=RED)
    # The first cap shares a depth component with its label; the other has a PET gap.
    body = np.linspace(base, tip if attached else tip-.035*axis, 80)
    support = np.column_stack((body, np.full(len(body), LOW+.052)))
    return label, cap, (support, np.tile(GRAY, (len(body), 1)))


def test_neighbor_cap_at_85_mm_does_not_displace_the_119_mm_cap():
    first = paired_bottle(.652, .013, 21.5, .119, 166, attached=True)
    third = paired_bottle(.551, -.006, 75.7, .124, 162, attached=False)
    # The wrong label-to-cap edge also has five midpoint returns in this pile.
    bridge = patch(.593, .035, nx=5, ny=1, dx=.012, dy=0, color=GRAY)
    for scene in ((*first, bridge, *third), (*third, bridge, *first)):
        hits = sorted(detect(*scene), key=lambda c: c["target_pose"][0])
        assert len(hits) == 2
        for hit, (x, y, angle) in zip(hits, [(.551, -.006, 75.7), (.652, .013, 21.5)]):
            assert hit["target_pose"] == pytest.approx([x, y, LOW+.031])
            assert math.degrees(hit["bottle_yaw_rad"]) == pytest.approx(angle)


@pytest.mark.parametrize("color, expected", [(RED, .421), (BLUE, .600)])
def test_nominal_spacing_beats_label_size_across_a_shared_cap(color, expected):
    # The larger, closer label wins only for the 118 mm family, not the 135 mm family.
    front = patch(.382, .10, nx=21, ny=5, dx=.070, dy=.016, color=color)
    rear = patch(.635, .10, nx=19, ny=5, dx=.070, dy=.016, color=color)
    cap = patch(.500, .10, nx=7, ny=5, dx=.018, dy=.012, h=.034, color=color)
    bridges = [patch(x, .10, nx=5, ny=1, dx=.012, dy=0, color=GRAY) for x in (.441, .5675)]
    target, = detect(front, rear, cap, *bridges)
    assert target["target_pose"][:2] == pytest.approx([expected, .10])


def test_exposed_end_unblocks_a_t_junction(tmp_path):
    third = (.551, -.006, 75.7)
    clear = clutter_scene(tmp_path, [third])
    assert clear["isolated"] and clear["needs_extract"] and "hook_y_m" not in clear
    result = clutter_scene(tmp_path, [(.652, .013, 21.5), third])
    near, far = sorted(result["candidates"], key=lambda c: c["target_pose"][0])
    assert near["target_pose"] == clear["target_pose"] == result["target_pose"]
    assert near["isolated"] and near["hook_y_m"] == result["hook_y_m"] == .0539
    assert far["target_pose"][:2] == pytest.approx([.652, .013], abs=.001)
    assert not far["isolated"] and "hook_y_m" not in far


def test_rear_hook_pocket_count_height_and_lateral_limits():
    center, axis = np.array([.55, 0.]), np.array([0., 1.])
    rear, yh = center[0] + .031, .035
    points = np.column_stack((np.linspace(rear+.020, rear+.060, 10),
                              np.full(10, yh), np.full(10, .040)))
    args = center, axis, .031, .178, []
    assert solver._select_hook_y(points[:9], *args) == (yh, False)
    assert solver._select_hook_y(points, *args) == (0., True)
    for side in (-1, 1):
        points[:, 1] = yh + side*.032
        assert solver._select_hook_y(points, *args) == (yh, False)
    points[:, 1] = yh
    points[:, 2] = .024
    assert solver._select_hook_y(points, *args) == (yh, False)


def test_blocked_dive_or_pull_lane_cannot_request_a_blind_hook():
    bottle = patch(.55, .10, color=RED)
    wall = patch(.615, .10, nx=10, ny=21, dx=.010, dy=.20, h=.10, color=GRAY)
    blocked, = detect(bottle, wall)
    assert blocked["needs_extract"] and not blocked["isolated"] and "hook_y_m" not in blocked
    # A 10-point obstacle blocks just the first offset lane, not the 15-point corridor.
    pocket = np.tile([.615, .10, .045], (10, 1))
    lane = np.tile([.40, .13, .045], (10, 1))
    args = np.array([.55, .10]), np.array([0., -1.]), .031, .178, []
    assert solver._select_hook_y(np.vstack((pocket, lane[:9])), *args) == (.13, True)
    assert solver._select_hook_y(np.vstack((pocket, lane)), *args) == (.07, True)


def test_offset_hook_protects_nearby_uprights():
    pocket = np.tile([.615, .10, .045], (10, 1))
    args = pocket, np.array([.55, .10]), np.array([0., 1.]), .031, .178
    assert solver._select_hook_y(*args, [(.60, .236)]) == (.13, True)
    assert solver._select_hook_y(*args, [(.60, .234)]) == (.07, True)
    assert solver._select_hook_y(*args, [(.60, .10)]) is None
    assert solver._select_hook_y(*args, [(.50, .10)]) == (.13, True)


def test_longitudinal_bottle_does_not_scan_sideways():
    pocket = np.tile([.67, .10, .045], (10, 1))
    args = np.array([.55, .10]), np.array([1., 0.]), .031, .178, []
    assert solver._select_hook_y(pocket, *args) is None


def test_mirrored_adaptive_hook_returns_world_coordinates(tmp_path):
    bottles = [(.652, .013, 21.5), (.551, -.006, 75.7)]
    left = clutter_scene(tmp_path, bottles)
    right = clutter_scene(tmp_path, bottles, mirrored=True)
    assert (left["arm"], right["arm"]) == ("left", "right")
    assert right["target_pose"] == pytest.approx(np.array(left["target_pose"]) * [1, -1, 1])
    assert right["bottle_yaw_rad"] == pytest.approx(math.pi-left["bottle_yaw_rad"])
    assert right["hook_y_m"] == -left["hook_y_m"]


def test_auto_skips_organized_uprights_and_checks_both_arms(tmp_path, monkeypatch):
    # Reuse a calibrated RGB-D fixture; isolate ranking from segmentation noise.
    clutter_scene(tmp_path, [(.55, .10, 60)])
    data = {"frame": {"path": str(tmp_path / "clutter.png"), "depth_path": str(tmp_path / "depth.npy")},
            "calibration": {"K": [[500, 0, 200], [0, 500, 200], [0, 0, 1]],
                            "T_base_from_cam": [[1, 0, 0, .59], [0, -1, 0, .08], [0, 0, -1, .56], [0, 0, 0, 1]]},
            "place_surface": "low"}
    monkeypatch.setattr(solver, "_slot_state", lambda *args: "free")

    def views(arm, *args):
        c = dict(bottle_height_m=.178, bottle_radius_m=.031, confidence=.95)
        if arm == "right":
            c.update(target_pose=[.65, -.09, LOW+.089])
            return [c], [((1, .2, False, .95, -.03), c)]
        c.update(pose_type="fallen", target_pose=[.42, .10, LOW+.031], needs_extract=False)
        return [c], [((0, True, -.42, .95), c)]

    monkeypatch.setattr(solver, "_arm_candidates", views)
    assert solver.solve(data)["arm"] == "right"
    assert solver.solve(dict(data, slots_xy_m=[[.58, .20]]))["arm"] == "left"
    assert solver.solve(dict(data, slots_xy_m=[[.65, -.09], [.58, -.20]]))["arm"] == "left"


def test_neighbor_requires_headroom_for_raised_upright_pull():
    def select(lip, height, h=.178):
        c = dict(target_pose=[.65, .09, LOW+h/2], bottle_height_m=h, bottle_radius_m=.031, confidence=.95)
        cloud = (np.tile([.58, .09, LOW+height], (16, 1)),)
        return solver._select([c], cloud, LOW, lip, .563, None, None, None)

    assert select(-.185, .040)[0][-1]["needs_raised_pull"]
    assert select(-.185, .040, .180)[0][-1]["needs_raised_pull"]
    assert select(-.185, .040, .182)[0][-1]["needs_raised_pull"]
    assert not select(-.185, .040, .184)  # less than 15 mm of headroom
    assert not select(-.185, .048, .180)  # only 9 mm below the raised bottle
    assert not select(-.205, .040)  # no room to lift over this return
    assert not select(-.185, .065)  # at finger height
