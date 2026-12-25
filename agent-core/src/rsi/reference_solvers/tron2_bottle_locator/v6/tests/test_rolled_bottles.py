"""Floor-cloud edge cases, run independently of the three-file native bundle."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location("locator_v6", Path(__file__).parents[1] / "solver.py")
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


def label_cap(n=15, distance=.10, color=RED):
    label = patch(.407, .125, nx=8, ny=5, dx=.035, dy=.020, color=RED)
    cap = patch(.407, .125-distance, nx=n, ny=1, dx=.018, dy=0, h=.032, color=color)
    return label, cap


def test_minimal_color_pair_without_intervening_depth():
    target, = detect(*label_cap())
    assert target["target_pose"] == pytest.approx([.407, .102, LOW+.031])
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


@pytest.mark.parametrize("x,n,bx", [(.409, 10, .358), (.50, 15, .391)])
def test_exact_flank_and_pull_blocker_counts(x, n, bx):
    bottle = patch(x, .09)
    for count in (n-1, n):
        # Outside the bottle band but still in the fingers or extraction path.
        blocker = patch(bx, .09, nx=count, ny=1, dx=.002, dy=0, h=.10, color=GRAY)
        target, = detect(bottle, blocker)
        assert target["isolated"] is (count < n)
        assert target["needs_extract"] is (x > .43)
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
    assert target["isolated"] and target["needs_extract"]


def test_merged_cap_and_foreground_only_produce_one_target():
    body = patch(.407, .09, color=GRAY)
    target, = detect(body, *label_cap())
    assert target["target_pose"] == pytest.approx([.407, .102, LOW+.031])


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
        assert target["target_pose"] == pytest.approx([.65752, .05988, LOW+.031])
        assert target["bottle_yaw_rad"] == pytest.approx(math.atan2(-.101, .046) % math.pi)
        assert target["bottle_height_m"] == .178 and target["bottle_radius_m"] == .031
        assert target["reachable"] and target["isolated"] and target["needs_extract"]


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
    assert target["target_pose"] == pytest.approx([.530+.12*.044, .10-.12*.099, LOW+.031])


@pytest.mark.parametrize("color", [RED, BLUE])
def test_colored_patch_on_another_body_is_not_a_cap(color):
    left, right = patch(.53, .10, color=GRAY), patch(.63, .10, color=GRAY)
    left[1].reshape(31, 11, 3)[13:18, 1:10] = color
    right[1].reshape(31, 11, 3)[13:18, 4:7] = color
    targets = detect(left, right)
    assert [t["target_pose"][0] for t in targets] == pytest.approx([.53, .63] if color == RED else [.53])
