"""Exercise route and waypoint safety in the map frame."""
import base64
import json
import math
import os
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from plugins.navi.map_planner import NavigationMap


def snapshot(rows, **fields):
    raw = bytes({".": 0, "#": 100, "?": 255}[c] for row in rows for c in row)
    return {"schema": "motus.navigation_map/1", "map_id": "floor", "revision": 1,
            "frame_id": "map", "segment_id": "floor", "width": len(rows[0]), "height": len(rows),
            "resolution_m": 1., "origin": {"x": 0., "y": 0., "yaw": 0.},
            "cells": base64.b64encode(zlib.compress(raw)).decode(), "places": [], **fields}


@pytest.mark.parametrize("marker", ["#", "?"])
def test_routes_around_wall_and_keeps_lookahead_on_accessible_side(marker):
    # Wall occupies x=[4,5], y=[0,5]. The disk must travel above it.
    grid = NavigationMap(snapshot(["...." + marker + "...."] * 5 + ["........."] * 4), .4)
    start, goal = (1.5, 1.3), (7.5, 1.5)
    path = grid.plan(start, goal)
    assert path[0] == start and path[-1] == goal
    assert max(p[1] for p in path) >= 5.4
    position, index = start, 0
    for _ in range(100):
        waypoint, index = grid.lookahead(position, path, index, 20.)
        step = math.dist(position, waypoint)
        assert step > 0
        alpha = min(1., .25 / step)
        position = tuple(a + alpha * (b-a) for a, b in zip(position, waypoint))
        dx = max(4. - position[0], 0., position[0] - 5.)
        assert math.hypot(dx, max(0., position[1] - 5.)) > .4
        if position == goal:
            break
    assert position == goal


def test_rotated_origin_and_fractional_endpoints_are_preserved():
    place = {"name": "dock", "x": 7.5, "y": 24.7, "yaw": .9}
    grid = NavigationMap(snapshot(["....."] * 3, origin={"x": 10., "y": 20., "yaw": math.pi / 2},
                                  places=[place]), .15)
    assert (grid.map_id, grid.revision, grid.frame_id) == ("floor", 1, "map")
    assert grid.places["dock"] == place
    start, end = (9.2, 21.5), (7.5, 24.7)
    path = grid.plan(start, end)
    assert path == [start, end]
    waypoint, index = grid.lookahead(start, path, 0, .65)
    assert math.dist(waypoint, start) == pytest.approx(.65)
    assert grid.lookahead(end, path, index, .65)[0] == end


@pytest.mark.parametrize("rows,start,end,radius", [
    ([".#", "#."], (.5, .5), (1.5, 1.5), .01),
    ([".??.."] * 4, (.5, 1.5), (3.5, 2.5), .25),
    ([".....", "##.##", "....."], (2.5, .5), (2.5, 2.5), .50),
    ([".....", "...#.", "....."], (2.9, 1.5), (.5, 1.5), .2),
    (["....."] * 4, (.2, 1.5), (3.5, 2.5), .2),
])
def test_no_corner_cutting_unsafe_footprint_or_endpoint_snapping(rows, start, end, radius):
    grid = NavigationMap(snapshot(rows), radius)
    with pytest.raises(ValueError):
        grid.plan(start, end)


def test_diameter_just_below_door_width_fits():
    grid = NavigationMap(snapshot(["....."] * 2 + ["##.##"] + ["....."] * 2), .49)
    assert grid.plan((2.5, .8), (2.5, 4.1)) == [(2.5, .8), (2.5, 4.1)]


def test_off_route_pose_on_other_side_of_wall_cannot_target_through_it():
    grid = NavigationMap(snapshot(["...#..."] * 5), .3)
    path = grid.plan((1.2, 1.5), (2.1, 3.5))
    with pytest.raises(ValueError):
        grid.lookahead((4.5, 2.5), path, 1, .5)


@pytest.mark.parametrize("fields", [
    {"schema": "other"}, {"map_id": ""}, {"frame_id": ""}, {"segment_id": None}, {"height": True},
    {"revision": True}, {"resolution_m": 0.}, {"width": 2}, {"cells": "??="},
    {"cells": base64.b64encode(zlib.compress(bytes([99, 0, 0, 0]))).decode()},
    {"cells": base64.b64encode(zlib.compress(bytes(60000))).decode()},
    {"cells": base64.b64encode(zlib.compress(bytes(4))[:-1]).decode()},
    {"places": [{"name": "a", "x": 0, "y": 1}] * 2},
    {"places": [{"name": "a", "x": 1, "y": float("nan")}]},
])
def test_malformed_snapshot_cannot_be_used(fields):
    with pytest.raises(ValueError):
        NavigationMap(snapshot(["...."], **fields), .2)


def test_local_segment_checks_the_swept_footprint_between_free_endpoints():
    grid = NavigationMap(snapshot(["......."] * 3 + ["...?..."] + ["......."] * 3), .3)
    assert grid.segment_clear((1., 2.6), (6., 2.6))
    assert not grid.segment_clear((1., 2.7), (6., 2.7))
    # Nearest point on a cell is its corner for the following diagonal pass.
    assert grid.segment_clear((1., 4.5), (4.5, 1.))
    assert not grid.segment_clear((1., 4.8), (4.8, 1.))


def test_plan_prefers_tracking_room_but_lookahead_accepts_safe_tracking_error():
    grid = NavigationMap(snapshot(["....#...."] * 4 + ["........."] * 5), .3, tracking_margin_m=.5)
    start, end = (1.5, 1.5), (7.5, 1.5)
    path = grid.plan(start, end)
    wall_check = NavigationMap(snapshot(["....#...."] * 4 + ["........."] * 5), .8)
    assert all(wall_check.segment_clear(a, b) for a, b in zip(path, path[1:]))
    # This leg is .6 m above the wall. Tracking remains safe at a .3 m base radius.
    position, corner = (3.7, 4.6), (5.5, 4.6)
    assert grid.lookahead(position, [corner], 0, 5.)[0] == corner


def test_optional_tracking_margin_does_not_close_a_door_the_chassis_fits():
    grid = NavigationMap(snapshot(["....."] * 2 + ["##.##"] + ["....."] * 2),
                         .42, tracking_margin_m=.15)
    assert grid.plan((2.5, .8), (2.5, 4.1)) == [(2.5, .8), (2.5, 4.1)]


def doorway(rows_open=9, marker="#", yaw=0.):
    # A 1 m thick separating wall across a 4 x 4 m room; 9 rows = .90 m.
    rows = []
    for y in range(40):
        neck = "." if 15 <= y < 15 + rows_open else marker
        rows.append("." * 15 + neck * 10 + "." * 15)
    return NavigationMap(snapshot(rows, resolution_m=.1, origin=dict(x=0., y=0., yaw=yaw)),
                         math.hypot(.45, .30) + .03, tracking_margin_m=.15,
                         half_length_m=.45, half_width_m=.30)


def test_lengthwise_passage_uses_actual_heading_and_handles_a_rotated_map():
    grid = doorway(yaw=math.pi/2)
    start, goal = (-1.95, .8), (-1.95, 3.2)
    assert not grid.segment_clear(start, goal)
    path = grid.plan(start, goal, start_yaw=math.pi/2)
    assert path == [start, goal]
    assert grid.lookahead((-1.95, 2.), path, 1, .5, yaw=math.pi/2)[0] == pytest.approx((-1.95, 2.5))
    assert grid.motion_clear((-1.95, 1.5, math.pi/2), (.5, 0., 0.), 2., waypoint=goal)
    with pytest.raises(ValueError):
        grid.plan((-1.95, 2.), goal, start_yaw=0.)


@pytest.mark.parametrize("marker", ["#", "?"])
def test_narrow_wall_and_unknown_openings_are_not_crossed(marker):
    grid = doorway(rows_open=6, marker=marker)
    with pytest.raises(ValueError):
        grid.plan((1., 1.8), (3., 1.8), start_yaw=0.)


def test_pivots_and_curved_packets_include_the_swept_rear_corners():
    grid = doorway()
    pose = (2., 1.95, 0.)
    assert grid.motion_clear(pose, (.22, 0., 0.), .7)
    assert not grid.motion_clear(pose, (0., 0., math.pi), 1.)
    assert not grid.motion_clear(pose, (.3, 0., 1.), 1.)
    assert not grid.motion_clear(pose, (0., .4, 0.), .5)
    assert not grid.motion_clear(pose, (.2, 0., 0.), .2, waypoint=(3., 2.6))
    assert grid.motion_clear((.75, .8, 0.), (0., 0., math.pi), 1.)


def test_off_axis_goals_are_reached_by_turning_in_the_room_before_the_door():
    grid = doorway()
    start, end = (.75, .85), (3.25, 3.15)
    path = grid.plan(start, end, start_yaw=math.pi/2)
    assert len(path) > 2 and path[0] == start and path[-1] == end
    yaw = math.pi/2
    for (x,y), (xx,yy) in zip(path, path[1:]):
        angle = math.atan2(yy-y, xx-x)
        turn = math.remainder(angle-yaw, 2*math.pi)
        assert grid.motion_clear((x, y, yaw), (0., 0., turn), 1.)
        assert grid.motion_clear((x, y, angle), (math.hypot(xx-x, yy-y), 0., 0.), 1.)
        yaw = angle


def test_tianyi_extended_map_blocks_unverified_glass_door():
    fixture = Path(__file__).parent / "fixtures" / "tianyi_2f_door_navigation_map.json"
    grid = NavigationMap(json.loads(fixture.read_text()), math.hypot(.30, .30) + .03, .15,
                         half_length_m=.30, half_width_m=.30)
    one, two = ((grid.places[name]["x"], grid.places[name]["y"]) for name in ("1", "2"))
    path = grid.plan(one, two, 0.)
    assert path[0] == one and path[-1] == two

    # Saved optimized base poses for source nodes 66 and 69, on opposite sides of the sill.
    before = (-6.9515314, 5.1423249)
    after = (-9.7125206, 5.2113457)
    for start, yaw, goal in ((before, -3.0200233, after),
                             (after, 3.0113101, one), (after, 3.0113101, two)):
        with pytest.raises(ValueError, match="footprint is outside known free space"):
            grid.plan(start, goal, yaw)


def test_oriented_path_allows_swept_turn_in_narrow_corner_without_full_pivot():
    # A 1.1 m-wide horizontal corridor (y in [1.4, 2.5)) bends 45 deg into a
    # diagonal corridor. A 1.0 x 0.4 m chassis (circumscribed radius ~0.57 m,
    # diameter ~1.14 m) has NO full-disk pivot room anywhere along the route,
    # yet its swept 45 deg turns clear the walls.
    rows = []
    for y in range(40):
        row = []
        for x in range(40):
            in_horiz = 14 <= y < 25 and x < 26
            in_diag = x >= 15 and -5 <= (y - x) < 7 and x < 36 and y < 36
            row.append("." if (in_horiz or in_diag) else "#")
        rows.append("".join(row))
    grid = NavigationMap(snapshot(rows, resolution_m=.1),
                         math.hypot(.50, .20) + .03, tracking_margin_m=.15,
                         half_length_m=.50, half_width_m=.20)
    start, goal = (.8, 1.95), (2.8, 2.95)
    path = grid.plan(start, goal, start_yaw=0.)
    assert path[0] == start and path[-1] == goal
    assert len(path) > 2
    assert not any(grid._clear(grid._grid(p), grid._grid(p), grid._radius) for p in path)
    yaw = 0.
    for (x, y), (xx, yy) in zip(path, path[1:]):
        angle = math.atan2(yy - y, xx - x)
        turn = math.remainder(angle - yaw, 2 * math.pi)
        assert grid.motion_clear((x, y, yaw), (0., 0., turn), 1.)
        assert grid.motion_clear((x, y, angle), (math.hypot(xx - x, yy - y), 0., 0.), 1.)
        yaw = angle


def test_bounded_start_and_goal_snapping_handles_wall_jitter_safely():
    # 0.05 m grid with a wall along x < 1.0 m (cols 0..19).
    rows = ["#" * 20 + "." * 40 for _ in range(40)]
    grid = NavigationMap(snapshot(rows, resolution_m=.05), .45)
    # Start is in a free cell at x=1.35 (0.35 m from wall < 0.45 m radius,
    # 0.125 m from nearest clear cell center at x=1.475 <= 0.20 m max_shift_m).
    path = grid.plan((1.35, 1.0), (2.2, 1.0))
    assert path[-1] == (2.2, 1.0)
    assert math.dist(path[0], (1.35, 1.0)) <= .20
    assert grid.segment_clear(path[0], path[-1])

    # Goal is in a free cell at x=1.18 (0.295 m from nearest clear cell center
    # at x=1.475: within the increased 0.35 m max_shift_m, beyond old 0.25 m).
    goal_path = grid.plan((2.2, 1.0), (1.18, 1.0))
    assert goal_path[0] == (2.2, 1.0)
    assert math.dist(goal_path[-1], (1.18, 1.0)) <= .35
    assert grid.segment_clear(goal_path[0], goal_path[-1])

    # Start inside a wall cell or > 0.20 m from any clear cell must still fail.
    with pytest.raises(ValueError):
        grid.plan((.95, 1.0), (2.2, 1.0))
    with pytest.raises(ValueError):
        grid.plan((1.15, 1.0), (2.2, 1.0))


def test_find_escape_entry_recovers_near_boundary_start_without_weakening_goal():
    # 0.05 m grid with a wall along x < 1.0 m (cols 0..19).
    rows = ["#" * 20 + "." * 40 for _ in range(40)]
    grid = NavigationMap(snapshot(rows, resolution_m=.05), .45)
    # Start is inside an occupied edge cell at x=0.95 (0.525 m from nearest clear cell at x=1.475).
    escaped = grid.find_escape_entry((.95, 1.0), (2.2, 1.0))
    assert escaped is not None
    entry, path = escaped
    assert math.dist(entry, (.95, 1.0)) <= .85
    assert path[0] == entry and path[-1] == (2.2, 1.0)
    assert grid.segment_clear(path[0], path[-1])
    # Start deep inside wall (> 0.85 m from clear space) must still be refused.
    assert grid.find_escape_entry((.20, 1.0), (2.2, 1.0)) is None
    # Invalid goal inside wall must still be refused.
    assert grid.find_escape_entry((.95, 1.0), (.50, 1.0)) is None

    # Thin wall separating two rooms: robot on left side must NOT escape through wall to right room.
    split_rows = ["." * 20 + "##" + "." * 20 for _ in range(40)]
    split_grid = NavigationMap(snapshot(split_rows, resolution_m=.05), .30)
    # Start at x=0.90 (free cell just left of wall at cols 20..21 = x 1.00..1.10), goal on right at x=1.60.
    assert split_grid.find_escape_entry((.90, 1.0), (1.60, 1.0)) is None


def test_large_floorplan_plans_without_scipy_or_cv2(monkeypatch):
    """Full-size maps (>250k cells) must succeed using the pure-NumPy bounded EDT."""
    import builtins
    import numpy as np
    real_import = builtins.__import__

    def no_native_edt(name, *args, **kwargs):
        if name == "cv2" or name.startswith("scipy"):
            raise ImportError(f"blocked {name} for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_native_edt)
    # 600x600 cells (360,000 cells, 30 m x 30 m at 0.05 m/cell) with a dividing wall + doorway.
    cells = np.zeros((600, 600), dtype=np.int8)
    cells[0, :] = cells[-1, :] = cells[:, 0] = cells[:, -1] = 100
    cells[:, 300] = 100
    cells[280:320, 300] = 0  # 2.0 m doorway
    payload = {
        "schema": "motus.navigation_map/1",
        "map_id": "big-floor",
        "frame_id": "map",
        "segment_id": "seg-1",
        "revision": 1,
        "width": 600,
        "height": 600,
        "resolution_m": 0.05,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(),
        "places": [],
    }
    grid = NavigationMap(payload, 0.45, tracking_margin_m=0.15)
    path = grid.plan((5.0, 15.0), (25.0, 15.0))
    assert path[0] == (5.0, 15.0)
    assert path[-1] == (25.0, 15.0)
    assert all(grid.segment_clear(a, b) for a, b in zip(path, path[1:]))


def test_plan_reference_reroutes_around_dynamic_blocked_zone_and_detects_dead_end():
    # Two-corridor loop: shorter top corridor (y=2) and longer bottom corridor (y=8).
    rows = [
        "#" * 12,
        "#" + "." * 10 + "#",
        "#" + "." * 10 + "#",  # top corridor (y=2..3)
        "#" + "." * 10 + "#",
        "#..######..#",
        "#..######..#",
        "#..######..#",
        "#" + "." * 10 + "#",
        "#" + "." * 10 + "#",  # bottom corridor (y=7..9)
        "#" + "." * 10 + "#",
        "#" * 12,
    ]
    grid = NavigationMap(snapshot(rows, resolution_m=1.0), 0.35)
    start, goal = (1.5, 2.5), (10.5, 2.5)
    path_open, _ = grid.plan_reference(start, goal)
    assert max(p[1] for p in path_open) < 4.5

    # Stamping a blocked zone across the top corridor forces rerouting via bottom.
    zones = [(6.0, 2.5, 1.8)]
    path_rerouted, _ = grid.plan_reference(start, goal, blocked_zones=zones)
    assert max(p[1] for p in path_rerouted) >= 7.0
    assert grid.path_enters_blocked_zones(path_rerouted, zones) is False

    # Single-corridor dead end still returns a finite path and reports True.
    single = NavigationMap(snapshot(["#" * 12, "#" + "." * 10 + "#", "#" + "." * 10 + "#", "#" * 12], resolution_m=1.0), 0.35)
    dead_end_zones = [(6.0, 2.0, 1.5)]
    dead_path, _ = single.plan_reference((1.5, 2.0), (10.5, 2.0), blocked_zones=dead_end_zones)
    assert dead_path[0] == (1.5, 2.0) and dead_path[-1] == (10.5, 2.0)
    assert single.path_enters_blocked_zones(dead_path, dead_end_zones) is True


def test_plan_reference_crosses_short_unknown_gap_instead_of_giant_detour():
    import numpy as np

    # Direct corridor (y=2..4) has a 1.0 m unknown gap at x=6; a much longer
    # all-free detour loops down to y=12..14. Soft A* should cross the short gap.
    w, h = 16, 16
    cells = np.full((h, w), 100, dtype=np.int8)
    cells[1:5, 1:15] = 0       # direct top corridor
    cells[1:5, 7:9] = -1       # ~1.0 m unknown depth gap (0.5 m/cell -> 2 cells)
    cells[1:15, 1:3] = 0       # west connector
    cells[1:15, 13:15] = 0     # east connector
    cells[12:15, 1:15] = 0     # long south detour
    payload = {
        "schema": "motus.navigation_map/1",
        "map_id": "gap_map",
        "frame_id": "map",
        "segment_id": "seg1",
        "revision": 1,
        "width": w,
        "height": h,
        "resolution_m": 0.5,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(),
        "places": [],
    }
    grid = NavigationMap(payload, 0.30, 0.05)
    path, _ = grid.plan_reference((1.0, 1.5), (7.0, 1.5))
    assert max(p[1] for p in path) < 3.0, f"expected direct corridor across short gap, got {path}"


def test_plan_reference_never_punches_through_solid_wall_even_with_long_detour_or_blocked_zone():
    """A 1-cell solid wall separating two corridors must never be punched through,
    even when the detour is >15 m long or a blocked_zone sits in the doorway."""
    import base64
    import zlib
    import numpy as np

    # 200 x 60 grid at 0.10 m/cell (20 m x 6 m):
    # Thin 1-cell horizontal wall at y=30 from x=0..189, doorway at x=190..199.
    h, w = 60, 200
    cells = np.zeros((h, w), dtype=np.int8)
    cells[30, :190] = 100
    payload = {
        "schema": "motus.navigation_map/1",
        "map_id": "wall_detour",
        "frame_id": "map",
        "segment_id": "seg1",
        "revision": 1,
        "width": w,
        "height": h,
        "resolution_m": 0.1,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(),
        "places": [],
    }
    grid = NavigationMap(payload, 0.30, 0.05)
    # Start on south side (1.0, 2.0), goal directly across wall on north side (1.0, 4.0):
    # Detour via doorway at x=19.5 is ~38 m (~380 cells), yet must go around wall.
    path, _ = grid.plan_reference((1.0, 2.0), (1.0, 4.0))
    assert max(p[0] for p in path) >= 18.5, f"path punched through wall: {path}"
    for a, b in zip(path[:-1], path[1:]):
        assert not grid.segment_hits_occupied(a, b), f"simplified segment clipped wall: {a}->{b}"

    # Even with a dynamic blocked_zone stamped in the doorway, must NOT punch through wall.
    path_bz, _ = grid.plan_reference((1.0, 2.0), (1.0, 4.0), blocked_zones=[(19.5, 3.0, 0.45)])
    assert max(p[0] for p in path_bz) >= 18.5, f"blocked_zone caused wall punch: {path_bz}"
    for a, b in zip(path_bz[:-1], path_bz[1:]):
        assert not grid.segment_hits_occupied(a, b), f"blocked_zone segment clipped wall: {a}->{b}"


def test_plan_reference_avoids_impassable_narrow_gap_for_wider_corridor():
    """A 0.40 m gap (narrower than chassis 2*half_width=0.60 m) must be bypassed
    in favor of a longer 1.40 m passable corridor."""
    import base64
    import zlib
    import numpy as np

    # 80 x 80 grid at 0.10 m/cell (8 m x 8 m): vertical wall at x=40 with two openings:
    # - narrow 0.40 m gap at y=18..21 (impassable for half_width=0.30 m)
    # - wide 1.40 m doorway at y=55..68 (passable)
    h, w = 80, 80
    cells = np.zeros((h, w), dtype=np.int8)
    cells[:, 40] = 100
    cells[18:22, 40] = 0
    cells[55:69, 40] = 0
    payload = {
        "schema": "motus.navigation_map/1", "map_id": "narrow_gap", "frame_id": "map",
        "segment_id": "seg1", "revision": 1, "width": w, "height": h, "resolution_m": 0.1,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(), "places": [],
    }
    grid = NavigationMap(payload, 0.50, 0.15, half_length_m=0.35, half_width_m=0.30)
    path, _ = grid.plan_reference((2.0, 2.0), (6.0, 2.0))
    # Crossing points near x=4.0 must go through the wide doorway (y >= 5.0), not the 0.40 m gap.
    cross_ys = [p[1] for p in path if 3.4 <= p[0] <= 4.6]
    assert cross_ys and min(cross_ys) >= 5.0, f"path entered impassable 0.40 m gap: {path}"


def test_plan_reference_still_uses_passable_doorway_and_preserves_corner_clearance():
    """An 0.85 m doorway (> 2*half_width=0.55 m, < 2*turn_radius) remains passable
    and polyline simplification must not clip the doorway jamb."""
    import base64
    import zlib
    import numpy as np

    # 80 x 80 grid at 0.05 m/cell (4 m x 4 m): wall at x=40 with 0.85 m doorway at y=32..48 (17 cells).
    h, w = 80, 80
    cells = np.zeros((h, w), dtype=np.int8)
    cells[:, 40] = 100
    cells[32:49, 40] = 0
    payload = {
        "schema": "motus.navigation_map/1", "map_id": "door_85cm", "frame_id": "map",
        "segment_id": "seg1", "revision": 1, "width": w, "height": h, "resolution_m": 0.05,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(), "places": [],
    }
    grid = NavigationMap(payload, 0.50, 0.15, half_length_m=0.41, half_width_m=0.275,
                         vx_max=0.5, wz_max=1.0, omnidirectional=False)
    # L-shaped approach from below-left to above-right through the 85 cm doorway.
    path, _ = grid.plan_reference((1.0, 0.8), (3.0, 3.2))
    for a, b in zip(path[:-1], path[1:]):
        assert not grid.segment_clips_clearance(a, b), f"simplified segment clipped doorway clearance: {a}->{b}"


def test_plan_reference_prefers_fast_wide_corridor_over_tight_squeezed_shortcut():
    """Between a tight 0.65 m squeeze and a slightly longer 2.0 m wide corridor,
    the travel-time cost field prefers the wide full-speed corridor."""
    import base64
    import zlib
    import numpy as np

    # 120 x 80 grid at 0.10 m/cell (12 m x 8 m):
    # Top corridor y=10..16 (0.7 m wide, tight for half_width=0.275 m, pref=0.65 m)
    # Bottom corridor y=35..55 (2.1 m wide, full-speed center)
    h, w = 80, 120
    cells = np.full((h, w), 100, dtype=np.int8)
    cells[10:17, 10:110] = 0    # tight straight corridor (10 m long)
    cells[10:56, 10:25] = 0     # west hall
    cells[10:56, 95:110] = 0    # east hall
    cells[35:56, 10:110] = 0    # wide corridor (~4 m detour, full speed)
    payload = {
        "schema": "motus.navigation_map/1", "map_id": "speed_choice", "frame_id": "map",
        "segment_id": "seg1", "revision": 1, "width": w, "height": h, "resolution_m": 0.1,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(), "places": [],
    }
    grid = NavigationMap(payload, 0.45, 0.20, half_length_m=0.35, half_width_m=0.275,
                         vx_max=0.5, wz_max=0.8, omnidirectional=False)
    path, _ = grid.plan_reference((1.5, 2.2), (10.5, 2.2))
    assert max(p[1] for p in path) >= 3.5, f"expected wide full-speed corridor, got {path}"


def test_plan_reference_uses_start_yaw_to_break_symmetric_fork():
    """On a symmetric loop around a central pillar, start_yaw breaks the tie
    toward the branch aligned with the robot's current heading."""
    import base64
    import zlib
    import numpy as np

    h, w = 80, 80
    cells = np.zeros((h, w), dtype=np.int8)
    cells[25:55, 30:50] = 100  # symmetric central pillar
    payload = {
        "schema": "motus.navigation_map/1", "map_id": "sym_fork", "frame_id": "map",
        "segment_id": "seg1", "revision": 1, "width": w, "height": h, "resolution_m": 0.1,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(), "places": [],
    }
    grid = NavigationMap(payload, 0.40, 0.10, half_length_m=0.30, half_width_m=0.25,
                         vx_max=0.5, wz_max=0.8, omnidirectional=False)
    path_north, _ = grid.plan_reference((1.5, 4.0), (6.5, 4.0), start_yaw=math.pi / 2)
    path_south, _ = grid.plan_reference((1.5, 4.0), (6.5, 4.0), start_yaw=-math.pi / 2)
    assert max(p[1] for p in path_north) > 5.5, f"expected north branch for +pi/2 yaw: {path_north}"
    assert min(p[1] for p in path_south) < 2.5, f"expected south branch for -pi/2 yaw: {path_south}"


def test_plan_reference_wall_hugging_start_pulls_away_before_doorway():
    """When starting 15 cm from the wall beside a doorway, string-pulling must NOT
    flatten the escape segment into a wall-scraping chord along the jamb."""
    import base64
    import zlib
    import numpy as np

    h, w = 120, 200
    cells = np.full((h, w), 100, dtype=np.int8)
    cells[20:100, 10:70] = 0    # room x in [0.5, 3.5], y in [1.0, 5.0]
    cells[52:69, 70:76] = 0     # 85 cm doorway at x=3.5..3.8, y=2.60..3.45
    cells[35:85, 76:190] = 0    # corridor
    payload = {
        "schema": "motus.navigation_map/1", "map_id": "wall_exit", "frame_id": "map",
        "segment_id": "seg1", "revision": 1, "width": w, "height": h, "resolution_m": 0.05,
        "origin": {"x": 0.0, "y": 0.0, "yaw": 0.0},
        "cells": base64.b64encode(zlib.compress(cells.tobytes())).decode(), "places": [],
    }
    grid = NavigationMap(payload, 0.50, 0.15, half_length_m=0.4125, half_width_m=0.275,
                         vx_max=0.5, wz_max=1.0, omnidirectional=False)
    path, _ = grid.plan_reference((3.35, 1.80), (9.0, 3.0), start_yaw=0.0)
    # First waypoint must pull left into open space (x <= 3.25) rather than scraping x=3.35..3.38.
    assert path[1][0] <= 3.25, f"path scraped right wall instead of pulling away: {path}"
    for a, b in zip(path[:-1], path[1:]):
        assert not grid.segment_clips_clearance(a, b), f"segment clipped clearance: {a}->{b}"
