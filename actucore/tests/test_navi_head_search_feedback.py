"""Closed-loop head-first search with the camera mounted on the moving head."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from plugins.navi import policy as P


def _mount(yaw):
    pitch = math.radians(29.35)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[sy, -sp*cy, cp*cy, 0.07],
                     [-cy, -sp*sy, cp*sy, 0.007],
                     [0., -cp, -sp, 1.3],
                     [0., 0., 0., 1.]])


def _cfg():
    return P.Config(head_wz_max=1., head_wy_max=.6,
                    reactive_intrinsics=(80, 60., 40.),
                    reactive_vertical_intrinsics=(60, 60., 30.))


def _tick(state, config, depth, tick):
    detections = {"timestamp": 1000. + tick * .1, "objects": []}
    base = P.step(detections=detections, depth=depth, odom=None, config=config, state=state, dt=.1)
    head = P.head_command(decision=base, detections=detections, depth=depth, config=config, state=state, dt=.1)
    return base, head


def test_measured_and_open_loop_scans_cover_both_sides_and_return_before_turn():
    for feedback, lidar in ((True, False), (True, True), (False, False)):
        cfg = _cfg()
        state = P.State(target="chair")
        angles = [0.]
        for tick in range(450):
            depth = {"source_ms": 1000000 + tick * 100}
            if feedback:
                depth.update(map=np.full((60, 80), 2.), body_from_optical=_mount(angles[-1]))
            else:
                depth["bands"] = {"left": 2., "center": 2., "right": 2.}
            if lidar:
                depth["lidar_points"] = np.array([[2., 0.], [-2., 0.]])
            base, head = _tick(state, cfg, depth, tick)
            if base.values and base.values[5]:
                assert abs(angles[-1]) <= cfg.head_yaw_deadband_rad
                break
            assert base.values == [0.] * 6
            angles.append(angles[-1] + head.values[5] * .1)
        else:
            raise AssertionError("base search never started")
        assert min(angles) < -1.15 and max(angles) > 1.15


def test_blocked_chassis_can_look_for_target_without_rotating_base():
    cfg = _cfg()
    state = P.State(target="chair")
    yaw = 0.
    scan_completed = False
    for tick in range(250):
        depth = {"source_ms": 1000000 + tick*100, "bands": {"left": .2, "center": .2, "right": .2}}
        base, head = _tick(state, cfg, depth, tick)
        assert not any(base.values or [])
        yaw += head.values[5] * .1
        if state.head_search.phase == "body":
            scan_completed = True
    assert scan_completed
    assert abs(yaw) <= cfg.head_yaw_deadband_rad


def test_reacquisition_starts_with_the_head_and_stalled_off_axis_fk_never_releases_base():
    cfg = _cfg()
    cfg.search_timeout_s = 1.0
    state = P.State(target="chair")
    state.reactive.last_target_yaw = -.4  # previously seen, now missing
    for tick in range(40):
        depth = {"source_ms": 1000000 + tick*100,
                 "body_from_optical": _mount(-.4), "map": np.full((60, 80), 2.)}
        base, head = _tick(state, cfg, depth, tick)
        assert not any(base.values or [])
        if tick == 0:
            assert head.mode == "scan"
        if base.status == P.FAILED:
            break
    assert base.status == P.FAILED
    assert state.failed_reason


def test_visible_candidate_ends_scan_and_holds_the_base_until_neutral():
    cfg = _cfg()
    state = P.State(target="chair")
    yaw = 0.
    for tick in range(70):
        depth = {"source_ms": 1000000 + tick * 100,
                 "bands": {"left": 2., "center": 2., "right": 2.},
                 "body_from_optical": _mount(yaw)}
        detections = {"timestamp": 1000. + tick * .1, "objects": []}
        if tick >= 10:
            detections["objects"] = [{"name": "chair", "confidence": .98, "position": [0., 0.]}]
        base = P.step(detections=detections, depth=depth, odom=None, config=cfg, state=state, dt=.1)
        head = P.head_command(decision=base, detections=detections, depth=depth, config=cfg,
                              state=state, dt=.1)
        if tick == 10:
            assert yaw < -.3 and head.mode == "recenter" and head.values[5] > 0
        if base.values and any(base.values):
            assert tick > 10
            assert abs(yaw) <= cfg.head_yaw_deadband_rad
            break
        yaw += head.values[5] * .1
    else:
        raise AssertionError("visible target never handed back to navigation")
