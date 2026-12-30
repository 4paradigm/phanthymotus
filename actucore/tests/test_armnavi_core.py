"""Unit tests for pure ROS-free `armnavi` modules: geometry, profile, camera, depth, track, policy."""

from __future__ import annotations

import math
import zlib

import numpy as np
import pytest

from plugins.armnavi import camera as C
from plugins.armnavi import depth as D
from plugins.armnavi import geometry as G
from plugins.armnavi import policy as P
from plugins.armnavi import profile as Prof
from plugins.armnavi.track import (
    COASTING,
    CONFIRMED,
    LOST,
    TENTATIVE,
    Observation3D,
    TargetTracker3D,
    TrackerConfig,
)


def _encode_depth(depth_m: np.ndarray) -> bytes:
    mm = np.where(np.isfinite(depth_m) & (depth_m > 0), np.round(depth_m * 1000.0), 0).astype("<u2")
    return zlib.compress(mm.tobytes())


# ── Geometry & Hand-Agnostic TCP Equivalence ─────────────────────────────────


def test_tcp_flange_roundtrip_across_all_presets():
    flange = (0.35, -0.12, 0.42, 0.0, 0.0, 0.0, 1.0)
    for preset in Prof.PRESETS.values():
        tcp = G.flange_to_tcp(flange, preset.tcp_offset)
        back = G.tcp_to_flange(tcp, preset.tcp_offset)
        pos_err, rot_err = G.pose_distance(flange, back)
        assert pos_err < 1e-9
        assert rot_err < 1e-9


def test_different_hands_produce_different_flange_poses_but_identical_tcp_semantics():
    """Core architecture invariant: parallel_gripper (top-down, 15cm axial) vs
    dexterous_hand (side, palm-offset + 90deg rotated) produce completely different
    flange poses for the SAME target object, yet both place their own functional
    TCP at `target - standoff * approach_dir` with `+Z_tcp == approach_dir`."""
    target = np.array([0.45, 0.05, 0.20], dtype=np.float64)
    live_tcp = (0.25, 0.0, 0.35, 1.0, 0.0, 0.0, 0.0)
    cfg = P.Config()

    gripper = Prof.PRESETS["parallel_gripper"]
    hand = Prof.PRESETS["dexterous_hand"]

    tcp_g, dir_g = P.compute_approach_tcp_pose(target, live_tcp, gripper, cfg)
    flange_g = G.tcp_to_flange(tcp_g, gripper.tcp_offset)

    tcp_h, dir_h = P.compute_approach_tcp_pose(target, live_tcp, hand, cfg)
    flange_h = G.tcp_to_flange(tcp_h, hand.tcp_offset)

    # Flange poses genuinely differ in both position and orientation
    flange_pos_diff, flange_rot_diff = G.pose_distance(flange_g, flange_h)
    assert flange_pos_diff > 0.10
    assert flange_rot_diff > 0.50

    # Yet transforming each flange back to its own TCP satisfies the exact same contract
    for flange, prof, expected_dir in ((flange_g, gripper, dir_g), (flange_h, hand, dir_h)):
        recovered_tcp = G.flange_to_tcp(flange, prof.tcp_offset)
        expected_pos = target - prof.standoff_m * np.array(expected_dir)
        assert np.allclose(recovered_tcp[:3], expected_pos, atol=1e-6)
        z_tcp = G.quat_to_matrix(recovered_tcp[3:7])[:, 2]
        assert np.allclose(z_tcp, expected_dir, atol=1e-6)


def test_profile_validation_rejects_bad_inputs():
    with pytest.raises(Prof.ProfileError):
        Prof.parse_profile("nonexistent_hand")
    with pytest.raises(Prof.ProfileError):
        Prof.parse_profile({"tcp_offset": [0, 0, 0.1, 0, 0, 0, 5.0]})
    with pytest.raises(Prof.ProfileError):
        Prof.parse_profile({"standoff_m": -0.05})
    with pytest.raises(Prof.ProfileError):
        Prof.parse_profile({"approach_mode": "custom"})  # missing approach_dir
    with pytest.raises(Prof.ProfileError):
        Prof.parse_profile({"envelope_radius_m": 0.0})

    custom = Prof.parse_profile(
        {
            "schema": Prof.SCHEMA,
            "name": "linkerhand_l20",
            "preset": "dexterous_hand",
            "standoff_m": 0.14,
            "insert_depth_m": 0.10,
        }
    )
    assert custom.name == "linkerhand_l20"
    assert custom.approach_mode == "side"
    assert custom.standoff_m == pytest.approx(0.14)
    assert custom.insert_depth_m == pytest.approx(0.10)


# ── Camera Intrinsics, Extrinsics & 3D Back-Projection ───────────────────────


def test_camera_eye_to_hand_and_eye_in_hand_roundtrip():
    decl = {
        "schema": C.SCHEMA,
        "topic": "/cam/depth",
        "id": "realsense/d435/depth",
        "width": 640,
        "height": 480,
        "K": [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0],
        "extrinsics": {
            "schema": C.EXTRINSICS_SCHEMA,
            "mount": "eye_to_hand",
            "parent_frame": "base_link",
            "translation": [0.10, 0.0, 0.80],
            # Optical +Z pointing straight down (-Z_base), +X right (+Y_base), +Y down (-X_base)
            "matrix": [
                [0.0, -1.0, 0.0, 0.40],
                [-1.0, 0.0, 0.0, 0.05],
                [0.0, 0.0, -1.0, 0.90],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "source": "measured",
        },
    }
    intr, notes = C.parse_intrinsics(decl)
    assert not notes
    extr, err = C.extract_declared_extrinsics(decl)
    assert err == "" and extr is not None and extr.mount == "eye_to_hand"

    # Centre pixel (0.5, 0.5) at depth 0.70m -> cam=(0, 0, 0.70) -> base=(0.40, 0.05, 0.20)
    p_cam = C.pixel_norm_to_camera_3d(0.5, 0.5, 0.70, intr)
    p_base = C.camera_to_base_3d(p_cam, extr)
    assert np.allclose(p_base, [0.40, 0.05, 0.20], atol=1e-6)

    proj = C.base_to_pixel(p_base, extr, intr)
    assert proj is not None
    assert proj[0] == pytest.approx(320.0, abs=1e-4)
    assert proj[1] == pytest.approx(240.0, abs=1e-4)
    assert proj[2] == pytest.approx(0.70, abs=1e-4)

    # Eye-in-hand composes live flange pose
    eih = C.parse_extrinsics({
        "mount": "eye_in_hand",
        "parent_frame": "ee_link",
        "translation": [0.0, 0.0, 0.05],
        "quaternion": [0.0, 0.0, 0.0, 1.0],
    })
    T_flange = G.pose_to_matrix((0.30, 0.10, 0.40, 0.0, 0.0, 0.0, 1.0))
    p_base_eih = C.camera_to_base_3d([0.0, 0.0, 0.25], eih, flange_matrix_base=T_flange)
    assert np.allclose(p_base_eih, [0.30, 0.10, 0.70], atol=1e-6)


def test_camera_extrinsics_rejects_bad_rotation():
    with pytest.raises(C.CameraGeometryError):
        C.parse_extrinsics({
            "mount": "eye_to_hand",
            "parent_frame": "base_link",
            "matrix": [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        })


# ── Depth Decoding & Target Sampling ─────────────────────────────────────────


def test_depth_sample_target_ignores_background_corners_and_holes():
    intr = C.Intrinsics(width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0, source="K")
    depth = np.full((480, 640), 1.50, dtype=np.float32)  # far table/background
    # Put an object at 0.65m inside central inner crop of box [0.4, 0.4, 0.6, 0.6]
    depth[210:270, 280:360] = 0.65
    # Punch some holes (0 -> NaN)
    depth[210:225, 280:300] = np.nan
    buf = _encode_depth(depth)
    decoded = D.decode_zlib(buf)

    sample = D.sample_target({"bbox_norm": [0.4, 0.4, 0.6, 0.6]}, decoded, intr)
    assert sample is not None
    assert sample.depth_m == pytest.approx(0.65, abs=0.005)
    assert sample.extent_m[0] > 0.10 and sample.extent_m[1] > 0.08

    # All-zero / NaN box returns None (never 0m!)
    empty = np.full((480, 640), np.nan, dtype=np.float32)
    assert D.sample_target({"bbox_norm": [0.4, 0.4, 0.6, 0.6]}, empty, intr) is None


# ── 3D Tracker Lifecycle ─────────────────────────────────────────────────────


def test_tracker_3d_lifecycle_confirm_gate_coast_and_lost():
    tr = TargetTracker3D(TrackerConfig(confirm_hits=3, confirm_window=5, gate_radius_m=0.15, max_coast_s=0.5))
    obs_true = Observation3D(
        position_base=np.array([0.45, 0.05, 0.20]),
        depth_m=0.70,
        extent_m=(0.08, 0.10),
        confidence=0.85,
    )

    # 1st and 2nd hit stay tentative (not drivable)
    tr.update([obs_true], 0.1)
    assert tr.state == TENTATIVE and not tr.is_drivable
    tr.update([obs_true], 0.1)
    assert tr.state == TENTATIVE and not tr.is_drivable

    # 3rd hit confirms
    tr.update([obs_true], 0.1)
    assert tr.state == CONFIRMED and tr.is_live_confirmed

    # Outlier jump 0.6m away is rejected -> coasts instead of jumping!
    obs_jump = Observation3D(
        position_base=np.array([1.05, 0.05, 0.20]),
        depth_m=1.20,
        extent_m=(0.08, 0.10),
        confidence=0.95,
    )
    tr.update([obs_jump], 0.1)
    assert tr.state == COASTING and tr.is_drivable and not tr.is_live_confirmed
    assert np.allclose(tr.position, [0.45, 0.05, 0.20], atol=0.02)

    # Sustained loss beyond max_coast_s transitions to LOST
    for _ in range(6):
        tr.update([], 0.1)
    assert tr.state == LOST and not tr.is_drivable


# ── Policy State Machine & Safety Guards ─────────────────────────────────────


def test_policy_safe_transit_then_approach_and_handoff():
    cfg = P.Config(
        max_linear_speed_m_s=0.30,
        max_angular_speed_rad_s=2.0,
        transit_clearance_m=0.10,
        transit_trigger_xy_m=0.12,
        settle_s=0.10,
        min_table_z_m=0.02,
    )
    prof = Prof.PRESETS["parallel_gripper"]
    state = P.State(
        mode=P.MODE_APPROACH,
        target="cup",
        frame="base_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )

    # Start TCP low at (0.20, -0.25, 0.15), target on table at (0.45, 0.15, 0.12)
    # Horizontal distance ~0.47m > transit_trigger_xy_m -> must LIFT first!
    live_tcp = (0.20, -0.25, 0.15, 1.0, 0.0, 0.0, 0.0)
    live_flange = G.tcp_to_flange(live_tcp, prof.tcp_offset)
    obs = [Observation3D(
        position_base=np.array([0.45, 0.15, 0.12]),
        depth_m=0.60,
        extent_m=(0.07, 0.10),
        confidence=0.90,
    )]

    saw_transit = False
    max_tcp_z = live_tcp[2]
    arrived_dec = None

    for _ in range(120):
        dec = P.step(
            candidates_3d=obs,
            live_flange_pose=live_flange,
            has_extrinsics=True,
            config=cfg,
            state=state,
            dt=0.05,
        )
        if dec.status == P.TRANSIT:
            saw_transit = True
        if dec.flange_pose is not None:
            # Ideal arm follows commanded flange pose
            live_flange = dec.flange_pose
            cur_tcp = G.flange_to_tcp(live_flange, prof.tcp_offset)
            max_tcp_z = max(max_tcp_z, cur_tcp[2])
        if dec.status == P.ARRIVED:
            arrived_dec = dec
            break

    assert saw_transit, "Long horizontal move must pass through safe TRANSIT clearance height"
    assert max_tcp_z >= 0.12 + prof.standoff_m + cfg.transit_clearance_m - 0.03
    assert arrived_dec is not None and arrived_dec.handoff is not None
    assert arrived_dec.handoff["target"] == "cup"
    assert arrived_dec.handoff["profile"] == "parallel_gripper"
    # Final TCP sits at standoff=0.10m directly above target z=0.12 -> z=0.22
    final_tcp = G.flange_to_tcp(live_flange, prof.tcp_offset)
    assert np.allclose(final_tcp[:3], [0.45, 0.15, 0.22], atol=0.015)


def test_policy_table_floor_and_workspace_guards_fail_closed():
    cfg = P.Config(min_table_z_m=0.05, workspace_lower=(-0.8, -0.8, 0.0), workspace_upper=(0.8, 0.8, 1.0))
    prof = Prof.parse_profile({"preset": "parallel_gripper", "standoff_m": 0.02, "finger_length_m": 0.04})
    state = P.State(
        mode=P.MODE_APPROACH,
        target="coin",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    live_flange = G.tcp_to_flange((0.35, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0), prof.tcp_offset)
    # Target at z=0.03 -> TCP z=0.05, fingertip z=0.01 < min_table_z_m=0.05 -> must fail closed!
    obs = [Observation3D(position_base=np.array([0.35, 0.0, 0.03]), depth_m=0.5, extent_m=(0.03, 0.01), confidence=0.9)]
    for _ in range(4):
        dec = P.step(candidates_3d=obs, live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=state, dt=0.05)
    assert dec.status == P.FAILED
    assert dec.flange_pose is None
    assert "min_table_z_m" in dec.reason


def test_policy_stuck_guard_fails_when_arm_makes_no_progress():
    cfg = P.Config(stuck_timeout_s=0.4, confirm_hits=1, confirm_window=1)
    prof = Prof.PRESETS["parallel_gripper"]
    state = P.State(
        mode=P.MODE_APPROACH,
        target="cup",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    frozen_flange = G.tcp_to_flange((0.20, 0.0, 0.35, 1.0, 0.0, 0.0, 0.0), prof.tcp_offset)
    obs = [Observation3D(position_base=np.array([0.45, 0.0, 0.20]), depth_m=0.6, extent_m=(0.08, 0.1), confidence=0.9)]
    dec = None
    for _ in range(15):
        dec = P.step(candidates_3d=obs, live_flange_pose=frozen_flange, has_extrinsics=True, config=cfg, state=state, dt=0.05)
        if dec.status == P.FAILED:
            break
    assert dec is not None and dec.status == P.FAILED and dec.flange_pose is None
    assert "无明显位移进展" in dec.reason


def test_policy_align_and_insert_and_retreat_blind_zone_safe():
    """`align_and_insert` advances along +Z_tcp with hand-specific `offset_tcp` even
    when visual depth is unavailable (e.g. eye-in-hand near blind zone), and `retreat`
    lifts vertically while preserving orientation."""
    cfg = P.Config(insert_speed_m_s=0.20, retreat_speed_m_s=0.20, settle_s=0.05, min_table_z_m=0.02)
    prof = Prof.PRESETS["parallel_gripper"]
    # Start TCP pointing straight down (+Z_tcp = [0, 0, -1]) at (0.40, 0.0, 0.22)
    q_down = G.build_approach_rotation((0.0, 0.0, -1.0), approach_mode="top_down")
    live_flange = G.tcp_to_flange((0.40, 0.0, 0.22, *q_down), prof.tcp_offset)

    st_ins = P.State(
        mode=P.MODE_ALIGN_INSERT,
        profile=prof,
        insert_depth_m=0.08,
        insert_offset_tcp=(0.01, -0.02, 0.0),
        refine_visual=True,
    )
    dec = None
    for _ in range(40):
        dec = P.step(candidates_3d=None, live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st_ins, dt=0.05)
        if dec.flange_pose is not None:
            live_flange = dec.flange_pose
        if dec.status == P.ARRIVED:
            break
    assert dec is not None and dec.status == P.ARRIVED
    inserted_tcp = G.flange_to_tcp(live_flange, prof.tcp_offset)
    # +Z_tcp is -Z_base, so inserting 0.08m lowers Z from 0.22 to 0.14
    assert inserted_tcp[2] == pytest.approx(0.14, abs=0.015)

    # Retreat straight up by 0.12m -> Z returns to 0.26 with orientation preserved
    st_ret = P.State(
        mode=P.MODE_RETREAT,
        profile=prof,
        retreat_distance_m=0.12,
        retreat_direction="up",
    )
    for _ in range(40):
        dec = P.step(candidates_3d=None, live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st_ret, dt=0.05)
        if dec.flange_pose is not None:
            live_flange = dec.flange_pose
        if dec.status == P.ARRIVED:
            break
    assert dec.status == P.ARRIVED
    retreated_tcp = G.flange_to_tcp(live_flange, prof.tcp_offset)
    assert retreated_tcp[2] == pytest.approx(0.26, abs=0.015)
    assert G.quat_angle(retreated_tcp[3:7], inserted_tcp[3:7]) < 0.02


def test_adopt_descriptor_relaxes_min_table_z_for_upper_body_frame():
    cfg = P.Config(max_linear_speed_m_s=0.15)
    notes = P.adopt_descriptor(cfg, {
        "frame": "torso_link",
        "limits": {
            "lower": [-0.6, -0.8, -0.6, -1, -1, -1, -1],
            "upper": [0.6, 0.8, 0.5, 1, 1, 1, 1],
            "max_velocity": [0.10, 0.10, 0.10, 0.5, 0.5, 0.5, 0.5],
        },
        "arms": {
            "arm_l": {"workspace": {"shoulder_origin_m": [0.0, 0.22, -0.02], "max_reach_m": 0.54}},
            "arm_r": {"workspace": {"shoulder_origin_m": [0.0, -0.22, -0.02], "max_reach_m": 0.54}},
        },
    })
    assert cfg.max_linear_speed_m_s == pytest.approx(0.10)
    assert cfg.max_angular_speed_rad_s == pytest.approx(0.50)
    assert cfg.min_table_z_m == pytest.approx(-0.6)
    assert "arm_l" in cfg.arm_workspaces and "arm_r" in cfg.arm_workspaces
    assert any("上身坐标系" in n for n in notes)


def test_profile_per_arm_overrides_and_camera_multi_mount_lookup():
    prof = Prof.parse_profile({
        "schema": "motus.eef_profile/1",
        "name": "dual_hand",
        "tcp_offset": [0.03, 0.0, -0.095, 1.0, 0.0, 0.0, 0.0],
        "approach_mode": "side",
        "arms": {
            "arm_l": {"tcp_offset": [0.03, 0.0, -0.095, 0.0, 1.0, 0.0, 0.0]},
            "arm_r": {"tcp_offset": [0.03, 0.0, -0.095, 1.0, 0.0, 0.0, 0.0]},
        },
    })
    assert prof.for_arm("arm_l").tcp_offset[3:] == pytest.approx((0.0, 1.0, 0.0, 0.0))
    assert prof.for_arm("left").tcp_offset[3:] == pytest.approx((0.0, 1.0, 0.0, 0.0))
    assert prof.for_arm("arm_r").tcp_offset[3:] == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert prof.for_arm("right").tcp_offset[3:] == pytest.approx((1.0, 0.0, 0.0, 0.0))

    decl = {
        "schema": "motus.camera/1",
        "topic": "/cam/depth",
        "id": "demo/cam/depth",
        "vendor": {
            "body_mount": {
                "schema": "motus.camera_mount/1",
                "topic": "/cam/body_mount",
                "parent_frame": "base_link",
                "mode": "dynamic",
                "length_unit": "m",
                "transform_direction": "body_from_camera",
            },
            "mounts": [
                {
                    "schema": "motus.camera_mount/1",
                    "topic": "/cam/torso_mount",
                    "parent_frame": "torso_link",
                    "mode": "dynamic",
                    "length_unit": "m",
                    "transform_direction": "body_from_camera",
                },
            ],
        },
    }
    assert C.body_mount_topic(decl, expected_parent_frame="base_link") == "/cam/body_mount"
    assert C.body_mount_topic(decl, expected_parent_frame="torso_link") == "/cam/torso_mount"
    assert C.body_mount_topic(decl, expected_parent_frame="unknown_link") is None


def test_adopt_descriptor_keeps_vision_age_budget_and_selects_nearest_arm():
    cfg = P.Config()
    P.adopt_descriptor(cfg, {
        "frame": "torso_link",
        "rate": {"expected_hz": 15, "max_hz": 30, "max_obs_age_ms": 300},
        "arms": {
            "arm_l": {"workspace": {"shoulder_origin_m": [0.0, 0.21, 0.02], "max_reach_m": 0.54}},
            "arm_r": {"workspace": {"shoulder_origin_m": [0.0, -0.21, 0.02], "max_reach_m": 0.54}},
        },
    })
    # Downstream 300 ms joint-servo age limit must NOT crush 10 Hz VOP+depth vision budget,
    # while fast 15 Hz EEF feedback honours the 300 ms budget directly.
    assert cfg.max_obs_age_ms >= 1000
    assert cfg.max_eef_age_ms == 300
    assert P.select_best_arm((0.40, -0.18, -0.10), cfg) == "arm_r"
    assert P.select_best_arm((0.40, +0.18, -0.10), cfg) == "arm_l"
    assert P.arm_reach_spec(cfg, "arm_l") == ((0.0, 0.21, 0.02), 0.54)
    assert P.arm_reach_spec(cfg, "right") == ((0.0, -0.21, 0.02), 0.54)


def test_adopt_descriptor_torso_link_table_z_guard_explicit_vs_warning():
    # 1. Descriptor declares table_z_m -> adopted directly as min_table_z_m
    cfg_declared = P.Config()
    notes_declared = P.adopt_descriptor(cfg_declared, {
        "frame": "torso_link",
        "table_z_m": -0.22,
        "limits": {"lower": [0.0, -0.6, -0.55], "upper": [0.7, 0.6, 0.55]},
    })
    assert cfg_declared.min_table_z_m == pytest.approx(-0.22)
    assert any("table_z_m" in n for n in notes_declared)

    # 2. Descriptor omits table_z_m & operator did not set explicit_min_table_z:
    #    - with auto_table_avoidance=True (default), adopts workspace floor with depth-guard note
    #    - with auto_table_avoidance=False, does NOT lower floor and fails closed on approach
    cfg_warn = P.Config()
    notes_warn = P.adopt_descriptor(cfg_warn, {
        "frame": "torso_link",
        "limits": {"lower": [0.0, -0.6, -0.55], "upper": [0.7, 0.6, 0.55]},
    })
    assert cfg_warn.min_table_z_m == pytest.approx(-0.55)
    assert cfg_warn.table_z_floor_unconfigured is True
    assert any("auto_table_avoidance" in n and "min_table_z_m" in n for n in notes_warn)

    cfg_closed = P.Config(auto_table_avoidance=False)
    notes_closed = P.adopt_descriptor(cfg_closed, {
        "frame": "torso_link",
        "limits": {"lower": [0.0, -0.6, -0.55], "upper": [0.7, 0.6, 0.55]},
    })
    assert cfg_closed.min_table_z_m == pytest.approx(P.Config.min_table_z_m)
    assert cfg_closed.table_z_floor_unconfigured is True
    assert any("fail-closed" in n for n in notes_closed)
    st_closed = P.State(
        mode=P.MODE_APPROACH,
        target="bottle",
        frame="torso_link",
        profile=Prof.PRESETS["dexterous_hand"],
        tracker=TargetTracker3D(P.tracker_config_from(cfg_closed)),
    )
    dec_closed = P.step(
        candidates_3d=[Observation3D(position_base=np.array([0.45, 0.0, -0.25]), depth_m=0.6, extent_m=None, confidence=0.9)],
        live_flange_pose=(0.25, -0.20, -0.15, 0.0, 0.0, 0.0, 1.0),
        has_extrinsics=True,
        config=cfg_closed,
        state=st_closed,
        dt=0.05,
    )
    assert dec_closed.status == P.FAILED and dec_closed.flange_pose is None
    assert "防撞桌保护" in dec_closed.reason

    # 3. Operator explicitly configured min_table_z_m -> never overwritten by workspace floor
    cfg_explicit = P.Config(min_table_z_m=-0.18, auto_table_avoidance=False)
    notes_explicit = P.adopt_descriptor(
        cfg_explicit,
        {
            "frame": "torso_link",
            "limits": {"lower": [0.0, -0.6, -0.55], "upper": [0.7, 0.6, 0.55]},
        },
        explicit_min_table_z=True,
    )
    assert cfg_explicit.min_table_z_m == pytest.approx(-0.18)
    assert cfg_explicit.table_z_floor_unconfigured is False
    assert not any("fail-closed" in n for n in notes_explicit)


def test_match_objects_tolerates_vop_color_qualifier_drift_without_picking_wrong_bottle():
    """Arm shadow flipping `bottle#bright muted cyan` -> `bottle#medium muted azure` must not
    drop tracking on a single bottle or an active 3D track, while multi-bottle ambiguity during
    initial acquire still refuses unrelated colors."""
    # Single bottle whose VOP color shifted under arm shadow
    drifted = [{"name": "bottle", "color": "medium muted azure", "confidence": 0.85}]
    assert len(P.match_objects(drifted, "bottle#bright muted cyan", min_confidence=0.35)) == 1

    # Two bottles on the table: during initial acquire, hue overlap picks only the cyan one,
    # and completely unrelated color refuses to guess.
    two_bottles = [
        {"name": "bottle", "color": "medium muted cyan", "confidence": 0.85},
        {"name": "bottle", "color": "bright vivid red", "confidence": 0.90},
    ]
    matched_hue = P.match_objects(two_bottles, "bottle#bright muted cyan", min_confidence=0.35, has_active_track=False)
    assert len(matched_hue) == 1 and matched_hue[0]["color"] == "medium muted cyan"
    assert P.match_objects(two_bottles, "bottle#dark green", min_confidence=0.35, has_active_track=False) == []
    # Once locked in 3D (`has_active_track=True`), return all same-class candidates so the 3D gate disambiguates.
    assert len(P.match_objects(two_bottles, "bottle#dark green", min_confidence=0.35, has_active_track=True)) == 2


def test_close_range_arm_occlusion_uses_terminal_lock_to_complete_approach():
    """Once confirmed and TCP enters the close-range arm-occlusion zone, losing VOP visibility
    for > max_coast_s completes approach cleanly via live FK instead of aborting."""
    prof = Prof.parse_profile({
        "name": "dexterous_hand",
        "tcp_offset": [0.03, 0.0, -0.115, 0.0, 1.0, 0.0, 0.0],
        "approach_mode": "side",
        "standoff_m": 0.16,
        "finger_length_m": 0.095,
    })
    cfg = P.Config(min_table_z_m=-0.6, max_coast_s=0.3, confirm_hits=2, confirm_window=3, settle_s=0.1)
    st = P.State(
        mode=P.MODE_APPROACH,
        target="bottle#bright muted cyan",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    target = np.array([0.55, 0.06, -0.25], dtype=np.float64)
    obs = Observation3D(position_base=target, depth_m=0.75, extent_m=(0.065, 0.20), confidence=0.88)
    # Start TCP ~24 cm from target (inside standoff + 0.25 m close-range occlusion zone)
    live_tcp = (0.31, 0.10, -0.25, 0.5, 0.5, 0.5, 0.5)
    live_flange = G.tcp_to_flange(live_tcp, prof.tcp_offset)

    # Confirm target over 3 visible ticks -> terminal_lock_pos latches!
    for _ in range(3):
        dec = P.step(candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
        if dec.flange_pose is not None:
            live_flange = dec.flange_pose
    assert st.terminal_lock_pos is not None

    # Now arm completely occludes bottle (`candidates_3d=[]`) for up to 3.0 s (> max_coast_s=0.3 s!)
    dec = None
    for _ in range(60):
        dec = P.step(candidates_3d=[], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
        if dec.flange_pose is not None:
            live_flange = dec.flange_pose
        if dec.status in (P.ARRIVED, P.FAILED):
            break
    assert dec is not None and dec.status == P.ARRIVED, dec
    assert dec.handoff is not None


def test_unreachable_target_fails_immediately_before_pre_lift():
    """An out-of-reach target must fail closed BEFORE entering pre_lift (zero wasted arm lift)."""
    prof = Prof.parse_profile({
        "name": "dexterous_hand",
        "tcp_offset": [0.03, 0.0, -0.115, 0.0, 1.0, 0.0, 0.0],
        "approach_mode": "side",
        "standoff_m": 0.16,
        "finger_length_m": 0.095,
    })
    cfg = P.Config(
        min_table_z_m=-0.75,
        confirm_hits=1,
        confirm_window=1,
        arm_workspaces={"arm_r": {"shoulder_origin": (0.0, -0.145, -0.02), "max_reach_m": 0.72}},
    )
    st = P.State(
        mode=P.MODE_APPROACH,
        target="bottle",
        arm="arm_r",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    live_flange = (0.0, -0.27, -0.66, 0.0, 0.0, 0.7071, 0.7071)
    obs = Observation3D(position_base=np.array([1.05, 0.0, -0.35]), depth_m=1.1, extent_m=(0.06, 0.2), confidence=0.9)
    dec = P.step(candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
    assert dec.status == P.FAILED
    assert dec.flange_pose is None
    assert st.pre_lift_flange is None
    assert "超出机械臂最大可达半径" in dec.reason


def test_estimate_object_geometry_3d_upright_vs_lying_and_table_filter():
    """3D foreground PCA distinguishes upright vs horizontally lying objects in < 5 ms."""
    import time
    rng = np.random.default_rng(42)

    # 1. Upright bottle (height 20 cm, width 6 cm) sitting on table z = -0.45 m
    table_z = -0.45
    n = 240
    bottle_pts = np.column_stack([
        0.50 + rng.uniform(-0.03, 0.03, n),
        0.15 + rng.uniform(-0.03, 0.03, n),
        table_z + rng.uniform(0.015, 0.215, n),
    ])
    # Mix in 60 tabletop points that should be filtered out
    table_pts = np.column_stack([
        0.50 + rng.uniform(-0.06, 0.06, 60),
        0.15 + rng.uniform(-0.06, 0.06, 60),
        table_z + rng.uniform(-0.005, 0.008, 60),
    ])
    geom_up = D.estimate_object_geometry_3d(np.vstack([bottle_pts, table_pts]), table_z_m=table_z)
    assert geom_up is not None
    assert geom_up.verticality > 0.90
    assert geom_up.lying_flat is False
    assert geom_up.closing_axis_base is None
    assert geom_up.height_above_table_m is not None and geom_up.height_above_table_m > 0.16

    # 2. Horizontally lying bar/remote along 30 deg in XY plane (length 18 cm, width 4 cm, height 3 cm)
    theta = math.radians(30.0)
    u_long = np.array([math.cos(theta), math.sin(theta), 0.0])
    u_short = np.array([-math.sin(theta), math.cos(theta), 0.0])
    s_long = rng.uniform(-0.09, 0.09, n)
    s_short = rng.uniform(-0.02, 0.02, n)
    s_z = rng.uniform(0.015, 0.045, n)
    lying_pts = (
        np.array([0.48, 0.10, table_z])[None, :]
        + s_long[:, None] * u_long[None, :]
        + s_short[:, None] * u_short[None, :]
        + s_z[:, None] * np.array([[0.0, 0.0, 1.0]])
    )
    geom_flat = D.estimate_object_geometry_3d(lying_pts, table_z_m=table_z)
    assert geom_flat is not None
    assert geom_flat.verticality < 0.15
    assert geom_flat.elongation >= 2.0
    assert geom_flat.lying_flat is True
    assert geom_flat.closing_axis_base is not None
    # Closing axis must be perpendicular to the horizontal long axis
    dot_long = abs(float(np.dot(np.array(geom_flat.closing_axis_base), u_long)))
    assert dot_long < 0.15


def test_resolve_auto_approach_upright_vs_flat_and_gripper_alignment():
    """Auto approach keeps side level for tall objects, tilts down for flat/lying objects on
    dexterous hands, and aligns top_down jaw closing axis for parallel grippers."""
    dex = Prof.PRESETS["dexterous_hand"]
    grip = Prof.PRESETS["parallel_gripper"]

    geom_up = D.ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0),
        verticality=1.0,
        elongation=3.0,
        extents_3d=(0.06, 0.06, 0.20),
        closing_axis_base=None,
        height_above_table_m=0.20,
        point_count=100,
    )
    m_up, tilt_up, hint_up = P.resolve_auto_approach(dex, extent_m=(0.065, 0.20), geometry_3d=geom_up)
    assert m_up == "side"
    assert tilt_up == pytest.approx(0.0)
    assert hint_up is None

    geom_flat = D.ObjectGeometry3D(
        major_axis_base=(0.866, 0.5, 0.0),
        verticality=0.0,
        elongation=3.2,
        extents_3d=(0.16, 0.09, 0.03),
        closing_axis_base=(0.5, -0.866, 0.0),
        height_above_table_m=0.035,
        point_count=100,
    )
    m_flat, tilt_flat, _ = P.resolve_auto_approach(dex, extent_m=(0.16, 0.035), geometry_3d=geom_flat)
    assert m_flat == "side"
    assert tilt_flat >= 0.50

    m_grip, tilt_grip, hint_grip = P.resolve_auto_approach(grip, extent_m=(0.16, 0.035), geometry_3d=geom_flat)
    assert m_grip == "top_down"
    assert tilt_grip == pytest.approx(0.0)
    assert hint_grip == geom_flat.closing_axis_base


def test_auto_approach_mode_hysteresis_and_handoff_metadata():
    """Single-frame flat noise must NOT flip locked side mode; 5 consistent confirmed frames
    do adapt, and arrived handoff carries approach_mode, approach_tilt_rad, and object_geometry."""
    prof = Prof.parse_profile({
        "name": "dexterous_hand",
        "tcp_offset": [0.032, 0.0, -0.050, 0.0, 1.0, 0.0, 0.0],
        "approach_mode": "side",
        "standoff_m": 0.16,
        "finger_length_m": 0.090,
    })
    cfg = P.Config(min_table_z_m=-0.7, confirm_hits=2, confirm_window=3, settle_s=0.05)
    st = P.State(
        mode=P.MODE_APPROACH,
        target="object",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
        auto_approach_mode=True,
    )
    target = np.array([0.48, 0.15, -0.35], dtype=np.float64)
    geom_up = D.ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0), verticality=0.98, elongation=2.5,
        extents_3d=(0.065, 0.065, 0.20), height_above_table_m=0.20, point_count=80,
    )
    geom_flat = D.ObjectGeometry3D(
        major_axis_base=(1.0, 0.0, 0.0), verticality=0.05, elongation=3.0,
        extents_3d=(0.16, 0.04, 0.03), closing_axis_base=(0.0, 1.0, 0.0),
        height_above_table_m=0.035, point_count=80,
    )
    obs_up = Observation3D(position_base=target, depth_m=0.7, extent_m=(0.065, 0.20), confidence=0.9, geometry_3d=geom_up)
    obs_flat = Observation3D(position_base=target, depth_m=0.7, extent_m=(0.16, 0.035), confidence=0.9, geometry_3d=geom_flat)

    live_tcp = (0.32, 0.15, -0.35, 0.5, 0.5, 0.5, 0.5)
    live_flange = G.tcp_to_flange(live_tcp, prof.tcp_offset)

    # Confirm upright -> locks side with tilt=0
    for _ in range(3):
        dec = P.step(candidates_3d=[obs_up], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
    assert st.resolved_approach_mode == "side"
    assert st.resolved_approach_tilt_rad == pytest.approx(0.0)

    # 2 noisy flat frames must NOT flip locked tilt (hysteresis = 5 frames)
    for _ in range(2):
        P.step(candidates_3d=[obs_flat], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
    assert st.resolved_approach_tilt_rad == pytest.approx(0.0)

    # 5+ consecutive flat frames DO flip to angled downward approach
    for _ in range(10):
        dec = P.step(candidates_3d=[obs_flat], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
        if dec.flange_pose is not None:
            live_flange = dec.flange_pose
    assert st.resolved_approach_tilt_rad >= 0.50

    # Drive to arrival and verify handoff metadata
    for _ in range(80):
        dec = P.step(candidates_3d=[obs_flat], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
        if dec.flange_pose is not None:
            live_flange = dec.flange_pose
        if dec.status in (P.ARRIVED, P.FAILED):
            break
    assert dec.status == P.ARRIVED
    assert dec.handoff is not None
    assert dec.handoff["approach_mode"] == "side"
    assert dec.handoff["approach_tilt_rad"] >= 0.50
    assert dec.handoff["object_geometry"]["lying_flat"] is True


def test_torso_frame_without_table_fails_closed_when_depth_misses_tabletop():
    """On a non-ground frame (`torso_link`) without explicit `min_table_z_m`, `armnavi` must
    fail closed (BLIND -> FAILED) whenever `auto_table_avoidance=True` has no detected tabletop,
    and resume immediately once a valid tabletop plane is present."""
    from plugins.armnavi.scene import SceneSnapshot, TableSurface

    prof = Prof.PRESETS["dexterous_hand"]
    cfg = P.Config(acquire_timeout_s=0.15, confirm_hits=1, confirm_window=1, require_table_surface=True)
    P.adopt_descriptor(cfg, {
        "frame": "torso_link",
        "limits": {
            "lower": [-0.5, -0.7, -0.6, -1, -1, -1, -1],
            "upper": [0.9, 0.7, 0.6, 1, 1, 1, 1],
        },
    })
    assert cfg.table_z_floor_unconfigured is True
    assert cfg.auto_table_avoidance is True
    assert cfg.require_table_surface is True

    st = P.State(
        mode=P.MODE_APPROACH,
        target="bottle",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    obs = Observation3D(position_base=np.array([0.48, 0.15, -0.25]), depth_m=0.7, extent_m=(0.065, 0.20), confidence=0.9)
    live_flange = (0.20, 0.15, -0.20, 0.0, 0.0, 0.0, 1.0)

    # 1. Strict mode (`require_table_surface=True`): no tabletop -> BLIND, then FAILED on timeout
    dec1 = P.step(
        candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg, state=st, dt=0.05, scene=SceneSnapshot(frame="torso_link", table=None),
    )
    assert dec1.flange_pose is None and dec1.status == P.BLIND

    dec2 = P.step(
        candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg, state=st, dt=0.12, scene=SceneSnapshot(frame="torso_link", table=None),
    )
    assert dec2.flange_pose is None and dec2.status == P.FAILED
    assert "桌面" in dec2.reason

    # 2. Fresh state WITH detected tabletop proceeds normally
    st_ok = P.State(
        mode=P.MODE_APPROACH,
        target="bottle",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    tbl = TableSurface(z_m=-0.42, front_x_m=0.35, back_x_m=0.90, min_y_m=-0.5, max_y_m=0.5, inliers=200, confidence=1.0)
    dec_ok = P.step(
        candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg, state=st_ok, dt=0.05, scene=SceneSnapshot(frame="torso_link", table=tbl),
    )
    assert dec_ok.flange_pose is not None
    assert dec_ok.status in (P.APPROACHING, P.TRANSIT)

    # 3. MODE_ALIGN_INSERT without a tabletop also fails closed in strict mode
    st_ins = P.State(
        mode=P.MODE_ALIGN_INSERT,
        target="bottle",
        frame="torso_link",
        profile=prof,
        insert_depth_m=0.10,
    )
    dec_ins = P.step(
        candidates_3d=[], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg, state=st_ins, dt=0.05, scene=None,
    )
    assert dec_ins.flange_pose is None and dec_ins.status == P.BLIND

    # 4. Default mode (`require_table_surface=False`): table-free scenes (mid-air handover /
    #    shelf) proceed bounded by ground/workspace floor `min_table_z_m`, while
    #    `place(relation='table')` STILL fails closed when no tabletop is detected!
    cfg_open = P.Config(acquire_timeout_s=0.15, confirm_hits=1, confirm_window=1)
    assert cfg_open.require_table_surface is False
    P.adopt_descriptor(cfg_open, {
        "frame": "torso_link",
        "limits": {
            "lower": [-0.5, -0.7, -0.6, -1, -1, -1, -1],
            "upper": [0.9, 0.7, 0.6, 1, 1, 1, 1],
        },
    })
    st_air = P.State(
        mode=P.MODE_APPROACH,
        target="bottle",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg_open)),
    )
    dec_air = P.step(
        candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg_open, state=st_air, dt=0.05, scene=SceneSnapshot(frame="torso_link", table=None),
    )
    assert dec_air.flange_pose is not None
    assert dec_air.status in (P.APPROACHING, P.TRANSIT)

    # Even with require_table_surface=False, placing onto a table (`relation='table'`)
    # without any detected tabletop MUST stay fail-closed!
    st_place_tbl = P.State(
        mode=P.MODE_PLACE,
        target="",
        frame="torso_link",
        profile=prof,
        place_relation="table",
    )
    dec_place_tbl = P.step(
        candidates_3d=[], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg_open, state=st_place_tbl, dt=0.05, scene=SceneSnapshot(frame="torso_link", table=None),
    )
    assert dec_place_tbl.flange_pose is None and dec_place_tbl.status == P.BLIND

    # Placing `on` a visually detected shelf/box object works without a tabletop plane
    st_place_on = P.State(
        mode=P.MODE_PLACE,
        target="box",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg_open)),
        place_relation="on",
    )
    dec_place_on = P.step(
        candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg_open, state=st_place_on, dt=0.05, scene=SceneSnapshot(frame="torso_link", table=None),
    )
    assert dec_place_on.flange_pose is not None
    assert dec_place_on.status in (P.TRANSIT, P.PLACING)


def test_upright_tabletop_object_pulls_overhead_biased_z_down_to_waist():
    """Overhead-pitched camera depth biases tall upright objects toward their upper shoulder/cap;
    with detected table + 3D upright height, policy pulls grasp Z down to 45% height above table."""
    from plugins.armnavi.scene import SceneSnapshot, TableSurface

    prof = Prof.PRESETS["dexterous_hand"]
    cfg = P.Config(min_table_z_m=-0.70, workspace_lower=(-1.2, -1.2, -0.8), confirm_hits=1, confirm_window=1)
    st = P.State(
        mode=P.MODE_APPROACH,
        target="bottle",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    # Table at -0.476 m, 18 cm tall upright bottle -> waist target is
    # max(table_z + 0.075, table_z + 0.48 * 0.18) = -0.3896 m (lower-mid center of mass),
    # whereas overhead 30th-percentile depth sampled the bottle shoulder at z = -0.355 m!
    tbl = TableSurface(z_m=-0.476, front_x_m=0.45, back_x_m=0.95, min_y_m=-0.5, max_y_m=0.5, inliers=400, confidence=1.0)
    geom_up = D.ObjectGeometry3D(
        major_axis_base=(0.0, 0.0, 1.0), verticality=0.99, elongation=2.1,
        extents_3d=(0.06, 0.05, 0.16), height_above_table_m=0.18, point_count=200,
    )
    obs = Observation3D(
        position_base=np.array([0.50, 0.16, -0.355]),
        depth_m=0.75,
        extent_m=(0.06, 0.16),
        confidence=0.9,
        geometry_3d=geom_up,
    )
    live_flange = (0.25, 0.16, -0.30, 0.0, 0.0, 0.0, 1.0)
    dec = P.step(
        candidates_3d=[obs],
        live_flange_pose=live_flange,
        has_extrinsics=True,
        config=cfg,
        state=st,
        dt=0.05,
        scene=SceneSnapshot(frame="torso_link", table=tbl),
    )
    assert dec.flange_pose is not None
    assert dec.target_pos_base is not None
    assert dec.target_pos_base[2] == pytest.approx(-0.476 + 0.48 * 0.18, abs=1e-4)


def test_two_corner_arch_bypass_executes_both_validated_waypoints():
    """Pass 2 (2-corner arch) must queue BOTH corners (wp1 -> wp2) on State so execution
    follows the exact validated polyline instead of cutting across the blocked chord wp1 -> p1."""
    from plugins.armnavi.scene import ObstacleSphere, SceneSnapshot, TableSurface

    prof = Prof.parse_profile({
        "schema": Prof.SCHEMA,
        "name": "test_hand",
        "tcp_offset": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "approach_mode": "side",
        "standoff_m": 0.10,
        "envelope_radius_m": 0.04,
    })
    cfg = P.Config(
        min_table_z_m=-0.70,
        workspace_lower=(-1.2, -1.2, -0.8),
        workspace_upper=(1.2, 1.2, 0.8),
        confirm_hits=1,
        confirm_window=1,
        obstacle_avoidance=True,
        auto_table_avoidance=True,
        max_linear_speed_m_s=0.30,
        max_angular_speed_rad_s=2.0,
    )
    tbl = TableSurface(z_m=-0.45, front_x_m=0.30, back_x_m=0.95, min_y_m=-0.5, max_y_m=0.5, inliers=400, confidence=1.0)
    # Place a tall wide obstacle directly on the chord from live_tcp=(0.35, 0.0, -0.32) to
    # approach_tcp=(0.65, 0.0, -0.32), plus a ceiling cap above the obstacle's midpoint so
    # single-waypoint Pass 1 cannot clear both chords, forcing Pass 2's 2-corner arch!
    obs_tall = ObstacleSphere(center=(0.50, 0.0, -0.30), radius_m=0.075, label="pillar")
    obs_side_l = ObstacleSphere(center=(0.50, 0.22, -0.30), radius_m=0.09, label="wall_l")
    obs_side_r = ObstacleSphere(center=(0.50, -0.22, -0.30), radius_m=0.09, label="wall_r")
    scene = SceneSnapshot(frame="torso_link", table=tbl, obstacles=(obs_tall, obs_side_l, obs_side_r))

    live_tcp = (0.35, 0.0, -0.32, 0.0, 0.0, 0.0, 1.0)
    goal_tcp = (0.65, 0.0, -0.32, 0.0, 0.0, 0.0, 1.0)
    blocking = P._segment_blocking_obstacle(
        np.array(live_tcp[:3]), np.array(goal_tcp[:3]), scene, P._hand_clearance_radius(prof, cfg)
    )
    assert blocking is not None
    # Restrict workspace_upper z just below top_z_apex so single-corner apex fails while 2-corner box arch passes
    # Check _plan_obstacle_bypass directly first
    clearance_r = P._hand_clearance_radius(prof, cfg)
    min_clear = blocking.radius_m + clearance_r
    top_z_lift = max(blocking.center[2] + min_clear + 0.045, live_tcp[2] + 0.08, goal_tcp[2] + 0.08)
    top_z_apex = max(blocking.center[2] + min_clear * 1.50 + 0.03, live_tcp[2] + 0.08, goal_tcp[2] + 0.08)
    assert top_z_apex > top_z_lift
    cfg.workspace_upper = (1.2, 1.2, top_z_lift + 0.02)

    wp_chain, _ = P._plan_obstacle_bypass(
        live_tcp=live_tcp, goal_tcp=goal_tcp, blocking=blocking,
        scene=scene, profile=prof, config=cfg, arm="arm_l",
    )
    assert len(wp_chain) == 2, f"Expected 2-corner arch, got {len(wp_chain)}"

    # Now drive P.step() from live_tcp and confirm it visits wp1, then transitions to wp2 (not goal_tcp!)
    st = P.State(
        mode=P.MODE_APPROACH,
        target="cup",
        arm="arm_l",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
        pre_lift_done=True,
        transit_done=True,
    )
    target_obs = Observation3D(
        position_base=np.array([0.75, 0.0, -0.32]),
        depth_m=0.75,
        extent_m=(0.06, 0.14),
        confidence=0.95,
    )
    dec1 = P.step(
        candidates_3d=[target_obs], live_flange_pose=live_tcp, has_extrinsics=True,
        config=cfg, state=st, dt=0.05, scene=scene,
    )
    assert dec1.status == P.TRANSIT
    assert len(st.bypass_waypoints) == 2
    planned_wp1, planned_wp2 = st.bypass_waypoints
    assert dec1.tcp_pose_goal[:3] == pytest.approx(planned_wp1[:3], abs=1e-4)

    # Teleport live pose to wp1: next step must advance to planned_wp2 (NOT cut directly to goal!)
    dec2 = P.step(
        candidates_3d=[target_obs], live_flange_pose=planned_wp1, has_extrinsics=True,
        config=cfg, state=st, dt=0.05, scene=scene,
    )
    assert dec2.status == P.TRANSIT
    assert len(st.bypass_waypoints) == 1
    assert dec2.tcp_pose_goal[:3] == pytest.approx(planned_wp2[:3], abs=1e-4)


def test_pre_lift_pulls_back_behind_close_table_edge_for_long_cad_fingers():
    """With a 20 cm CAD hand and a close table edge (`front_x=0.34 m`), pre_lift must pull
    `pre_lift_flange[0]` behind `front_x - tool_fwd_clear` so fingertips clear the table while rising."""
    from plugins.armnavi.scene import SceneSnapshot, TableSurface

    prof = Prof.parse_profile({
        "schema": Prof.SCHEMA,
        "name": "inspire_cad",
        "tcp_offset": [0.045, 0.0, -0.125, 0.0, 1.0, 0.0, 0.0],
        "approach_mode": "side",
        "standoff_m": 0.12,
        "finger_length_m": 0.075,
        "envelope_radius_m": 0.045,
    })
    cfg = P.Config(
        min_table_z_m=-0.75,
        workspace_lower=(-0.8, -0.9, -0.85),
        workspace_upper=(0.9, 0.9, 0.7),
        shoulder_origin=(0.0, 0.145, -0.02),
        max_reach_m=0.72,
        confirm_hits=1,
        confirm_window=1,
        auto_table_avoidance=True,
    )
    tbl = TableSurface(z_m=-0.495, front_x_m=0.34, back_x_m=0.90, min_y_m=-0.48, max_y_m=0.48, inliers=500, confidence=1.0)
    st = P.State(
        mode=P.MODE_APPROACH,
        target="bottle",
        arm="arm_l",
        frame="torso_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
    )
    obs = Observation3D(
        position_base=np.array([0.58, 0.28, -0.37]),
        depth_m=0.65,
        extent_m=(0.062, 0.19),
        confidence=0.95,
    )
    live_flange = (0.0, 0.27, -0.66, 0.0, 0.0, 0.0, 1.0)
    dec = P.step(
        candidates_3d=[obs], live_flange_pose=live_flange, has_extrinsics=True,
        config=cfg, state=st, dt=0.05, scene=SceneSnapshot(frame="torso_link", table=tbl),
    )
    assert dec.status == P.TRANSIT
    assert st.pre_lift_flange is not None
    # Wrist stays <= 0.12 m so 20 cm extended fingers remain behind front_x=0.34 m while rising!
    assert st.pre_lift_flange[0] <= 0.125


def test_adopt_descriptor_tightens_max_eef_age_honoring_driver_budget():
    """`adopt_descriptor` tightens `max_eef_age_ms` to the driver's declared 300 ms budget
    (rather than raising it to 400 ms) while enforcing a 200 ms floor for 15 Hz EEF poses."""
    cfg = P.Config()
    notes = P.adopt_descriptor(cfg, {"frame": "base_link", "rate": {"max_obs_age_ms": 300}})
    assert cfg.max_eef_age_ms == 300
    assert any("300 ms" in n for n in notes)

    cfg_tiny = P.Config()
    P.adopt_descriptor(cfg_tiny, {"frame": "base_link", "rate": {"max_obs_age_ms": 80}})
    assert cfg_tiny.max_eef_age_ms == 200


def test_tabletop_mounted_arm_frames_keep_mounting_table_floor():
    """Tabletop-mounted arms (`base_link`, `arm_base_link`, `fr3_link0`, `panda_link0`)
    have Z=0 on the mounting table and must NEVER lower `min_table_z_m` to negative
    workspace_lower[2], unlike elevated humanoid frames (`torso_link`, `waist_yaw_link`)."""
    for frame in ("base_link", "arm_base_link", "fr3_link0", "panda_link0", "rm_base"):
        cfg = P.Config()
        P.adopt_descriptor(cfg, {
            "frame": frame,
            "limits": {"lower": [-0.6, -0.6, -0.35], "upper": [0.8, 0.6, 0.9]},
        })
        assert cfg.table_z_floor_unconfigured is False, frame
        assert cfg.min_table_z_m == pytest.approx(P.Config.min_table_z_m), frame

    for frame in ("torso_link", "waist_yaw_link", "pelvis_link"):
        cfg = P.Config()
        P.adopt_descriptor(cfg, {
            "frame": frame,
            "limits": {"lower": [-0.5, -0.7, -0.85], "upper": [0.8, 0.7, 0.6]},
        })
        assert cfg.table_z_floor_unconfigured is True, frame
        assert cfg.min_table_z_m == pytest.approx(-0.85), frame


def test_goal_deadband_suppresses_depth_jitter_and_tracks_real_motion():
    """During `MODE_APPROACH`, sub-deadband depth jitter (< 12 mm) holds `last_approach_tcp`
    steady to avoid wrist twitching, while real target movement (> 12 mm) updates immediately."""
    prof = Prof.PRESETS["parallel_gripper"]
    cfg = P.Config(
        min_table_z_m=0.02,
        confirm_hits=1,
        confirm_window=1,
        goal_deadband_m=0.012,
    )
    st = P.State(
        mode=P.MODE_APPROACH,
        target="cup",
        frame="base_link",
        profile=prof,
        tracker=TargetTracker3D(P.tracker_config_from(cfg)),
        pre_lift_done=True,
        transit_done=True,
    )
    live_flange = (0.35, 0.0, 0.50, 0.0, 1.0, 0.0, 0.0)
    obs0 = Observation3D(position_base=np.array([0.40, 0.00, 0.15]), depth_m=0.6, extent_m=(0.06, 0.08), confidence=0.9)
    dec0 = P.step(candidates_3d=[obs0], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
    assert dec0.flange_pose is not None and st.last_approach_tcp is not None
    tcp0 = st.last_approach_tcp

    # 6 mm depth jitter -> suppressed cleanly (goal stays locked to tcp0)
    obs_jitter = Observation3D(position_base=np.array([0.404, 0.004, 0.152]), depth_m=0.6, extent_m=(0.06, 0.08), confidence=0.9)
    P.step(candidates_3d=[obs_jitter], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
    assert st.last_approach_tcp == tcp0

    # Real 6 cm motion -> goal updates immediately
    obs_moved = Observation3D(position_base=np.array([0.40, 0.06, 0.15]), depth_m=0.6, extent_m=(0.06, 0.08), confidence=0.9)
    for _ in range(3):
        P.step(candidates_3d=[obs_moved], live_flange_pose=live_flange, has_extrinsics=True, config=cfg, state=st, dt=0.05)
    assert st.last_approach_tcp is not None
    assert st.last_approach_tcp[1] > tcp0[1] + 0.02


def test_compute_object_contact_faces_outputs_five_standard_faces():
    """`compute_object_contact_faces` returns `size_m`, `yaw_deg`, and 5 contact faces
    (`left/right/front/back/top`) from foreground 3D points and gracefully falls back on sparse data."""
    rng = np.random.default_rng(42)
    # 10 cm x 16 cm x 20 cm box centered at (0.50, 0.10, 0.12)
    pts = np.column_stack([
        rng.uniform(0.45, 0.55, 120),
        rng.uniform(0.02, 0.18, 120),
        rng.uniform(0.02, 0.22, 120),
    ])
    info = D.compute_object_contact_faces(pts, (0.50, 0.10, 0.12))
    assert set(info["faces_m"].keys()) == {"left", "right", "front", "back", "top"}
    assert info["size_m"][0] == pytest.approx(0.09, abs=0.02)
    assert info["size_m"][1] == pytest.approx(0.145, abs=0.02)
    assert info["size_m"][2] == pytest.approx(0.18, abs=0.02)
    assert info["faces_m"]["left"]["normal"] == [0.0, 1.0, 0.0]
    assert info["faces_m"]["right"]["normal"] == [0.0, -1.0, 0.0]
    assert info["faces_m"]["front"]["normal"] == [-1.0, 0.0, 0.0]
    assert info["faces_m"]["back"]["normal"] == [1.0, 0.0, 0.0]
    assert info["faces_m"]["top"]["normal"] == [0.0, 0.0, 1.0]
    assert info["faces_m"]["left"]["point"][1] > info["faces_m"]["right"]["point"][1]
    assert info["faces_m"]["back"]["point"][0] > info["faces_m"]["front"]["point"][0]
    assert info["faces_m"]["top"]["point"][2] > 0.19

    # Sparse fallback uses extent_2d cleanly without raising
    sparse = D.compute_object_contact_faces(None, (0.50, 0.10, 0.12), extent_2d=(0.08, 0.14))
    assert set(sparse["faces_m"].keys()) == {"left", "right", "front", "back", "top"}
    assert sparse["faces_m"]["top"]["point"][2] == pytest.approx(0.12 + 0.07, abs=1e-3)







