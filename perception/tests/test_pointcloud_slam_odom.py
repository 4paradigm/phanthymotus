import copy

import pytest

from plugins.pointcloud_slam_odom import decode_legacy_odom


def sample():
    return {
        "schema": "motus.odom/1", "stamp_ms": 1234, "frame": "body",
        "twist": [None] * 6,
        "pose": {"position": [1, 2, 3], "quaternion": [0, 0, 0, 1],
                 "frame_id": "segment_odom", "child_frame_id": "segment_base",
                 "covariance": [0.0] * 36},
        "vendor": {"status": "tracking", "segment_id": "segment"},
    }


def test_pose_frames_come_from_pose_not_twist():
    result = decode_legacy_odom(sample())
    assert result.frame_id == "segment_odom"
    assert result.child_frame_id == "segment_base"
    assert result.stamp_ms == 1234
    assert result.segment_id == "segment"
    assert result.position == (1.0, 2.0, 3.0)


@pytest.mark.parametrize("change", [
    lambda s: s.update(pose=None),
    lambda s: s.update(schema="wrong"),
    lambda s: s.update(stamp_ms=0),
    lambda s: s["vendor"].update(status="lost"),
    lambda s: s["vendor"].update(segment_id=""),
    lambda s: s["pose"].update(frame_id=""),
    lambda s: s["pose"].update(child_frame_id=""),
    lambda s: s["pose"].update(position=[float("nan"), 0, 0]),
    lambda s: s["pose"].update(quaternion=[0, 0, 0, 0]),
    lambda s: s["pose"].update(quaternion=[0, 0, 0, 2]),
    lambda s: s["pose"].update(covariance=[0] * 35),
    lambda s: s["pose"].update(covariance=[float("inf")] * 36),
])
def test_rejects_unusable_samples(change):
    data = copy.deepcopy(sample())
    change(data)
    with pytest.raises(ValueError):
        decode_legacy_odom(data)


def standard_sample():
    data = sample()
    data['units'] = {'length': 'm', 'linear': 'm/s', 'angular': 'rad/s'}
    data['vendor'] = {'motus_slam': {
        'status': 'tracking', 'segment_id': 'run-1',
        'stamp_source': 'measurement', 'clock_id': 'robot-clock',
    }}
    data['pose']['covariance'] = None
    return data


def test_standard_pose_accepts_unknown_covariance_and_preserves_clock():
    from plugins.pointcloud_slam_odom import decode_slam_odom
    result = decode_slam_odom(standard_sample())
    assert result.segment_id == 'run-1'
    assert result.clock_id == 'robot-clock'
    assert result.covariance is None


def test_standard_pose_requires_actual_numeric_pose():
    from plugins.pointcloud_slam_odom import decode_slam_odom
    data = standard_sample(); data['pose'] = None
    with pytest.raises(ValueError): decode_slam_odom(data)


@pytest.mark.parametrize('twist_stamp', [2000, None])
def test_slam_decoder_uses_independent_pose_measurement_time(twist_stamp):
    from plugins.pointcloud_slam_odom import decode_slam_odom
    value = standard_sample()
    value['stamp_ms'] = twist_stamp
    value['pose']['stamp_ms'] = 1234
    value['vendor']['motus_slam']['stamp_ns'] = 1_234_000_123
    result = decode_slam_odom(value)
    assert result.stamp_ms == 1234
    assert result.stamp_ns == 1_234_000_123
    assert value['stamp_ms'] == twist_stamp


def test_slam_decoder_keeps_legacy_top_level_pose_time():
    from plugins.pointcloud_slam_odom import decode_slam_odom
    value = standard_sample()
    result = decode_slam_odom(value)
    assert result.stamp_ms == 1234
    assert result.stamp_ns == 1_234_000_000


@pytest.mark.parametrize('offset,expected', [(0, True), (50_000_000, True), (50_000_001, False), (None, False)])
def test_height_matching_requires_capture_timed_body_gravity(offset, expected):
    from plugins.pointcloud_slam_odom import decode_slam_odom
    value = standard_sample()
    tick = 3_000_000_000
    value['vendor']['motus_slam'].update(pose_source='external_fusion', pose_reference='body', stamp_ns=tick)
    value['vendor']['external_fusion'] = {} if offset is None else {'body_gravity_stamp_ns': tick-offset}
    assert decode_slam_odom(value).gravity_aligned is expected


def _diag_cov(pos, rot=(0.01, 0.01, 0.01)):
    matrix = [0.0] * 36
    for i, v in enumerate(pos):
        matrix[i * 7] = float(v)
    for i, v in enumerate(rot):
        matrix[(i + 3) * 7] = float(v)
    return tuple(matrix)


def test_relative_odom_covariance_bounds_cumulative_marginal_variance():
    from plugins.pointcloud_slam_odom import (
        PoseSample,
        RELATIVE_POS_VAR_MAX,
        RELATIVE_POS_VAR_MIN,
        RELATIVE_ROT_VAR_MAX,
        RELATIVE_ROT_VAR_MIN,
        relative_odom_covariance,
    )
    token = b'0123456789abcdef'
    prev = PoseSample(191_000, 'odom', 'body', 'seg', (10.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                      _diag_cov((5.0, 28.0, 0.5), (0.04, 0.04, 0.2)),
                      precise_stamp_ns=191_000_000_000, external_continuity=token)
    curr = PoseSample(191_500, 'odom', 'body', 'seg', (10.35, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                      _diag_cov((5.02, 28.05, 0.5), (0.04, 0.04, 0.205)),
                      precise_stamp_ns=191_500_000_000, external_continuity=token)
    rel = relative_odom_covariance(curr, prev)
    assert len(rel) == 36
    for idx in (0, 7, 14):
        assert RELATIVE_POS_VAR_MIN <= rel[idx] <= RELATIVE_POS_VAR_MAX
    for idx in (21, 28, 35):
        assert RELATIVE_ROT_VAR_MIN <= rel[idx] <= RELATIVE_ROT_VAR_MAX
    assert rel[7] < 0.1  # Must not leak 28 m^2 cumulative wall-normal variance.
    assert rel[7] > rel[14]  # Axis with larger upstream delta has higher relative variance.


def test_relative_odom_covariance_scales_with_motion_and_avoids_over_rigidity():
    from plugins.pointcloud_slam_odom import PoseSample, RELATIVE_POS_VAR_MIN, relative_odom_covariance
    token = b'0123456789abcdef'
    cov = _diag_cov((1.0, 1.0, 1.0), (0.05, 0.05, 0.05))
    prev = PoseSample(1000, 'odom', 'body', 'seg', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                      cov, precise_stamp_ns=1_000_000_000, external_continuity=token)
    still = PoseSample(1500, 'odom', 'body', 'seg', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                       _diag_cov((0.5, 0.5, 0.5), (0.02, 0.02, 0.02)),
                       precise_stamp_ns=1_500_000_000, external_continuity=token)
    moved = PoseSample(1500, 'odom', 'body', 'seg', (0.8, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                       _diag_cov((0.5, 0.5, 0.5), (0.02, 0.02, 0.02)),
                       precise_stamp_ns=1_500_000_000, external_continuity=token)
    rel_still = relative_odom_covariance(still, prev)
    rel_moved = relative_odom_covariance(moved, prev)
    assert rel_still[0] >= RELATIVE_POS_VAR_MIN
    assert rel_moved[0] > rel_still[0]


def test_relative_odom_covariance_rotates_world_delta_into_previous_body_frame():
    import math
    from plugins.pointcloud_slam_odom import PoseSample, relative_odom_covariance
    token = b'0123456789abcdef'
    q_yaw90 = (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))
    prev = PoseSample(1000, 'odom', 'body', 'seg', (0.0, 0.0, 0.0), q_yaw90,
                      _diag_cov((1.0, 1.0, 1.0)), precise_stamp_ns=1_000_000_000, external_continuity=token)
    curr = PoseSample(1500, 'odom', 'body', 'seg', (0.0, 0.2, 0.0), q_yaw90,
                      _diag_cov((1.0, 1.02, 1.0)), precise_stamp_ns=1_500_000_000, external_continuity=token)
    rel = relative_odom_covariance(curr, prev)
    # At +90 deg yaw, world Y aligns with body X (index 0), not body Y (index 7).
    assert rel[0] > rel[7] + 0.015


def test_relative_odom_covariance_clamps_first_frame_and_origin_change():
    from plugins.pointcloud_slam_odom import (
        PoseSample,
        RELATIVE_POS_VAR_MAX,
        RELATIVE_POS_VAR_MIN,
        relative_odom_covariance,
    )
    huge = PoseSample(1000, 'odom', 'body', 'seg-a', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                      _diag_cov((28.0, 0.0, 0.01)), precise_stamp_ns=1_000_000_000,
                      external_continuity=b'a' * 16)
    first = relative_odom_covariance(huge, None)
    assert first[0] == pytest.approx(RELATIVE_POS_VAR_MAX)
    assert first[7] == pytest.approx(RELATIVE_POS_VAR_MIN)
    assert first[14] == pytest.approx(0.01)

    reset = PoseSample(1500, 'odom', 'body', 'seg-b', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                       _diag_cov((28.0, 0.0, 0.01)), precise_stamp_ns=1_500_000_000,
                       external_continuity=b'b' * 16)
    after_reset = relative_odom_covariance(reset, huge)
    assert after_reset == first
