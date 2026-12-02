import hashlib
import struct
from dataclasses import replace
import pytest
import numpy as np
from test_pointcloud_slam_ros import cloud
from plugins.spatial_time import TimePolicy
from plugins.pointcloud_math import backproject_depth, filter_far_depth_outliers
from plugins.pointcloud_normalization import filter_far_range_outliers, normalize_cloud


def ctx():return TimePolicy('receipt').select({},1_000_000_000,100)


def test_big_endian_xyz_matches_little_endian_and_output_digest_changes():
    source=cloud();source.is_bigendian=True
    source.data=struct.pack('>ffffff',1,2,3,.5,.001,42)
    digest=hashlib.sha256(source.data).hexdigest()
    result=normalize_cloud(source,ctx(),digest)
    assert not result.message.is_bigendian
    np.testing.assert_array_equal(np.frombuffer(result.message.data,'<f4').reshape(-1,3),[[1,2,3]])
    assert result.source_digest==digest and result.output_digest != digest
    assert source.is_bigendian
    assert result.context.time_basis=='receipt_estimated'
    assert result.context.ingress_monotonic_ns==100


def test_row_padding_removed_without_coordinate_change():
    source=cloud();source.width=1;source.height=2;source.point_step=12;source.row_step=16
    source.fields=source.fields[:3]
    source.data=struct.pack('<fffIfffI',1,2,3,42,4,5,6,99)
    result=normalize_cloud(source,ctx(),hashlib.sha256(source.data).hexdigest())
    np.testing.assert_array_equal(np.frombuffer(result.message.data,'<f4').reshape(-1,3),[[1,2,3],[4,5,6]])


def test_original_digest_mismatch_is_diagnostic_without_blocking_conversion():
    result=normalize_cloud(cloud(),ctx(),'0'*64)
    assert not result.source_digest_verified
    assert result.message.width == 1


@pytest.mark.parametrize('change',[lambda m:setattr(m,'row_step',1),lambda m:setattr(m,'data',m.data+b'x'),
    lambda m:setattr(m.fields[2],'offset',2)])
def test_invalid_layout_rejected(change):
    source=cloud();change(source)
    with pytest.raises(ValueError):normalize_cloud(source,ctx(),None)


def test_optional_bad_points_filtered():
    source=cloud(points=[(1,2,3),(float('nan'),2,3)])
    result=normalize_cloud(source,ctx(),None)
    assert result.message.width==1 and result.message.is_dense
    assert result.source_digest_verified is False


def test_normalize_cloud_filters_isolated_far_range_spike_without_shifting_wall():
    near_points = [(1.0, 0.0, 0.5), (1.5, 0.2, 0.1)]
    far_wall = [(6.0, 0.0, 0.0), (6.02, 0.05, 0.02), (6.01, -0.04, 0.03), (6.03, 0.02, -0.02)]
    far_spike = [(6.8, 1.5, 0.4)]  # isolated far-range outlier
    source = cloud(points=near_points + far_wall + far_spike)
    result = normalize_cloud(
        source, ctx(), None,
        far_outlier_range_m=4.5, far_outlier_voxel_m=0.25, far_outlier_min_neighbors=3,
    )
    out_pts = np.frombuffer(result.message.data, '<f4').reshape(-1, 3)
    expected = np.asarray(near_points + far_wall, dtype='<f4')
    np.testing.assert_array_equal(out_pts, expected)
    assert 'filter_far_outliers' in result.context.transformations


def test_normalize_cloud_max_range_rejects_all_filtered_cloud():
    source = cloud(points=[(7.0, 0.0, 0.0)])
    with pytest.raises(ValueError, match='range filtering'):
        normalize_cloud(source, ctx(), None, max_range_m=5.0)


def test_filter_far_depth_outliers_suppresses_far_spike_and_grazing_edge_preserving_wall():
    depth = np.full((16, 16), 6.0, dtype=np.float32)
    # Inject a +0.45 m far-range spike on the 6 m wall
    depth[8, 8] = 6.45
    filtered = filter_far_depth_outliers(depth, fx=600.0, fy=600.0, far_range_m=4.5)
    assert np.isnan(filtered[8, 8])
    # Surrounding clean 6 m wall pixels stay completely unshifted
    assert filtered[8, 7] == pytest.approx(6.0)
    assert filtered[4, 4] == pytest.approx(6.0)

    # Near-range spike (< 4.5 m) is untouched
    near = np.full((10, 10), 2.0, dtype=np.float32)
    near[5, 5] = 2.5
    near_filtered = filter_far_depth_outliers(near, fx=600.0, fy=600.0, far_range_m=4.5)
    assert near_filtered[5, 5] == pytest.approx(2.5)

    # Extreme grazing-angle far surface (>80 deg incidence) is suppressed
    grazing = np.full((12, 12), 5.5, dtype=np.float32)
    for c in range(12):
        grazing[:, c] = 5.0 + 0.12 * c  # (fx/z)*dz/du ~ (600/5.5)*0.12 ~ 13.1 -> cos_theta ~ 0.076 < 0.2
    grazing_filtered = filter_far_depth_outliers(grazing, fx=600.0, fy=600.0, far_range_m=4.5)
    assert np.isnan(grazing_filtered[6, 6])

    # backproject_depth with filter_far_outliers=True removes the far spike cleanly
    pts_raw = backproject_depth(depth, 600.0, 600.0, 8.0, 8.0, 1, 0.1, 10.0)
    pts_flt = backproject_depth(depth, 600.0, 600.0, 8.0, 8.0, 1, 0.1, 10.0, filter_far_outliers=True)
    assert len(pts_flt) < len(pts_raw)
    assert float(pts_flt[:, 2].max()) == pytest.approx(6.0)
