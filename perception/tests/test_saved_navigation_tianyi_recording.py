"""Opt-in regression for the independently recorded Tianyi 2F map and query."""
import base64
import hashlib
import json
import math
import os
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from plugins.pointcloud_slam_navigation import SavedMapNavigation
from plugins.pointcloud_slam_snapshot import _matrix, _transform, _unpack


# The old native statistic also existed on a visual-only path. Its producer
# was verified as body-frame external fusion for this particular recording.
# Do not transfer that interpretation to other archives or live odometry.
_MAP_SHA = '16fa34f2b42abe860acb84096e5e2a67cc158ddd27f8eda954786bed3fcc3482'
_QUERY_SHA = 'dc236fdf824a3e8e061e75016d11a694230de4d3bcab72df90189c8f7a5d23ac'


def _recording(variable, digest):
    path = Path(os.environ[variable]).resolve(strict=True)
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    assert checksum.hexdigest() == digest, 'unexpected recording: ' + str(path)
    return path


def test_sparse_native_nodes_keep_only_witnessed_motion():
    if not any(name in os.environ for name in ('TIANYI_2F_MAP_DB', 'TIANYI_2F_QUERY_DB')):
        pytest.skip('set TIANYI_2F_MAP_DB and TIANYI_2F_QUERY_DB to run the field recording')

    import cv2

    reference = _recording('TIANYI_2F_MAP_DB', _MAP_SHA)
    query = _recording('TIANYI_2F_QUERY_DB', _QUERY_SHA)
    with closing(sqlite3.connect(query.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        frames = db.execute(
            'SELECT n.id,n.map_id,n.stamp,n.pose,d.scan,d.scan_info,s.stamp,s.data '
            'FROM Node n LEFT JOIN Data d ON n.id=d.id LEFT JOIN Statistics s ON n.id=s.id '
            'ORDER BY n.id'
        ).fetchall()

    # Keep real scan stamps in both arms. Removing only the witness reproduces
    # the old interpretation of each >2 s gap as an odometry outage.
    cv2.setRNGSeed(741)
    matcher = SavedMapNavigation(reference)
    rows = []
    for use_witness in (False, True):
        matcher.reset()
        previous_stamp = gap_stamp = None
        matched, gaps = [], []
        for index, (node, map_id, seconds, pose, scan, info, stat_stamp, stats) in enumerate(frames, 1):
            assert node == index and map_id == 0 and stat_stamp == seconds
            stamp = round(seconds * 1e9)
            delta = 0 if previous_stamp is None else stamp - previous_stamp
            assert previous_stamp is None or delta > 0
            previous_stamp = stamp
            fields = zlib.decompress(stats).rstrip(b'\0').split(b';')
            continuous = b'Motus/MeasuredExternalContinuity/:1' in fields
            assert continuous == (node > 1)
            if delta > 2_000_000_000:
                gaps.append(node)
                if not (use_witness and continuous):
                    gap_stamp = stamp
            result = matcher.observe(stamp, _transform(_unpack(scan), _matrix(info[28:])),
                                     _matrix(pose), reacquiring=delta > 500_000_000,
                                     odom_gap_stamp_ns=gap_stamp)
            row = dict(id=node, stamp_ns=stamp, stamp_ms=stamp // 1_000_000, status=result['status'],
                       last_match_stamp_ms=None, x=None, y=None, yaw=None)
            if result['status'] == 'localized':
                assert result['last_match_stamp_ns'] == stamp
                if not matched:
                    assert result['global_inlier_fraction'] >= .78
                    assert result['global_inlier_fraction'] - result['alternative_fraction'] >= .12
                    # The first accepted view is in the south part of the saved map.
                    np.testing.assert_allclose(result['pose'][:2, 3], [-1.0, -5.8], atol=.4)
                matched.append(node)
                mapped = result['pose']
                row.update(x=float(mapped[0, 3]), y=float(mapped[1, 3]),
                           yaw=math.atan2(mapped[1, 0], mapped[0, 0]),
                           last_match_stamp_ms=result['last_match_stamp_ns'] // 1_000_000)
            else:
                assert result['pose'] is None and result['last_match_stamp_ns'] is None
                if matched:
                    row['status'] = 'lost'
            if use_witness:
                rows.append(row)

        assert len(frames) == 263 and len(gaps) == 23
        if use_witness:
            assert matched[0] == 22 and matched[-1] == 263 and len(matched) >= 230
        else:
            assert not matched

    if os.environ.get('TIANYI_2F_MATCHES'):
        archive = reference.parents[2]
        manifest = json.loads((archive / 'manifest.json').read_text())
        segment, = json.loads((archive / '1.json').read_text())['segments']
        assert manifest['revision'] == 1 and segment['database_sha256'] == _MAP_SHA
        grid = matcher.grid
        navigation_map = dict(schema='motus.navigation_map/1', map_id=manifest['id'], revision=1,
                              segment_id=segment['segment_id'], frame_id=segment['frame_id'],
                              width=grid['width'], height=grid['height'], resolution_m=grid['resolution'],
                              origin=dict(x=grid['origin_x'], y=grid['origin_y'], yaw=0.),
                              cells=base64.b64encode(zlib.compress(grid['data'].tobytes())).decode(),
                              places=manifest['tags']['1'])
        with Path(os.environ['TIANYI_2F_MATCHES']).open('x') as output:
            for entry in [dict(navigation_map=navigation_map), *rows]:
                print(json.dumps(entry, allow_nan=False), file=output)
