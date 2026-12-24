"""One supervised RTAB-Map estimator per calibrated RGB-D card instance."""
from collections import Counter, OrderedDict, deque
from array import array
from copy import copy, deepcopy
from dataclasses import replace
import json
import logging
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
_REAL_POPEN = subprocess.Popen
import tempfile
import threading
import time
import uuid

import numpy as np

from .camera_geometry import decode_depth_zlib

from utils.cv2_compat import cuda_available
from utils.dds_transport import receive_environment

from .rgbd_odometry_contract import PairBuffer, SIGMA_LIMIT_M, make_sample
from .rgbd_pairing import RgbdPairer, RgbdPair
from .spatial_time import TimePolicy
from .rgbd_imu import ImuAttitude
from .rgbd_association import (RotationHints, association_enabled, native_hint_statistics,
                               require_rotation_hint_runtime)
from .rgbd_recovery import (AuxiliaryHealthProbe, ASSISTANCE_RETRY_S,
                            ESKF_WARM_REINIT_COOLDOWN_S, VISUAL_INITIALIZATION_S,
                            assistance_mode, fusion_fallback_recoverable, visual_calibration)
from .rgbd_fusion import (MAX_FRAME_AGE_NS, MAX_VISUAL_RESULT_AGE_NS, ShortTermFusion, log_rotation,
                          observation_covariance, pose_values)
from .rgbd_body_mount import CaptureMounts
from .rgbd_decode_worker import RgbdDecodeWorker
from .rgbd_geometry import GeometryWorker, observation_quality
from .spatial_quality import MotionGate, QualityReport
from .spatial_recovery import RecoveryPolicy
from .spatial_input import latency_summary
from utils.ros_lifecycle import dispose_node


def require_runtime():
    from ament_index_python.packages import get_package_prefix
    path = Path(get_package_prefix('rtabmap_odom')) / 'lib/rtabmap_odom/rgbd_odometry'
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError('RTAB-Map RGB-D odometry runtime unavailable')
    return path


def stamp_ns(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def native_capture_stamp(color, depth):
    # Pinned RGBDOdometry::commonCallback compares rclcpp::Time::seconds(),
    # chooses the later image (depth on a double-precision tie), then retains
    # that original header. Never round the chosen stamp or fuzzy-join results.
    rgb, z = stamp_ns(color), stamp_ns(depth)
    return rgb if float(rgb)/1e9 > float(z)/1e9 else z


# pointcloud_slam pauses a segment for at most 1 s (wall time and capture
# stamps after its last pose). Resume in-segment only within 0.8 s of the last
# published capture, leaving margin for native latency jitter; otherwise the
# segment ends and supervised recovery starts a new one.
RECOVERY_NS, PAUSE_RESUME_NS = 1_000_000_000, 800_000_000
# Engineering bound for a head/body camera, not a validated motion model: a
# resumed estimate farther than this from the last published pose is treated as
# a native reset/relocalization and must start a new segment.
RESUME_TRANSLATION_M, RESUME_SPEED_MPS = .05, 1.
RESUME_ROTATION_RAD, RESUME_RATE_RADPS = np.deg2rad(5.), np.deg2rad(90.)
# Same-capture fused/visual translation uses the existing verified recovery
# bound. Keep the tighter rotation bound when handing off from ESKF.
FALLBACK_OFFSET_M, FALLBACK_OFFSET_RAD = RESUME_TRANSLATION_M, np.deg2rad(2.)
F2M_SHARED_INLIERS = 20  # pinned RTAB-Map Vis/MinInliers
F2M_STRONG_SHARED_INLIERS = 2 * F2M_SHARED_INLIERS
F2M_TRACKING_SHARED_INLIERS = 12
F2M_PROOF_SPREAD_M = .05
# Allow small RTAB-Map F2M local bundle-adjustment refinements (matching
# VisualRecovery.h's 0.02 m bound) without accepting a reset/shifted map.
F2M_LANDMARK_TOLERANCE_M = .02
# Tighter bound when admitting a single high-variance (> 0.04 m^2) frame.
F2M_UNCERTAIN_LANDMARK_TOLERANCE_M = .005
F2F_TRACKING_MIN_INLIERS = 80
F2F_TRACKING_MIN_INLIER_RATIO = .4
# Native F2M keeps its local map while reporting lost and can re-register to
# it several seconds later. Keep the segment open for that long only while the
# same estimator still delivers results for fresh captures; the resumed pose
# must still prove unchanged 3-D landmarks. The bound matches the SLAM
# consumer's witnessed-run gap, measured from the last published capture.
F2M_RELOCALIZATION_MAX_NS = 4_500_000_000
F2M_RELOCALIZATION_LATENCY_NS = 1_000_000_000
F2M_BRIDGE_MAX_AGE_NS = 500_000_000
IMU_STARTUP_GRACE_S = 1.5
# Bound DDS FIFO history so lower-rate IMUs (e.g. ~15 Hz) cannot accumulate a
# multi-second delay line while still absorbing ~160 ms bursts at 200 Hz.
IMU_QOS_DEPTH = 32


class EstimateGate:
    """Hard errors end a segment; transient visual rejections only pause output.

    `recovering` keeps feeding the same native estimator but publishes no pose.
    Three consecutive valid estimates continuous with the last published pose
    resume tracking; persistent degradation or a discontinuity ends the segment.
    """
    def __init__(self, segment, frame, clock):
        self.segment, self.frame, self.clock = segment, frame, clock
        self.state, self.reason = 'initializing', None
        self.last_input = self.last_stamp = self.last_result_stamp = 0
        self.good = 0
        self.recover_by = None
        self.last_pose = None
        self.last_tracking_received = self.input_resumed_at = 0
        self.loss_kind = None
        self.rejection = None
        self.recovery_policy = self.pause_context = None
        self.input_period_ns = self.processing_p95_ns = None
        self.input_intervals = deque(maxlen=32)
        self.last_native_stamp = self.last_result_received = 0
        self.result_period_ns = self.native_processing_p95_ns = None
        self.result_intervals = deque(maxlen=32)
        self.anchor_info = None
        self.landmark_history = deque(maxlen=16)
        self.uncertain_seed = None
        self.last_verification_pose = None
        self.last_verification_points = {}
        self.relocalization_points = None
        self.partial_landmark_streak = False
        self.relocalization_deadline = self.relocalization_deadline_mono = None
        self.relocalization_grace_used = False
        self.relocalization_extended = False
        self.relocalization_failure = 'output'
        self.relocalization_native_loss_streak = 0

    def _recovery_window(self, started):
        if self.recovery_policy is None:
            return None
        periods = [v for v in (self.input_period_ns, self.result_period_ns) if v is not None]
        tails = [v for v in (self.processing_p95_ns, self.native_processing_p95_ns) if v is not None]
        return self.recovery_policy.begin(max(periods) if periods else None,
                                          max(tails, default=None), started)

    def _start_landmark_verification(self, now):
        if self.relocalization_deadline is None:
            started = time.monotonic_ns()
            window = self._recovery_window(started)
            # Freeze a separate deadline for landmark verification. No pose
            # is published until the measured landmarks agree.
            budget = window.budget_ns if window else RECOVERY_NS
            self.relocalization_deadline = now + budget
            self.relocalization_deadline_mono = started + budget

    def _extend_landmark_verification(self, now):
        """Wait longer only while the same native estimator still works on fresh captures."""
        received = getattr(self, 'last_input_received', self.last_input)
        limit = self.last_tracking_received + F2M_RELOCALIZATION_MAX_NS + F2M_RELOCALIZATION_LATENCY_NS
        if (self.last_pose is None or not self.last_tracking_received or
                not received or now - received > 1_500_000_000 or
                not self.last_result_received or now - self.last_result_received > 1_500_000_000 or
                self.last_result_stamp >= self.last_pose[0] + F2M_RELOCALIZATION_MAX_NS or
                now >= limit):
            return False
        step = max(500_000_000, self.result_period_ns or 0)
        self.relocalization_deadline = min(now + step, limit)
        self.relocalization_deadline_mono = time.monotonic_ns() + (self.relocalization_deadline - now)
        self.relocalization_extended = True
        self.reason = 'waiting for native matches to the last tracked F2M landmarks (extended)'
        return True

    def record_input(self, stamp, *, now_ns=None):
        """Record input cadence and liveness without advancing visual-gate timers."""
        if self.state == 'lost':
            return
        if self.last_input and stamp > self.last_input:
            self.input_intervals.append(stamp-self.last_input)
            self.input_period_ns = int(np.median(self.input_intervals)) if len(self.input_intervals)>=5 else None
        received = stamp if now_ns is None else now_ns
        previous = getattr(self, 'last_input_received', 0)
        if previous and received-previous > 1_500_000_000:
            self.input_resumed_at = received
        self.last_input = stamp
        self.last_input_received = received

    def reset_for_fusion(self):
        """Disarm visual-gate tracking/relocalization state while ESKF owns tracking.

        Preserves input liveness/cadence and measured native timing so watchdogs
        and any subsequent fallback retain accurate bounds without stale timers.
        """
        self.state, self.reason = 'initializing', None
        self.last_stamp = self.last_result_stamp = 0
        self.good = 0
        self.recover_by = None
        self.last_pose = None
        self.last_tracking_received = 0
        self.loss_kind = None
        self.rejection = None
        self.pause_context = None
        self.last_native_stamp = self.last_result_received = 0
        self.result_intervals.clear()
        self.anchor_info = None
        self.landmark_history.clear()
        self.uncertain_seed = None
        self.last_verification_pose = None
        self.last_verification_points = {}
        self.relocalization_points = None
        self.partial_landmark_streak = False
        self.relocalization_deadline = self.relocalization_deadline_mono = None
        self.relocalization_grace_used = False
        self.relocalization_extended = False
        self.relocalization_failure = None
        self.relocalization_native_loss_streak = 0

    def input(self, stamp, *, now_ns=None):
        self.status(stamp if now_ns is None else now_ns)
        if self.state != 'lost':
            if self.relocalization_points is not None:
                self._start_landmark_verification(stamp if now_ns is None else now_ns)
            self.record_input(stamp, now_ns=now_ns)

    def fault(self, reason, kind='other'):
        if self.state != 'lost':
            self.loss_kind = kind
        self.state, self.reason = 'lost', self.reason if self.state == 'lost' else str(reason)

    def degrade(self, reason, now, *, stamp=None, native_lost=False):
        """Reject one estimate. Tracking pauses; evidence must be rebuilt."""
        self.rejection = str(reason)
        self.uncertain_seed = None
        self.last_verification_pose = None
        self.last_verification_points = {}
        if self.state == 'lost':
            return
        if stamp is not None:
            self.last_result_stamp = stamp
            self.last_result_received = now
        self.good = 0
        if self.relocalization_points is not None:
            # Rejections clear consecutive evidence but cannot spend the rest
            # of the frozen verification window or authorize a pose.
            self.relocalization_failure = 'relocalization'
            self.relocalization_native_loss_streak = self.relocalization_native_loss_streak + 1 if native_lost else 0
            return
        if self.state in ('initializing', 'tracking', 'recovering'):
            if self.recover_by is None:
                self.pause_context = self._recovery_window(time.monotonic_ns())
                self.recover_by = now + (self.pause_context.budget_ns if self.pause_context else RECOVERY_NS)
            self.state, self.reason = 'recovering', 'visual estimate rejected: ' + str(reason)

    @staticmethod
    def _matched_points(info):
        # The native lite message carries only inliers in the current F2M world.
        if info is None or getattr(info, 'type', None) != 0:
            return {}
        ids = getattr(info, 'local_map_keys', ())
        values = getattr(info, 'local_map_values', ())
        if len(ids) != len(values):
            return {}
        inliers = set(getattr(info, 'word_inliers', ()))
        return {i: (p.x, p.y, p.z) for i, p in zip(ids, values)
                if i in inliers and math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)}

    @staticmethod
    def _landmark_close(point, reference, tolerance=F2M_LANDMARK_TOLERANCE_M):
        if reference is None:
            return False
        dx = point[0] - reference[0]
        dy = point[1] - reference[1]
        dz = point[2] - reference[2]
        limit = tolerance + 1e-9
        return dx*dx + dy*dy + dz*dz <= limit*limit

    @staticmethod
    def _shared_landmarks(points, previous, minimum=F2M_SHARED_INLIERS, *, spread=0.,
                          tolerance=F2M_LANDMARK_TOLERANCE_M):
        limit_sq = (tolerance + 1e-9) ** 2
        unchanged = {p for i, p in points.items()
                     if (ref := previous.get(i)) is not None and
                     (p[0]-ref[0])**2 + (p[1]-ref[1])**2 + (p[2]-ref[2])**2 <= limit_sq}
        if len(unchanged) < minimum:
            return 0
        xyz = np.array(list(unchanged))
        # Require two independent directions. For the additional recovery
        # evidence, reject narrow features at the metric scale of the map.
        rank = np.linalg.matrix_rank(xyz-xyz.mean(axis=0), tol=spread*math.sqrt(len(xyz)) if spread else None)
        return len(unchanged) if rank >= 2 else 0

    def _relocalization_support(self, points):
        support = self._shared_landmarks(points, self.relocalization_points, spread=F2M_PROOF_SPREAD_M)
        if not support and not self.partial_landmark_streak:
            # Preserve the established full match to the single published anchor.
            support = self._shared_landmarks(points, self._matched_points(self.anchor_info))
        return support

    def _recent_landmarks(self, stamp):
        points = {}
        for when, info in self.landmark_history:
            if 0 < stamp-when <= 3_000_000_000:
                points.update(self._matched_points(info))
        return points

    def _timeout(self, reason, kind):
        if self.state == 'tracking' or (self.state == 'recovering' and self.pause_context is not None):
            points = self._matched_points(self.anchor_info)
            if len(points) >= F2M_SHARED_INLIERS:
                # Keep previously published views from the same native world
                # when a turn leaves the final anchor only partly visible.
                self.relocalization_points = self._recent_landmarks(self.last_pose[0])
                self.relocalization_points.update(points)
                self.relocalization_deadline = self.relocalization_deadline_mono = None
                self.relocalization_grace_used = False
                self.relocalization_extended = False
                self.relocalization_failure = 'output'
                self.relocalization_native_loss_streak = 0
                self.good = 0
                self.pause_context = self.recover_by = None
                self.state, self.reason = 'recovering', 'waiting for native matches to the last tracked F2M landmarks'
                return
        self.fault(reason, kind)

    def status(self, now):
        if self.relocalization_points is not None:
            extension_expired = (self.relocalization_extended and
                                 now-self.last_tracking_received >
                                 F2M_RELOCALIZATION_MAX_NS+F2M_RELOCALIZATION_LATENCY_NS)
            if extension_expired or (self.relocalization_deadline is not None and
                    (now > self.relocalization_deadline or time.monotonic_ns() > self.relocalization_deadline_mono)):
                if extension_expired or not self._extend_landmark_verification(now):
                    self.fault('native F2M relocalization did not verify the old landmarks; restart required',
                               self.relocalization_failure)
            return self.state
        received = getattr(self, "last_input_received", self.last_input)
        unanchored = self.last_pose is None and self.state == 'initializing'
        if received and now - received > 1_500_000_000:
            if unanchored and now-received <= int(VISUAL_INITIALIZATION_S*1e9):
                self.good, self.uncertain_seed = 0, None
                return self.state
            self._timeout('RGB-D input stale; restart to begin a new segment', 'input')
            return self.state
        # Before any published anchor, fresh weak results prove liveness only.
        # An anchored segment still expires against its accepted visual stamps.
        # Measure native output silence from its last delivery. A capture may
        # already be hundreds of milliseconds old when registration finishes.
        visual_stamp = self.last_tracking_received or self.last_stamp
        if self.last_pose is None or self.pause_context is not None:
            visual_stamp = self.last_result_received or self.last_result_stamp
            if unanchored and visual_stamp:
                visual_stamp = max(visual_stamp, self.input_resumed_at)
        if visual_stamp and now - visual_stamp > 1_500_000_000:
            self._timeout('visual estimate stale; restart to begin a new segment', 'output')
            return self.state
        if self.state == 'recovering' and self.recover_by is not None and (
                now > self.recover_by or
                (self.pause_context is not None and self.pause_context.expired(time.monotonic_ns()))):
            self._timeout(f'visual degradation persisted beyond {(self.pause_context.budget_ns if self.pause_context else RECOVERY_NS)/1e9:g} s; restart to begin a new segment', 'visual')
        return self.state

    def _continuous(self, stamp, position, rotation, anchor=None):
        anchor = self.last_pose if anchor is None else anchor
        if anchor is None:
            return True
        last_stamp, last_position, last_rotation = anchor
        dt = max(0., (stamp - last_stamp) / 1e9)
        return (np.linalg.norm(position - last_position) <= RESUME_TRANSLATION_M + RESUME_SPEED_MPS*dt and
                np.linalg.norm(log_rotation(last_rotation.T @ rotation)) <=
                RESUME_ROTATION_RAD + RESUME_RATE_RADPS*dt)

    def accept(self, msg, info, now):
        if self.status(now) == 'lost' or stamp_ns(msg) != stamp_ns(info):
            return None
        stamp = stamp_ns(msg)
        if msg.header.frame_id != self.segment + '_odom' or msg.child_frame_id != self.frame:
            self.fault('native visual frame or segment changed; restart required', 'frame')
            return None
        if now - stamp < -50_000_000:
            self.fault('visual estimate capture time is in the future', 'clock')
            return None
        if stamp <= max(self.last_stamp, self.last_result_stamp) or now - stamp > MAX_VISUAL_RESULT_AGE_NS:
            self.rejection = 'stale or out-of-order visual estimate'  # never counted as evidence
            return None
        first_native_result = not self.last_native_stamp
        if self.last_native_stamp and stamp > self.last_native_stamp:
            self.result_intervals.append(stamp-self.last_native_stamp)
            if len(self.result_intervals) >= 5:
                self.result_period_ns = int(np.median(self.result_intervals))
        self.last_native_stamp = stamp
        self.last_result_stamp = stamp
        self.last_result_received = now
        if first_native_result and self.last_pose is None and not info.lost and info.inliers == 0:
            # Native odometry seeds its local map before it can register a
            # pair. This first diagnostic is neither tracking nor a loss.
            self.reason = 'waiting for visual matches after native initialization'
            return None
        try:
            if info.lost or info.inliers < 10:
                raise ValueError('visual tracking lost or insufficient inliers')
            covariance = np.asarray(msg.pose.covariance, dtype=float).reshape(6, 6)
            if (not np.isfinite(covariance).all() or
                    not np.allclose(covariance, covariance.T, atol=1e-8) or
                    np.any(np.diag(covariance) < 0) or
                    not (np.linalg.eigvalsh(covariance).min() >= -1e-10)):
                raise ValueError('visual covariance exceeds tracking bounds')
            rotation_ok = np.linalg.eigvalsh(covariance[3:, 3:]).max() <= .12
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            pose = dict(position=[p.x, p.y, p.z], quaternion=[q.x, q.y, q.z, q.w],
                        frame_id=msg.header.frame_id, child_frame_id=self.frame,
                        covariance=covariance.ravel().tolist())
            sample = make_sample('tracking', stamp, self.segment, self.clock, pose)
            position, rotation = pose_values(pose)
        except (ValueError, TypeError, AttributeError, np.linalg.LinAlgError) as error:
            self.degrade(error, now, native_lost=getattr(info, 'lost', False) is True)
            return None
        verifying = self.relocalization_points is not None
        if verifying:
            self.relocalization_native_loss_streak = 0
        recent = verifying and stamp-self.last_pose[0] <= 3_000_000_000
        uncertain = np.any(np.diag(covariance)[:3] > .04)
        points = self._matched_points(info) if verifying or uncertain else {}
        shared = self._relocalization_support(points) if verifying else None
        if verifying and not shared and self.good >= 2 and not self.partial_landmark_streak:
            # Two anchored measurements may track a turn into a new view. The
            # third still needs exact unchanged landmarks and bounded motion.
            shared = self._shared_landmarks(points, self.last_verification_points)
        support = 0
        seed = None
        variance = np.linalg.eigvalsh(covariance[:3, :3]).max() if uncertain else 0.
        flow_ratio = 0.
        if (uncertain and rotation_ok and not verifying and self.last_pose is not None and
                getattr(info, 'type', None) == 1 and variance <= SIGMA_LIMIT_M**2 and
                F2F_TRACKING_MIN_INLIERS <= info.inliers <= getattr(info, 'matches', 0) and
                stamp-self.last_pose[0] <= 1_500_000_000 and self._continuous(stamp, position, rotation)):
            # The F2F frontend supplies measured feature tracks, not old F2M
            # landmarks. Keep the native covariance and require strong matches
            # in the same segment for this narrow band above the strict limit.
            ratio = info.inliers / info.matches
            if ratio >= F2F_TRACKING_MIN_INLIER_RATIO:
                flow_ratio = ratio
        if uncertain and rotation_ok and (not verifying or recent) and variance <= .25:
            # Native variances describe an uncertain measured position. Require
            # independent repeated registrations in this same F2M world.
            if verifying:
                support = shared
            elif len(points) >= F2M_SHARED_INLIERS:
                reference = ((self.last_pose, self._matched_points(self.anchor_info))
                             if self.last_pose is not None else self.uncertain_seed)
                if reference is not None:
                    anchor, previous = reference
                    if stamp-anchor[0] <= 1_500_000_000 and self._continuous(stamp, position, rotation, anchor):
                        # Dense native tracking can retain a near-limit frame
                        # with fewer unchanged 3-D points during a turn.
                        minimum = (F2M_TRACKING_SHARED_INLIERS if self.state == 'tracking' and
                                   variance <= SIGMA_LIMIT_M**2 and info.inliers >= 4*F2M_SHARED_INLIERS
                                   else F2M_SHARED_INLIERS)
                        support = self._shared_landmarks(points, previous, minimum,
                                                         tolerance=F2M_UNCERTAIN_LANDMARK_TOLERANCE_M)
                        if not support and self.state == 'tracking' and info.inliers >= 4*F2M_SHARED_INLIERS:
                            # A turn can exchange the most recent view without
                            # losing previously accepted world points.
                            support = self._shared_landmarks(points, self._recent_landmarks(stamp),
                                                             tolerance=F2M_UNCERTAIN_LANDMARK_TOLERANCE_M)
                if self.last_pose is None:
                    seed = ((stamp, position, rotation), points)
        if not rotation_ok or (uncertain and not (support or flow_ratio)):
            self.degrade('visual covariance exceeds tracking bounds', now)
            self.uncertain_seed = seed
            if uncertain and self.last_pose is None:
                # No map/pose has been published in this segment. Keep the
                # native map alive while quality settles, without allowing a
                # weak pose onto the output or extending an old SLAM pause.
                self.state, self.recover_by = 'initializing', None
            return None
        self.uncertain_seed = seed
        if support:
            sample['vendor']['visual_uncertainty'] = dict(method='native_f2m_landmarks',
                                                         shared_landmarks=support)
        elif flow_ratio:
            sample['vendor']['visual_uncertainty'] = dict(method='native_f2f_optical_flow',
                                                         inlier_ratio=flow_ratio)
        if not verifying and self.state == 'recovering' and self.last_pose is not None:
            pause = self.pause_context.budget_ns-200_000_000 if self.pause_context else PAUSE_RESUME_NS
            if stamp-self.last_pose[0] > pause:
                self._timeout(f'visual recovery exceeded the {pause/1e9:g} s in-segment pause bound; '
                              'restart to begin a new segment', 'visual')
                if self.relocalization_points is None or (uncertain and stamp-self.last_pose[0] > 3_000_000_000):
                    return None
                verifying = True
                points = points or self._matched_points(info)
                shared = self._relocalization_support(points)
        required = 3
        partial = False
        if verifying:
            if self.relocalization_extended and stamp-self.last_pose[0] > F2M_RELOCALIZATION_MAX_NS:
                self.fault('native F2M relocalization exceeded the in-segment capture bound; restart required',
                           'relocalization')
                return None
            # A fresh matched result may arrive just as the ordinary pause
            # expires, before another RGB-D pair reaches input().
            self._start_landmark_verification(now)
            old_points = {key: point for key, point in points.items()
                          if self._landmark_close(point, self.relocalization_points.get(key))}
            # Short interruptions can occur while the camera is moving. Cap the
            # motion at one second of travel unless many unchanged old 3-D
            # landmarks pin this pose in the same F2M world, in which case the
            # bounded relocalization window itself limits the travel.
            travel = (F2M_RELOCALIZATION_MAX_NS if len(old_points) >= F2M_STRONG_SHARED_INLIERS
                      else 1_000_000_000)
            motion_stamp = min(stamp, self.last_pose[0]+travel)
            fresh_low_variance = not uncertain and stamp-self.last_pose[0] <= F2M_RELOCALIZATION_MAX_NS
            if self.partial_landmark_streak and not fresh_low_variance:
                self.good = 0
            if not self.good:
                self.partial_landmark_streak = False
            # Normal-covariance registrations with partial old 3-D support
            # may corroborate a turn. The publishing frame must itself match
            # the full old-world threshold after this consecutive evidence.
            if not shared and fresh_low_variance:
                partial = bool(self._shared_landmarks(points, self.relocalization_points, minimum=10,
                                                      spread=F2M_PROOF_SPREAD_M))
            if ((not shared and not partial) or not self._continuous(motion_stamp, position, rotation) or
                    (self.last_verification_pose is not None and
                     not self._continuous(stamp, position, rotation, self.last_verification_pose))):
                self.good = 0
                self.last_verification_pose = None
                self.last_verification_points = {}
                self.relocalization_failure = 'relocalization'
                return None
            if not uncertain and len(old_points) >= F2M_STRONG_SHARED_INLIERS:
                strong = self._shared_landmarks(old_points, self.last_verification_points,
                                                F2M_STRONG_SHARED_INLIERS)
                if strong and self.good == 1:
                    required, shared = 2, strong
                elif self.recovery_policy and not self.relocalization_grace_used and self.result_period_ns:
                    # Allow one more measured interval after a strong old-map
                    # match. Weak matches and later candidates cannot renew it.
                    grace = min(500_000_000, self.result_period_ns)
                    self.relocalization_deadline += grace
                    self.relocalization_deadline_mono += grace
                    self.relocalization_grace_used = True
            self.partial_landmark_streak = self.partial_landmark_streak or partial
            self.last_verification_pose = (stamp, position, rotation)
            self.last_verification_points = points
        if self.state != 'tracking' and not self._continuous(stamp, position, rotation):
            self.fault('visual estimate resumed discontinuously; restart to begin a new segment', 'visual')
            return None
        self.rejection = None
        self.last_stamp = stamp
        self.good += 1
        if self.good < required or partial:
            return None
        if not verifying and self.state == 'recovering' and self.anchor_info is not None:
            # A short pause can finish before the dedicated verification phase.
            # Report only matches to the actual last published anchor.
            shared = self._shared_landmarks(self._matched_points(info), self._matched_points(self.anchor_info),
                                            spread=F2M_PROOF_SPREAD_M) or None
        self.state, self.reason, self.recover_by = 'tracking', None, None
        self.pause_context = None
        if shared is not None:
            sample['vendor']['relocalization'] = dict(method='native_f2m_landmarks',
                anchor_stamp_ns=self.last_pose[0], shared_landmarks=shared,
                outage_s=round((stamp-self.last_pose[0])/1e9, 3), extended=self.relocalization_extended)
            self.relocalization_points = self.last_verification_pose = None
            self.last_verification_points = {}
            self.relocalization_deadline = self.relocalization_deadline_mono = None
            self.relocalization_extended = False
        self.anchor_info = info if len(getattr(info, 'word_inliers', ())) >= F2M_SHARED_INLIERS else None
        if self.anchor_info is not None:
            self.landmark_history.append((stamp, self.anchor_info))
        self.last_pose = (stamp, position, rotation)
        self.last_tracking_received = now
        return sample


def estimator_environment(directory):
    """Give only the native child room for fragmented RGBDImage UDP bursts."""
    env = dict(receive_environment(directory), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    if (env.get('ROS_LOCALHOST_ONLY') != '1' or
            any(env.get(key) for key in ('FASTRTPS_DEFAULT_PROFILES_FILE',
                                        'FASTDDS_DEFAULT_PROFILES_FILE', 'FASTDDS_BUILTIN_TRANSPORTS')) or
            any(Path(name).is_file() for name in ('DEFAULT_FASTRTPS_PROFILES.xml',
                                                 'DEFAULT_FASTDDS_PROFILES.xml'))):
        return env
    rmw = env.get('RMW_IMPLEMENTATION')
    if not rmw:
        from rclpy.utilities import get_rmw_implementation_identifier
        rmw = get_rmw_implementation_identifier()
    if rmw not in ('rmw_fastrtps_cpp', 'rmw_fastrtps_dynamic_cpp'):
        return env
    # Humble's generated localhost transport uses the kernel's default
    # receive buffer. Keep the loopback scope with an explicit UDP profile.
    profile = Path(directory) / 'native-dds.xml'
    profile.write_text('''<dds xmlns="http://www.eprosima.com">
  <profiles>
    <transport_descriptors><transport_descriptor>
      <transport_id>native_loopback</transport_id><type>UDPv4</type>
      <receiveBufferSize>1048576</receiveBufferSize>
      <interfaceWhiteList><address>127.0.0.1</address></interfaceWhiteList>
    </transport_descriptor></transport_descriptors>
    <participant profile_name="native_loopback" is_default_profile="true"><rtps>
      <userTransports><transport_id>native_loopback</transport_id></userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps></participant>
  </profiles>
</dds>''', encoding='utf-8')
    env.update(ROS_LOCALHOST_ONLY='0', FASTRTPS_DEFAULT_PROFILES_FILE=str(profile))
    return env


def estimator_parameters(calibration, segment):
    frontend = calibration.get('visual_frontend', 'f2m_feature')
    if frontend not in ('f2m_feature', 'f2f_optical_flow'):
        raise ValueError('unsupported RGB-D visual frontend')
    max_features = calibration.get('max_features', 1000)
    if type(max_features) is not int or not 100 <= max_features <= 5000:
        raise ValueError('invalid RGB-D max_features')
    # Pinned RTAB-Map OdometryF2M forcibly replaces Vis/CorType=1 with 0.
    # Optical flow must use F2F (Odom/Strategy=1), never a fake F2M toggle.
    optical = frontend == 'f2f_optical_flow'
    # The private compressed RGB-D samples can span several DDS fragments.
    # Match the reliable Python writer, while keeping native IMU best-effort.
    params = {'frame_id': calibration['frame_id'], 'odom_frame_id': segment + '_odom',
              'publish_tf': False, 'subscribe_rgbd': True, 'qos': 1, 'qos_imu': 2,
              'topic_queue_size': 1, 'sync_queue_size': 1,
              'Odom/ResetCountdown': '0', 'Odom/Strategy': '1' if optical else '0',
              'Odom/KeyFrameThr': '0.35',
              'Vis/CorType': '1' if optical else '0',
              'Vis/MaxFeatures': str(max_features),
              'Vis/MinInliers': '15',
              'Vis/MinDepth': '0.2',
              'Vis/MaxDepth': '4.5',
              'GFTT/MinDistance': '10',
              'GFTT/QualityLevel': '0.0005'}
    if not optical:
        # Cap F2M local map size so Jetson update_time stays ~40-60 ms instead
        # of ballooning to 150-250 ms as the default 2000-point map fills up.
        params['OdomF2M/MaxSize'] = '600'
        params['OdomF2M/MaxNewFeatures'] = '250'
    native_imu = (calibration.get('imu_topic') and not calibration.get('short_term_compensation') and
                  not association_enabled(calibration))
    if not optical and not native_imu:
        params['motus_matched_landmarks'] = True
    if optical:
        params.update({'Vis/CorFlowWinSize': '16', 'Vis/CorFlowMaxLevel': '3',
                       'Vis/CorFlowIterations': '30', 'Vis/CorFlowPyramidWithGuess': 'true'})
    if cuda_available():
        params.update({'GFTT/Gpu': 'true', 'ORB/Gpu': 'true', 'FAST/Gpu': 'true'})
        if optical:
            params['Vis/CorFlowGpu'] = 'true'
        else:
            params['Vis/CorNNType'] = '4'
    if native_imu:
        params.update(wait_imu_to_init=True, **{'Odom/GuessSmoothingDelay': '0'})
    else:
        # Camera-start map axes: optical forward/right/down become +X/-Y/-Z.
        # This sets the world basis, not the camera child frame or a body mount.
        # Native attitude-only IMU initialization above owns gravity alignment;
        # fusion keeps this visual basis, including visual-only fallback.
        params['initial_pose'] = '0 0 0 -1.5707963267948966 0 -1.5707963267948966'
    if association_enabled(calibration):
        params.update(motus_rotation_hint=True, wait_imu_to_init=False, guess_frame_id='',
                      **{'Odom/GuessMotion': 'true', 'Odom/GuessSmoothingDelay': '0',
                         'Odom/FilteringStrategy': '0', 'Optimizer/GravitySigma': '0'})
    return params


def registration_report(sample, frontend, native=None, *, depth_enabled=False):
    """Optional diagnostics from the *same capture frame*, never a pose claim.

    OdomInfo inliers cover optical-flow or feature correspondences.
    Depth diagnostics come from this sample's fusion snapshot, never mutable
    filter state. Missing measurements remain None.
    """
    vendor = sample.get('vendor') or {}
    fusion = vendor.get('fusion') or {}
    quality = fusion.get('quality') or {}
    depth = quality.get('geometry') or {}
    native = native or {}
    image = ({key: quality.get(key) for key in
              ('visual_usable', 'depth_fraction', 'contrast', 'sharpness', 'reason')}
             if 'visual_usable' in quality else None)
    return {
        'frontend': frontend,
        'status': (vendor.get('motus_slam') or {}).get('status'),
        'native_inliers': native.get('inliers'),
        'native_lost': native.get('lost'),
        'capture_to_diagnostic_ms': native.get('latency_ms'),
        'image_quality': image,
        'depth_icp': {
            'enabled': bool(depth_enabled),
            'attempted': bool(depth.get('attempted', False)),
            'accepted': bool(depth.get('accepted', False)),
            'inliers': depth.get('inliers'),
            'rmse_m': depth.get('rmse'),
            'overlap': depth.get('overlap'),
            'condition': depth.get('condition'),
            'rank': depth.get('rank'),
            'full_pose_supported': depth.get('full_pose_supported'),
            'reject_reason': depth.get('reason')
        }
    }


_NATIVE_FRAME_FAULT = 'native visual frame/segment changed; restart required'


def _native_frame_changed(msg, segment, frame):
    return (getattr(getattr(msg, 'header', None), 'frame_id', None) != segment+'_odom' or
            getattr(msg, 'child_frame_id', None) != frame)


class CaptureObservations:
    """Bounded exact-stamp joins with capture-order delivery and late-result discard."""
    MAX_IN_FLIGHT = 8
    MAX_NATIVE_IN_FLIGHT = 1
    IMU_JOIN_GRACE_NS = 150_000_000
    FIFO_REORDER_GRACE_NS = 50_000_000

    def __init__(self, fusion, startup_gate=None):
        self.fusion = fusion
        self.startup_gate = startup_gate
        self.visual_sink = None
        self.external_gate = None
        self.external_previous = None
        self.external_failure = None
        self.frames = OrderedDict()
        self.last_added = 0
        self.geometry_capture = None
        self.last_tracking_info = None
        self.counts = Counter()
        self.expired = deque(maxlen=32)
        self.native_delays = deque(maxlen=16)
        self.native_intervals = deque(maxlen=16)
        self.last_native_received = None
        self.last_result_received = 0
        self.retry_wait_ns = 0

    def has_capacity(self):
        return len(self.frames) < self.MAX_IN_FLIGHT

    def native_in_flight(self, now=None):
        """Count captures still waiting on native RTAB-Map (not yet completed or expired)."""
        count = 0
        for entry in self.frames.values():
            ready = ('pose' in entry and 'info' in entry) or getattr(entry.get('info'), 'lost', False)
            if ready:
                continue
            if now is not None and now >= entry['deadline']:
                continue
            count += 1
        return count

    def _native_period_ns(self):
        return int(np.median(self.native_intervals)) if self.native_intervals else None

    def _wait_budget(self):
        latency = (int(np.percentile(self.native_delays, 90))+75_000_000
                   if len(self.native_delays) >= 4 else 500_000_000)
        cadence = self._native_period_ns() or 0
        capture_period = getattr(self.fusion, 'input_period_ns', None) or 0
        return min(MAX_VISUAL_RESULT_AGE_NS, max(250_000_000, latency, self.retry_wait_ns,
                                                 2*max(cadence, capture_period)))

    def add_frame(self, stamp, color, depth, now, *, image_quality=None):
        outputs = self.drain(now)
        if stamp <= self.last_added:
            self.fusion.fault('fusion capture timestamp repeated or reset', 'input')
            return outputs
        if not self.has_capacity() or now-stamp >= MAX_FRAME_AGE_NS:
            return outputs
        self.last_added = stamp
        wait = self._wait_budget()
        self.frames[stamp] = dict(color=color, depth=depth, image_quality=image_quality, added=now,
                                  deadline=min(now+wait, stamp+MAX_VISUAL_RESULT_AGE_NS))
        self.counts['queued'] += 1
        return outputs

    def result(self, kind, msg, now):
        stamp = stamp_ns(msg)
        self.counts[kind+'_received'] += 1
        entry = self.frames.get(stamp)
        if stamp in self.expired or (entry is not None and now > entry['deadline']):
            self.counts[kind+'_after_deadline'] += 1
        elif entry is None:
            self.counts[kind+'_unqueued'] += 1
        else:
            completes = kind not in entry and ('pose' if kind == 'info' else 'info') in entry
            entry[kind] = msg
            if (kind == 'pose' and not entry.get('frame_fault') and
                    _native_frame_changed(msg, self.fusion.segment, self.fusion.frame)):
                entry['frame_fault'] = True
                # A wrong-frame duplicate supersedes an earlier native decision.
                # The ordered native drain must see the latched boundary once.
                entry.pop('native_processed', None)
                entry.pop('eskf_observation', None)
            self.counts[kind+'_joined'] += 1
            if completes:
                self.native_delays.append(max(0, now-entry['added']))
                self.retry_wait_ns = max(0, self.retry_wait_ns-75_000_000)
                if self.last_native_received is not None and now > self.last_native_received:
                    self.native_intervals.append(now-self.last_native_received)
                self.last_native_received = now
                if len(self.native_intervals) >= 3:
                    self.fusion.result_period_ns = self._native_period_ns()
                    self.fusion.native_processing_p95_ns = int(np.percentile(self.native_delays, 95))
                    self._sync_external_gate()
            if completes or (kind == 'info' and getattr(msg, 'lost', False)):
                self.last_result_received = max(self.last_result_received, now)
                if self.external_gate is not None:
                    self.external_gate.last_result_received = max(self.external_gate.last_result_received, now)
                # Native RTAB-Map processes captures strictly FIFO. When a newer
                # capture finishes, any earlier incomplete capture was almost
                # certainly dropped in DDS or topic_queue_size; tighten its
                # deadline to a short reorder grace instead of blocking for 500 ms.
                reorder_deadline = now + self.FIFO_REORDER_GRACE_NS
                for earlier_stamp, earlier in self.frames.items():
                    if earlier_stamp >= stamp:
                        break
                    if not (('pose' in earlier and 'info' in earlier) or
                            getattr(earlier.get('info'), 'lost', False)):
                        earlier['deadline'] = min(earlier['deadline'], reorder_deadline)
        return self.drain(now)

    def _joined_visual(self, entry):
        msg, info = entry.get('pose'), entry.get('info')
        if (entry.get('frame_fault') or
                (msg is not None and _native_frame_changed(msg, self.fusion.segment, self.fusion.frame))):
            return None, _NATIVE_FRAME_FAULT
        if info is not None and info.lost:
            return None, 'native visual tracking lost'
        if info is None:
            return None, 'visual diagnostic missing' if msg is not None else 'visual pose and diagnostic missing'
        if info.inliers < 10:
            return None, 'visual inliers below 10'
        if msg is None:
            return None, 'visual pose missing'
        try:
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            pose = dict(position=[p.x, p.y, p.z], quaternion=[q.x, q.y, q.z, q.w],
                        frame_id=msg.header.frame_id, child_frame_id=msg.child_frame_id,
                        covariance=list(msg.pose.covariance), quality_weight=max(1., 50./info.inliers))
            pose_values(pose)
            return pose, None
        except (ValueError, TypeError, AttributeError, np.linalg.LinAlgError):
            return None, 'invalid visual pose or covariance'

    def _visual(self, pose, reason):
        """Apply the ESKF covariance limits to a joined visual pose."""
        if pose is None:
            return None, reason
        try:
            observation_covariance(pose)
        except (ValueError, TypeError, AttributeError, np.linalg.LinAlgError):
            return None, 'invalid visual pose or covariance'
        return pose, None

    def _sync_external_gate(self, gate=None):
        gate = self.external_gate if gate is None else gate
        if gate is None:
            return
        policy = getattr(self.fusion, 'recovery_policy', None)
        if gate.recovery_policy is None and policy is not None:
            gate.recovery_policy = policy
        processing_p95 = getattr(self.fusion, 'processing_p95_ns', None)
        if processing_p95 is not None:
            gate.processing_p95_ns = processing_p95
        native_p95 = getattr(self.fusion, 'native_processing_p95_ns', None)
        if native_p95 is not None:
            gate.native_processing_p95_ns = native_p95
        result_period = getattr(self.fusion, 'result_period_ns', None)
        if result_period is not None and (gate.result_period_ns is None or len(gate.result_intervals) < 5):
            gate.result_period_ns = result_period
        input_period = getattr(self.fusion, 'input_period_ns', None)
        if input_period is not None and gate.input_period_ns is None:
            gate.input_period_ns = input_period

    def _native_gate(self, now):
        gate = self.external_gate
        if gate is not None and (gate.last_pose is not None or gate.status(now) != 'lost' or
                                 gate.loss_kind in ('frame', 'clock')):
            self._sync_external_gate(gate)
            return gate
        self.external_previous = None
        gate = EstimateGate(self.fusion.segment, self.fusion.frame, self.fusion.clock)
        gate.recovery_policy = self.fusion.recovery_policy
        self._sync_external_gate(gate)
        # A newly attached sink can continue from the last capture-matched raw
        # visual pose. Never seed from inertial prediction or a geometry update.
        tracking = self.fusion.last_tracking
        if (self.external_gate is None and tracking is not None and tracking[2] is not None and
                0 <= now-self.fusion.last_visual_wall <= MAX_VISUAL_RESULT_AGE_NS):
            gate.last_pose = (tracking[0], *pose_values(tracking[2]))
            gate.state, gate.good, gate.last_stamp = 'tracking', 3, tracking[0]
            gate.last_tracking_received = self.fusion.last_visual_wall
            gate.last_result_received = max(self.fusion.last_visual_wall, self.last_result_received)
            gate.anchor_info = self.last_tracking_info
            self.external_previous = gate.last_pose
        elif self.last_result_received:
            gate.last_result_received = self.last_result_received
        self.external_gate = gate
        return gate

    def _drain_external_visual(self, now):
        # A complete native pair can serve the external filter even while an
        # earlier ESKF capture is waiting for IMU or depth registration.
        for stamp, entry in self.frames.items():
            if entry.get('native_processed'):
                continue
            info = entry.get('info')
            if (('pose' not in entry or info is None) and not getattr(info, 'lost', False)
                    and now < entry['deadline']):
                break  # Preserve capture order for native continuity checks.
            visual, reason = self._joined_visual(entry)
            entry['native_processed'] = True
            eskf_visual, eskf_reason = self._visual(visual, reason)
            entry['eskf_observation'] = (eskf_visual, eskf_reason)
            gate = self._native_gate(now)
            gate.input(stamp, now_ns=now)
            if visual is not None:
                quality = entry['image_quality']
                if quality is None:
                    quality = entry['image_quality'] = observation_quality(entry['color'], entry['depth'])
                candidate = (stamp, *pose_values(visual))
                if not quality['visual_usable']:
                    reason = 'image_' + quality['reason']
                elif self.external_previous is not None and not gate._continuous(
                        *candidate, anchor=self.external_previous):
                    reason = 'discontinuous native visual observation'
            if reason is not None:
                self.external_previous = None
                if reason == _NATIVE_FRAME_FAULT:
                    gate.fault(reason, 'frame')
                else:
                    gate.degrade(reason, now, stamp=stamp, native_lost=getattr(info, 'lost', False))
            else:
                sample = gate.accept(entry['pose'], info, now)
                if gate.good and gate.last_stamp == stamp:
                    self.external_previous = candidate
                elif not gate.good and gate.rejection is not None and eskf_visual is None:
                    # Preserve the recovery anchor reset for covariance failures
                    # that previously failed the shared validation.
                    self.external_previous = None
                if sample is not None:
                    self.visual_sink(stamp, gate.segment, visual)
            if gate.state == 'lost' and (gate.last_pose is not None or gate.loss_kind in ('frame', 'clock')):
                # Native joins can run ahead of an older capture waiting for IMU.
                # Expose this terminal boundary only when the ordered drain reaches it.
                entry['native_fault'] = (gate.reason, gate.loss_kind)

    def drain(self, now):
        if self.visual_sink is not None:
            self._drain_external_visual(now)
        outputs = []
        if self.geometry_capture is not None:
            self.fusion.poll_geometry(now)
            if self.fusion.geometry_job is not None:
                return outputs
            # Complete the measured capture before any newer filter state.
            outputs.append(self.fusion.output(self.geometry_capture))
            self.geometry_capture = None
        while self.frames:
            stamp, entry = next(iter(self.frames.items()))
            age = now-stamp
            ready = ('pose' in entry and 'info' in entry) or getattr(entry.get('info'), 'lost', False)
            coverage = bool(self.fusion.samples) and self.fusion.samples[-1][0] >= stamp
            if ('imu_deadline' not in entry and not coverage and self.fusion.filter is not None and
                    'pose' in entry and 'info' in entry and not entry['info'].lost):
                entry['imu_deadline'] = min(entry['deadline'] + self.IMU_JOIN_GRACE_NS,
                                            stamp + MAX_VISUAL_RESULT_AGE_NS)
            deadline = entry.get('imu_deadline', entry['deadline'])
            if 'imu_deadline' in entry and now > deadline:
                # A late drain cannot establish that coverage was ready by the deadline.
                coverage = False
            visual_only_startup = self.fusion.filter is None and not self.fusion.samples
            if (not ready or (not coverage and not visual_only_startup)) and now < deadline:
                break
            if outputs and (entry.get('frame_fault') or
                            (self.external_failure is None and entry.get('native_fault'))):
                # The session publishes returned samples using the current
                # filter state. Deliver earlier corrections before faulting.
                # A handed-off native failure must not split later healthy ESKF work.
                break
            self.frames.pop(stamp)
            if entry.get('native_fault'):
                self.external_failure = entry['native_fault']
            if entry.get('frame_fault'):
                # The independent gate can inspect newer captures while the
                # ESKF waits for IMU. Only this ordered drain faults the ESKF.
                self.fusion.fault(_NATIVE_FRAME_FAULT, 'frame')
            if age > MAX_VISUAL_RESULT_AGE_NS:
                # A delayed delivery is unusable without changing the capture clock.
                self.counts['stale_capture'] += 1
                self.expired.append(stamp)
                continue
            if not ready or (not coverage and not visual_only_startup):
                self.counts['deadline_expired'] += 1
            if not ready:
                self.expired.append(stamp)
                self.counts['visual_result_missing'] += 1
                # A deadline miss provides a lower bound even when no complete
                # pair arrives to refresh the observed latency estimate.
                self.retry_wait_ns = max(self.retry_wait_ns, entry['deadline']-entry['added']+150_000_000)
            elif getattr(entry.get('info'), 'lost', False):
                self.counts['native_tracking_lost'] += 1
            if not coverage:
                self.counts['imu_uncovered'] += 1
            visual, reason = entry.get('eskf_observation') or self._visual(*self._joined_visual(entry))
            if age > MAX_FRAME_AGE_NS and (visual is None or not coverage):
                # An older submitted frame is useful only with a matching
                # measured correction and IMU coverage at its original stamp.
                self.counts['stale_capture'] += 1
                if ready:
                    self.expired.append(stamp)
                continue
            if not coverage and self.fusion.filter is not None:
                # Do not propagate an initialized estimate without the right
                # IMU bracket. The watchdog still bounds time without correction.
                if ready:
                    self.expired.append(stamp)
                continue
            self.counts['completed'] += 1
            sample = self.fusion.observe_frame(stamp, entry['color'], entry['depth'], visual, now,
                                               reason=reason, arrival_ns=entry['added'], image_quality=entry['image_quality'])
            probe = self.startup_gate
            if probe is not None:
                if self.fusion.filter is not None:
                    self.startup_gate = None
                elif ready and 'pose' in entry and 'info' in entry:
                    if probe.status(now) == 'lost':
                        probe = self.startup_gate = EstimateGate(probe.segment, probe.frame, probe.clock)
                    probe.input(stamp, now_ns=now)
                    probe.accept(entry['pose'], entry['info'], now)
                else:
                    probe.degrade(reason or 'incomplete visual measurement', now)
            if visual is not None and sample.get('pose') is not None:
                self.last_tracking_info = entry['info']
            if getattr(self.fusion, 'geometry_job', None) is not None:
                self.geometry_capture = stamp
                break
            outputs.append(sample)
        return outputs


def observation_calibration(calibration, ingress_clock_id):
    result = dict(calibration)
    if result.get('time_basis') == 'receipt_estimated':
        result['clock_id'] = ingress_clock_id
    return result


class _PendingRgbdPairs(queue.Queue):
    def offer_tracking_pair(self, pair, now):
        # Preserve the first queued view across a burst so F2M has a smaller
        # motion step. Keep the newest view too and replace an aging bridge.
        with self.not_full:
            dropped = self._qsize() == self.maxsize
            if dropped:
                color, depth = self.queue[0]
                if now - max(color[0], depth[0]) >= F2M_BRIDGE_MAX_AGE_NS:
                    self._get()
                else:
                    self.queue.pop()
            self._put(pair)
            self.unfinished_tasks += 1
            self.not_empty.notify()
            return dropped


class RgbdSession:
    def __init__(self, calibration, executor, topic, *, publish_output=True, input_registry=None,
                 requested_calibration=None, mode_transition=None):
        self.input_registry, self.input_leases = input_registry, []
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String
        from nav_msgs.msg import Odometry
        from rtabmap_msgs.msg import RGBDImage, OdomInfo
        calibration = dict(calibration)
        start_with_rotation_only = calibration.pop('_start_with_rotation_only', False)
        self._started_with_rotation_only = start_with_rotation_only
        self.requested_calibration = dict(calibration if requested_calibration is None else requested_calibration)
        self.time_policy = TimePolicy(input_registry.clock_id if input_registry else 'rgbd_ingress/' + uuid.uuid4().hex)
        self.contexts_by_stamp = OrderedDict()
        calibration = observation_calibration(calibration, self.time_policy.clock_id)
        self.assistance_unavailable = None
        if association_enabled(calibration):
            binary = require_runtime()
            try:
                require_rotation_hint_runtime(binary)
            except RuntimeError as error:
                calibration['inertial_association'] = False
                calibration.pop('controller_rotation', None)
                self.assistance_unavailable = str(error)
        self.calibration, self.executor, self.topic = calibration, executor, topic
        self.publish_output = publish_output
        self.segment = 'rgbd_' + uuid.uuid4().hex[:12]
        self.gate = EstimateGate(self.segment, calibration['frame_id'], calibration['clock_id'])
        self.gate.recovery_policy = RecoveryPolicy() if input_registry is not None else None
        self.motion_gate = MotionGate(calibration.get('motion_limits'))
        self.previous_motion = None
        self.quality_by_stamp = OrderedDict()
        self.processing_ages = deque(maxlen=32)
        self.processing_observations = deque(maxlen=32)
        self.stage_times={k:deque(maxlen=128) for k in ('decode','imu_wait')}
        from .odometry_offline_calib import load_offline_prior
        self._offline_prior = load_offline_prior(calibration)
        self.fusion = (ShortTermFusion(self.segment, calibration['frame_id'], calibration['clock_id'],
                       calibration['K'], calibration.get('depth_geometry', False),
                       inertial_association=association_enabled(calibration),
                       offline_prior=self._offline_prior)
                       if calibration.get('short_term_compensation') else None)
        if self.fusion is not None:
            self.fusion.recovery_policy = self.gate.recovery_policy
        self.observations = (CaptureObservations(self.fusion, EstimateGate(
            self.segment, calibration['frame_id'], calibration['clock_id'])) if self.fusion else None)
        self.mounts = (CaptureMounts(calibration['body_mount'], calibration['frame_id'], calibration['clock_id'])
                       if calibration.get('body_mount') else None)
        self.imu = (self.fusion.imu if self.fusion else
                    ImuAttitude(calibration['frame_id'], calibration['clock_id'])
                    if calibration.get('imu_topic') and not association_enabled(calibration) else None)
        self.auxiliary_probe = (AuxiliaryHealthProbe(calibration['frame_id'], calibration['clock_id'],
            require_translation=bool(self.requested_calibration.get('short_term_compensation')))
            if self.requested_calibration.get('imu_topic')
            else None)
        self.imu_coverage_timed_out = False
        self.imu_topic = (calibration.get('imu_topic') or self.requested_calibration.get('imu_topic')
                          if self.auxiliary_probe is not None else calibration.get('imu_topic'))
        self.lock = threading.RLock()
        self.imu_queue_lock = threading.Lock()
        self.imu_pending, self.imu_overflow = deque(), False
        self.pairs = RgbdPairer() if input_registry is not None or 'input_declarations' in calibration else PairBuffer()
        self.pending = _PendingRgbdPairs(maxsize=2)
        self.probe_stamp = None
        self.probe_ack = threading.Event()
        self.latest_inputs = {}
        self.results = {'pose': OrderedDict(), 'info': OrderedDict()}
        self.registration_by_stamp = OrderedDict()
        self.last_registration = None
        self.status_publisher = None
        self.summary_origin = None
        self.last_summary_ns = self.last_summary_state = None
        self.native_reports = 0
        self.last_native_report_at = None
        self.stop_event = threading.Event()
        self.process = self.worker = None
        self._decode_worker = None
        self.spin_worker = None
        self.geometry_worker = None
        self.rotation_hints = None
        self.owns_executor = False
        self.directory = tempfile.TemporaryDirectory(prefix='motus-rgbd-')
        self.log = None
        self.counts = dict(pairs=0, estimates=0, dropped_pairs=0, rejected_inputs=0)
        self.input_rejection = None
        self.fallback = None
        self._warm_fusion = None
        self._warm_reinit_at = 0.
        self._warm_relocks = 0
        self._warm_last_reject = None
        self.started = time.monotonic()
        self.visual_initialization_started = self.mode_changed_at = self.started
        self.first_tracking_at = None
        self.initialization_timed_out = False
        self.mode_transition = deepcopy(mode_transition)
        self.node = Node(self.segment)
        try:
            if self.fusion is not None and self.fusion.geometry is not None and not start_with_rotation_only:
                # ICP never runs under self.lock: IMU ingress, native results
                # and stop remain responsive while it computes.
                self.geometry_worker = GeometryWorker(self.fusion.geometry)
                self.fusion.geometry_runner = self.geometry_worker
            if self.imu_topic is not None:
                from rclpy.executors import MultiThreadedExecutor
                # Use a private multi-threaded executor so self.imu_callback_group
                # (lock-free _enqueue_imu) runs concurrently with visual results,
                # watchdog, and mount callbacks that acquire self.lock.
                num_threads = 3 if self.mounts is not None else 2
                self.executor = MultiThreadedExecutor(num_threads=num_threads, context=self.node.context)
                self.owns_executor = True
            self.publisher = self.node.create_publisher(String, topic, qos_profile_sensor_data)
            self.status_publisher = self.node.create_publisher(
                String, (topic[:-11] if topic.endswith('/state/odom') else topic) + '/status',
                qos_profile_sensor_data)
            native_rgbd_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
            self.rgbd = self.node.create_publisher(RGBDImage, '/' + self.segment + '/rgbd_image', native_rgbd_qos)
            self.rotation_hints = RotationHints(calibration, self.node, self.segment, qos_profile_sensor_data)
            controller = calibration.get('controller_rotation')
            if controller is not None:
                self.node.create_subscription(String, controller['topic'], self._controller_imu,
                                              qos_profile_sensor_data)
            if start_with_rotation_only and self.fusion is not None:
                # Use the existing optional-hint fallback before processing any captures.
                self.fusion.fault('recovering visual tracking before retrying ESKF')
                self._check_fusion(time.time_ns())
                if mode_transition is not None:
                    self.mode_transition = dict(mode_transition, to_mode=self.fallback['mode'])
            for kind in ('color', 'depth'):
                input_topic = calibration[kind + '_topic']
                if input_registry is None:
                    self.node.create_subscription(CompressedImage, input_topic,
                        lambda m, k=kind: self._image(k, m), qos_profile_sensor_data)
                else:
                    self.input_leases.append(input_registry.acquire(input_topic, CompressedImage,
                        calibration['input_declarations'].get(input_topic, {}),
                        lambda m, context, k=kind: self._image(k, m, context),
                        max_pending=1, readonly_payload=True))
            self.node.create_subscription(Odometry, '/' + self.segment + '/visual',
                                          lambda m: self._result('pose', m), qos_profile_sensor_data)
            self.node.create_subscription(OdomInfo, '/' + self.segment + '/diagnostic',
                                          lambda m: self._result('info', m), qos_profile_sensor_data)
            if self.imu_topic is not None:
                from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
                if self.imu is not None and self.fusion is None:
                    from sensor_msgs.msg import Imu
                    self.imu_pub = self.node.create_publisher(Imu, '/' + self.segment + '/imu', qos_profile_sensor_data)
                # Preserve capture intervals across short stalls while keeping
                # DDS FIFO latency bounded for lower-rate IMUs.
                imu_qos = QoSProfile(depth=IMU_QOS_DEPTH, reliability=ReliabilityPolicy.BEST_EFFORT)
                self.imu_callback_group = MutuallyExclusiveCallbackGroup()
                for source in self.requested_calibration.get('imu_candidates', (self.imu_topic,)):
                    self.node.create_subscription(String, source, self._enqueue_imu, imu_qos,
                                                  callback_group=self.imu_callback_group)
            if self.mounts is not None:
                if self.owns_executor:
                    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
                    self.mount_callback_group = MutuallyExclusiveCallbackGroup()
                    self.node.create_subscription(String, self.mounts.declaration['topic'], self._mount,
                                                  qos_profile_sensor_data,
                                                  callback_group=self.mount_callback_group)
                else:
                    self.node.create_subscription(String, self.mounts.declaration['topic'], self._mount,
                                                  qos_profile_sensor_data)
            self.node.create_timer(.05 if self.fusion else .2, self._watchdog)
            self.executor.add_node(self.node)
            params = estimator_parameters(calibration, self.segment)
            path = Path(self.directory.name) / 'parameters.json'
            path.write_text(json.dumps({'/**': {'ros__parameters': params}}))
            self.log = (Path(self.directory.name) / 'estimator.log').open('ab', buffering=0)
            cmd = [str(require_runtime()), '--ros-args', '--params-file', str(path),
                   '-r', '__ns:=/' + self.segment, '-r', '__node:=rgbd_odometry',
                   '-r', 'odom:=/' + self.segment + '/visual',
                   '-r', 'odom_info_lite:=/' + self.segment + '/diagnostic']
            if self.imu is not None and self.fusion is None:
                cmd.extend(['-r', 'imu:=/' + self.segment + '/imu'])
            if self.rotation_hints.enabled:
                cmd.extend(['-r', 'rotation_hint:=/' + self.segment + '/rotation_hint'])
            self.process = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT,
                start_new_session=True, env=estimator_environment(self.directory.name))
            # Spawn a dedicated GIL-free decode/PNG child process for real native
            # sessions on aligned cameras so co-located plugins (e.g. pointcloud_slam)
            # cannot starve rgbd_odometry on the shared perception GIL.
            if (isinstance(self.process, _REAL_POPEN) and
                    os.environ.get('MOTUS_RGBD_DECODE_PROCESS', '1') != '0'):
                c_size = tuple(calibration.get('color_size', (640, 480)))
                d_size = tuple(calibration.get('depth_size', (640, 480)))
                floating = calibration.get('depth_format') == 'image/depth-f32-zlib'
                geom = calibration.get('image_geometry')
                aligned_ok = (geom is None or
                              (getattr(geom, '_aligned', False) and
                               not getattr(getattr(geom, 'color', None), 'distorted', False) and
                               getattr(geom, 'scale', .001) == .001 and not floating))
                if c_size == d_size and aligned_ok:
                    try:
                        self._decode_worker = RgbdDecodeWorker(
                            color_size=c_size, depth_size=d_size, floating=floating)
                    except Exception as error:
                        logging.getLogger(__name__).warning(
                            'RGB-D %s: falling back to inline decode (worker spawn failed: %s)',
                            self.segment, error)
                        self._decode_worker = None
            worker = threading.Thread(target=self._work, name=self.segment, daemon=True)
            worker.start()
            self.worker = worker
            if self.owns_executor:
                spin_worker = threading.Thread(target=self._spin, name=self.segment+'_ros', daemon=True)
                spin_worker.start()
                self.spin_worker = spin_worker
        except Exception:
            self.close(report_idle=False)
            raise

    def _spin(self):
        try:
            while not self.stop_event.is_set():
                self.executor.spin_once(timeout_sec=.05)
        except Exception as error:
            if not self.stop_event.is_set():
                with self.lock:
                    self.gate.fault('RGB-D callback executor: ' + str(error), 'process')
                    if self.fusion is not None:
                        self.fusion.fault(self.gate.reason)

    def _image(self, kind, msg, context=None):
        if self.stop_event.is_set():
            return
        with self.lock:
            try:
                now = time.time_ns()
                header = getattr(msg, 'header', None)
                capture = stamp_ns(msg) if getattr(header, 'stamp', None) is not None else None
                stamp = now if capture is None else capture
                if isinstance(self.pairs, RgbdPairer):
                    if context is None:
                        declaration = self.calibration.get('input_declarations', {}).get(self.calibration[kind + '_topic'], {})
                        source = dict(declaration.get('vendor') or {}, stamp_ns=capture)
                        context = self.time_policy.select(source, now, time.monotonic_ns())
                    stamp = context.observation_stamp_ns
                self.latest_inputs[kind] = now
                fusing = self._fusing()
                if fusing:
                    if self.gate.state == 'lost':
                        return
                elif self.gate.status(now) == 'lost':
                    return
                try:
                    pair = (self.pairs.push(kind, msg, context) if isinstance(self.pairs, RgbdPairer) else
                            self.pairs.push(kind, stamp, msg, now))
                except ValueError as error:
                    # Only malformed payload structure is rejected here.
                    self.counts['rejected_inputs'] += 1
                    self.input_rejection = f'{kind}: {error}'
                    return
                if pair:
                    pair_now = time.time_ns()
                    if fusing:
                        self.gate.record_input(pair[1][0], now_ns=pair_now)
                    else:
                        self.gate.input(pair[1][0], now_ns=pair_now)
                    # Keep two measured successors during relocalization.
                    capacity = 2 if (not fusing and self.gate.relocalization_points is not None) else 1
                    if (capacity == 1 and self.gate.state == 'tracking' and not fusing and
                            not self.calibration.get('external_candidates') and
                            self.calibration.get('visual_frontend', 'f2m_feature') == 'f2m_feature'):
                        self.counts['dropped_pairs'] += self.pending.offer_tracking_pair(pair, now)
                        return
                    while self.pending.qsize() >= capacity:
                        try:
                            self.pending.get_nowait()
                        except queue.Empty:
                            break
                        self.counts['dropped_pairs'] += 1
                    self.pending.put_nowait(pair)
            except (ValueError, queue.Full) as error:
                self.gate.fault(error, 'frame')

    def has_fresh_inputs(self, now_ns):
        with self.lock:
            return all(kind in self.latest_inputs and
                       -50_000_000 <= now_ns-self.latest_inputs[kind] <= 1_500_000_000
                       for kind in ('color', 'depth'))

    def _probing_auxiliary(self):
        return (getattr(self, 'auxiliary_probe', None) is not None and
                (self.imu is None or self.gate.state == 'lost' or
                 (self.fusion is None and self.requested_calibration.get('short_term_compensation')) or
                 (getattr(self, 'fusion', None) is not None and self.fusion.state == 'lost')))

    def _mode_info(self):
        requested = assistance_mode(getattr(self, 'requested_calibration', self.calibration))
        effective = (self.fallback['mode'] if getattr(self, 'fallback', None) is not None
                     else assistance_mode(self.calibration))
        transition = getattr(self, 'mode_transition', None)
        return dict(requested=requested, effective=effective, degraded=requested != effective,
                    reason=(self.fallback['reason'] if getattr(self, 'fallback', None) is not None else
                            getattr(self, 'assistance_unavailable', None) or
                            (transition['reason'] if transition else None)),
                    transition=deepcopy(transition))

    def _auxiliary_info(self, now_ns, now_s):
        probe = getattr(self, 'auxiliary_probe', None)
        if probe is None:
            return dict(enabled=False, status='unavailable' if getattr(self, 'assistance_unavailable', None)
                        else 'disabled', reason=getattr(self, 'assistance_unavailable', None))
        if not self._probing_auxiliary():
            return dict(enabled=True, status='inactive', reason='requested assistance is active')
        return dict(probe.info(now_ns, now_s), restore_cooldown_remaining_s=round(max(
            0., ASSISTANCE_RETRY_S-(now_s-self.mode_changed_at)), 2))

    def _initialization_info(self, now_s):
        started = getattr(self, 'visual_initialization_started', getattr(self, 'started', now_s))
        finished = getattr(self, 'first_tracking_at', None)
        if finished is not None:
            phase = 'complete'
        elif getattr(self, 'initialization_timed_out', False):
            phase = 'timed_out'
        elif not (getattr(self.gate, "last_input_received", 0) or self.gate.last_input):
            phase = 'waiting_rgbd'
        elif self._fusing():
            phase = 'waiting_low_motion' if self.fusion.filter is None else 'waiting_consistency'
        elif self.imu is not None and self.imu.state == 'initializing':
            phase = 'waiting_imu'
        else:
            phase = 'waiting_visual'
        reason = self.fusion.reason if self._fusing() else self.gate.reason
        return dict(phase=phase, elapsed_s=round(max(0., (now_s if finished is None else finished)-started), 2),
                    budget_s=VISUAL_INITIALIZATION_S, reason=reason,
                    consecutive_visual_estimates=self.fusion.good if self._fusing() else self.gate.good,
                    required_visual_estimates=3,
                    fusion_visual_samples=len(self.fusion.warmup) if self._fusing() else None,
                    imu_samples=len(self.imu.history) if self.imu is not None else 0)

    def _check_initialization(self, now_s):
        if self.gate.state == 'lost' or getattr(self, 'first_tracking_at', None) is not None:
            return
        if self.gate.last_pose is not None or (self.gate.state == 'tracking' and not self._fusing()):
            return  # a tracking segment has separate bounded visual recovery rules
        if not (getattr(self.gate, "last_input_received", 0) or self.gate.last_input):
            return  # the watchdog's separate input timeout identifies missing images
        elapsed = now_s-getattr(self, 'visual_initialization_started', self.started)
        if self._fusing() and self.imu.state == 'initializing':
            now_ns = time.time_ns()
            probe = getattr(self.observations, 'startup_gate', None)
            raw_tracking = (probe is not None and probe.state == 'tracking' and
                            0 <= now_ns-probe.last_stamp <= MAX_VISUAL_RESULT_AGE_NS)
            if raw_tracking or (elapsed >= IMU_STARTUP_GRACE_S and self.has_fresh_inputs(now_ns)):
                self.fusion.fault('camera IMU unavailable during startup; using visual tracking')
                self._check_fusion(now_ns)
                return
        if self._fusing() and self.fusion.filter is None:
            probe = getattr(self.observations, 'startup_gate', None)
            now_ns = time.time_ns()
            if (probe is not None and probe.state == 'tracking' and
                    0 <= now_ns-probe.last_stamp <= MAX_VISUAL_RESULT_AGE_NS and
                    (elapsed >= 5. or probe.last_stamp == self.fusion.visual_fallback_stamp)):
                self.fusion.fault('ESKF awaits low-motion initialization; measured visual tracking available')
                self._check_fusion(now_ns)
                return
        if elapsed < VISUAL_INITIALIZATION_S:
            return
        if self._fusing():
            # Constructing an ESKF is not successful initialization. Repeated
            # short coasts may otherwise keep it below its first tracking pose
            # forever while each new visual sample refreshes the outage bound.
            self.fusion.fault(f'fusion initialization timed out after {VISUAL_INITIALIZATION_S:g} s '
                              'without an admitted tracking pose; visual fallback required')
            self._check_fusion(time.time_ns())
        elif self.imu is None or self.fusion is not None or self.imu.state != 'initializing':
            # An absent attitude source keeps the distinct 10 s IMU timeout.
            # A healthy attitude source does not extend visual warmup forever.
            self.initialization_timed_out = True
            # Only a fresh result rejected after the last valid one is visual evidence.
            kind = 'visual' if self.gate.last_result_stamp > self.gate.last_stamp else 'output'
            self.gate.fault(f'visual initialization timed out after {VISUAL_INITIALIZATION_S:g} s '
                            'without three valid estimates; restart required', kind)

    def recovery_target(self, now_s, now_ns):
        """Recommend a new segment; never enable an auxiliary filter in place."""
        with self.lock:
            mode = self._mode_info()
            source = getattr(self, 'restart_calibration', self.calibration)
            if (mode['degraded'] and self.gate.state == 'lost' and
                    self.gate.loss_kind in ('visual', 'relocalization')):
                # Healthy IMU packets cannot fix a failed visual frontend or map rejoin.
                calibration = dict(source) if self.rotation_hints.enabled else visual_calibration(source)
                if self.rotation_hints.enabled and calibration.get('short_term_compensation'):
                    calibration['_start_with_rotation_only'] = True
                return dict(action='restart', calibration=calibration, reason=self.gate.reason)
            health = self._auxiliary_info(now_ns, now_s)
            in_segment_warm_relock = (
                self.gate.state != 'lost' and
                getattr(self, 'fallback', None) is not None and
                bool(self.fallback.get('recoverable')) and
                self.imu is not None and self.imu.state == 'active'
            )
            if (mode['degraded'] and health.get('status') == 'ready' and
                    not in_segment_warm_relock and
                    now_s-self.mode_changed_at >= ASSISTANCE_RETRY_S):
                calibration = dict(source)
                for key in ('imu_topic', 'imu_assisted', 'short_term_compensation',
                            'depth_geometry', 'inertial_association'):
                    if key in self.requested_calibration:
                        calibration[key] = self.requested_calibration[key]
                return dict(action='restore_assistance', calibration=calibration,
                            reason='auxiliary source passed numeric format checks')
            attitude = None
            fusion_lost = self.gate.state == 'lost' and self.gate.loss_kind == 'fusion'
            if fusion_lost or (self.fallback is not None and not self.rotation_hints.enabled):
                attitude = self.imu
            elif (self.imu is None and health.get('attitude_ready') and
                  now_s-self.mode_changed_at >= ASSISTANCE_RETRY_S):
                attitude = self.auxiliary_probe.validator
            if attitude is not None and attitude.covers(self.gate.last_input, now_ns):
                # Native gravity initialization owns a different world basis.
                # Switch through the supervisor so it publishes a fresh segment.
                return dict(action='degrade_assistance' if fusion_lost else 'restore_assistance', calibration=dict(source,
                    imu_topic=self.requested_calibration['imu_topic'], imu_assisted=True,
                    short_term_compensation=False, depth_geometry=False, inertial_association=False),
                    reason='ESKF unavailable; rotation available for native attitude assistance')
            auxiliary_loss = (self.imu is not None and
                              (self.gate.loss_kind in ('imu', 'fusion') or self.imu_coverage_timed_out))
            if self.gate.state == 'lost' and (auxiliary_loss or getattr(self, 'fallback', None) is not None):
                if self.rotation_hints.enabled:
                    # Optional hints never block images. Preserve their input in
                    # the new segment even if the next ESKF has no lever arm.
                    return dict(action='restart', calibration=source, reason=self.gate.reason)
                return dict(action='degrade_assistance', calibration=visual_calibration(source),
                            reason=self.gate.reason or mode['reason'])
            return None

    def _mount(self, msg):
        if self.stop_event.is_set():
            return
        try:
            packet = json.loads(msg.data)
            now = time.time_ns()
        except (ValueError, TypeError, AttributeError) as error:
            with self.lock:
                if not self.stop_event.is_set():
                    # Body-reference evidence is optional: camera VO remains valid.
                    self.mounts.fault(error)
            return
        with self.lock:
            if self.stop_event.is_set():
                return
            try:
                self.mounts.observe(packet, now)
            except (ValueError, TypeError, AttributeError) as error:
                # Body-reference evidence is optional: camera VO remains valid.
                self.mounts.fault(error)

    def _enqueue_imu(self, msg):
        if self.stop_event.is_set():
            return
        with self.imu_queue_lock:
            if len(self.imu_pending) >= 100:
                self.imu_overflow = True
                self.imu_pending.popleft()
            self.imu_pending.append((msg, time.time_ns()))

    def _controller_imu(self, msg):
        if self.stop_event.is_set():
            return
        try:
            packet = json.loads(msg.data)
            now = time.time_ns()
        except (ValueError, TypeError, AttributeError):
            return
        with self.lock:
            if self.stop_event.is_set():
                return
            self.rotation_hints.observe_controller(packet, now)

    def _drain_imu(self):
        # Caller owns the estimator lock; ingress only touches its own queue.
        if not hasattr(self, 'imu_pending'):
            return
        with self.imu_queue_lock:
            if not self.imu_pending:
                return
            pending = list(self.imu_pending)
            self.imu_pending.clear()
            self.imu_overflow = False
        for msg, received_ns in pending:
            if self.stop_event.is_set():
                return
            self._imu(msg, received_ns)

    def _imu(self, msg, received_ns=None):
        with self.lock:
            if self.stop_event.is_set():
                return
            try:
                now = time.time_ns() if received_ns is None else received_ns
                packet = json.loads(msg.data)
                if isinstance(packet, dict) and packet.get('schema') == 'motus.odom/1':
                    return  # Untyped canvas inputs are routed by their actual payload.
                if (isinstance(packet, dict) and packet.get('schema') == 'motus.imu/1' and
                        'quaternion' in packet):
                    self.rotation_hints.observe_controller(packet, now, aligned=True)
                    if 'angular_velocity' not in packet and 'linear_acceleration' not in packet:
                        return  # An orientation-only packet is an optional hint, not a fusion input.
                if self._probing_auxiliary():
                    self.auxiliary_probe.observe(packet, now, time.monotonic())
                if self.gate.state == 'lost' or self.imu is None:
                    return
                if getattr(self, 'fusion', None) is not None:
                    if self.fusion.state != 'lost':
                        try:
                            self.fusion.observe_imu(packet, now)
                        except ValueError:
                            # Each stage records its own fault. Missing translation
                            # stops ESKF but leaves a valid rotation available.
                            return
                    else:
                        self.imu.observe(packet, now)
                        warm = getattr(self, '_warm_fusion', None)
                        if warm is not None and warm.state != 'lost':
                            try:
                                warm.observe_imu(packet, now)
                            except ValueError as error:
                                self._warm_fusion = None
                                self._warm_reinit_at = time.monotonic()
                                if ('translation' in str(error).lower() and
                                        getattr(self, 'fallback', None) is not None):
                                    self.fallback['recoverable'] = False
                    return
                sample = self.imu.observe(packet, now)
                if sample is None:
                    return
                from sensor_msgs.msg import Imu
                out = Imu()
                out.header.frame_id = self.calibration['frame_id']
                out.header.stamp.sec, out.header.stamp.nanosec = divmod(sample['stamp_ns'], 10**9)
                (out.orientation.x, out.orientation.y, out.orientation.z, out.orientation.w) = sample['quaternion']
                out.orientation_covariance = [0.] * 9  # estimated orientation; covariance unknown
                (out.angular_velocity.x, out.angular_velocity.y, out.angular_velocity.z) = sample['angular_velocity']
                (out.linear_acceleration.x, out.linear_acceleration.y, out.linear_acceleration.z) = sample['linear_acceleration']
                self.imu_pub.publish(out)
            except (ValueError, TypeError, AttributeError, RuntimeError) as error:
                if self._probing_auxiliary():
                    self.auxiliary_probe.reset(error)
                if self.gate.state == 'lost' or self.imu is None:
                    return
                self.imu.fault(error)
                if getattr(self, 'fusion', None) is not None:
                    self.fusion.fault(error)
                else:
                    self.gate.fault('IMU assistance: ' + str(error), 'imu')

    def _imu_frame_ready(self, stamp, now):
        if self.gate.status(now) == 'lost':
            return False
        if self.imu is None or getattr(self, 'fusion', None) is not None:
            return True  # only the attitude-prior native estimator waits for IMU coverage
        covered = self.imu.covers(stamp, now)
        if self.imu.state == 'lost':
            self.gate.fault('IMU assistance: ' + str(self.imu.reason), 'imu')
        return covered

    def _wait_for_imu(self, stamp, *, deadline=None):
        # Images and IMU travel independently. Allow bounded arrival skew,
        # releasing the estimator lock while waiting for actual IMU coverage.
        if deadline is None:
            deadline = time.monotonic() + .15
        while not self.stop_event.is_set():
            with self.lock:
                self._drain_imu()
                if self.fusion is not None or self._imu_frame_ready(stamp, time.time_ns()):
                    self.imu_coverage_timed_out = False
                    return True
                if self.gate.state == 'lost':
                    return False
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                with self.lock:
                    self.imu_coverage_timed_out = True
                return False
            self.stop_event.wait(min(.005, remaining))
        return False

    def _work(self):
        from sensor_msgs.msg import CompressedImage, CameraInfo
        from rtabmap_msgs.msg import RGBDImage
        import cv2
        cam_params = None
        while not self.stop_event.is_set():
            if not self.rgbd.get_subscription_count():
                # The private, volatile reader may still be discovering this
                # session. Keep the latest pair pending until it can receive.
                self.stop_event.wait(.02)
                continue
            if self._fusing():
                with self.lock:
                    now_ns = time.time_ns()
                    native_full = (not self.observations.has_capacity() or
                                   self.observations.native_in_flight(now_ns) >= self.observations.MAX_NATIVE_IN_FLIGHT)
                if native_full:
                    # Leave the unsent pair in the latest-frame queue so native
                    # topic_queue_size=1 never overflows and drops frames.
                    self.stop_event.wait(.01)
                    continue
            try:
                pair = self.pending.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                (_, src_color), (_, src_depth) = pair
                # Native names identify the configured numeric optical frame.
                # Producer labels remain on the originals retained by the pair.
                # Avoid deep-copying compressed byte payloads twice per frame.
                color = copy(src_color)
                color.header = deepcopy(src_color.header)
                depth = copy(src_depth)
                depth.header = deepcopy(src_depth.header)
                color.header.frame_id = depth.header.frame_id = self.calibration['frame_id']
                if isinstance(pair, RgbdPair):
                    # Only native transport copies gain observation stamps. Source
                    # headers and both original contexts remain in the association.
                    for message, ctx in ((color, pair.color_time), (depth, pair.depth_time)):
                        message.header.stamp.sec, message.header.stamp.nanosec = divmod(ctx.observation_stamp_ns, 10**9)
                capture_stamp = native_capture_stamp(color, depth)
                capture_clock = None
                if isinstance(pair, RgbdPair):
                    if (pair.color_time.time_basis == pair.depth_time.time_basis == 'source_capture' and
                            pair.color_time.normalized_clock_id == pair.depth_time.normalized_clock_id):
                        capture_clock = pair.color_time.normalized_clock_id
                    selected = pair.color_time if capture_stamp == pair.color_time.observation_stamp_ns else pair.depth_time
                    other=pair.depth_time if selected is pair.color_time else pair.color_time
                    selected=replace(selected,observation_id=uuid.uuid4().hex,
                        parent_observation_ids=(pair.color_context.observation_id,pair.depth_context.observation_id),
                        transformations=selected.transformations+('rgbd_association',),
                        **{k:getattr(selected,k) if getattr(selected,k) is not None else getattr(other,k)
                           for k in ('source_id','source_epoch','geometry_version','mapping_version')})
                # Prepare images while IMU arrives, retaining the original wait budget.
                imu_deadline = time.monotonic() + .15
                decode_started=time.monotonic_ns()
                depth_width,depth_height=self.calibration.get('depth_size',(640,480))
                color_width,color_height=self.calibration.get('color_size',(640,480))
                floating = self.calibration.get('depth_format') == 'image/depth-f32-zlib'
                image = depth_image = image_quality = png_bytes = None
                decode_worker = getattr(self, '_decode_worker', None)
                if decode_worker is not None:
                    need_depth = bool(self._fusing() and self.calibration.get('depth_geometry', False))
                    try:
                        image_quality, png_bytes, rect_jpg, depth_image = decode_worker.process_frame(
                            bytes(color.data), bytes(depth.data), need_depth=need_depth)
                        if rect_jpg is not None:
                            color.data = array('B', rect_jpg)
                    except (BrokenPipeError, OSError):
                        decode_worker.close()
                        self._decode_worker = None
                        png_bytes = None
                if png_bytes is None:
                    image = cv2.imdecode(np.frombuffer(color.data, np.uint8), cv2.IMREAD_COLOR)
                    registry = getattr(self, 'input_registry', None)
                    if registry is not None and isinstance(pair, RgbdPair):
                        raw_depth = registry.decode_raw_depth(pair.depth_context, depth.data, depth_width, depth_height,
                                                              floating=floating)
                    else:
                        raw_depth = decode_depth_zlib(bytes(depth.data), depth_width, depth_height, floating=floating)
                    if image is None or image.shape != (color_height, color_width, 3):
                        raise ValueError('RGB-D payload does not match declared image dimensions')
                    geometry = self.calibration.get('image_geometry')
                    if geometry is None:
                        if (color_width, color_height) != (depth_width, depth_height):
                            raise ValueError('RGB-D camera geometry is required for different image sizes')
                        depth_image = raw_depth
                    else:
                        rectified = geometry.rectify_color(image)
                        if rectified is not image:
                            encoded, buffer = cv2.imencode('.jpg', rectified, [cv2.IMWRITE_JPEG_QUALITY, 95])
                            if not encoded:
                                raise ValueError('rectified RGB encoding failed')
                            color.data = array('B', buffer.tobytes())
                        image = rectified
                        depth_image = (raw_depth if geometry._aligned and geometry.scale == .001 and not floating
                                       else geometry.align_depth(raw_depth))
                    image_quality = observation_quality(image, depth_image)
                    png_pixels = depth_image
                    # Uncompressed lossless PNG (level 0) is ~2x faster to encode
                    # in Python and decode in RTAB-Map than level-1 RLE while
                    # staying well within the 1 MB loopback UDP buffer (~615 KB).
                    png_parameters = [cv2.IMWRITE_PNG_COMPRESSION, 0]
                    if depth_image.dtype != np.uint16:
                        # RTAB-Map encodes float depth as four PNG byte channels.
                        png_pixels = np.ascontiguousarray(depth_image, dtype='<f4').view(np.uint8).reshape(
                            color_height, color_width, 4)
                    ok, png = cv2.imencode('.png', png_pixels, png_parameters)
                    if not ok:
                        raise ValueError('RGB-D lossless depth encoding failed')
                    png_bytes = png.tobytes()
                out = RGBDImage()
                out.header = deepcopy(depth.header)
                # RTAB-Map supports lossless PNG depth in RGBDImage. Keep the
                # native inter-process message bounded instead of fragmenting
                # 1.5 MB of raw RGB/depth over best-effort DDS on every frame.
                out.rgb_compressed = color
                out.depth_compressed = CompressedImage()
                out.depth_compressed.header = deepcopy(depth.header)
                out.depth_compressed.format = 'png'
                out.depth_compressed.data = array('B', png_bytes)
                if cam_params is None:
                    cam_k = self.calibration['K'].ravel().tolist()
                    cam_params = (
                        cam_k,
                        [0.] * 5,
                        [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                        [cam_k[0], 0., cam_k[2], 0., 0., cam_k[4], cam_k[5], 0., 0., 0., 1., 0.],
                    )
                cam_k, cam_d, cam_r, cam_p = cam_params
                for field in ('rgb_camera_info', 'depth_camera_info'):
                    info = CameraInfo()
                    info.header = deepcopy(out.header)
                    info.width, info.height = color_width, color_height
                    info.k, info.d, info.distortion_model = cam_k, cam_d, 'plumb_bob'
                    info.r = cam_r
                    info.p = cam_p
                    setattr(out, field, info)
                decode_ns = max(0, time.monotonic_ns() - decode_started)
                if hasattr(self, 'stage_times'):
                    with self.lock:
                        self.stage_times['decode'].append(decode_ns)
                wait_started=time.monotonic_ns()
                covered=self._wait_for_imu(capture_stamp, deadline=imu_deadline)
                wait_ns = max(0, time.monotonic_ns() - wait_started)
                if hasattr(self, 'stage_times'):
                    with self.lock:
                        self.stage_times['imu_wait'].append(wait_ns)
                if not covered:
                    with self.lock:
                        self.counts['dropped_pairs'] += 1
                    continue
                probe_deadline = None
                should_publish = False
                with self.lock:
                    self._drain_imu()
                    ready = (self.gate.state != 'lost' if self.fusion is not None else
                             self._imu_frame_ready(capture_stamp, time.time_ns()))
                    if ready and not self.stop_event.is_set():
                        if self._fusing():
                            for sample in self.observations.add_frame(capture_stamp, image, depth_image, time.time_ns(),
                                                                      image_quality=image_quality):
                                self._publish(sample)
                                self.counts['estimates'] += 1
                            self._check_fusion(time.time_ns())
                            if self._fusing() and capture_stamp not in self.observations.frames:
                                self.counts['dropped_pairs'] += 1
                                continue
                        if self.gate.state == 'lost':
                            continue
                        if isinstance(pair, RgbdPair):
                            if self.gate.last_result_stamp == 0:
                                self.gate.clock = selected.normalized_clock_id
                                self.calibration['clock_id'] = selected.normalized_clock_id
                            self.contexts_by_stamp[capture_stamp] = (selected, pair)
                            while len(self.contexts_by_stamp) > 32:
                                self.contexts_by_stamp.popitem(last=False)
                        if not hasattr(self, 'quality_by_stamp'):
                            self.quality_by_stamp = OrderedDict()
                        self.quality_by_stamp[capture_stamp] = QualityReport(**{
                            k: image_quality[k] for k in ('contrast', 'sharpness', 'depth_fraction')})
                        while len(self.quality_by_stamp) > 32:
                            self.quality_by_stamp.popitem(last=False)
                        if getattr(self, 'rotation_hints', None) is not None:
                            self.rotation_hints.offer(self.imu, capture_stamp, time.time_ns(),
                                                      capture_clock=capture_clock)
                        probe_deadline = (None if self._fusing() else
                                          getattr(self.gate, 'relocalization_deadline_mono', None))
                        if probe_deadline is not None:
                            # A probe may still produce no native result. Use measured
                            # delivery latency before trying the next capture.
                            period = self.gate.result_period_ns or self.gate.input_period_ns
                            if period:
                                reply_ns = max(period, self.gate.processing_p95_ns or 0,
                                               self.gate.native_processing_p95_ns or 0)
                                probe_deadline = min(probe_deadline, time.monotonic_ns() + reply_ns)
                            self.probe_stamp = capture_stamp
                            self.probe_ack.clear()
                        self.counts['pairs'] += 1
                        should_publish = True
                if should_publish and not self.stop_event.is_set():
                    self.rgbd.publish(out)
                if probe_deadline is not None and not self.stop_event.is_set():
                    # Native odometry has one processing slot. Release the
                    # session lock while it registers this actual capture.
                    self.probe_ack.wait(max(0., (probe_deadline - time.monotonic_ns()) / 1e9))
            except Exception as error:
                with self.lock:
                    self.gate.fault(error)

    def _fusing(self):
        return getattr(self, 'fusion', None) is not None and getattr(self, 'fallback', None) is None

    def _check_fusion(self, now):
        stream = getattr(self, 'external_stream', None)
        failure = getattr(getattr(self, 'observations', None), 'external_failure', None)
        if self._fusing() and failure is not None and stream is not None and stream.active:
            # A live external track still needs its native visual producer. End
            # this session through the supervisor, which retains the body fuser.
            self.fusion.fault(*failure)
            self.gate.fault(*failure)
        if (self._fusing() and self.fusion.state == 'initializing' and
                getattr(self.fusion, 'warm_reinits', 0) > 0 and
                self.fusion.visual_fallback_stamp is not None and self.gate.state != 'lost'):
            self.fusion.fault('ESKF re-initializing after transient pause; using visual tracking',
                              'fusion_transient')
        if (getattr(self, 'fusion', None) is not None and getattr(self, 'fallback', None) is None and
                self.fusion.state == 'lost' and self.gate.state != 'lost'):
            if self.fusion.loss_kind in ('frame', 'clock', 'input'):
                self.gate.fault(self.fusion.reason, self.fusion.loss_kind)
            else:
                self._enter_fallback(now)

    def _enter_fallback(self, now):
        """ESKF stopped: continue with the native visual estimate if continuous.

        Optional rotation hints can influence native association, but never
        reset its pose origin or replace visual measurements. Its poses share
        this segment's odom frame; fused corrections can introduce an offset.
        Keep the segment only if the offset at the last published fused capture
        is within the continuity bound. This proves no statistical independence.
        """
        reason = str(self.fusion.reason)
        offset = self.fusion.tracking_offset()
        if self.fusion.last_tracking is not None and offset is None:
            self.gate.fault('ESKF lost after geometry tracking; no capture-matched visual pose '
                            'to prove fallback continuity', 'fusion')
            return
        if offset is not None and (offset[0] > FALLBACK_OFFSET_M or offset[1] > FALLBACK_OFFSET_RAD):
            self.gate.fault(f'ESKF lost ({reason}); visual-only fallback cannot prove coordinate '
                            f'continuity (fused/visual offset {offset[0]:.3f} m, '
                            f'{np.rad2deg(offset[1]):.1f} deg)', 'fusion')
            return
        hints = getattr(self, 'rotation_hints', None)
        mode = ('controller_rotation' if self.calibration.get('controller_rotation') else
                'visual' if hints and hints.enabled else 'visual_only')
        recoverable = (fusion_fallback_recoverable(reason, self.fusion.loss_kind) or
                       getattr(self, '_started_with_rotation_only', False))
        self.fallback = dict(mode=mode, reason=reason, since_ns=now, recoverable=recoverable,
                             fused_visual_offset_m=None if offset is None else round(offset[0], 4),
                             fused_visual_offset_deg=None if offset is None else round(float(np.rad2deg(offset[1])), 2))
        self.mode_changed_at = time.monotonic()
        self._warm_reinit_at = self.mode_changed_at
        self._warm_fusion = (self._new_warm_fusion()
                             if recoverable and self.imu is not None and self.imu.state == 'active'
                             and self.fusion.translations is not None else None)
        self.mode_transition = dict(action='degrade_assistance', previous_segment=self.segment,
                                    from_mode=assistance_mode(self.calibration), to_mode=mode, reason=reason)
        if self.gate.last_pose is None and self.fusion.last_tracking is None:
            # The visual phase gets one bounded initialization window after
            # unsuccessful fusion warmup, never one window per weak frame.
            self.visual_initialization_started = self.mode_changed_at
        self.observations.counts['cancelled_on_fallback'] += len(self.observations.frames)
        gate = self.gate
        # Keep the native timing evidence for subsequent recovery phases.
        if self.fusion.result_period_ns is not None:
            gate.result_period_ns = self.fusion.result_period_ns
        gate.native_processing_p95_ns = self.fusion.native_processing_p95_ns
        gate.good = 0
        gate.last_stamp = max(gate.last_stamp, self.fusion.last_visual)
        probe = getattr(self.observations, 'startup_gate', None)
        if (self.fusion.last_tracking is None and probe is not None and probe.state == 'tracking'
                and 0 <= now-probe.last_stamp <= MAX_VISUAL_RESULT_AGE_NS):
            # No fused pose was published. Keep the evidence already verified
            # in the same native world; the next distinct capture must qualify.
            gate.good, gate.last_result_stamp = 2, probe.last_stamp
            gate.last_result_received = probe.last_result_received
            gate.uncertain_seed = (probe.last_pose, gate._matched_points(probe.anchor_info))
            # Before the first fused pose, outstanding native measurements
            # still use the verified visual world. Keep their exact-stamp join
            # slots, including a pose or diagnostic that has already arrived.
            for stamp, entry in self.observations.frames.items():
                incomplete = 'pose' not in entry or 'info' not in entry
                if incomplete and stamp > probe.last_result_stamp and now <= entry['deadline']:
                    for kind, results in self.results.items():
                        results[stamp] = entry.get(kind)
        self.observations.frames.clear()
        self.observations.startup_gate = None
        if self.fusion.last_tracking is not None:
            # Something was published: resuming is a bounded recovery.
            stamp, fused, _ = self.fusion.last_tracking
            gate.last_pose = (stamp, *pose_values(fused))
            visual_wall = self.fusion.last_visual_wall or now
            gate.last_tracking_received = visual_wall
            gate.last_result_received = max(
                gate.last_result_received,
                visual_wall,
                getattr(self.observations, 'last_result_received', 0) or 0,
            )
            info = self.observations.last_tracking_info
            if info is not None and stamp_ns(info) == stamp:
                gate.anchor_info = info
            self.fusion._start_pause()
            pause = self.fusion.pause_context
            mono_now = time.monotonic_ns()
            if pause is not None and not pause.expired(mono_now):
                # Reuse the measured cadence and any deadline already promised to mapping.
                gate.pause_context = pause
                gate.recover_by = now + max(0, pause.deadline_monotonic_ns - mono_now)
            else:
                gate.pause_context = None
                gate.recover_by = None
            gate.degrade(reason, now)
        gate.reason = mode.replace('_', '-') + ' fallback after ESKF loss: ' + reason
        logging.getLogger(__name__).warning('RGB-D %s: %s', self.segment, gate.reason)

    def _new_warm_fusion(self, previous=None):
        warm_prior = None
        for donor in (previous, getattr(self, 'fusion', None)):
            if donor is not None and getattr(donor, 'filter', None) is not None:
                warm_prior = dict(
                    g=donor.filter.g.copy(),
                    bg=donor.filter.bg.copy(),
                    ba=donor.filter.ba.copy(),
                )
                break
        if warm_prior is None and self.imu is not None and self.imu.state == 'active':
            warm_prior = {}
        warm = ShortTermFusion(
            self.segment, self.calibration['frame_id'], self.calibration['clock_id'],
            self.calibration['K'], self.calibration.get('depth_geometry', False),
            inertial_association=association_enabled(self.calibration),
            warm_prior=warm_prior)
        warm.recovery_policy = self.gate.recovery_policy
        for donor in (previous, getattr(self, 'fusion', None), getattr(self, 'gate', None)):
            if donor is None:
                continue
            for attr in ('input_period_ns', 'processing_p95_ns', 'result_period_ns', 'native_processing_p95_ns'):
                if getattr(warm, attr, None) is None:
                    value = getattr(donor, attr, None)
                    if value is not None:
                        setattr(warm, attr, value)
        if self.imu is not None and self.imu.state == 'active':
            warm.imu = deepcopy(self.imu)
            # Seed recent IMU samples/extrinsics so warm re-lock does not wait
            # through a redundant ImuAttitude gravity warmup or empty buffer.
            best = None
            for donor in (previous, getattr(self, 'fusion', None)):
                if (donor is not None and donor.translations is not None and donor.samples and
                        donor.samples[-1][0] >= self.imu.last_stamp - 200_000_000):
                    if best is None or donor.samples[-1][0] > best.samples[-1][0]:
                        best = donor
            if best is not None:
                warm.translations = best.translations.copy()
                warm.lever = best.lever.copy()
                warm.samples.extend(best.samples)
                warm.imu_coverage.extend(best.imu_coverage)
        return warm

    def _step_warm_fusion(self, stamp, pose_msg, info_msg, now):
        """Warm-reinitialize ESKF in the background during recoverable visual fallback."""
        fallback = getattr(self, 'fallback', None)
        if (fallback is None or not fallback.get('recoverable') or
                self.fusion is None or self.imu is None or self.imu.state != 'active'):
            return
        now_s = time.monotonic()
        warm = getattr(self, '_warm_fusion', None)
        if warm is not None and warm.state == 'lost':
            if now_s - getattr(self, '_warm_reinit_at', 0.) < ESKF_WARM_REINIT_COOLDOWN_S:
                return
            warm = self._warm_fusion = self._new_warm_fusion(previous=warm)
            self._warm_reinit_at = now_s
        elif warm is None:
            if now_s - getattr(self, '_warm_reinit_at', 0.) < ESKF_WARM_REINIT_COOLDOWN_S:
                return
            warm = self._warm_fusion = self._new_warm_fusion()
            self._warm_reinit_at = now_s
        if not warm.samples or warm.samples[-1][0] < stamp:
            self._warm_last_reject = 'waiting_imu_coverage'
            return
        try:
            p, q = pose_msg.pose.pose.position, pose_msg.pose.pose.orientation
            visual_pose = dict(
                position=[p.x, p.y, p.z], quaternion=[q.x, q.y, q.z, q.w],
                frame_id=pose_msg.header.frame_id, child_frame_id=pose_msg.child_frame_id,
                covariance=list(pose_msg.pose.covariance),
                quality_weight=max(1., 50. / max(1, info_msg.inliers)),
            )
            observation_covariance(visual_pose)
        except (ValueError, TypeError, AttributeError, np.linalg.LinAlgError):
            self._warm_last_reject = 'invalid_visual_covariance'
            return
        quality = dict(visual_usable=True, weight=1., depth_fraction=1.,
                       contrast=1., sharpness=1., reason=None)
        warm.observe_frame(stamp, None, None, visual_pose, now, image_quality=quality)
        if warm.state != 'tracking' or warm.filter is None:
            self._warm_last_reject = warm.reason or warm.state
            return
        offset = warm.tracking_offset()
        if offset is None or offset[0] > FALLBACK_OFFSET_M or offset[1] > FALLBACK_OFFSET_RAD:
            self._warm_last_reject = (
                'offset_missing' if offset is None else
                f'offset_exceeded({offset[0]:.3f}m,{float(np.rad2deg(offset[1])):.1f}deg)')
            self._warm_fusion = None
            self._warm_reinit_at = now_s
            return
        previous_mode = fallback['mode']
        warm.imu = self.imu
        warm.last_visual_wall = now
        self.fusion = warm
        self._warm_fusion = None
        self._warm_last_reject = None
        if getattr(self, 'geometry_worker', None) is not None:
            self.fusion.geometry_runner = self.geometry_worker
        old_obs = self.observations
        new_obs = CaptureObservations(self.fusion)
        if old_obs is not None:
            new_obs.visual_sink = old_obs.visual_sink
            new_obs.counts.update(old_obs.counts)
            new_obs.native_delays.extend(old_obs.native_delays)
            new_obs.native_intervals.extend(old_obs.native_intervals)
            new_obs.last_added = max(old_obs.last_added, stamp)
        else:
            new_obs.last_added = stamp
        # Pre-register any captures already sent to RTAB-Map during fallback so
        # their returning results are joined into ESKF instead of dropped as unqueued.
        wait = new_obs._wait_budget()
        for pending_stamp in sorted(getattr(self, 'contexts_by_stamp', ())):
            if pending_stamp > new_obs.last_added and 0 <= now - pending_stamp < MAX_FRAME_AGE_NS:
                q_report = getattr(self, 'quality_by_stamp', {}).get(pending_stamp)
                iq = (dict(visual_usable=True, weight=1.,
                           contrast=q_report.contrast, sharpness=q_report.sharpness,
                           depth_fraction=q_report.depth_fraction, reason='usable')
                      if q_report is not None else quality)
                new_obs.frames[pending_stamp] = dict(
                    color=None, depth=None, image_quality=iq, added=now,
                    deadline=min(now + wait, pending_stamp + MAX_VISUAL_RESULT_AGE_NS))
                new_obs.last_added = pending_stamp
                new_obs.counts['queued'] += 1
        new_obs.last_tracking_info = info_msg
        new_obs.last_result_received = now
        self.observations = new_obs
        self.gate.reset_for_fusion()
        for pending_results in self.results.values():
            pending_results.clear()
        self.probe_stamp = None
        if hasattr(self, 'probe_ack'):
            self.probe_ack.set()
        self.fallback = None
        self._warm_relocks = getattr(self, '_warm_relocks', 0) + 1
        self.mode_changed_at = now_s
        self.mode_transition = dict(
            action='restore_assistance', previous_segment=self.segment,
            from_mode=previous_mode, to_mode=assistance_mode(self.calibration),
            reason='ESKF warm re-locked after visual/IMU stabilization')
        logging.getLogger(__name__).info(
            'RGB-D %s: ESKF warm re-locked in-segment from %s', self.segment, previous_mode)

    def _label_fallback(self, sample):
        vendor = sample['vendor']
        fallback = self.fallback['mode']
        vendor['fallback'] = fallback
        vendor['fusion'] = {'enabled': True, 'status': 'lost', 'reason': self.fallback['reason'],
                            'fallback': fallback, 'mapping_allowed': sample['pose'] is not None}
        if vendor['motus_slam']['status'] == 'tracking':
            vendor['reason'] = fallback.replace('_', '-') + ' fallback: ESKF ' + self.fallback['reason'][:80]
        return sample

    def _observe_external_visual(self, stamp, segment, pose):
        if self.publish_output and getattr(self, 'external_stream', None) is not None:
            self.external_stream.visual(stamp, segment, pose)

    def _publish(self, sample):
        if not self.publish_output:
            return  # a replacement cannot advertise tracking before old cleanup succeeds
        from std_msgs.msg import String
        self._drain_imu()
        now = time.time_ns()
        if self.imu and getattr(self, 'fusion', None) is None and self.imu.status(now) == 'lost':
            self.gate.fault('IMU assistance: ' + str(self.imu.reason), 'imu')
        self._check_fusion(now)
        stamp = sample['vendor']['motus_slam']['stamp_ns']
        if self.gate.state == 'lost' or (self._fusing() and self.fusion.state == 'lost'):
            reason = self.fusion.reason if self._fusing() else self.gate.reason
            sample = make_sample('lost', stamp, self.segment, self.calibration['clock_id'], reason=reason)
        elif getattr(self, 'fallback', None) is not None:
            if sample['vendor'].get('source') == 'rgbd_eskf':  # never forward fused state after fallback
                sample = make_sample(self.gate.state, stamp, self.segment, self.calibration['clock_id'],
                                     reason=self.gate.reason)
            sample = self._label_fallback(sample)
        if (sample['vendor']['motus_slam']['status'] == 'recovering' and not self._fusing() and
                self.gate.state == 'recovering' and self.gate.last_pose is not None and
                self.gate.relocalization_points is None):
            # Declared, bounded in-segment pause the SLAM consumer can honour.
            sample['vendor']['pause'] = dict(source='visual_gate', status='recovering', mapping_allowed=False)
        association = getattr(self, 'contexts_by_stamp', {}).get(stamp)
        context = association[0] if association else None
        if getattr(self, 'mounts', None) is not None:
            sample = self.mounts.attach(sample, time.time_ns())
        if context is not None:
            self.published_context = context
            pair = association[1]
            slam = sample['vendor']['motus_slam']
            slam.update(profile='motus_slam/2', observation=context.to_dict(), clock_id=context.normalized_clock_id)
            if slam['status'] == 'tracking':
                slam['stamp_source'] = 'measurement' if context.time_basis == 'source_capture' else context.time_basis
            sample['vendor']['association'] = dict(id=pair.association_id, method=pair.method, skew_ns=pair.skew_ns,
                inputs=[pair.color_context.to_dict(), pair.depth_context.to_dict()])
        quality = getattr(self, 'quality_by_stamp', {}).get(stamp, QualityReport())
        sample['vendor']['observation_quality'] = quality.to_dict()
        if context is not None and context.observation_id not in self.processing_observations:
            self.processing_observations.append(context.observation_id)
            self.processing_ages.append(max(0, time.monotonic_ns()-context.ingress_monotonic_ns))
            self.gate.processing_p95_ns = int(np.percentile(self.processing_ages, 95))
            if len(self.gate.result_intervals) >= 5:
                self.gate.native_processing_p95_ns = None
            if self.fusion is not None:
                self.fusion.input_period_ns = self.gate.input_period_ns
                self.fusion.processing_p95_ns = self.gate.processing_p95_ns
            if getattr(self, 'observations', None) is not None:
                self.observations._sync_external_gate()
        pause_owner = self.fusion if self._fusing() else self.gate
        pause = getattr(pause_owner, 'pause_context', None)
        if pause is not None and sample['vendor']['motus_slam']['status'] in ('coasting','recovering'):
            anchor = (self.fusion.last_tracking[0] if self._fusing() and self.fusion.last_tracking else
                      self.gate.last_pose[0] if self.gate.last_pose else None)
            if anchor is not None:
                sample['vendor']['pause_context'] = pause.to_dict(anchor_stamp_ns=anchor, ingress_clock_id=self.time_policy.clock_id)
        if sample['vendor']['motus_slam']['status'] == 'tracking' and hasattr(self, 'motion_gate'):
            decision = self.motion_gate.evaluate(self.previous_motion, sample, context, quality)
            sample['vendor']['motion_decision'] = dict(action=decision.action, reason=decision.reason)
            if decision.action != 'accept':
                if decision.action=='new_segment':
                    self.gate.fault(decision.reason,'visual')
                    if self.fusion is not None:self.fusion.fault(decision.reason)
                else:self.gate.degrade(decision.reason, now, stamp=stamp)
                sample['pose'] = None
                sample['vendor']['reason']=decision.reason
                sample['vendor']['motus_slam'].update(status=self.gate.state, stamp_source='unknown')
                sample['vendor']['pause'] = dict(status='recovering',mapping_allowed=False)
            else:self.previous_motion = deepcopy(sample)
        sample['vendor']['imu_assistance'] = self.imu.info(time.time_ns()) if self.imu else {'enabled': False}
        sample['vendor']['inertial_association'] = (self.rotation_hints.info(stamp, native=self._native_hint_statistics(now))
            if getattr(self, 'rotation_hints', None) is not None else {'enabled': False})
        if sample['pose'] is not None and sample['vendor']['motus_slam']['status'] == 'tracking':
            if getattr(self, 'first_tracking_at', None) is None:
                self.first_tracking_at = time.monotonic()
        sample['vendor']['mode'] = self._mode_info()
        sample['vendor']['initialization'] = self._initialization_info(time.monotonic())
        sample['vendor']['auxiliary_recovery'] = self._auxiliary_info(now, time.monotonic())
        stamp = (sample['vendor'].get('motus_slam') or {}).get('stamp_ns')
        native = self.registration_by_stamp.pop(stamp, None)
        report = registration_report(
            sample, self.calibration.get('visual_frontend', 'f2m_feature'), native,
            depth_enabled=bool(self.fusion and self.fusion.geometry))
        sample['vendor']['registration'] = report
        self.last_registration = deepcopy(report)
        stream = getattr(self, 'external_stream', None)
        if stream is not None:
            stream.visual_state = sample['vendor']['motus_slam']['status']
            if sample['pose'] is not None and sample['vendor']['source'] == 'rtabmap_rgbd_odometry':
                self._observe_external_visual(stamp, self.segment, sample['pose'])
            if stream.active:
                return
        output = String(data=json.dumps(sample, allow_nan=False))
        if context is not None and getattr(self, 'input_registry', None) is not None:
            self.input_registry.register_derived(self.topic, output, context, 'rgbd_odometry')
        self.publisher.publish(output)
        self._publish_status(sample, now)

    def _publish_status(self, sample, now):
        """Bumi-shaped display summary; never promote a fusion prediction to pose."""
        from std_msgs.msg import String
        vendor = sample['vendor']
        slam = vendor['motus_slam']
        state = (slam['status'], vendor['reason'])
        tick = time.monotonic_ns()
        if (self.last_summary_ns is not None and tick-self.last_summary_ns < 200_000_000
                and state == self.last_summary_state):
            return
        position = sample['pose']['position'] if sample['pose'] is not None else None
        if position is not None and self.summary_origin is None:
            self.summary_origin = list(position)
        summary = dict(status=slam['status'], turn_angle_deg=None,
                       displacement_m=round(math.dist(position, self.summary_origin), 3)
                       if position is not None else None,
                       position_m=[round(v, 3) for v in position] if position is not None else None,
                       pose_reference=vendor['pose_reference'],
                       age_ms=round((now-slam['stamp_ns'])/1e6, 1)
                       if slam['stamp_source'] == 'measurement' else None,
                       reason=vendor['reason'],
                       mode=deepcopy(vendor.get('mode', self._mode_info())),
                       initialization=deepcopy(vendor.get('initialization', self._initialization_info(time.monotonic()))),
                       auxiliary_recovery=deepcopy(vendor.get('auxiliary_recovery',
                           self._auxiliary_info(now, time.monotonic()))))
        try:
            self.status_publisher.publish(String(data=json.dumps(summary, allow_nan=False)))
        except Exception as error:
            logging.getLogger(__name__).warning('RGB-D status unavailable: %s', error)
        self.last_summary_ns, self.last_summary_state = tick, state

    def _remember_native(self, msg):
        """Store only capture-time-matched diagnostics, with bounded memory."""
        stamp = stamp_ns(msg)
        if stamp <= 0:
            return
        inliers = getattr(msg, 'inliers', None)
        inliers = inliers if type(inliers) is int and inliers >= 0 else None
        lost = getattr(msg, 'lost', None)
        lost = lost if type(lost) is bool else None
        latency_ms = (time.time_ns() - stamp) / 1e6
        if not 0. <= latency_ms <= 1500.:
            latency_ms = None
        self.registration_by_stamp[stamp] = {
            'inliers': inliers, 'lost': lost, 'latency_ms': latency_ms}
        self.registration_by_stamp.move_to_end(stamp)
        while len(self.registration_by_stamp) > 32:
            self.registration_by_stamp.popitem(last=False)
        self.native_reports += 1
        self.last_native_report_at = time.monotonic()

    def _result(self, kind, msg):
        with self.lock:
            if self.stop_event.is_set():
                return
            self._drain_imu()
            now = time.time_ns()
            if kind == 'pose' and _native_frame_changed(msg, self.gate.segment, self.gate.frame):
                # A live fusion capture owns its frame decision in capture
                # order. Outside that queue the session boundary is immediate.
                entry = (self.observations.frames.get(stamp_ns(msg)) if self._fusing() and
                         self.fusion.state != 'lost' else None)
                if entry is None or now > entry['deadline']:
                    self.gate.fault(_NATIVE_FRAME_FAULT, 'frame')
                    if getattr(self, 'fusion', None) is not None:
                        self.fusion.fault(_NATIVE_FRAME_FAULT, 'frame')
                    return
            if kind == 'info' and hasattr(self, 'registration_by_stamp'):
                self._remember_native(msg)
                if stamp_ns(msg) == getattr(self, 'probe_stamp', None):
                    self.probe_ack.set()
            if self._fusing():
                if self.gate.state != 'lost':
                    for sample in self.observations.result(kind, msg, now):
                        self._publish(sample)
                        self.counts['estimates'] += 1
                    self._check_fusion(time.time_ns())
                return
            stamp = stamp_ns(msg)
            if (getattr(self, 'fallback', None) is not None and stamp <= self.observations.last_added
                    and stamp not in self.results[kind]):
                # Only incomplete native measurements retained at startup can finish here.
                return
            if (kind == 'info' and msg.lost and
                    stamp > max(self.gate.last_stamp, self.gate.last_result_stamp) and
                    -50_000_000 <= now-stamp <= MAX_VISUAL_RESULT_AGE_NS):
                # Pause before the matching pose arrives; the same estimator keeps running.
                self.gate.degrade('visual estimator reported lost tracking', now, stamp=stamp, native_lost=True)
            if self.gate.state == 'lost':
                return
            stamp = stamp_ns(msg)
            self.results[kind][stamp] = msg
            while len(self.results[kind]) > 20:
                self.results[kind].popitem(last=False)
            if all(values.get(stamp) is not None for values in self.results.values()):
                pose, info = (self.results[k].pop(stamp) for k in ('pose', 'info'))
                now = time.time_ns()
                sample = self.gate.accept(pose, info, now) if self._imu_frame_ready(stamp, now) else None
                if sample:
                    self._publish(sample)
                    self.counts['estimates'] += 1
                    if getattr(self, 'fallback', None) is not None and self.fallback.get('recoverable'):
                        self._step_warm_fusion(stamp, pose, info, now)
                elif (self.gate.state == 'recovering' and self.gate.last_pose is not None and
                        stamp > self.gate.last_pose[0]):
                    # Capture-stamped barrier: the map pauses before any later cloud.
                    self._publish(make_sample('recovering', stamp, self.segment,
                                              self.calibration['clock_id'], reason=self.gate.reason))

    def _watchdog(self):
        with self.lock:
            if self.stop_event.is_set():
                return
            self._drain_imu()
            if self.process is not None and self.process.poll() is not None:
                self.gate.fault('RGB-D estimator exited', 'process')
            if not (getattr(self.gate, "last_input_received", 0) or self.gate.last_input) and time.monotonic() - self.started > 10:
                self.gate.fault('waiting for calibrated RGB-D inputs timed out', 'input')
            self._check_initialization(time.monotonic())
            if self._fusing():
                now = time.time_ns()
                self.fusion.poll_geometry(now)
                for sample in self.observations.drain(now):
                    self._publish(sample)
                    self.counts['estimates'] += 1
                if self.gate.state == 'lost':
                    self.fusion.fault(self.gate.reason)
                self.fusion.status(now)
                self._check_fusion(now)
                if self._fusing():
                    # A bounded pending observation has no final verdict yet.
                    # A premature pause would clear SLAM's matching cloud.
                    if self.fusion.state != 'tracking' and self.observations.geometry_capture is None:
                        self._publish(self.fusion.watchdog_output(now))
                    return
            if self.imu is not None and getattr(self, 'fusion', None) is None:
                if self.imu.status(time.time_ns()) == 'lost':
                    self.gate.fault('IMU assistance: ' + str(self.imu.reason), 'imu')
                elif self.imu.state == 'initializing' and time.monotonic() - self.started > 10:
                    self.gate.fault('waiting for usable camera IMU attitude timed out', 'imu')
            if self.gate.status(time.time_ns()) != 'tracking':
                # A pause carries native capture evidence, not the watchdog's
                # receipt time; transport latency must not expire SLAM's segment.
                stamp = self.gate.last_result_stamp or self.gate.last_stamp or time.time_ns()
                self._publish(make_sample(self.gate.state, stamp, self.segment,
                                          self.calibration['clock_id'], reason=self.gate.reason))

    def _native_hint_statistics(self, now):
        """Poll the native log at most once per second; the counters are diagnostics only."""
        if not getattr(self, 'rotation_hints', None) or not self.rotation_hints.enabled or self.log is None:
            return None
        cached = getattr(self, '_hint_statistics', None)
        if cached is not None and now - cached[0] < 1_000_000_000:
            return cached[1]
        value = native_hint_statistics(Path(self.directory.name) / 'estimator.log')
        self._hint_statistics = (now, value)
        return value

    def _time_metadata(self):
        context=getattr(self,'published_context',None)
        if context is None:return {}
        result=dict(observation=context.to_dict())
        if context.time_basis in ('receipt_estimated', 'capture_estimated'):
            from .spatial_contract import input_declaration
            result['input_metadata']=[input_declaration(self.topic,'pose',self.calibration['frame_id'],context)]
        return result

    def _warm_fusion_info(self):
        warm = getattr(self, '_warm_fusion', None)
        if warm is None and getattr(self, 'fallback', None) is None and getattr(self, '_warm_relocks', 0) == 0:
            return None
        return {
            'active': warm is not None,
            'state': warm.state if warm is not None else None,
            'reason': warm.reason if warm is not None else None,
            'warmup_len': len(warm.warmup) if warm is not None else 0,
            'imu_samples': len(warm.samples) if warm is not None else 0,
            'good': warm.good if warm is not None else 0,
            'has_filter': warm.filter is not None if warm is not None else False,
            'has_translations': warm.translations is not None if warm is not None else False,
            'last_reject': getattr(self, '_warm_last_reject', None),
            'relocks': getattr(self, '_warm_relocks', 0),
        }

    def info(self):
        with self.lock:
            self._drain_imu()
            now = time.time_ns()
            if self.fusion:
                self.fusion.status(now)
                self._check_fusion(now)
            self._check_initialization(time.monotonic())
            fusing = self._fusing()
            return {'state': 'running', 'status': self.fusion.state if fusing else self.gate.status(now),
                    'reason': self.fusion.reason if fusing else self.gate.reason, 'segment_id': self.segment,
                    'pose_reference': 'camera_optical', **self.counts,
                    **self._time_metadata(),
                    'last_measurement_ns': self.gate.last_stamp,
                    'visual_rejection': self.gate.rejection,
                    'loss_kind': self.gate.loss_kind,
                    'input_rejections': {'count': self.counts['rejected_inputs'],
                                         'last_reason': self.input_rejection},
                    'fallback': deepcopy(self.fallback),
                    'warm_fusion': self._warm_fusion_info(),
                    'mode': self._mode_info(),
                    'initialization': self._initialization_info(time.monotonic()),
                    'auxiliary_recovery': self._auxiliary_info(now, time.monotonic()),
                    'assistance_unavailable': self.assistance_unavailable,
                    'imu_assistance': self.imu.info(time.time_ns()) if self.imu else {'enabled': False},
                    'inertial_association': (self.rotation_hints.info(native=self._native_hint_statistics(now))
                                             if self.rotation_hints else {'enabled': False}),
                    'fusion': self.fusion.info(time.time_ns(), history=True) if self.fusion else {'enabled': False},
                    'registration': deepcopy(self.last_registration),
                    'native_reports': self.native_reports,
                    'timing': dict(end_to_end=latency_summary(self.processing_ages),
                                   **{k:latency_summary(v) for k,v in self.stage_times.items()}),
                    'input_delivery': [lease.status() for lease in self.input_leases],
                    'pairing': dict(dropped=dict(self.pairs.dropped_by_side),
                                    last_skew_ns=self.pairs.last_skew_ns,
                                    pending=self.pairs.pending_count)
                               if isinstance(self.pairs, RgbdPairer) else None,
                    'native_join': dict(self.observations.counts, pending=len(self.observations.frames))
                                   if self.observations is not None else None,
                    'body_mount': self.mounts.info(time.time_ns()) if self.mounts else {'status': 'undeclared'},
                    'estimator_log': str(Path(self.directory.name) / 'estimator.log')}

    def close(self, *, report_idle=True):
        self.stop_event.set()
        if hasattr(self, 'probe_ack'):
            self.probe_ack.set()
        for lease in getattr(self, "input_leases", ()):
            lease.close()
        if self.spin_worker is not None:
            wake = getattr(self.executor, 'wake', None)
            if callable(wake):
                wake()
            self.spin_worker.join(timeout=5)
            if self.spin_worker.is_alive():
                raise RuntimeError('RGB-D callback worker did not stop')
        if self.worker is not None:
            self.worker.join(timeout=5)
            if self.worker.is_alive():
                if getattr(self, '_decode_worker', None) is not None:
                    self._decode_worker.close()
                    self._decode_worker = None
                    self.worker.join(timeout=2)
                if self.worker.is_alive():
                    raise RuntimeError('RGB-D decoding worker did not stop')
        if getattr(self, '_decode_worker', None) is not None:
            self._decode_worker.close()
            self._decode_worker = None
        if getattr(self, 'geometry_worker', None) is not None and not self.geometry_worker.close(5):
            raise RuntimeError('RGB-D geometry worker did not stop')
        if self.process is not None:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                if self.process.poll() is not None:
                    break
                try:
                    os.killpg(self.process.pid, sig)
                except ProcessLookupError:
                    self.process.wait(timeout=1)
                    break
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    continue
            self.process.wait(timeout=1)
        try:
            if report_idle and self.status_publisher is not None:
                self._publish_status(make_sample('idle', time.time_ns(), self.segment,
                    self.calibration['clock_id'], reason='RGB-D odometry stopped'), time.time_ns())
        finally:
            if self.owns_executor:
                # Remove node and shut down the private multi-threaded executor
                # (joining any in-flight worker callbacks) before destroying handles.
                try:
                    self.executor.remove_node(self.node)
                    wake = getattr(self.executor, 'wake', None)
                    if callable(wake):
                        wake()
                except Exception as error:
                    logging.getLogger(__name__).warning(
                        'failed to remove ROS node %r from executor: %s', self.segment, error)
                try:
                    self.executor.shutdown(timeout_sec=5)
                except Exception as error:
                    logging.getLogger(__name__).warning(
                        'failed to shutdown ROS executor for %r: %s', self.segment, error)
                try:
                    self.node.destroy_node()
                except Exception as error:
                    logging.getLogger(__name__).warning(
                        'failed to destroy ROS node %r: %s', self.segment, error)
            else:
                dispose_node(self.executor, self.node, label=self.segment)
            if self.log is not None:
                self.log.close()
            self.directory.cleanup()
