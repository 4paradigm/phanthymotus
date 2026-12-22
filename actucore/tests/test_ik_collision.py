"""Unit tests for ActuCore IK URDF capsule self-collision checker."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ACTUCORE_DIR = Path(__file__).resolve().parents[1]
if str(ACTUCORE_DIR) not in sys.path:
    sys.path.insert(0, str(ACTUCORE_DIR))

from plugins.ik.collision import SelfCollisionChecker

# Torso + head + 3-link arm (topology distance >= 3 between torso_link/head_link and forearm/wrist):
# - At q=[0, 0, 0]: arm points forward (+X) away from torso -> clear.
# - At q=[-pi/2, 0, 0]: arm swings inward (-Y) directly through torso_link -> colliding.
SIMPLE_COLLISION_URDF = """<?xml version="1.0"?>
<robot name="col_test">
  <link name="base_link"/>
  <link name="torso_link">
    <collision>
      <origin xyz="0 0 0.35"/>
      <geometry><cylinder radius="0.12" length="0.60"/></geometry>
    </collision>
  </link>
  <link name="head_link">
    <collision>
      <origin xyz="0 0 0.10"/>
      <geometry><sphere radius="0.10"/></geometry>
    </collision>
  </link>
  <link name="shoulder_link"/>
  <link name="upper_arm"/>
  <link name="forearm"/>
  <link name="wrist_link"/>
  <link name="ee_link"/>

  <joint name="base_to_torso" type="fixed">
    <parent link="base_link"/><child link="torso_link"/>
    <origin xyz="0 0 0"/>
  </joint>
  <joint name="torso_to_head" type="fixed">
    <parent link="torso_link"/><child link="head_link"/>
    <origin xyz="0 0 0.65"/>
  </joint>
  <joint name="shoulder_yaw" type="revolute">
    <parent link="torso_link"/><child link="shoulder_link"/>
    <origin xyz="0 0.25 0.40"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14"/>
  </joint>
  <joint name="shoulder_pitch" type="revolute">
    <parent link="shoulder_link"/><child link="upper_arm"/>
    <origin xyz="0.05 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14"/>
  </joint>
  <joint name="elbow_yaw" type="revolute">
    <parent link="upper_arm"/><child link="forearm"/>
    <origin xyz="0.22 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14"/>
  </joint>
  <joint name="wrist_yaw" type="revolute">
    <parent link="forearm"/><child link="wrist_link"/>
    <origin xyz="0.22 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14"/>
  </joint>
  <joint name="wrist_fixed" type="fixed">
    <parent link="wrist_link"/><child link="ee_link"/>
    <origin xyz="0.08 0 0"/>
  </joint>
</robot>
"""


def test_known_clear_vs_colliding_arm_configurations():
    checker = SelfCollisionChecker(
        SIMPLE_COLLISION_URDF,
        arm_link_radius_m=0.040,
        body_link_radius_m=0.095,
        safety_margin_m=0.010,
    )
    # Forward reach (+X) is well clear of torso
    res_clear = checker.check({"shoulder_yaw": 0.0, "shoulder_pitch": 0.0, "elbow_yaw": 0.0, "wrist_yaw": 0.0})
    assert res_clear.colliding is False
    assert res_clear.min_clearance_m > 0.05

    # Swinging arm inward (-pi/2) drives forearm/wrist right through the torso cylinder
    res_hit = checker.check({"shoulder_yaw": -math.pi / 2.0, "shoulder_pitch": 0.0, "elbow_yaw": 0.0, "wrist_yaw": 0.0})
    assert res_hit.colliding is True
    assert res_hit.min_clearance_m < 0.0
    assert res_hit.pair is not None
    assert "碰撞" in res_hit.reason or "余量" in res_hit.reason


def test_repulsion_gradient_pushes_arm_away_from_torso():
    checker = SelfCollisionChecker(
        SIMPLE_COLLISION_URDF,
        arm_link_radius_m=0.040,
        body_link_radius_m=0.095,
        safety_margin_m=0.010,
    )
    # Near-collision pose (arm swung inward toward torso)
    jmap = {"shoulder_yaw": -1.10, "shoulder_pitch": 0.0, "elbow_yaw": 0.0, "wrist_yaw": 0.0}
    c_before, grad = checker.repulsion_gradient(
        jmap,
        ["shoulder_yaw", "shoulder_pitch", "elbow_yaw", "wrist_yaw"],
        influence_distance_m=0.10,
    )
    assert grad.shape == (4,)
    assert grad[0] > 0.0
    jmap_after = dict(jmap, shoulder_yaw=jmap["shoulder_yaw"] + 0.05)
    c_after = checker.check(jmap_after).min_clearance_m
    assert c_after > c_before


def test_body_landmarks_returns_head_and_base():
    checker = SelfCollisionChecker(SIMPLE_COLLISION_URDF)
    landmarks = checker.body_landmarks(
        {"shoulder_yaw": 0.0, "shoulder_pitch": 0.0, "elbow_yaw": 0.0, "wrist_yaw": 0.0},
        base_link="base_link",
    )
    assert isinstance(landmarks, dict)
    assert "head" in landmarks


def test_urdf_collision_primitives_replace_fallback_capsules():
    """Links declaring `<collision>` must use their declared primitive radius, not an extra fallback capsule."""
    urdf = """<?xml version="1.0"?>
    <robot name="prim_priority">
      <link name="base_link"/>
      <link name="torso_link">
        <collision>
          <origin xyz="0 0 0"/>
          <geometry><sphere radius="0.05"/></geometry>
        </collision>
      </link>
      <link name="l1"/><link name="l2"/><link name="l3"/>
      <link name="tip_link">
        <collision>
          <origin xyz="0 0 0"/>
          <geometry><sphere radius="0.02"/></geometry>
        </collision>
      </link>
      <joint name="j0" type="fixed"><parent link="base_link"/><child link="torso_link"/><origin xyz="0 0 0"/></joint>
      <joint name="j1" type="revolute"><parent link="torso_link"/><child link="l1"/><origin xyz="0 0.04 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
      <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0.04 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
      <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/><origin xyz="0 0.04 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
      <joint name="j4" type="fixed"><parent link="l3"/><child link="tip_link"/><origin xyz="0 0.08 0"/></joint>
    </robot>
    """
    # torso_link(0,0,0) primitive radius 0.05 vs nearest non-adjacent capsule l3->tip_link(y=0.12..0.20, r=0.01):
    # dist 0.12 - (0.05 + 0.01 + 0.01 margin) = 0.05 m.
    # If fallback body radius (0.50 m!) had been added on torso_link->l1, clearance would be deeply negative.
    checker = SelfCollisionChecker(
        urdf,
        arm_link_radius_m=0.01,
        body_link_radius_m=0.50,
        safety_margin_m=0.01,
    )
    assert "torso_link->l1" not in [c.label for c in checker._capsules]
    res = checker.check({"j1": 0.0, "j2": 0.0, "j3": 0.0})
    assert res.colliding is False
    assert abs(res.min_clearance_m - 0.05) < 1e-4
