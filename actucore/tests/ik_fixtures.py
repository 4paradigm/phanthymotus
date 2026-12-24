"""Shared URDF and motus.control/1 descriptor fixtures for `actucore/tests`."""

from __future__ import annotations

# 7-DoF generic redundant arm (with 1 upstream waist joint for extra_joints tests)
SEVEN_DOF_URDF = """<?xml version="1.0"?>
<robot name="test_arm7">
  <link name="base_link"/>
  <link name="torso_link"/>
  <link name="link1"/>
  <link name="link2"/>
  <link name="link3"/>
  <link name="link4"/>
  <link name="link5"/>
  <link name="link6"/>
  <link name="link7"/>
  <link name="ee_link"/>

  <joint name="waist_yaw" type="revolute">
    <parent link="base_link"/>
    <child link="torso_link"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="torso_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.20" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0 0 0.0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="link2"/>
    <child link="link3"/>
    <origin xyz="0 0 0.30" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="link3"/>
    <child link="link4"/>
    <origin xyz="0 0 0.0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="link4"/>
    <child link="link5"/>
    <origin xyz="0 0 0.28" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.8" upper="2.8"/>
  </joint>
  <joint name="j6" type="revolute">
    <parent link="link5"/>
    <child link="link6"/>
    <origin xyz="0 0 0.0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2"/>
  </joint>
  <joint name="j7" type="revolute">
    <parent link="link6"/>
    <child link="link7"/>
    <origin xyz="0 0 0.12" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14"/>
  </joint>
  <joint name="ee_fixed" type="fixed">
    <parent link="link7"/>
    <child link="ee_link"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/>
  </joint>
</robot>
"""

ARM_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]


def single_arm_descriptor(expected_hz: float = 30.0) -> dict:
    return {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 7,
        "joint_names": list(ARM_JOINTS),
        "units": {"angle": "rad", "time": "s"},
        "limits": {
            "lower": [-2.8, -2.2, -2.8, -2.4, -2.8, -2.2, -3.14],
            "upper": [2.8, 2.2, 2.8, 2.4, 2.8, 2.2, 3.14],
            "max_velocity": [1.5] * 7,
            "max_delta_per_step": [1.5 / expected_hz] * 7,
        },
        "frame": "base_link",
        "rate": {
            "max_hz": 50.0,
            "expected_hz": expected_hz,
            "watchdog_ms": 200,
            "max_obs_age_ms": 300,
        },
        "force_torque": None,
        "urdf_ref": "model",
    }


def dual_arm_with_gripper_descriptor(expected_hz: float = 30.0) -> dict:
    """Simulated G1 / Tron2 style mixed vector (arm_l + gripper_l + arm_r + gripper_r)."""
    names = (
        list(ARM_JOINTS)
        + ["gripper_l"]
        + [f"r_{n}" for n in ARM_JOINTS]
        + ["gripper_r"]
    )
    return {
        "control_interface": "motus.control/1",
        "mode": "joint_position",
        "dof": 16,
        "joint_names": names,
        "units": {"angle": "rad", "normalized": "0-1", "time": "s"},
        "groups": [
            {"name": "arm_l", "offset": 0, "count": 7, "unit": "rad", "resource": "arm_l"},
            {"name": "gripper_l", "offset": 7, "count": 1, "unit": "normalized", "resource": "gripper_l"},
            {"name": "arm_r", "offset": 8, "count": 7, "unit": "rad", "resource": "arm_r"},
            {"name": "gripper_r", "offset": 15, "count": 1, "unit": "normalized", "resource": "gripper_r"},
        ],
        "limits": {
            "lower": [-2.8] * 7 + [0.0] + [-2.8] * 7 + [0.0],
            "upper": [2.8] * 7 + [1.0] + [2.8] * 7 + [1.0],
            "max_velocity": [1.5] * 7 + [2.0] + [1.5] * 7 + [2.0],
            "max_delta_per_step": [1.5 / expected_hz] * 7 + [0.1] + [1.5 / expected_hz] * 7 + [0.1],
        },
        "frame": "base_link",
        "rate": {
            "max_hz": 50.0,
            "expected_hz": expected_hz,
            "watchdog_ms": 200,
            "max_obs_age_ms": 300,
        },
        "force_torque": None,
    }
