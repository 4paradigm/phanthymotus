"""Shared, embodiment-agnostic URDF kinematics, collision, QP, and frame library for ActuCore.

Pure NumPy + stdlib (no ROS, no card-specific MCP/HTTP logic). Reusable by
``spatial_action_sequence`` and future motion/manipulation ActuCore cards.
"""

from .collision import Capsule, CollisionChecker, CollisionPairInfo
from .frames import BUILTIN_FRAMES, FrameRegistry
from .kinematics import (
    KinematicTree,
    LinkInertial,
    PartSpec,
    UrdfJoint,
    make_transform,
    matrix_to_quat_xyzw,
    quat_xyzw_to_matrix,
    rotation_error_vec,
    shortest_angular_diff,
)
from .qp_solver import QPSolveResult, TaskTarget, WholeBodyQPSolver

__all__ = [
    "BUILTIN_FRAMES",
    "Capsule",
    "CollisionChecker",
    "CollisionPairInfo",
    "FrameRegistry",
    "KinematicTree",
    "LinkInertial",
    "PartSpec",
    "QPSolveResult",
    "TaskTarget",
    "UrdfJoint",
    "WholeBodyQPSolver",
    "make_transform",
    "matrix_to_quat_xyzw",
    "quat_xyzw_to_matrix",
    "rotation_error_vec",
    "shortest_angular_diff",
]
