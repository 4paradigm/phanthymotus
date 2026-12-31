"""Reference frame registry for spatial_action_sequence.

Supports built-in ``base`` and ``relative`` frames plus live dynamic body frames
(e.g. ``torso`` on humanoids / lift robots) updated from forward kinematics.
"""

from __future__ import annotations

import threading

import numpy as np

from .kinematics import matrix_to_quat_xyzw, quat_xyzw_to_matrix

BUILTIN_FRAMES = frozenset(("base", "relative"))


class FrameRegistry:
    """Thread-safe frame registry rooted at ``base`` with live dynamic body frames."""

    def __init__(self):
        self._lock = threading.Lock()
        self._dynamic_frames: dict[str, np.ndarray] = {}

    def set_dynamic_frames(self, frames: dict[str, np.ndarray]) -> None:
        """Register/replace built-in live body frames (e.g. 'torso' on humanoids/lift robots)."""
        with self._lock:
            self._dynamic_frames = {
                str(k): np.asarray(T, dtype=float).copy()
                for k, T in frames.items()
                if str(k) not in BUILTIN_FRAMES
            }

    def update_dynamic_frame(self, name: str, T_base: np.ndarray) -> None:
        with self._lock:
            if name in self._dynamic_frames:
                self._dynamic_frames[name] = np.asarray(T_base, dtype=float).copy()

    def dynamic_names(self) -> list[str]:
        with self._lock:
            return sorted(self._dynamic_frames.keys())

    def list_names(self) -> list[str]:
        with self._lock:
            return ["base", "relative", *sorted(self._dynamic_frames.keys())]

    def frame_to_base_matrix(self, frame: str) -> np.ndarray:
        fname = str(frame or "base").strip()
        if fname == "base":
            return np.eye(4, dtype=float)
        if fname == "relative":
            raise ValueError("'relative' frame must be resolved against current part pose")
        with self._lock:
            if fname in self._dynamic_frames:
                return self._dynamic_frames[fname].copy()
        raise KeyError(f"unknown frame {fname!r}")

    def transform_pose_to_base(
        self,
        frame: str,
        position: Iterable[float | None] | None,
        quat_xyzw: Iterable[float] | None,
        *,
        current_pos: np.ndarray,
        current_R: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Resolve (position, quat_xyzw) in `frame` into base_link frame.

        Returns ``(target_pos_base[3], pos_mask[3 bool], target_R_base or None)``.
        Supports ``None`` wildcards in ``position`` (e.g. ``[None, None, 1.05]``).
        """
        fname = str(frame or "base").strip()
        pos_mask = np.zeros(3, dtype=bool)
        if position is None:
            pos_raw = np.zeros(3, dtype=float)
        else:
            vals = list(position)
            if len(vals) != 3:
                raise ValueError("position must have length 3 ([x, y, z], elements may be null)")
            pos_raw = np.zeros(3, dtype=float)
            for idx, v in enumerate(vals):
                if v is not None:
                    fv = float(v)
                    if not np.isfinite(fv):
                        raise ValueError("position entries must be finite numbers or null")
                    pos_raw[idx] = fv
                    pos_mask[idx] = True

        R_in = quat_xyzw_to_matrix(quat_xyzw) if quat_xyzw is not None else None

        if fname == "relative":
            # Relative delta in base-aligned coordinates; null entries keep current coordinate
            target_pos = current_pos.copy()
            for idx in range(3):
                if pos_mask[idx]:
                    target_pos[idx] = current_pos[idx] + pos_raw[idx]
            target_R = (R_in @ current_R) if R_in is not None else None
            return target_pos, pos_mask, target_R

        T_fb = self.frame_to_base_matrix(fname)
        R_fb = T_fb[:3, :3]
        p_fb = T_fb[:3, 3]
        if np.all(pos_mask):
            target_pos = p_fb + R_fb @ pos_raw
        elif np.any(pos_mask):
            # Convert current_pos into `frame`, substitute specified axes, transform back to base
            cur_in_f = R_fb.T @ (current_pos - p_fb)
            for idx in range(3):
                if pos_mask[idx]:
                    cur_in_f[idx] = pos_raw[idx]
            target_pos = p_fb + R_fb @ cur_in_f
            # Transfer partial pos_mask axis-for-axis when the frame is axis-aligned with base
            # (e.g. base or upright dynamic 'torso'); only promote to full 3-DoF hold for rotated frames.
            if fname != "base":
                axis_aligned = bool(np.all(np.max(np.abs(R_fb), axis=1) >= 1.0 - 1e-2))
                if axis_aligned:
                    pos_mask = (np.abs(R_fb) @ pos_mask.astype(float)) > 0.5
                else:
                    pos_mask = np.ones(3, dtype=bool)
        else:
            target_pos = current_pos.copy()

        target_R = (R_fb @ R_in) if R_in is not None else None
        return target_pos, pos_mask, target_R

    def transform_vector_to_base(self, frame: str, vec3: Iterable[float]) -> np.ndarray:
        v = np.asarray(list(vec3), dtype=float).reshape(3)
        fname = str(frame or "base").strip()
        if fname in ("base", "relative"):
            return v
        T_fb = self.frame_to_base_matrix(fname)
        return T_fb[:3, :3] @ v
