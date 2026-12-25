"""Session-scoped reference frame registry for spatial_action_sequence.

Frames registered via ``set_frame`` live strictly in memory for the current
session and are cleared on restart/stop so stale external camera calibrations
never silently drive a robot after physical camera movement (fail-closed).
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Iterable

import numpy as np

from .kinematics import make_transform, matrix_to_quat_xyzw, quat_xyzw_to_matrix

BUILTIN_FRAMES = frozenset(("base", "relative"))


@dataclass(frozen=True)
class FrameEntry:
    name: str
    parent: str
    translation_m: np.ndarray
    quat_xyzw: np.ndarray

    def to_matrix(self) -> np.ndarray:
        return make_transform(quat_xyzw_to_matrix(self.quat_xyzw), self.translation_m)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "parent": self.parent,
            "translation_m": [round(float(v), 5) for v in self.translation_m],
            "rotation_quat_xyzw": [round(float(v), 5) for v in self.quat_xyzw],
        }


class FrameRegistry:
    """Thread-safe session-memory frame tree rooted at ``base``."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frames: dict[str, FrameEntry] = {}
        self._dynamic_frames: dict[str, np.ndarray] = {}

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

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
            return ["base", "relative", *sorted(self._dynamic_frames.keys()), *sorted(self._frames.keys())]

    def custom_names(self) -> list[str]:
        with self._lock:
            return sorted(self._frames.keys())

    def list_custom_dicts(self) -> dict[str, dict]:
        with self._lock:
            return {name: self._frames[name].to_dict() for name in sorted(self._frames.keys())}

    def set_frame(
        self,
        name: str,
        translation_m: Iterable[float],
        rotation_quat_xyzw: Iterable[float] = (0.0, 0.0, 0.0, 1.0),
        parent: str = "base",
    ) -> dict:
        fname = str(name or "").strip()
        if not fname:
            raise ValueError("frame name must be non-empty")
        if fname in BUILTIN_FRAMES:
            raise ValueError(f"cannot overwrite built-in frame {fname!r}")
        parent_name = str(parent or "base").strip()
        if parent_name == "relative":
            raise ValueError("frame parent cannot be 'relative'")
        t = np.asarray(list(translation_m), dtype=float)
        if t.shape != (3,) or not np.all(np.isfinite(t)):
            raise ValueError("translation_m must be 3 finite numbers [x, y, z]")
        q = np.asarray(list(rotation_quat_xyzw), dtype=float)
        if q.shape != (4,) or not np.all(np.isfinite(q)):
            raise ValueError("rotation_quat_xyzw must be 4 finite numbers [qx, qy, qz, qw]")
        qn = float(np.linalg.norm(q))
        if qn < 1e-6:
            raise ValueError("rotation_quat_xyzw must have non-zero norm")
        q = q / qn
        if q[3] < 0.0:
            q = -q

        with self._lock:
            if fname in self._dynamic_frames:
                raise ValueError(f"cannot overwrite built-in dynamic frame {fname!r}")
            if parent_name != "base" and parent_name not in self._frames and parent_name not in self._dynamic_frames:
                raise ValueError(f"unknown parent frame {parent_name!r}")
            # Prevent cycles
            cur = parent_name
            seen = {fname}
            while cur != "base" and cur not in self._dynamic_frames:
                if cur in seen:
                    raise ValueError(f"cyclic frame parent chain involving {fname!r}")
                seen.add(cur)
                cur = self._frames[cur].parent
            entry = FrameEntry(name=fname, parent=parent_name, translation_m=t, quat_xyzw=q)
            self._frames[fname] = entry
            return entry.to_dict()

    def remove_frame(self, name: str) -> dict:
        fname = str(name or "").strip()
        if fname in BUILTIN_FRAMES:
            raise ValueError(f"cannot remove built-in frame {fname!r}")
        with self._lock:
            if fname in self._dynamic_frames:
                raise ValueError(f"cannot remove built-in dynamic frame {fname!r}")
            if fname not in self._frames:
                raise KeyError(f"unknown custom frame {fname!r}")
            dependents = [k for k, v in self._frames.items() if v.parent == fname]
            if dependents:
                raise ValueError(f"cannot remove frame {fname!r}: referenced as parent by {dependents}")
            del self._frames[fname]
            return {"removed_frame": fname, "frames": ["base", "relative", *sorted(self._dynamic_frames.keys()), *sorted(self._frames.keys())]}

    def frame_to_base_matrix(self, frame: str) -> np.ndarray:
        fname = str(frame or "base").strip()
        if fname == "base":
            return np.eye(4, dtype=float)
        if fname == "relative":
            raise ValueError("'relative' frame must be resolved against current part pose")
        with self._lock:
            if fname in self._dynamic_frames:
                return self._dynamic_frames[fname].copy()
            if fname not in self._frames:
                raise KeyError(f"unknown frame {fname!r}")
            chain: list[FrameEntry] = []
            cur = fname
            base_T = np.eye(4, dtype=float)
            while cur != "base":
                if cur in self._dynamic_frames:
                    base_T = self._dynamic_frames[cur].copy()
                    break
                entry = self._frames[cur]
                chain.append(entry)
                cur = entry.parent
        T = base_T
        for entry in reversed(chain):
            T = T @ entry.to_matrix()
        return T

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
