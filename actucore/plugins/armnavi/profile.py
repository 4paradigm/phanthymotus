"""End-effector geometry & approach contract (`motus.eef_profile/1`).

Why this exists:
Different hands and grippers do NOT share the same flange approach pose — a
16 cm parallel gripper approaches top-down while a LinkerHand L20 approaches
from the side with its palm offset from the wrist flange.

Rather than encoding per-hand branches inside `armnavi`, every hand/gripper
declares a small static `EEFProfile` mapping its functional grasp centre (TCP)
to the arm's flange (`T_flange_tcp`) plus its preferred approach geometry.
`armnavi` then brings every hand's TCP to the exact same semantic pre-grasp
state (`target - standoff * approach_dir`, `+Z_tcp` aligned with approach_dir),
and transforms TCP -> flange once before publishing `control/eef`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from .geometry import is_finite_seq, normalize_quat, unit_vector, validate_pose7

SCHEMA = "motus.eef_profile/1"

APPROACH_MODES = ("top_down", "side", "lateral", "front", "direct", "custom")
ORIENTATION_MODES = ("full_6d", "position_only")


class ProfileError(ValueError):
    """Raised when an end-effector profile declaration is malformed."""


@dataclass(frozen=True)
class EEFProfile:
    """Authoritative geometry & pre-grasp declaration for one hand/gripper model."""

    name: str = "parallel_gripper"
    # Rigid transform from arm flange (`tip_link`) to functional grasp centre (TCP):
    # `[x, y, z, qx, qy, qz, qw]` in metres + unit quaternion (xyzw).
    tcp_offset: tuple[float, ...] = (0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0)
    approach_mode: str = "top_down"
    approach_dir: tuple[float, float, float] | None = None
    approach_tilt_rad: float = 0.0
    standoff_m: float = 0.10
    insert_depth_m: float = 0.08
    retreat_m: float = 0.12
    envelope_radius_m: float = 0.06
    finger_length_m: float = 0.0
    orientation_mode: str = "full_6d"
    preferred_orientation: tuple[float, float, float, float] | None = None
    roll_rad: float = 0.0
    source: str = "preset"
    # Optional per-arm profile overrides for mirrored dual-arm hands (e.g. left vs right dexterous hands).
    arms: tuple[tuple[str, "EEFProfile"], ...] = ()

    def for_arm(self, arm: str = "") -> "EEFProfile":
        """Resolve per-arm override if declared (supports exact name and left/right aliases)."""
        if not self.arms or not arm:
            return self
        arm_map = dict(self.arms)
        req = str(arm).strip()
        if req in arm_map:
            return arm_map[req]
        low = req.lower()
        left_aliases = {"left", "l", "arm_l", "left_arm", "arm_left", "左", "左臂", "左手"}
        right_aliases = {"right", "r", "arm_r", "right_arm", "arm_right", "右", "右臂", "右手"}
        if low in left_aliases or low.endswith("_l") or "left" in low:
            for key, prof in self.arms:
                kl = key.lower()
                if kl in left_aliases or kl.endswith("_l") or "left" in kl:
                    return prof
        if low in right_aliases or low.endswith("_r") or "right" in low:
            for key, prof in self.arms:
                kl = key.lower()
                if kl in right_aliases or kl.endswith("_r") or "right" in kl:
                    return prof
        return self

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema"] = SCHEMA
        data["tcp_offset"] = list(self.tcp_offset)
        if self.approach_dir is not None:
            data["approach_dir"] = list(self.approach_dir)
        if self.preferred_orientation is not None:
            data["preferred_orientation"] = list(self.preferred_orientation)
        if self.arms:
            data["arms"] = {k: v.to_dict() for k, v in self.arms}
        else:
            data.pop("arms", None)
        return data


# Reference presets for common end-effector families when a standalone hand
# driver does not yet declare its own `eef_profile`. Using a preset instead of
# a driver declaration is always surfaced in `armnavi.info().degraded`.
PRESETS: dict[str, EEFProfile] = {
    "bare_flange": EEFProfile(
        name="bare_flange",
        tcp_offset=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        approach_mode="direct",
        standoff_m=0.12,
        insert_depth_m=0.05,
        retreat_m=0.10,
        envelope_radius_m=0.045,
        finger_length_m=0.0,
        orientation_mode="position_only",
        source="preset",
    ),
    "parallel_gripper": EEFProfile(
        name="parallel_gripper",
        tcp_offset=(0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0),
        approach_mode="top_down",
        standoff_m=0.10,
        insert_depth_m=0.08,
        retreat_m=0.12,
        envelope_radius_m=0.06,
        finger_length_m=0.04,
        orientation_mode="full_6d",
        source="preset",
    ),
    "dexterous_hand": EEFProfile(
        name="dexterous_hand",
        # Palm grasp centre forward along wrist (+Z=0.14m), slightly off-axis
        # (+X=0.03m), rotated +90 deg around Y so +Z_tcp points out of the palm.
        tcp_offset=(0.03, 0.0, 0.14, 0.0, 0.7071067811865476, 0.0, 0.7071067811865476),
        approach_mode="side",
        approach_tilt_rad=0.0,
        standoff_m=0.12,
        insert_depth_m=0.09,
        retreat_m=0.14,
        envelope_radius_m=0.10,
        finger_length_m=0.08,
        orientation_mode="full_6d",
        source="preset",
    ),
    "suction": EEFProfile(
        name="suction",
        tcp_offset=(0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 1.0),
        approach_mode="top_down",
        standoff_m=0.08,
        insert_depth_m=0.07,
        retreat_m=0.12,
        envelope_radius_m=0.04,
        finger_length_m=0.0,
        orientation_mode="full_6d",
        source="preset",
    ),
}


def _non_negative_float(value: Any, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProfileError(f"eef_profile.{name} 必须是数字，收到 {value!r}")
    out = float(value)
    if not math.isfinite(out) or (out < 0.0 if allow_zero else out <= 0.0):
        cond = ">= 0" if allow_zero else "> 0"
        raise ProfileError(f"eef_profile.{name} 必须为有限且 {cond} 的数，收到 {value!r}")
    return out


def parse_profile(
    raw: dict | str | EEFProfile | None,
    *,
    base: EEFProfile | None = None,
    default_source: str = "driver",
) -> EEFProfile:
    """Validate and construct an `EEFProfile` from a preset name or dict.

    If `base` is provided, omitted fields inherit from `base` (useful for
    per-action overrides such as changing `standoff_m` on a single `approach`).
    """
    if isinstance(raw, EEFProfile):
        return raw

    if raw is None:
        return base if base is not None else PRESETS["parallel_gripper"]

    if isinstance(raw, str):
        key = raw.strip().lower()
        if key not in PRESETS:
            raise ProfileError(
                f"未知的末端预设 {raw!r}，可选：{', '.join(sorted(PRESETS))}"
            )
        return PRESETS[key]

    if not isinstance(raw, dict):
        raise ProfileError(f"eef_profile 必须是对象或预设名，收到 {type(raw).__name__}")

    schema = raw.get("schema")
    if schema is not None and schema != SCHEMA:
        raise ProfileError(f"eef_profile.schema 必须为 {SCHEMA!r}，收到 {schema!r}")

    preset_name = str(raw.get("preset") or "").strip().lower()
    if preset_name:
        if preset_name not in PRESETS:
            raise ProfileError(
                f"未知的末端预设 {preset_name!r}，可选：{', '.join(sorted(PRESETS))}"
            )
        parent = PRESETS[preset_name]
    elif base is not None:
        parent = base
    else:
        parent = PRESETS["parallel_gripper"]

    name = str(raw.get("name") or parent.name).strip() or parent.name

    raw_tcp = raw.get("tcp_offset")
    if raw_tcp is None:
        tcp_offset = parent.tcp_offset
    elif isinstance(raw_tcp, (list, tuple)) and len(raw_tcp) == 3 and is_finite_seq(raw_tcp):
        # Convenience: 3-element translation inherits identity orientation.
        tcp_offset = (float(raw_tcp[0]), float(raw_tcp[1]), float(raw_tcp[2]), 0.0, 0.0, 0.0, 1.0)
    else:
        try:
            tcp_offset = validate_pose7(raw_tcp, strict_quat=True)
        except ValueError as exc:
            raise ProfileError(f"eef_profile.tcp_offset 无效：{exc}") from exc

    approach_mode = str(raw.get("approach_mode") or parent.approach_mode).strip().lower()
    if approach_mode not in APPROACH_MODES:
        raise ProfileError(
            f"eef_profile.approach_mode 无效：{approach_mode!r}，可选：{', '.join(APPROACH_MODES)}"
        )

    raw_dir = raw.get("approach_dir")
    if raw_dir is None:
        approach_dir = parent.approach_dir
    else:
        if not isinstance(raw_dir, (list, tuple)) or len(raw_dir) != 3 or not is_finite_seq(raw_dir):
            raise ProfileError(f"eef_profile.approach_dir 必须是 3 维有限向量，收到 {raw_dir!r}")
        if sum(float(v) ** 2 for v in raw_dir) < 1e-12:
            raise ProfileError("eef_profile.approach_dir 不能是零向量")
        u = unit_vector(raw_dir)
        approach_dir = (float(u[0]), float(u[1]), float(u[2]))
    if approach_mode == "custom" and approach_dir is None:
        raise ProfileError("approach_mode='custom' 时必须提供 3 维向量 approach_dir")

    tilt = parent.approach_tilt_rad
    if raw.get("approach_tilt_rad") is not None:
        val = raw["approach_tilt_rad"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ProfileError(f"eef_profile.approach_tilt_rad 无效：{val!r}")
        tilt = float(val)
        if not -math.pi / 2 <= tilt <= math.pi / 2:
            raise ProfileError("eef_profile.approach_tilt_rad 必须在 [-π/2, π/2] 内")

    standoff_m = (
        _non_negative_float(raw["standoff_m"], "standoff_m", allow_zero=True)
        if raw.get("standoff_m") is not None
        else parent.standoff_m
    )
    insert_depth_m = (
        _non_negative_float(raw["insert_depth_m"], "insert_depth_m", allow_zero=True)
        if raw.get("insert_depth_m") is not None
        else parent.insert_depth_m
    )
    retreat_m = (
        _non_negative_float(raw["retreat_m"], "retreat_m", allow_zero=True)
        if raw.get("retreat_m") is not None
        else parent.retreat_m
    )
    envelope_radius_m = (
        _non_negative_float(raw["envelope_radius_m"], "envelope_radius_m", allow_zero=False)
        if raw.get("envelope_radius_m") is not None
        else parent.envelope_radius_m
    )
    finger_length_m = (
        _non_negative_float(raw["finger_length_m"], "finger_length_m", allow_zero=True)
        if raw.get("finger_length_m") is not None
        else parent.finger_length_m
    )

    orientation_mode = str(raw.get("orientation_mode") or parent.orientation_mode).strip().lower()
    if orientation_mode not in ORIENTATION_MODES:
        raise ProfileError(
            f"eef_profile.orientation_mode 无效：{orientation_mode!r}，"
            f"可选：{', '.join(ORIENTATION_MODES)}"
        )

    raw_ori = raw.get("preferred_orientation")
    if raw_ori is None:
        preferred_orientation = parent.preferred_orientation
    else:
        try:
            preferred_orientation = normalize_quat(raw_ori, strict=True)
        except ValueError as exc:
            raise ProfileError(f"eef_profile.preferred_orientation 无效：{exc}") from exc

    roll_rad = parent.roll_rad
    if raw.get("roll_rad") is not None:
        val = raw["roll_rad"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ProfileError(f"eef_profile.roll_rad 无效：{val!r}")
        roll_rad = float(val)

    source = str(raw.get("source") or default_source).strip() or default_source

    base_profile = EEFProfile(
        name=name,
        tcp_offset=tcp_offset,
        approach_mode=approach_mode,
        approach_dir=approach_dir,
        approach_tilt_rad=tilt,
        standoff_m=standoff_m,
        insert_depth_m=insert_depth_m,
        retreat_m=retreat_m,
        envelope_radius_m=envelope_radius_m,
        finger_length_m=finger_length_m,
        orientation_mode=orientation_mode,
        preferred_orientation=preferred_orientation,
        roll_rad=roll_rad,
        source=source,
    )

    raw_arms = raw.get("arms")
    if raw_arms is None:
        if not parent.arms or preset_name:
            return base_profile
        # Preserve per-arm overrides (e.g. mirrored left/right TCP offsets) when applying
        # top-level scalar updates like `standoff_m` or `approach_mode` to a dual-arm profile.
        overlay = {k: v for k, v in raw.items() if k not in ("arms", "schema", "preset")}
        inherited_arms = tuple(
            (arm_key, parse_profile(overlay, base=arm_prof, default_source=source) if overlay else arm_prof)
            for arm_key, arm_prof in parent.arms
        )
        return EEFProfile(
            name=name,
            tcp_offset=tcp_offset,
            approach_mode=approach_mode,
            approach_dir=approach_dir,
            approach_tilt_rad=tilt,
            standoff_m=standoff_m,
            insert_depth_m=insert_depth_m,
            retreat_m=retreat_m,
            envelope_radius_m=envelope_radius_m,
            finger_length_m=finger_length_m,
            orientation_mode=orientation_mode,
            preferred_orientation=preferred_orientation,
            roll_rad=roll_rad,
            source=source,
            arms=inherited_arms,
        )
    if not isinstance(raw_arms, dict):
        raise ProfileError("eef_profile.arms 必须是按臂名映射的对象")
    parsed_arms: list[tuple[str, EEFProfile]] = []
    for arm_key, arm_raw in raw_arms.items():
        key = str(arm_key or "").strip()
        if not key:
            continue
        if not isinstance(arm_raw, dict):
            raise ProfileError(f"eef_profile.arms[{key!r}] 必须是对象")
        arm_clean = {k: v for k, v in arm_raw.items() if k != "arms"}
        arm_prof = parse_profile(arm_clean, base=base_profile, default_source=source)
        parsed_arms.append((key, arm_prof))
    return EEFProfile(
        name=name,
        tcp_offset=tcp_offset,
        approach_mode=approach_mode,
        approach_dir=approach_dir,
        approach_tilt_rad=tilt,
        standoff_m=standoff_m,
        insert_depth_m=insert_depth_m,
        retreat_m=retreat_m,
        envelope_radius_m=envelope_radius_m,
        finger_length_m=finger_length_m,
        orientation_mode=orientation_mode,
        preferred_orientation=preferred_orientation,
        roll_rad=roll_rad,
        source=source,
        arms=tuple(parsed_arms),
    )
