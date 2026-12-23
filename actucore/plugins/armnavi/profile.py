"""标准末端能力名片（motus.eef_profile/1）解析，完全与具体机型和手型解耦。"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ArmEefProfile:
    """单条机械臂末端执行器的几何与抓取能力描述。"""

    eef_type: str = "palm_pad"
    max_aperture_m: float = 0.0
    tcp_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    palm_normal: tuple[float, float, float] = (1.0, 0.0, 0.0)
    supported_grasps: tuple[str, ...] = ("push",)

    def to_dict(self) -> dict:
        return {
            "type": self.eef_type,
            "max_aperture_m": round(self.max_aperture_m, 4),
            "tcp_offset_m": [round(v, 4) for v in self.tcp_offset_m],
            "palm_normal": [round(v, 4) for v in self.palm_normal],
            "supported_grasps": list(self.supported_grasps),
        }


def _vec3(raw, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return default
    try:
        vals = (float(raw[0]), float(raw[1]), float(raw[2]))
    except (TypeError, ValueError):
        return default
    if not all(math.isfinite(v) for v in vals):
        return default
    return vals


def _unit3(raw, default: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = _vec3(raw, default)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 1e-6:
        return default
    return (x / norm, y / norm, z / norm)


def parse_arm_profile(raw: dict | None) -> ArmEefProfile:
    """将单臂字典解析为 ArmEefProfile；缺省字段安全回退。"""
    if not isinstance(raw, dict):
        return ArmEefProfile()
    eef_type = str(raw.get("type") or "palm_pad").strip() or "palm_pad"
    try:
        aperture = max(0.0, float(raw.get("max_aperture_m", 0.0)))
        if not math.isfinite(aperture):
            aperture = 0.0
    except (TypeError, ValueError):
        aperture = 0.0
    tcp_offset = _vec3(raw.get("tcp_offset_m"), (0.0, 0.0, 0.0))
    palm_normal = _unit3(raw.get("palm_normal"), (1.0, 0.0, 0.0))
    raw_grasps = raw.get("supported_grasps")
    if isinstance(raw_grasps, (list, tuple)):
        grasps = tuple(str(g).strip() for g in raw_grasps if str(g).strip())
    else:
        grasps = ("push",)
    return ArmEefProfile(
        eef_type=eef_type,
        max_aperture_m=aperture,
        tcp_offset_m=tcp_offset,
        palm_normal=palm_normal,
        supported_grasps=grasps or ("push",),
    )


def parse_eef_profile(raw: dict | None) -> dict[str, ArmEefProfile]:
    """解析整机或单臂 motus.eef_profile/1 字典为 {arm_name: ArmEefProfile}。"""
    if not isinstance(raw, dict):
        return {}
    arms_raw = raw.get("arms")
    if isinstance(arms_raw, dict) and arms_raw:
        return {str(name): parse_arm_profile(spec) for name, spec in arms_raw.items() if isinstance(spec, dict)}
    if any(k in raw for k in ("type", "max_aperture_m", "tcp_offset_m", "palm_normal", "supported_grasps")):
        return {"default": parse_arm_profile(raw)}
    return {}


def resolve_arm_profile(profiles: dict[str, ArmEefProfile], arm_name: str) -> ArmEefProfile:
    """按臂名（含 left/right 常见别名）查找末端能力名片，未命中返回安全默认。"""
    if not profiles:
        return ArmEefProfile()
    if arm_name in profiles:
        return profiles[arm_name]
    low = (arm_name or "").strip().lower()
    if low in ("left", "l", "left_arm", "arm_l", "左", "左臂"):
        for k, v in profiles.items():
            if k.lower().endswith("_l") or "left" in k.lower():
                return v
    if low in ("right", "r", "right_arm", "arm_r", "右", "右臂"):
        for k, v in profiles.items():
            if k.lower().endswith("_r") or "right" in k.lower():
                return v
    return profiles.get("default") or next(iter(profiles.values()))
