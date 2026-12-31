"""Target selection, distance estimation, and stable object formatting for navi policy."""

from __future__ import annotations

import math
import numpy as np

from . import depth as depth_mod
from .policy_types import Config, State, _clamp
from .track import backproject_box_to_depth

def _matching_objects(objects, name: str, min_confidence: float) -> list:
    """Filter `objects` matching `name` (`key`, exact name, or substring) above `min_confidence`."""
    wanted = (name or "").strip().lower()
    if not wanted:
        return []
    candidates = [o for o in (objects or [])
                  if float(o.get("confidence") or 0) >= min_confidence]
    # A key from `list_visible_objects` (`chair#azure`) beats a bare name.
    keyed = [o for o in candidates if object_key(o).lower() == wanted]
    if keyed:
        return keyed
    exact = [o for o in candidates if str(o.get("name", "")).lower() == wanted]
    return exact or [o for o in candidates
                     if wanted in str(o.get("name", "")).lower()]


def select_target(objects, name: str, config: Config):
    """The detection to chase, or None.

    Exact name first, then substring, so `navigate_to("chair")` finds
    `"office chair"` without `navigate_to("air")` finding it too. Among equals,
    the most confident; among equally confident, the most central — which keeps
    the choice stable frame to frame when two of the same thing are in view.
    """
    pool = _matching_objects(objects, name, config.min_confidence)
    if not pool:
        return None
    return max(pool, key=lambda o: (round(float(o.get("confidence") or 0), 2),
                                    -abs(_bearing(o))))


def _bearing(obj) -> float:
    position = obj.get("position") or [0.0, 0.0]
    return float(position[0]) if position else 0.0


def _pitch_offset(obj) -> float:
    """Normalised vertical offset in [-1, 1], down-positive (matches vop)."""
    position = obj.get("position") or [0.0, 0.0]
    return float(position[1]) if len(position) > 1 else 0.0


def _rotate_aim_point(obj) -> tuple[float, float]:
    """Return normalised `(bearing, pitch)` aim point in [-1, 1].

    For `person` with a valid `bbox_norm`, aim at horizontal centre and 25%
    down from the top edge (face / upper-chest region) rather than box centre
    (waist/hips), which is both more natural for head tracking and immune to
    lower-body occlusion jitter. Other classes use the geometric centre.
    """
    bbox = obj.get("bbox_norm")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            x1 = y1 = x2 = y2 = -1.0
        if 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0:
            name = str(obj.get("name") or "").strip().lower()
            v_ratio = 0.25 if name == "person" else 0.5
            aim_x = (x1 + x2) - 1.0
            aim_y = 2.0 * (y1 + v_ratio * (y2 - y1)) - 1.0
            return _clamp(aim_x, 1.0), _clamp(aim_y, 1.0)
    return _clamp(_bearing(obj), 1.0), _clamp(_pitch_offset(obj), 1.0)


def _rotate_candidate_distance(obj, depth, config: Config) -> float | None:
    if depth is None:
        return None
    name = str(obj.get("name") or "").strip().lower()
    if name == "person":
        dist = person_torso_distance(obj, depth)
        if dist is not None:
            return dist
    return target_distance(obj, depth, config)


def _select_rotate_target(objects, name: str, depth, config: Config, state: State, *, new_frame):
    """Pick the best matching target for rotation-only following.

    Returns `(obj, distance_m)`:
    - When depth is available, acquisition prefers the **nearest** matching
      target, and a locked track switches to a nearer target only after it
      stays closer by `rotate_switch_margin_m` for `rotate_switch_hits` frames.
    - Without depth, acquisition falls back to confidence + centrality, and
      locked tracking maintains image-plane continuity.
    """
    locked = (state.rotate_hits >= config.confirm_hits
              and state.rotate_bearing is not None)
    min_conf = config.sustain_confidence if locked else config.min_confidence
    pool = _matching_objects(objects, name, min_conf)
    if not pool:
        state.rotate_switch_count = 0
        return None, None

    dists = {id(o): _rotate_candidate_distance(o, depth, config) for o in pool}
    with_dist = [o for o in pool if dists[id(o)] is not None]

    if not locked:
        state.rotate_switch_count = 0
        if with_dist:
            best = min(with_dist, key=lambda o: (
                dists[id(o)],
                -round(float(o.get("confidence") or 0), 2),
                abs(_bearing(o)),
            ))
            return best, dists[id(best)]
        best = max(pool, key=lambda o: (round(float(o.get("confidence") or 0), 2),
                                        -abs(_bearing(o))))
        return best, None

    prev_b = state.rotate_bearing or 0.0
    prev_p = state.rotate_pitch or 0.0
    current = min(pool, key=lambda o: (
        math.hypot(_rotate_aim_point(o)[0] - prev_b,
                   _rotate_aim_point(o)[1] - prev_p),
        -round(float(o.get("confidence") or 0), 2),
    ))
    cur_jump = math.hypot(_rotate_aim_point(current)[0] - prev_b,
                          _rotate_aim_point(current)[1] - prev_p)
    cur_dist = dists[id(current)]
    depth_jump = (
        cur_dist is not None
        and state.rotate_dist is not None
        and abs(cur_dist - state.rotate_dist) > max(0.60, config.rotate_switch_margin_m * 2.0)
    )
    if (cur_jump > config.rotate_assoc_gate and depth_jump) or (
            len(pool) >= 2 and cur_jump > 0.65):
        state.rotate_switch_count = 0
        return None, None

    if with_dist:
        nearest = min(with_dist, key=lambda o: dists[id(o)])
        near_dist = dists[id(nearest)]
        if (nearest is not current and cur_dist is not None
                and near_dist < cur_dist - config.rotate_switch_margin_m):
            if new_frame:
                aim = _rotate_aim_point(nearest)
                challenger = state.rotate_challenger
                if challenger is not None and state.rotate_switch_count:
                    old_key, old_aim = challenger
                    closest = min(pool, key=lambda o: math.dist(_rotate_aim_point(o), old_aim))
                    if closest is not nearest or object_key(nearest) != old_key:
                        state.rotate_switch_count = 0
                state.rotate_switch_count += 1
                state.rotate_challenger = (object_key(nearest), aim)
            if state.rotate_switch_count >= config.rotate_switch_hits:
                state.rotate_switch_count = 0
                return nearest, near_dist
        else:
            state.rotate_switch_count = 0
    else:
        state.rotate_switch_count = 0
    return current, cur_dist


def _hysteresis(error: float, active: bool, engage: float, release: float) -> bool:
    """Two-threshold deadband hysteresis to prevent chatter around center."""
    mag = abs(error)
    if active:
        return mag > release
    return mag > engage



def person_torso_distance(obj, depth) -> float | None:
    """Sample the central upper body; a foreground box can hide the legs."""
    box = (obj or {}).get("bbox_norm")
    if not box or (depth or {}).get("map") is None:
        return None
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    torso_box = (left + .25 * width, top + .20 * height,
                 right - .25 * width, top + .50 * height)
    torso = depth_mod.sample_box(depth["map"], torso_box)
    if torso is None:
        return None
    # If foreground depth bleeds into the upper torso (strongly bimodal 20%-50%
    # band), prefer the 50%-75% lower-body band only when it agrees with the
    # upper-torso p75 (same human surface, never a far background wall).
    torso_far = depth_mod.sample_box(depth["map"], torso_box, percentile=75)
    if torso_far is not None and torso_far > torso and not depth_mod._same_surface(torso, torso_far):
        lower = depth_mod.sample_box(depth["map"], (left + .25 * width, top + .50 * height,
                                                    right - .25 * width, top + .75 * height))
        if lower is not None and depth_mod._same_surface(torso_far, lower):
            return lower
    near = depth_mod.sample_box(depth["map"], box)
    # Retain the nearer surface of a slanted person for close approach.
    return min(torso, near) if near is not None and depth_mod._same_surface(torso, near) else torso


def target_distance(obj, depth, config: Config) -> float | None:
    """How far the chosen object is, by whatever the depth source allows.

    `bbox` is much better than a centre point — it samples the whole object
    rather than one patch that may land on a gap — so it is used when vop
    publishes it. Both paths return None rather than a guess.
    """
    if depth is None:
        return None
    from . import depth as depth_mod

    if depth.get("map") is not None:
        bbox = obj.get("bbox_norm")
        if bbox:
            return depth_mod.sample_box(depth["map"], bbox)
        return depth_mod.sample_point(depth["map"], obj.get("position") or [0, 0])
    # Summary-only: the best available is the band the target sits in, which is
    # the nearest obstacle there and not the target itself. Usable for "am I
    # about to arrive", misleading for anything finer.
    bands = depth.get("bands") or {}
    return bands.get(_band_of(_bearing(obj)))


def _band_of(bearing: float) -> str:
    if bearing < -1 / 3:
        return "left"
    if bearing > 1 / 3:
        return "right"
    return "center"



# ── The stable object list ───────────────────────────────────────────────────
#
# Single-frame detections flicker. A chair that is really there may appear in
# seven of ten consecutive frames, and one frame will conjure a 0.4-confidence
# "backpack" out of nothing. Hand a single frame to an LLM to choose a target
# from and it will eventually choose something that does not exist in the next
# one — after which the card goes straight into its search behaviour, which
# looks like a robot turning towards a direction nothing was ever in.
#
# So what is exposed is the **intersection over the last N frames**: only what
# keeps appearing counts.

# Target identity. Colour belongs in the key as well as the name, or two chairs
# collapse into one entry and `navigate_to("chair")` reaches whichever of them
# happens to win — which is not a choice the caller made. The colour comes from
# vop's triple, a directly comparable string under `publish_color: name`.
def hue_of(obj) -> str:
    """色相，从 vop 的两种颜色形态里取，取不到返回 ""。

    `publish_color` 有两档会带颜色，形态不同，而两档都是长期支持的：

        name（默认）  "dim muted azure"      —— 三元组字符串，色相是最后一个词
        full          {"dominant_hue": …, …} —— 完整的 12 数 + 4 标签

    早先这里只认第一种，对字典直接做 `str(...).split(" ")[-1]`，于是从字典的
    repr 尾巴上抠出了 `'green'}` 当色相。真机上表现为 list_visible_objects 给出
    的 key 是 `person#'green'}`，照它填进 navigate_to 又对不上（字符会被 shell
    或人手改掉一个），机器人转满一圈报「目标不在视野内」—— 而目标一直在画面正
    中，10/10 帧都看得见。
    """
    colour = obj.get("color")
    if isinstance(colour, dict):
        return str(colour.get("dominant_hue") or "").strip()
    text = str(colour or "").strip()
    return text.split(" ")[-1] if text else ""


def colour_text(obj) -> str:
    """一句能读的颜色，同样两种形态都认。"""
    colour = obj.get("color")
    if isinstance(colour, dict):
        return str(colour.get("color_name") or colour.get("dominant_hue") or "")
    return str(colour or "")


def object_key(obj) -> str:
    name = str(obj.get("name") or "?")
    # Hue only: brightness swings frame to frame with the lighting, and putting
    # it in the identity makes one chair flicker between two entries, neither of
    # which reaches the stability threshold.
    hue = hue_of(obj)
    return f"{name}#{hue}" if hue and hue != "neutral" else name


def describe(obj, distance_m=None) -> str:
    """一句人（和 LLM）能读、也能原样回填给 navigate_to 的描述。"""
    parts = [str(obj.get("name") or "?")]
    colour = colour_text(obj)
    if colour:
        parts.append(colour)
    bearing = _bearing(obj)
    if abs(bearing) <= 0.15:
        where = "ahead"
    else:
        side = "left" if bearing < 0 else "right"
        where = f"far {side}" if abs(bearing) > 0.6 else side
    parts.append(where)
    if distance_m is not None:
        parts.append(f"{distance_m:.1f}m")
    return " · ".join(parts)


def stable_objects(frames, *, min_frames: int = 6, config: Config = None) -> list:
    """在最近这些帧里反复出现的物体。

    `frames` 是最近 N 帧的 vop 载荷，最新的在最后。`min_frames` 是至少要出现在
    几帧里 —— 不要求全部出现过，因为遮挡和边缘抖动会让一个确实在那里的东西漏掉
    一两帧，而把阈值定成「全部」等于把列表清空。

    返回按「出现帧数、置信度」排序，所以最可靠的排在最前 —— LLM 通常取第一个。
    """
    config = config or Config()
    seen: dict = {}
    for index, frame in enumerate(frames):
        for obj in (frame or {}).get("objects") or []:
            if float(obj.get("confidence") or 0) < config.min_confidence:
                continue
            key = object_key(obj)
            entry = seen.setdefault(key, {"frames": set(), "last": obj,
                                          "confidence": 0.0})
            entry["frames"].add(index)
            # Keep the newest frame as the source of bearing: both the object
            # and the robot may be moving, and an older bearing points at where
            # the target no longer is.
            entry["last"] = obj
            entry["confidence"] = max(entry["confidence"],
                                      float(obj.get("confidence") or 0))

    out = []
    for key, entry in seen.items():
        count = len(entry["frames"])
        if count < min_frames:
            continue
        out.append({
            "key": key,
            "name": entry["last"].get("name"),
            "color": entry["last"].get("color"),
            "position": entry["last"].get("position"),
            "bearing": _bearing(entry["last"]),
            "confidence": round(entry["confidence"], 2),
            "seen_in_frames": count,
            "of_frames": len(frames),
            "object": entry["last"],
        })
    out.sort(key=lambda o: (-o["seen_in_frames"], -o["confidence"]))
    return out
