"""Manual, image-only fold rehearsal. Never accesses the arm."""

import cv2
import numpy as np

from plugins.garment_fold2d import plan, torso

STEPS = ("video_flat", "right_in", "both_in", "verify")
ACTIONS = ("fold_right_sleeve", "fold_left_sleeve", "fold_hem", "inspect")


def right_cuff(poly, hi, y, height, span):
    """Require an outer seam and a lower edge returning to the right armpit."""
    vertices = cv2.approxPolyDP(poly, .017*height, True).reshape(-1, 2)
    candidates = []
    for i, a in enumerate(vertices):
        for direction in (-1, 1):
            b = vertices[(i+direction) % len(vertices)]
            c = vertices[(i+2*direction) % len(vertices)]
            dx, dy = map(int, b-a)
            if (.09*height <= dy <= .36*height and abs(dx) <= .85*dy
                    and y < a[1] < b[1] < y+.58*height
                    and min(a[0], b[0]) > hi+.05*span
                    and abs(c[0]-hi) < .08*span and abs(c[1]-b[1]) < .1*height
                    and b[0]-c[0] > .06*span):
                candidates.append(((a+b)//2).tolist())
    if len(candidates) != 1:
        raise ValueError("需要清晰且唯一的右袖口和右腋下边缘")
    return candidates[0]


def inspect_stage(data, index, baseline=None, *, right_only=False):
    """Fixed overhead camera, collar up. Reject ambiguous silhouettes."""
    objects = [o for o in data["objects"] if o["confidence"] >= .6]
    if len(objects) != 1 or objects[0]["category"] != "short_sleeved_shirt":
        raise ValueError("需要单件可识别的短袖")
    outline = data.get("outline_px") or []
    if len(outline) < 3 or data["status"] == "possibly_cropped":
        raise ValueError("衣物轮廓不完整")
    w, h = data["image_size"]
    poly = np.int32(outline)
    x, y, width, height = cv2.boundingRect(poly)
    if min(x, y, w-x-width, h-y-height) <= max(3, .01*min(w, h)):
        raise ValueError("衣物过于靠近画面边缘")
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    lo, hi, _, _ = torso(mask)
    span = hi-lo
    if right_only:
        if index != 0 or data["status"] not in ("review_candidates", "ambiguous_shape"):
            raise ValueError("仅支持初始右袖预演")
        point = right_cuff(poly, hi, y, height, span)
        preview = plan(mask, "video_flat", {"right_sleeve_tip": point})
        preview.update(complete=False, scope="right_sleeve_only")
        return preview, None
    if baseline:
        old_span, old_height, size = baseline
        if size != [w, h] or abs(span/old_span-1) > .25:
            raise ValueError("相机或衣身宽度变化过大，请重新检查")
        ratio = height/old_height
        if index < 3 and not .8 <= ratio <= 1.2:
            raise ValueError("衣长变化异常")
    upper = mask[y:y+int(.49*height)]
    sides = []
    for part in (upper[:, :max(0, lo-int(.08*span))], upper[:, hi+int(.08*span)+1:]):
        rows = np.flatnonzero(part.any(axis=1))
        sides.append(len(rows) > .06*height)
    if tuple(sides) != ((True, True), (True, False), (False, False), (False, False))[index]:
        raise ValueError("袖口轮廓与预期阶段不符，请检查摆放或遮挡")
    if index == 3:
        fill = float(mask.sum())/(width*height)
        if not .35 <= ratio <= .7 or fill < .75:
            raise ValueError("折后衣长或轮廓不符合预期")
        return {"height_ratio": round(ratio, 3), "fill": round(fill, 3),
                "requires_visual_check": True}, baseline
    if index == 0:
        if data["status"] != "review_candidates":
            raise ValueError("需要完整的初始关键点")
        points = data["candidates_px"]
    elif index == 1:
        rows = np.flatnonzero(upper[:, :lo-int(.08*span)].any(axis=1))
        row = int(np.median(rows))
        points = {"left_sleeve_tip": [int(upper[row].argmax()), y+row]}
    else:
        rows, cols = np.nonzero(mask[y+int(.9*height):y+height])
        points = {}
        for name, side in (("left_hem", lo), ("right_hem", hi)):
            i = np.argmin((cols-side)**2 + (height-1-int(.9*height)-rows)**2)
            points[name] = [int(cols[i]), int(rows[i])+y+int(.9*height)]
    preview = plan(mask, STEPS[index], points)
    preview["simulation"] = ["approach", "pinch", "lift", "transfer", "lower",
                             "release", "retreat", "reobserve"]
    return preview, baseline or (span, height, [w, h])


def project_moves(moves, calibration, frame):
    """Table projections only. No cloth height, tool orientation or IK."""
    from plugins.garment_table import load, pixel_to_base
    if not calibration or not frame:
        return {"available": False, "reason": "missing_table_calibration_or_frame"}
    try:
        table = load(calibration)
        projected = []
        for move in moves:
            pair = pixel_to_base(table, {"pick": move["from_px"], "place": move["to_px"]})
            if len(pair) != 2 or pair["pick"] == pair["place"]:
                raise ValueError("invalid projected pair")
            projected.append({"feature": move["feature"], **pair})
        return {"available": True, "frame": frame, "units": "mm",
                "table_plane_only": True, "moves": projected}
    except (ValueError, OSError, TypeError, cv2.error):
        return {"available": False, "reason": "invalid_table_projection"}


class Preview:
    def __init__(self):
        self.index, self.stamp, self.baseline = 0, 0, None

    def evaluate(self, action, frame, table=None, base=None):
        result = {"review_only": True, "executable": False, "robot_command": None}
        if action == "reset":
            self.index, self.stamp, self.baseline = 0, 0, None
        elif action == "preview_right":
            if self.index or not frame:
                raise ValueError("需要初始阶段的新识别帧")
            stamp, data = frame
            preview, _ = inspect_stage(data, 0, right_only=True)
            result.update(step="fold_right_sleeve", preview=preview, stamp_ns=stamp)
        elif action != "info":
            if self.index >= 4 or action != ("preview" if self.index == 0 else "check_next"):
                raise ValueError("阶段不匹配，请查看进度或重置")
            if frame is None or frame[0] <= self.stamp:
                raise ValueError("等待新的识别帧")
            stamp, data = frame
            preview, baseline = inspect_stage(data, self.index, self.baseline)
            if preview.get("moves"):
                preview["table_projection"] = project_moves(
                    preview["moves"], table, base)
            result.update(step=ACTIONS[self.index], preview=preview, stamp_ns=stamp)
            self.baseline, self.stamp = baseline, stamp
            self.index += 1
        result["next_check"] = STEPS[self.index] if self.index < 4 else "manual_review"
        return result
