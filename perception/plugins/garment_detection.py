"""garment perception. Input is BGR, coordinates are image pixels."""
import cv2
import numpy as np


def main_outline(contour, width, height):
    """Separate mask islands joined by thin polygon bridges."""
    if len(contour) < 3:
        return []
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.int32(contour)], 1)
    size = max(3, int(min(width, height)*.009) | 1)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    parts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not parts:
        return []
    largest = max(parts, key=cv2.contourArea)
    if cv2.contourArea(largest) < .75 * mask.sum():
        return []
    return largest.reshape(-1, 2).tolist()


def inspect_outline(contour, width, height):
    """Geometric candidates only. Assumes a flat shirt with collar at the top."""
    pts = np.asarray(contour, dtype=np.int32).reshape(-1, 2)
    if len(pts) < 3 or cv2.contourArea(pts) < 100:
        return {"status": "invalid_mask"}
    x, y, w, h = cv2.boundingRect(pts)
    margin = max(3, round(min(width, height) * 0.01))
    edges = [name for name, gap in zip(
        ("left", "top", "right", "bottom"),
        (x, y, width-x-w, height-y-h)) if gap <= margin]
    if edges:
        return {"status": "possibly_cropped", "edges": edges}

    # Sample the filled mask so results do not depend on polygon vertex order.
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts - (x, y)], 1)
    left = mask.argmax(axis=1)
    right = w - 1 - mask[:, ::-1].argmax(axis=1)
    torso = slice(int(.59*h), int(.85*h))
    lo, hi = int(np.median(left[torso])), int(np.median(right[torso]))
    bad = {"status": "ambiguous_shape"}
    if min(w, h) < 40 or hi-lo < .3*w:
        return bad
    points, refs = {}, {}
    for side, edge, column, sign in (("left", left, lo, -1), ("right", right, hi, 1)):
        rows = np.arange(int(.04*h), int(.50*h))
        span = sign * (edge[rows] - column)
        if span.max() < .07*w:
            return bad
        # Look for a long, mostly vertical outer seam on either side.
        poly = cv2.approxPolyDP(pts, .018*h, True).reshape(-1, 2) - (x, y)
        seams = []
        # A low cuff is plausible only if the edge returns to the torso below it.
        below = np.median(edge[int(.59*h):int(.64*h)])
        for u, v in zip(poly, np.roll(poly, -1, axis=0)):
            dx, dy = abs(v-u)
            if (.09*h <= dy <= .36*h and dx <= .85*dy
                    and max(u[1], v[1]) < .58*h
                    and (max(u[1], v[1]) < .52*h or sign*(below-column) < .05*w)
                    and min(sign*(u[0]-column), sign*(v[0]-column)) > .025*w):
                outer = max((u, v), key=lambda pt: (sign*pt[0], -pt[1]))
                seams.append((int(dy), int((u[1]+v[1])//2), int(outer[1])))
        if not seams:
            return bad
        _, mid, corner = max(seams)
        refs[side+"_cuff_corner"] = [int(x+edge[corner]), y+corner]
        # Shoulder proxy: intersection of torso side projection and upper outline.
        shoulder = int(mask[:, column].argmax())
        if shoulder > .24*h or shoulder >= mid:
            return bad
        band = np.arange(int(.95*h), h)
        row = int(band[np.argmax(sign*edge[band] + .6*band)])
        if abs(edge[row]-column) > .15*w:
            return bad
        points[side+"_sleeve_tip"] = [int(x+edge[mid]), y+mid]
        points[side+"_hem"] = [int(x+edge[row]), y+row]
        corners = [u for u in poly if u[1] < min(mid, .15*h)
                   and abs(u[0]-column) < .08*w]
        if corners:
            column = int(min(corners, key=lambda u: abs(u[0]-column))[0])
            shoulder = int(mask[:, column].argmax())
        refs[side+"_shoulder"] = [x+column, y+shoulder]
    cx = (points["left_hem"][0] + points["right_hem"][0]) // 2
    rows = np.flatnonzero(mask[:, cx-x])
    if rows.size and rows[-1] >= .88*h:
        refs["hem_center"] = [cx, y+int(rows[-1])]
    return {"status": "review_candidates", "candidates_px": points,
            "references_px": refs}


def extra_landmarks(outline, refs):
    """Estimate underarms from concavity and neck opening from its upper notch."""
    pts = np.int32(outline).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(pts)
    poly = cv2.approxPolyDP(pts, .008*h, True)
    try:
        defects = cv2.convexityDefects(poly, cv2.convexHull(poly, returnPoints=False))
    except cv2.error:
        return {}, None
    center = (refs["left_shoulder"][0] + refs["right_shoulder"][0]) / 2
    extra = {}
    for side, sign in (("left", -1), ("right", 1)):
        choices = []
        # OpenCV 4.x returns convexity defects shaped (N, 1, 4); 5.x returns (N, 4).
        for _, _, idx, depth in ([] if defects is None else defects.reshape(-1, 4)):
            u, v = map(int, poly[idx, 0])
            if (.2*h < v-y < .52*h and .14*w < sign*(u-center) < .42*w
                    and depth/256 > .045*w):
                choices.append((int(depth), [u, v]))
        if choices:
            extra[side+"_armpit"] = max(choices)[1]

    # Estimate opening center halfway between the back edge and the inner seam.
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts-(x, y)], 1)
    top = mask.argmax(axis=0)
    mid = int(center-x)
    radius = int(.13*w)
    band = top[mid-radius:mid+radius+1]
    if len(band) != 2*radius+1 or radius < 4:
        return extra, None
    peak = int(np.argmax(band))
    if not .45*radius < peak < 1.55*radius:
        return extra, None
    l = int(band[:peak].argmin())
    r = peak + int(band[peak:].argmin())
    if band[peak]-max(band[l], band[r]) < .018*h or r-l < .09*w:
        return extra, None
    return extra, [x+mid-radius+(l+r)//2, y+int(band[peak])]


def collar_center(frame, notch, width):
    """Require a curved dark seam below the back edge. Otherwise abstain."""
    if notch is None:
        return None
    x, y = notch
    span = int(.055*width)
    roi = frame[y:y+int(.11*width), x-span:x+span+1]
    if span < 5 or roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    dark = cv2.GaussianBlur(gray, (0, 0), max(2, width*.003)) - smooth
    scores = []
    for curve in (.009, .015, .022):
        offset = np.rint(curve*width*(np.arange(-span, span+1)/span)**2).astype(int)
        for row in range(int(.035*width), len(gray)):
            values = dark[row-offset, np.arange(len(offset))]
            scores.append((float(np.median(values)), row))
    if not scores or max(scores)[0] < 7:
        return None
    return [x, y + max(scores)[1]//2]


def upright_angle(pts):
    """Rotation (deg) that minimises the garment's rotated bounding area."""
    pts = np.float32(pts).reshape(-1, 2)
    if len(pts) < 4:
        return 0.0
    center = pts.mean(axis=0)

    def area(angle):
        m = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
        rot = (m @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :2]
        _, _, bw, bh = cv2.boundingRect(np.rint(rot).astype(np.int32))
        return bw * bh

    coarse = min(np.arange(-40.0, 40.01, 2.0), key=area)
    fine = min(np.arange(coarse - 2.0, coarse + 2.01, 0.5), key=area)
    return float(fine)


def upright(outline, frame):
    """Rotate frame and outline so the garment's long axis is vertical.

    A camera is not guaranteed to look straight down the shirt: the
    top-down geometric checks below assume the collar is at the top. Rotating
    first keeps that assumption while landmarks are mapped back to the
    original frame before they leave this module.
    """
    pts = np.int32(outline).reshape(-1, 2)
    angle = upright_angle(pts)
    if len(pts) < 4 or abs(angle) <= 1.0:
        return frame, outline, 0.0, None
    h, w = frame.shape[:2]
    pad_x, pad_y = w // 2, h // 2
    big_w, big_h = w + 2 * pad_x, h + 2 * pad_y
    big = cv2.copyMakeBorder(frame, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    m = cv2.getRotationMatrix2D((big_w / 2, big_h / 2), angle, 1.0)
    rotated = np.array([(m @ np.array([p[0] + pad_x, p[1] + pad_y, 1.0]))[:2] for p in pts])
    warped = cv2.warpAffine(big, m, (big_w, big_h))
    inverse = cv2.invertAffineTransform(m)
    return warped, np.rint(rotated).astype(np.int32).tolist(), angle, (inverse, pad_x, pad_y)


def back_project(points, transform):
    """Map points measured on the upright image back to the ORIGINAL frame."""
    if transform is None:
        return {key: [int(round(a)), int(round(b))] for key, (a, b) in points.items()}
    inverse, pad_x, pad_y = transform
    out = {}
    for key, value in points.items():
        m = inverse @ np.array([value[0], value[1], 1.0])
        out[key] = [int(round(m[0])) - pad_x, int(round(m[1])) - pad_y]
    return out


CLASSES = ('short_sleeved_shirt', 'long_sleeved_shirt', 'short_sleeved_outwear',
           'long_sleeved_outwear', 'vest', 'sling', 'shorts', 'trousers', 'skirt',
           'short_sleeved_dress', 'long_sleeved_dress', 'vest_dress', 'sling_dress')


def decode_instances(outputs, meta):
    """Pinned YOLOv8-seg: xywh, 13 scores, 32 prototype coefficients per anchor."""
    from plugins.vision_runtime import undo_letterbox
    rows, proto = sorted(outputs, key=lambda a: a.ndim)
    if rows.shape != (1, 49, 8400) or proto.shape != (1, 32, 160, 160):
        raise ValueError('Unexpected garment segmentation model layout')
    rows = rows[0].T
    scores = rows[:, 4:17].max(axis=1)
    keep = scores >= .1
    rows, scores = rows[keep], scores[keep]
    if not len(rows):
        return []
    classes = rows[:, 4:17].argmax(axis=1)
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    offsets = boxes.copy()
    offsets[:, :2] += classes[:, None] * 2048
    indices = np.asarray(cv2.dnn.NMSBoxes(offsets.tolist(), scores.tolist(), .1, .7)).ravel()
    boxes[:, 2:] += boxes[:, :2]
    mapped = undo_letterbox(boxes, meta)
    objects = []
    for i in indices[:100]:
        objects.append(dict(category=CLASSES[classes[i]], confidence=round(float(scores[i]), 4),
                            bbox_xyxy=np.rint(mapped[i]).astype(int).tolist(), contour_px=[]))
    selected = [i for i, obj in enumerate(objects) if obj['confidence'] >= .6]
    if len(selected) == 1 and objects[selected[0]]['category'] == CLASSES[0]:
        # Only this mask is consumed by the landmark path. Crop in prototype space.
        i = indices[selected[0]]
        mask = (rows[i, 17:] @ proto[0].reshape(32, -1)).reshape(160, 160)
        x1, y1, x2, y2 = boxes[i] / 4
        yy, xx = np.ogrid[:160, :160]
        mask[(xx < x1) | (xx >= x2) | (yy < y1) | (yy >= y2)] = 0
        binary = (cv2.resize(mask, (640, 640)) > 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
            pts = (contour - [meta.pad_x, meta.pad_y]) / meta.scale
            pts = np.clip(np.rint(pts), 0, [meta.orig_w-1, meta.orig_h-1])
            objects[selected[0]]['contour_px'] = pts.astype(int).tolist()
    return objects


class GarmentDetector:
    def __init__(self, session):
        self.model = session

    def detect(self, frame):
        h, w = frame.shape[:2]
        from plugins.vision_runtime import letterbox, to_blob
        canvas, meta = letterbox(frame, 640, 640)
        outputs = self.model.run(None, {'images': to_blob(canvas, np.float32)})
        data = {"image_size": [w, h], "status": "no_detection",
                "candidates_px": {}, "references_px": {}, "collar_px": None,
                "rotation_deg": 0.0, "objects": decode_instances(outputs, meta)}
        selected = [obj for obj in data["objects"] if obj["confidence"] >= .6]
        if len(selected) > 1:
            data["status"] = "multiple_detections"
        elif selected and selected[0]["category"] == "short_sleeved_shirt":
            outline = main_outline(selected[0]["contour_px"], w, h)
            data["outline_px"] = outline
            up_frame, up_outline, angle, transform = upright(outline, frame)
            data["rotation_deg"] = round(angle, 2)
            up_h, up_w = up_frame.shape[:2]
            data.update(inspect_outline(up_outline, up_w, up_h))
            if data["status"] == "review_candidates":
                extra, notch = extra_landmarks(up_outline, data["references_px"])
                data["references_px"].update(extra)
                data["collar_px"] = collar_center(
                    up_frame, notch, cv2.boundingRect(np.int32(up_outline))[2])
            data["candidates_px"] = back_project(data.get("candidates_px", {}), transform)
            data["references_px"] = back_project(data.get("references_px", {}), transform)
            if data.get("collar_px"):
                data["collar_px"] = back_project({"collar": data["collar_px"]}, transform)["collar"]
        elif data["objects"]:
            data["status"] = "uncertain_or_other"
        return data
