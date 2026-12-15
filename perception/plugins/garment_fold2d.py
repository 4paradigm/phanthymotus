"""Image-only fold planning. Image left/right, collar up. No robot interface.

Migrated from the Franka garment review pipeline. does not yet publish a
calibrated RGB-D pair, so plans stay in pixels and are never executable.
"""
import cv2
import numpy as np

STAGES = ("flat", "video_flat", "right_in", "left_in", "both_in")


def reflect(point, line):
    a, b = np.asarray(line, float)
    t = b-a
    if t@t < 1:
        raise ValueError("degenerate fold line")
    p = np.asarray(point, float)
    return 2*(a+t*((p-a)@t)/(t@t))-p


def torso(mask):
    _, y, w, h = cv2.boundingRect(mask)
    if h < 80 or w < 60:
        raise ValueError("missing torso")
    # Clear the lower cuff edge of foreshortened shirts before sampling sides.
    rows = np.arange(y+int(.59*h), y+int(.78*h))
    band = mask[rows]
    if not band.any(axis=1).all():
        raise ValueError("incomplete torso")
    lo = band.argmax(1)
    hi = mask.shape[1]-1-band[:, ::-1].argmax(1)
    if np.median(hi-lo) < .32*w or max(np.std(lo), np.std(hi)) > .04*w:
        raise ValueError("unstable sides")
    return int(np.median(lo)), int(np.median(hi)), y, h


def plan(mask, stage, points, complete=True, clear=False):
    """Return review-only pixel moves for the requested fold stage."""
    if stage not in STAGES:
        raise ValueError("unknown fold stage")
    lo, hi, y, h = torso(mask)
    mid = (lo+hi)/2
    if stage != "both_in":
        left = stage in ("flat", "right_in")
        name = ("left" if left else "right")+"_sleeve_tip"
        if name not in points:
            raise ValueError("missing cuff")
        u, v = points[name]
        x = lo if left else hi
        if not (0 < v-y < .5*h and (u < x if left else u > x)):
            raise ValueError("cuff outside expected region")
        line = [[x, y], [x, y+int(.47*h)]]
        pairs = [(name, [u, v])]
    else:
        if not complete or not all(k in points for k in ("left_hem", "right_hem")):
            raise ValueError("need full hem and upper boundary")
        pairs = [(k, points[k]) for k in ("left_hem", "right_hem")]
        if not pairs[0][1][0] < mid < pairs[1][1][0] or any(p[1] < y+.9*h for _, p in pairs):
            raise ValueError("invalid hem")
        line = [[lo, y+round(.55*h)], [hi, y+round(.55*h)]]
    moves = []
    for key, p in pairs:
        q = np.rint(reflect(p, line)).astype(int).tolist()
        for i, j in (p, q):
            if not (0 <= i < mask.shape[1] and 0 <= j < mask.shape[0]):
                raise ValueError("outside frame")
        if not cv2.dilate(mask, np.ones((11, 11), np.uint8))[p[1], p[0]]:
            raise ValueError("point off garment")
        if not lo <= q[0] <= hi or not mask[q[1], q[0]]:
            raise ValueError("target outside torso")
        moves.append(dict(feature=key, from_px=list(p), to_px=q))
    return dict(stage_assumed=stage, fold_line_px=line, moves=moves, complete=complete,
                visibility_checked=clear, preview_only=True, robot_command=None)


def plan_from_outline(outline_px, points_px, image_size, stage="flat"):
    """Rasterise the detected outline and plan one review-only fold stage."""
    pts = np.int32(outline_px).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("missing outline")
    w, h = image_size
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return plan(mask, stage, points_px)
