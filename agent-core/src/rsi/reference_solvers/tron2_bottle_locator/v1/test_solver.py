"""Synthetic projections, never hardware or network input."""
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from solver import solve


def scene(tmp_path, pitch=.78, yaw=0., blue=True, offsets=(.02,)):
    # Project a 23 cm bottle, clear white interior and just its rim/sides visible.
    k = np.array([[480, 0, 320], [0, 480, 240], [0, 0, 1]])
    c, s = math.cos(pitch), math.sin(pitch)
    a, b = math.cos(yaw), math.sin(yaw)
    t = np.array([[b, -a*s, a*c, 0], [-a, -b*s, b*c, 0], [0, -c, -s, .23], [0, 0, 0, 1]])

    def pixel(y, z):
        p = k @ t[:3, :3].T @ ([.56, y, z] - t[:3, 3])
        return [round(float(x / p[2])) for x in p[:2]]

    frame = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(frame)
    for y in offsets:
        u, base = pixel(y, -.435)
        v, top = pixel(y, -.205)
        draw.polygon([(u-18, base), (u+18, base), (v+18, top+12), (v+8, top),
                      (v-8, top), (v-18, top+12)], outline="#555555", width=3)
        if blue:
            draw.rectangle((v-8, top, v+8, top+10), fill="blue")
    path = tmp_path / "desk.jpg"
    frame.save(path, quality=95)
    return {"frame": {"path": str(path)}, "calibration": {"K": k.tolist(), "T_base_from_cam": t.tolist()}}


@pytest.mark.parametrize("pitch,yaw,cap", [(.78, 0, True), (.9, .09, True), (.68, -.06, False)])
def test_plane_survives_depth_holes_and_view_change(tmp_path, pitch, yaw, cap):
    args = scene(tmp_path, pitch, yaw, cap)
    hit = solve(dict(args, roi_xy_m=[[.48, .65], [-.1, .1]], depth_stats={"median_m": 0}))
    assert hit["target_pose"] == pytest.approx([.56, .02, -.32], abs=.018)
    assert hit["bottle_radius_m"] == pytest.approx(.032, abs=.008)
    assert not hit["depth_fused"] and hit["base_pixel"][1] > hit["top_pixel"][1]


def test_depth_requires_support_and_agreement(tmp_path):
    data = scene(tmp_path)
    for depth, valid in ((.865, True), (1.6, False), (0, False)):
        data["depth_stats"] = {"median_m": depth, "valid_fraction": .9}
        assert solve(data)["depth_fused"] is valid


def test_head_angles_need_the_optical_mount(tmp_path):
    data = scene(tmp_path)
    cal = data["calibration"]
    camera = np.asarray(cal.pop("T_base_from_cam"))
    cal["head_q"] = [.4, 0.]
    with pytest.raises(ValueError, match="mount"):
        solve(data)
    c, s = math.cos(.4), math.sin(.4)
    head = np.array([[c, 0, s, .09756], [0, 1, 0, .03009], [-s, 0, c, .36615], [0, 0, 0, 1]])
    cal["T_head_from_cam"] = (np.linalg.inv(head) @ camera).tolist()
    assert solve(data)["target_pose"] == pytest.approx([.56, .02, -.32], abs=.018)


def test_ambiguous_targets_require_roi(tmp_path):
    data = scene(tmp_path, offsets=(.02, -.1))
    with pytest.raises(ValueError, match="ambiguous"):
        solve(data)
    assert solve(dict(data, roi_xy_m=[[.48, .65], [-.05, .05]]))["target_pose"][1] > 0


def test_wrong_roi_and_missing_object_fail_closed(tmp_path):
    data = scene(tmp_path)
    with pytest.raises(ValueError):
        solve(dict(data, roi_xy_m=[1, 1, 2, 2]))
    Image.new("RGB", (640, 480), "white").save(data["frame"]["path"])
    with pytest.raises(ValueError):
        solve(data)


@pytest.mark.parametrize("body", [(28, 82, 190), (185, 22, 48)])
def test_oblique_cylinder_rejects_ochre_clutter(tmp_path, body):
    pitch = .94
    c, s = math.cos(pitch), math.sin(pitch)
    k = np.array([[480, 0, 320], [0, 480, 240], [0, 0, 1]])
    t = np.array([[0, -s, c, 0], [-1, 0, 0, 0], [0, -c, -s, .32], [0, 0, 0, 1]])
    frame = Image.new("RGB", (640, 480), "#dddddd")
    draw = ImageDraw.Draw(frame)
    draw.line([(0, 225), (639, 205)], fill="#444444", width=9)

    def cylinder(y, fill):
        # Project both circular rims and the connecting cylinder surface.
        rims = []
        for z in (-.435, -.205):
            ring = []
            for a in np.linspace(0, 2*math.pi, 81):
                point = [.51 + .034*math.cos(a), y + .034*math.sin(a), z]
                p = k @ t[:3, :3].T @ (point - t[:3, 3])
                ring.append(tuple(round(float(x/p[2])) for x in p[:2]))
            draw.polygon(ring, fill)
            rims.append(ring)
        base, top = rims
        for i in range(len(base)-1):
            draw.polygon([base[i], base[i+1], top[i+1], top[i]], fill)

    cylinder(.085, body)
    cylinder(-.115, (191, 132, 34))
    path = tmp_path / "oblique.jpg"
    frame.save(path, quality=95)
    data = {"frame": {"path": str(path)}, "calibration": {"K": k.tolist(), "T_base_from_cam": t.tolist()}}
    hit = solve(dict(data, roi_xy_m=[.42, -.20, .60, .18]))
    assert math.dist(hit["target_pose"], [.51, .085, -.32]) < .012
    assert hit["bottle_radius_m"] == pytest.approx(.034, abs=.005)
    with pytest.raises(ValueError, match="no supported"):
        solve(dict(data, roi_xy_m=[[.42, .60], [-.20, -.05]]))
