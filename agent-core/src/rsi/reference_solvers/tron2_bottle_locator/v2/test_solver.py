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


def rgbd(tmp_path, centers, table=-.435, pitch=1.08, night=False, height=.2315):
    """Analytic pinhole intersections with body, shoulder and cap; no renderer."""
    rng = np.random.default_rng(17)
    k = np.array([[465., 0, 320], [0, 465., 240], [0, 0, 1.]])
    c, s = math.cos(pitch), math.sin(pitch)
    t = np.array([[0, -s, c, .13], [-1, 0, 0, .03], [0, -c, -s, .31], [0, 0, 0, 1]])
    v, u = np.indices((480, 640))
    rays = t[:3, :3] @ np.linalg.inv(k)
    dx, dy, dz = (r[0]*u + r[1]*v + r[2] for r in rays)
    ox, oy, oz = t[:3, 3]
    z = (table-oz) / dz
    color = np.full(z.shape, 170, dtype=np.uint8)
    for x, y in centers:
        a = dx*dx + dy*dy
        b = dx*(ox-x) + dy*(oy-y)
        for r, top, value in [(.0315, .166, 108), (.025, .19, 95), (.015, height, 230)]:
            disc = b*b - a*((ox-x)**2 + (oy-y)**2 - r*r)
            near = (-b-np.sqrt(np.maximum(disc, 0))) / a
            far = (-b+np.sqrt(np.maximum(disc, 0))) / a
            hit = np.maximum(near, (table + top - oz) / dz)
            mask = (disc >= 0) & (hit < z) & (hit <= far)
            z[mask] = hit[mask]
            color[mask] = value
    z += rng.normal(0, .0005, z.shape)
    z[rng.random(z.shape) < .025] = np.nan
    path = tmp_path / "frame.png"
    depth = tmp_path / "depth.npy"
    Image.fromarray(color // (3 if night else 1)).convert("RGB").save(path)
    np.save(depth, z.astype("f"))
    return {"frame": {"path": str(path), "depth_path": str(depth)}, "low_table_z_m": table,
            "calibration": {"K": k.tolist(), "T_base_from_cam": t.tolist()}}


@pytest.mark.parametrize("xy,table,pitch,night", [
    ((.34, .0), -.435, 1.08, True), ((.47, .22), -.435, 1.08, False),
    ((.41, .09), -.435, 1.24, False), ((.62, .1), -.1445, .68, True),
    ((.66, .18), -.1445, 1.05, False),
 ])
def test_metric_surface_fit(tmp_path, xy, table, pitch, night):
    data = rgbd(tmp_path, [xy], table, pitch, night)
    hit = solve(data)
    assert math.dist(hit["target_pose"], [*xy, table+.2315/2]) < .0025
    assert hit["bottle_radius_m"] == pytest.approx(.032, abs=.002)
    assert hit["bottle_height_m"] == pytest.approx(.2315, abs=.003)
    assert hit["depth_fused"] and hit["rim_contrast"] >= 9 and .65 < hit["confidence"] <= 1
    assert hit["height_prior"] == (pitch == 1.05)


def test_rgbd_ambiguity_and_roi(tmp_path):
    data = rgbd(tmp_path, [(.40, .03), (.43, .18)])
    with pytest.raises(ValueError, match="ambiguous"):
        solve(data)
    hit = solve(dict(data, roi_xy_m=[[.39,.46],[.11,.2]]))
    assert math.dist(hit["target_pose"][:2], [.43,.18]) < .002
    with pytest.raises(ValueError, match="no supported"):
        solve(dict(data, roi_xy_m=[.31,.06,.35,.14]))


def test_rgbd_rejects_flat_color_short_objects_or_wrong_shape(tmp_path):
    data = rgbd(tmp_path, [(.42, .08)], height=.199)
    with pytest.raises(ValueError, match="no supported"):
        solve(data)
    data = rgbd(tmp_path, [(.42, .08)])
    Image.new("RGB", (640, 480), "gray").save(data["frame"]["path"])
    with pytest.raises(ValueError, match="no supported"):
        solve(data)
    np.save(data["frame"]["depth_path"], np.ones((480, 320)))
    with pytest.raises(ValueError, match="aligned"):
        solve(data)
