"""Plan in a saved occupancy grid. All public coordinates are in its map frame."""
import base64
import binascii
from functools import lru_cache
import heapq
import math
import zlib

import numpy as np


# 4M cells (~100 m x 100 m at 0.05 m/cell) bounds Jetson EDT memory/latency.
_MAX_CELLS = 4 * 1024 * 1024
_MAX_AXIS = 4096
# Bound the pure-Python 1D fallback used only for unbounded/huge-radius calls
# when neither scipy nor cv2 is installed. Normal NavigationMap construction
# uses the vectorized NumPy bounded EDT below, which handles full-size maps.
_MAX_PYTHON_EDT_CELLS = 250_000
_MAX_NUMPY_BOUNDED_RADIUS = 128
_STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
_STEP_ANGLES = tuple(math.atan2(dy, dx) for dx, dy in _STEPS)
_STEP_LEN = tuple(math.sqrt(2.0) if (dx and dy) else 1.0 for dx, dy in _STEPS)


def _build_turn_table():
    table = []
    for a in _STEP_ANGLES:
        row = []
        for b in _STEP_ANGLES:
            diff = abs(math.atan2(math.sin(b - a), math.cos(b - a)))
            if diff < 0.2:
                row.append(0.0)
            elif diff < 1.0:
                row.append(0.25)
            elif diff < 1.9:
                row.append(1.0)
            elif diff < 2.7:
                row.append(1.8)
            else:
                row.append(2.5)
        table.append(tuple(row))
    return tuple(table)


_TURN_FACTOR = _build_turn_table()


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite map coordinate or dimension")
    return value


def _integer(value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid map revision or dimensions")
    return value


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing map, frame or place name")
    return value


def _edt_1d(f):
    """Exact 1D squared Euclidean distance transform (Felzenszwalb-Huttenlocher)."""
    n = len(f)
    v = [0] * n
    z = [0.] * (n + 1)
    k = 0
    z[0] = -math.inf
    z[1] = math.inf
    for q in range(1, n):
        fq = float(f[q])
        r = v[k]
        s = ((fq + q * q) - (float(f[r]) + r * r)) / (2. * (q - r))
        while s <= z[k]:
            k -= 1
            r = v[k]
            s = ((fq + q * q) - (float(f[r]) + r * r)) / (2. * (q - r))
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = math.inf
    out = np.empty(n, dtype=np.float32)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d = q - v[k]
        out[q] = d * d + float(f[v[k]])
    return out


def _numpy_bounded_edt_sq(blocked, r_cap):
    """Exact vectorized NumPy 2D squared EDT for distances <= r_cap cells.

    Cells strictly farther than r_cap from every blocked cell return > r_cap^2.
    """
    h, w = blocked.shape
    cap_sq = np.float32((r_cap + 1) * (r_cap + 1))
    g = np.full((h, w), cap_sq, dtype=np.float32)
    dy_max = min(r_cap, h - 1)
    for dy in range(dy_max, 0, -1):
        d2 = np.float32(dy * dy)
        g[dy:][blocked[:-dy]] = d2
        g[:-dy][blocked[dy:]] = d2
    g[blocked] = np.float32(0.)
    out = g.copy()
    dx_max = min(r_cap, w - 1)
    for dx in range(1, dx_max + 1):
        d2 = np.float32(dx * dx)
        np.minimum(out[:, dx:], g[:, :-dx] + d2, out=out[:, dx:])
        np.minimum(out[:, :-dx], g[:, dx:] + d2, out=out[:, :-dx])
    return out


def _edt_sq(blocked, max_radius=None):
    """Exact 2D squared Euclidean distance (in cells^2) to the nearest blocked cell center."""
    h, w = blocked.shape
    if not blocked.any():
        return np.full((h, w), np.inf, dtype=np.float32)
    try:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(~blocked)
        return (dist * dist).astype(np.float32, copy=False)
    except ImportError:
        pass
    try:
        import cv2
        dist = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return (dist * dist).astype(np.float32, copy=False)
    except ImportError:
        pass
    if max_radius is not None:
        r_cap = max(1, int(math.ceil(max_radius)) + 2)
        if r_cap <= _MAX_NUMPY_BOUNDED_RADIUS:
            return _numpy_bounded_edt_sq(blocked, r_cap)
    if h * w > _MAX_PYTHON_EDT_CELLS:
        raise ValueError(
            "navigation map is too large for pure-Python distance transform; "
            "install scipy or opencv (cv2)"
        )
    inf = np.float32(1e9)
    tmp = np.where(blocked, np.float32(0.), inf)
    for x in range(w):
        if blocked[:, x].any():
            tmp[:, x] = _edt_1d(tmp[:, x])
    out = np.empty((h, w), dtype=np.float32)
    for y in range(h):
        out[y, :] = _edt_1d(tmp[y, :])
    return out


class NavigationMap:
    def __init__(self, payload, radius_m, tracking_margin_m=0., *, half_length_m=None, half_width_m=None,
                 vx_max=0.4, wz_max=0.8, omnidirectional=False):
        if not isinstance(payload, dict) or payload.get("schema") != "motus.navigation_map/1":
            raise ValueError("invalid navigation map schema")
        self.map_id = _name(payload.get("map_id"))
        self.frame_id = _name(payload.get("frame_id"))
        _name(payload.get("segment_id"))
        self.revision = _integer(payload.get("revision"), 1)
        self.width = _integer(payload.get("width"), 1)
        self.height = _integer(payload.get("height"), 1)
        if self.width > _MAX_AXIS or self.height > _MAX_AXIS:
            raise ValueError("navigation map axis exceeds the dimension limit")
        size = self.width * self.height
        if size > _MAX_CELLS:
            raise ValueError("navigation map exceeds the cell limit")
        self.resolution = _number(payload.get("resolution_m"))
        if self.resolution <= 0 or _number(radius_m) <= 0:
            raise ValueError("resolution and footprint radius must be positive")
        self._radius = radius_m / self.resolution + 1e-10  # Treat tangency as collision.
        if _number(tracking_margin_m) < 0:
            raise ValueError("tracking margin must be nonnegative")
        self._preferred_radius = self._radius + tracking_margin_m / self.resolution
        self._rect = None
        if half_length_m is not None or half_width_m is not None:
            length, width = _number(half_length_m), _number(half_width_m)
            base_radius = math.hypot(length, width)
            if min(length, width) <= 0 or radius_m < base_radius:
                raise ValueError("invalid chassis footprint or safety radius")
            self._rect = (length / self.resolution, width / self.resolution)
            self._padding = (radius_m - base_radius) / self.resolution + 1e-10
        # Narrowest straight-passable half-width vs full rotation envelope.
        self._inscribed_radius = (
            min(self._rect[0], self._rect[1]) if self._rect is not None else self._radius
        )
        # Equivalent cell cost of a 90-degree heading change derived from chassis
        # kinematics: differential-drive robots (vy=0) pay a larger deceleration/
        # turn time cost than omnidirectional bases.
        vx = max(0.1, float(vx_max) if type(vx_max) in (int, float) and math.isfinite(vx_max) else 0.4)
        wz = max(0.2, float(wz_max) if type(wz_max) in (int, float) and math.isfinite(wz_max) else 0.8)
        turn_scale = 0.25 if omnidirectional else 0.60
        self._turn_cost_90 = max(0.5, min(3.0, turn_scale * (vx / wz) / self.resolution))
        origin = payload.get("origin")
        if not isinstance(origin, dict):
            raise ValueError("invalid map origin")
        self._x, self._y, yaw = (_number(origin.get(k)) for k in ("x", "y", "yaw"))
        self._yaw = yaw
        self._cos, self._sin = math.cos(yaw), math.sin(yaw)
        data = payload.get("cells")
        if not isinstance(data, str):
            raise ValueError("missing encoded navigation grid")
        try:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(base64.b64decode(data, validate=True), size + 1)
        except (binascii.Error, zlib.error) as exc:
            raise ValueError("corrupt navigation grid") from exc
        if not decoder.eof or decoder.unused_data or len(raw) != size:
            raise ValueError("grid payload does not match dimensions")
        cells = np.frombuffer(raw, dtype=np.int8).reshape(self.height, self.width)
        if not ((cells == -1) | (cells == 0) | (cells == 100)).all():
            raise ValueError("invalid occupancy value")
        self._cells = cells
        self._blocked = cells != 0
        max_edt_r = max(self._preferred_radius, self._radius)
        self._edt_sq = _edt_sq(self._blocked, max_radius=max_edt_r)
        # Distance specifically to solid occupied walls (cells >= 50) distinguishes
        # physically impassable narrow gaps from partially mapped doorway edges.
        self._occ_edt_sq = _edt_sq(cells >= 50, max_radius=max_edt_r)
        self._occ_dist = np.sqrt(np.maximum(np.float32(0.0), self._occ_edt_sq))
        inscribed = max(1e-3, self._inscribed_radius)
        pref = max(inscribed + 1e-3, self._preferred_radius)
        band = max(1e-6, pref - inscribed)
        d_free = np.sqrt(np.maximum(np.float32(0.0), self._edt_sq))
        d_occ = self._occ_dist
        # Three-tier passability + travel-time cost for free cells:
        # 1) d_free >= pref: full-speed corridor center (1.0x)
        # 2) inscribed <= d_occ & d_free < pref: passable with speed taper (1.0..4.5x)
        # 3) d_occ < inscribed: physically narrower than chassis half-width (60..120x),
        #    strongly steering A* to wider passages while remaining << solid wall (2000x)
        #    so wall-hugging starts or single map specks never deadlock.
        closeness = np.clip((pref - d_free) / band, 0.0, 1.0)
        speed_cost = np.float32(1.0) + np.float32(3.5) * closeness * closeness
        narrow_wall_cost = np.float32(60.0) + np.float32(60.0) * np.clip(
            np.float32(1.0) - d_occ / np.float32(inscribed), 0.0, 1.0
        )
        free_cost = np.where(d_occ < np.float32(inscribed), narrow_wall_cost, speed_cost)
        # Unknown cells within ~0.8 m of mapped free space (and not touching an
        # occupied wall) represent short depth-mapping gaps inside real corridors
        # (4.5x) rather than deep unexplored rooms (14.0x).
        gap_r = max(2, int(round(0.8 / self.resolution)))
        free_dist_sq = _edt_sq(cells == 0, max_radius=gap_r)
        occ_adj = self._occ_edt_sq <= np.float32(1.0)
        unk_cost = np.where(
            (free_dist_sq <= np.float32(gap_r * gap_r)) & (~occ_adj),
            np.float32(4.5),
            np.float32(14.0),
        )
        soft_cost = np.where(
            cells >= 50,
            np.float32(2000.0),
            np.where(cells < 0, unk_cost, free_cost),
        )
        self._soft_base_cost = soft_cost.astype(np.float32, copy=False).ravel().tolist()
        self._occ_dist_flat = self._occ_dist.ravel().tolist()
        places = payload.get("places")
        if not isinstance(places, list):
            raise ValueError("invalid navigation map places")
        self.places = {}
        for place in places:
            if not isinstance(place, dict):
                raise ValueError("invalid place")
            name = _name(place.get("name"))
            if name in self.places:
                raise ValueError("ambiguous place name")
            entry = {"name": name, "x": _number(place.get("x")), "y": _number(place.get("y"))}
            if "yaw" in place:
                entry["yaw"] = _number(place["yaw"])
            self.places[name] = entry

    def _grid(self, point):
        x, y = point
        x, y = _number(x) - self._x, _number(y) - self._y
        return ((self._cos*x + self._sin*y) / self.resolution,
                (-self._sin*x + self._cos*y) / self.resolution)

    def _world(self, point):
        x, y = point
        return (self._x + self.resolution * (self._cos*x - self._sin*y),
                self._y + self.resolution * (self._sin*x + self._cos*y))

    def _clear(self, a, b, radius, points=None, *, static_map=True):
        """Check a whole swept disk against closed unit cells and/or live points in grid coordinates."""
        ax, ay = a
        bx, by = b
        r = radius
        xmin, xmax = min(ax, bx), max(ax, bx)
        ymin, ymax = min(ay, by), max(ay, by)
        if static_map and (xmin <= r or ymin <= r or xmax >= self.width-r or ymax >= self.height-r):
            return False
        dx, dy = bx-ax, by-ay
        length2 = dx*dx + dy*dy
        if points is not None and len(points):
            x, y = points[:, 0]-ax, points[:, 1]-ay
            t = np.clip((x*dx + y*dy) / length2, 0., 1.) if length2 else 0.
            if (((x-t*dx)**2 + (y-t*dy)**2) <= r*r).any():
                return False
        if not static_map:
            return True
        left, bottom = math.ceil(xmin-r)-1, math.ceil(ymin-r)-1
        row, col = np.nonzero(self._blocked[bottom:math.floor(ymax+r)+1,
                                            left:math.floor(xmax+r)+1])
        if not len(col):
            return True
        cx, cy = col + (left+.5), row + (bottom+.5)
        # A square expanded by a disk consists of two face strips and four
        # corner disks. Test each strip on the x, y and segment-normal axes.
        for hx, hy in ((.5+r, .5), (.5, .5+r)):
            overlaps = ((cx+hx >= xmin) & (cx-hx <= xmax) &
                        (cy+hy >= ymin) & (cy-hy <= ymax) &
                        (abs((cx-ax)*dy - (cy-ay)*dx) <= hx*abs(dy) + hy*abs(dx)))
            if overlaps.any():
                return False
        for ox, oy in ((-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5)):
            x, y = cx + ox - ax, cy + oy - ay
            t = np.clip((x*dx + y*dy) / length2, 0., 1.) if length2 else 0.
            if (((x-t*dx)**2 + (y-t*dy)**2) <= r*r).any():
                return False
        return True

    def _rectangle_clear(self, a, b, heading, extra=0., points=None, *, static_map=True):
        """Sweep a fixed rectangle along a chord, with isotropic clearance.

        The swept polygon's separating axes are the grid axes, the chassis
        axes and the chord normal. Expanding each projection by the padding
        conservatively includes the rounded corners of the padded footprint.
        """
        length, width = self._rect
        c, s = math.cos(heading), math.sin(heading)
        padding = self._padding + extra
        rx = length*abs(c) + width*abs(s) + padding
        ry = length*abs(s) + width*abs(c) + padding
        ax, ay = a
        bx, by = b
        xmin, xmax = min(ax, bx)-rx, max(ax, bx)+rx
        ymin, ymax = min(ay, by)-ry, max(ay, by)+ry
        if static_map:
            if xmin <= 0 or ymin <= 0 or xmax >= self.width or ymax >= self.height:
                return False
            left, bottom = math.ceil(xmin)-1, math.ceil(ymin)-1
            rows, cols = np.nonzero(self._blocked[bottom:math.floor(ymax)+1,
                                                  left:math.floor(xmax)+1])
            cx, cy = cols + (left + .5), rows + (bottom + .5)
            half_cell = .5
        else:
            cx = np.empty(0, dtype=np.float64)
            cy = np.empty(0, dtype=np.float64)
            half_cell = 0.
        if points is not None and len(points):
            px, py = points.T
            near = (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)
            if near.any():
                # Depth samples have no grid quantization. Preserve their actual
                # position through narrow openings and include the same padding.
                if static_map:
                    half_cell = np.r_[np.full(len(cx), .5), np.zeros(near.sum())]
                cx, cy = np.r_[cx, px[near]], np.r_[cy, py[near]]
        if not len(cx):
            return True
        dx, dy = bx-ax, by-ay
        cx, cy = cx - (ax+bx)/2, cy - (ay+by)/2
        overlap = np.ones(len(cx), dtype=bool)
        # The crop already tests the grid x/y axes, including boundary contact.
        for nx, ny in ((c, s), (-s, c), (-dy, dx)):
            limit = (length*abs(nx*c + ny*s) + width*abs(-nx*s + ny*c)
                     + .5*abs(nx*dx + ny*dy) + half_cell*(abs(nx)+abs(ny))
                     + padding*math.hypot(nx, ny))
            overlap &= abs(cx*nx + cy*ny) <= limit
        return not overlap.any()

    def _motion_clear(self, pos, heading, vx, vy, wz, duration, waypoint=None, points=None, *, static_map=True):
        # Each interval uses the exact constant-twist endpoint. Bound the
        # centre arc's deviation from its chord by max_acceleration * dt² / 8,
        # and the corner rotation about the midpoint yaw by its chord length.
        steps = max(1, math.ceil(abs(wz*duration)/math.radians(5)))
        dt = duration / steps
        half_turn = wz*dt/2
        chord_time = dt * (math.sin(half_turn)/half_turn if half_turn else 1.)
        sagitta = math.hypot(vx, vy) * abs(wz) * dt*dt/8
        corner = 2*self._radius * math.sin(abs(half_turn)/2)
        for _ in range(steps):
            mid = heading + half_turn
            c, s = math.cos(mid), math.sin(mid)
            end = (pos[0] + chord_time*(vx*c - vy*s), pos[1] + chord_time*(vx*s + vy*c))
            clear = self._clear(pos, end, self._radius + sagitta, points, static_map=static_map)
            if not clear and self._rect is not None:
                clear = self._rectangle_clear(pos, end, mid, sagitta + corner, points, static_map=static_map)
            if not clear:
                return False
            pos, heading = end, heading + 2*half_turn
        return (not static_map or waypoint is None or (vx == 0 and vy == 0)
                or self._approach_clear(pos, waypoint, heading))

    def motion_clear(self, pose, twist, duration_s, *, waypoint=None, body_points=None, static_map=True):
        """Sweep the held twist against the map and/or body-frame (forward, left) points."""
        x, y, yaw = pose
        vx, vy, wz = (_number(v) for v in twist)
        if _number(duration_s) < 0:
            raise ValueError("negative motion duration")
        pos, heading = self._grid((x, y)), _number(yaw) - self._yaw
        points = None
        if body_points is not None and len(body_points):
            c, s = math.cos(heading), math.sin(heading)
            points = body_points @ np.array([[c, s], [-s, c]]) / self.resolution + pos
        return self._motion_clear(pos, heading,
                                  vx/self.resolution, vy/self.resolution, wz, duration_s,
                                  self._grid(waypoint) if waypoint is not None else None, points,
                                  static_map=static_map)

    def _approach_clear(self, a, b, heading):
        if self._clear(a, b, self._radius):
            return True
        if self._rect is None or heading is None:
            return False
        if a == b:
            return self._rectangle_clear(a, b, heading)
        direction = math.atan2(b[1]-a[1], b[0]-a[0])
        turn = math.remainder(direction-heading, 2*math.pi)
        return (self._rectangle_clear(a, b, direction)
                and (self._clear(a, a, self._radius)
                     or self._motion_clear(a, heading, 0., 0., turn, 1.)))

    def segment_clear(self, start, end):
        """Check the swept base footprint between two map-frame positions."""
        return self._clear(self._grid(start), self._grid(end), self._radius)

    def has_margin(self, position, margin_m):
        """Check whether position clears static obstacles by at least radius + margin_m."""
        p = self._grid(position)
        return self._clear(p, p, self._radius + max(0., _number(margin_m)) / self.resolution)

    # Estimated (pending real-robot calibration): max_shift_m=0.35 m snaps a free-cell
    # goal near a wall to the nearest footprint-clear center without leaving the spot.
    def _nearest_clear_goal(self, goal, radius, max_shift_m=.35):
        """Snap a free-cell goal whose safety disk grazes an obstacle to the nearest clear cell."""
        b = self._grid(goal)
        gx, gy = math.floor(b[0]), math.floor(b[1])
        if not (0 <= gx < self.width and 0 <= gy < self.height) or self._blocked[gy, gx]:
            return None
        max_cells = int(math.ceil(max_shift_m / self.resolution))
        candidates = []
        for dy in range(-max_cells, max_cells + 1):
            for dx in range(-max_cells, max_cells + 1):
                nx, ny = gx + dx, gy + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height) or self._blocked[ny, nx]:
                    continue
                cand = (nx + .5, ny + .5)
                dist_m = math.hypot(cand[0] - b[0], cand[1] - b[1]) * self.resolution
                if dist_m <= max_shift_m:
                    candidates.append((dist_m, cand))
        for _, cand in sorted(candidates, key=lambda item: item[0]):
            if self._clear(cand, cand, radius) and self._clear(cand, b, .01):
                return self._world(cand)
        return None

    # Estimated (pending real-robot calibration): max_shift_m=0.20 m absorbs typical
    # localization jitter when the start footprint grazes a static-map obstacle.
    def _nearest_clear_start(self, start, radius, heading=None, max_shift_m=.20, goal=None):
        """Snap a free-cell start whose footprint grazes an obstacle to the nearest clear cell."""
        a = self._grid(start)
        sx, sy = math.floor(a[0]), math.floor(a[1])
        if not (0 <= sx < self.width and 0 <= sy < self.height) or self._blocked[sy, sx]:
            return None
        g = self._grid(goal) if goal is not None else None
        base_goal_m = math.hypot(g[0] - a[0], g[1] - a[1]) * self.resolution if g is not None else 0.
        max_cells = int(math.ceil(max_shift_m / self.resolution))
        candidates = []
        for dy in range(-max_cells, max_cells + 1):
            for dx in range(-max_cells, max_cells + 1):
                nx, ny = sx + dx, sy + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height) or self._blocked[ny, nx]:
                    continue
                cand = (nx + .5, ny + .5)
                dist_m = math.hypot(cand[0] - a[0], cand[1] - a[1]) * self.resolution
                if dist_m <= max_shift_m:
                    score = dist_m
                    if g is not None:
                        cand_goal_m = math.hypot(g[0] - cand[0], g[1] - cand[1]) * self.resolution
                        score += .35 * (cand_goal_m - base_goal_m)
                    candidates.append((score, dist_m, cand))
        for _, _, cand in sorted(candidates, key=lambda item: (item[0], item[1])):
            if not self._clear(a, cand, .01):
                continue
            if self._clear(cand, cand, radius) or (
                self._rect is not None and heading is not None
                and self._rectangle_clear(cand, cand, heading)
            ):
                return self._world(cand)
        return None

    def _escape_ray_ok(self, start_grid, cand_grid):
        """Ensure start -> cand does not cross through a wall into another room.

        Allows leaving an initial occupied edge cell within max(0.15 m, 2 cells)
        of start, but once free space is entered no blocked cell may be crossed.
        """
        ax, ay = start_grid
        bx, by = cand_grid
        dist_cells = math.hypot(bx - ax, by - ay)
        steps = max(2, int(math.ceil(dist_cells * 4.)))
        max_edge_m = max(.15, 2. * self.resolution)
        entered_free = False
        for i in range(1, steps + 1):
            t = i / steps
            px = ax + (bx - ax) * t
            py = ay + (by - ay) * t
            ix, iy = math.floor(px), math.floor(py)
            if not (0 <= ix < self.width and 0 <= iy < self.height):
                return False
            blocked = bool(self._blocked[iy, ix])
            if blocked:
                if entered_free:
                    return False
                if math.hypot(px - ax, py - ay) * self.resolution > max_edge_m:
                    return False
            else:
                entered_free = True
        return entered_free

    # Estimated (pending real-robot calibration): max_escape_m=0.85 m bounds how far
    # the base may step out from a stale obstacle edge before giving up.
    def find_escape_entry(self, start, goal, *, max_escape_m=.85, heading=None):
        """Find the nearest footprint-clear entry cell with a valid path to goal.

        Used only when the robot's current pose grazes or lies inside a stale
        static-map obstacle cell, so the live reactive controller can safely
        turn and walk out into known free space under real-time depth sensing.
        Never bypasses goal validation and never crosses a wall into another room.
        """
        b = self._grid(goal)
        effective_goal = (goal if self._clear(b, b, self._radius)
                          else self._nearest_clear_goal(goal, self._radius))
        if effective_goal is None:
            return None
        a = self._grid(start)
        eg = self._grid(effective_goal)
        base_goal_m = math.hypot(eg[0] - a[0], eg[1] - a[1]) * self.resolution
        sx, sy = math.floor(a[0]), math.floor(a[1])
        max_cells = int(math.ceil(max_escape_m / self.resolution))
        candidates = []
        for dy in range(-max_cells, max_cells + 1):
            ny = sy + dy
            if not (0 <= ny < self.height):
                continue
            for dx in range(-max_cells, max_cells + 1):
                nx = sx + dx
                if not (0 <= nx < self.width) or self._blocked[ny, nx]:
                    continue
                cand = (nx + .5, ny + .5)
                dist_m = math.hypot(cand[0] - a[0], cand[1] - a[1]) * self.resolution
                if dist_m <= max_escape_m:
                    cand_goal_m = math.hypot(eg[0] - cand[0], eg[1] - cand[1]) * self.resolution
                    score = dist_m + .35 * (cand_goal_m - base_goal_m)
                    candidates.append((score, dist_m, cand))
        tried = 0
        for _, _, cand in sorted(candidates, key=lambda item: (item[0], item[1])):
            if not self._clear(cand, cand, self._radius):
                continue
            if not self._escape_ray_ok(a, cand):
                continue
            entry = self._world(cand)
            tried += 1
            try:
                path = self._plan(entry, effective_goal, self._radius)
                return entry, path
            except ValueError:
                if tried >= 32:
                    break
        return None

    def plan(self, start, goal, start_yaw=None):
        """Return a line-of-sight-checked polyline with the exact endpoints."""
        heading = None if start_yaw is None else _number(start_yaw) - self._yaw
        if self._preferred_radius > self._radius:
            try:
                return self._plan(start, goal, self._preferred_radius)
            except ValueError:
                # A narrow passage or endpoint may fit only the base envelope.
                pass

        def solve(s, g):
            try:
                return self._plan(s, g, self._radius)
            except ValueError:
                if self._rect is not None and heading is not None:
                    return self._oriented_path(s, g, heading)
                raise

        try:
            return solve(start, goal)
        except ValueError as err:
            b = self._grid(goal)
            snapped_goal = (self._nearest_clear_goal(goal, self._radius)
                            if not self._clear(b, b, self._radius) else None)
            if snapped_goal is not None:
                try:
                    return solve(start, snapped_goal)
                except ValueError:
                    pass
            a = self._grid(start)
            start_clear = (self._clear(a, a, self._radius)
                           or (self._rect is not None and heading is not None
                               and self._rectangle_clear(a, a, heading)))
            snapped_start = (self._nearest_clear_start(start, self._radius, heading=heading, goal=goal)
                             if not start_clear else None)
            if snapped_start is not None:
                for g in (goal, snapped_goal):
                    if g is None:
                        continue
                    try:
                        return solve(snapped_start, g)
                    except ValueError:
                        pass
            raise err

    def _plan(self, start, goal, radius):
        a, b = self._grid(start), self._grid(goal)
        if not self._clear(a, a, radius) or not self._clear(b, b, radius):
            raise ValueError("start or goal footprint is outside known free space")
        if self._clear(a, b, radius):
            return [tuple(start), tuple(goal)]
        safe_r = self._preferred_radius if self._preferred_radius > radius else radius
        source = (math.floor(a[0]), math.floor(a[1]))
        target = (math.floor(b[0]), math.floor(b[1]))

        def center(node):
            return node[0] + .5, node[1] + .5

        if not self._clear(a, center(source), radius) or not self._clear(center(target), b, radius):
            raise ValueError("endpoint has no safe connection to its grid cell")

        hi_sq = (radius + .71) ** 2
        lo_sq = max(0., radius - .01) ** 2
        safe_sq = safe_r * safe_r
        band = max(1e-6, safe_r - radius)
        w_lim, h_lim = self.width - radius, self.height - radius
        edt = self._edt_sq

        @lru_cache(maxsize=None)
        def walkable(x, y):
            if not (0 <= x < self.width and 0 <= y < self.height):
                return False
            px, py = x + .5, y + .5
            if px <= radius or py <= radius or px >= w_lim or py >= h_lim:
                return False
            d2 = float(edt[y, x])
            if d2 > hi_sq:
                return True
            if d2 < lo_sq:
                return False
            return self._clear((px, py), (px, py), radius)

        costs, parents = {source: 0.}, {}
        queue = [(0., 0., source)]
        while queue:
            _, cost, node = heapq.heappop(queue)
            if node == target:
                break
            if cost != costs[node]:
                continue
            x, y = node
            for dx, dy in _STEPS:
                nxt = (x+dx, y+dy)
                step = math.sqrt(2) if dx and dy else 1.
                if cost + step >= costs.get(nxt, math.inf) or not walkable(*nxt):
                    continue
                # Between adjacent centers, every grid square is nearest to
                # one of the rectangle's corners. Check the other two too.
                if dx and dy and not (walkable(x+dx, y) and walkable(x, y+dy)):
                    continue
                if safe_r > radius:
                    d2 = float(edt[nxt[1], nxt[0]])
                    if d2 < safe_sq:
                        closeness = max(0., min(1., (safe_r - math.sqrt(d2)) / band))
                        step *= 1. + 3. * closeness * closeness
                new_cost = cost + step
                if new_cost >= costs.get(nxt, math.inf):
                    continue
                costs[nxt], parents[nxt] = new_cost, node
                hx, hy = abs(nxt[0]-target[0]), abs(nxt[1]-target[1])
                heuristic = max(hx, hy) + (math.sqrt(2)-1) * min(hx, hy)
                heapq.heappush(queue, (new_cost + heuristic, new_cost, nxt))
        else:
            raise ValueError("no footprint-safe route in known free space")

        nodes = [target]
        while nodes[-1] != source:
            nodes.append(parents[nodes[-1]])
        points = [a] + [center(node) for node in reversed(nodes)] + [b]

        if safe_r > radius:
            def _point_clearance(p):
                ix = min(self.width - 1, max(0, int(math.floor(p[0]))))
                iy = min(self.height - 1, max(0, int(math.floor(p[1]))))
                return max(radius, min(safe_r, math.sqrt(float(edt[iy, ix])) - .71))

            corners = [a]
            corner_r = _point_clearance(a)
            for i in range(1, len(points)-1):
                nxt_r = _point_clearance(points[i+1])
                shortcut_r = max(radius, min(corner_r, nxt_r))
                if not self._clear(corners[-1], points[i+1], shortcut_r):
                    corners.append(points[i])
                    corner_r = _point_clearance(points[i])
        else:
            corners = [a]
            for i in range(1, len(points)-1):
                if not self._clear(corners[-1], points[i+1], radius):
                    corners.append(points[i])
        return [tuple(start)] + [self._world(p) for p in corners[1:]] + [tuple(goal)]

    def _oriented_path(self, start, goal, heading):
        """Use straight oriented moves through necks and turn in clear space."""
        a, b = self._grid(start), self._grid(goal)
        if (not self._rectangle_clear(a, a, heading)
                or not self._clear(b, b, min(self._rect) + self._padding)):
            raise ValueError("start or goal footprint is outside known free space")
        if self._approach_clear(a, b, heading):
            return [tuple(start), tuple(goal)]

        # Anchor the lattice at the measured point so a perfectly aligned
        # base in a narrow corridor need not pivot to a nearby cell center.
        def point(x, y):
            return (a[0] + x, a[1] + y)

        @lru_cache(maxsize=None)
        def can_pivot(x, y):
            p = point(x, y)
            return self._clear(p, p, self._radius)

        @lru_cache(maxsize=None)
        def straight(x, y, step):
            dx, dy = step
            return self._rectangle_clear(point(x, y), point(x+dx, y+dy), math.atan2(dy, dx))

        # A disk-clear position can accept the next heading from any arrival.
        # In a neck or corner without full-disk pivot room, allow turns whose
        # actual swept rotation clears all obstacles.
        direction = {step: math.atan2(step[1], step[0]) for step in _STEPS}

        @lru_cache(maxsize=None)
        def turn_clear(x, y, incoming_k, k):
            p = point(x, y)
            from_yaw = direction[_STEPS[incoming_k]] if incoming_k >= 0 else heading
            turn = math.remainder(direction[_STEPS[k]] - from_yaw, 2*math.pi)
            return self._motion_clear(p, from_yaw, 0., 0., turn, 1.)

        source = (0, 0, -1)
        costs, parents = {source: 0.}, {}
        queue = [(math.dist(a, b), 0., source)]
        while queue:
            _, cost, node = heapq.heappop(queue)
            if cost != costs[node]:
                continue
            x, y, incoming = node
            p = point(x, y)
            can_turn = can_pivot(x, y)
            yaw = direction[_STEPS[incoming]] if incoming >= 0 else heading
            if math.dist(p, b) <= math.sqrt(2) and self._approach_clear(p, b, yaw):
                break
            for k, step in enumerate(_STEPS):
                dx, dy = step
                nx, ny = x+dx, y+dy
                if not straight(x, y, step):
                    continue
                if not can_turn and (node == source or k != incoming) and not turn_clear(x, y, incoming, k):
                    continue
                nxt = (nx, ny, -1 if can_pivot(nx, ny) else k)
                new_cost = cost + math.hypot(dx,dy)
                if new_cost < costs.get(nxt, math.inf):
                    costs[nxt], parents[nxt] = new_cost, node
                    heapq.heappush(queue, (new_cost + math.dist(point(nx, ny), b), new_cost, nxt))
        else:
            raise ValueError("no footprint-safe route in known free space")

        points = [b]
        while node != source:
            points.append(point(*node[:2]))
            node = parents[node]
        points.append(a)
        corners = [a]
        for p in reversed(points[:-1]):
            if math.dist(corners[-1], p) < 1e-10:
                continue
            if len(corners) >= 2:
                u, v = corners[-2], corners[-1]
                dx, dy = v[0]-u[0], v[1]-u[1]
                ex, ey = p[0]-v[0], p[1]-v[1]
                if abs(dx*ey - dy*ex) < 1e-12 and dx*ex + dy*ey > 0:
                    corners.pop()
            corners.append(p)
        return [tuple(start)] + [self._world(p) for p in corners[1:-1]] + [tuple(goal)]

    def lookahead(self, position, path, index, distance_m, yaw=None):
        """Advance towards the furthest visible route leg within the lookahead."""
        if _number(distance_m) <= 0 or not 0 <= index < len(path):
            raise ValueError("invalid path lookahead")
        robot = self._grid(position)
        heading = None if yaw is None else _number(yaw) - self._yaw
        if not self._approach_clear(robot, self._grid(path[index]), heading):
            raise ValueError("no safe connection to current route waypoint")
        while index + 1 < len(path) and math.dist(position, path[index]) <= distance_m:
            if not self._approach_clear(robot, self._grid(path[index+1]), heading):
                break
            index += 1
        end = path[index]
        length = math.dist(position, end)
        if length <= distance_m:
            return end, index
        fraction = distance_m / length
        return tuple(a + fraction*(b-a) for a, b in zip(position, end)), index

    def segment_hits_occupied(self, a, b) -> bool:
        """Return True if the world-frame segment a->b passes through any occupied cell (cells >= 50)."""
        ax, ay = self._grid(a)
        bx, by = self._grid(b)
        steps = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) * 2.0)))
        for i in range(1, steps):
            t = i / steps
            ix = int(math.floor(ax + t * (bx - ax)))
            iy = int(math.floor(ay + t * (by - ay)))
            if 0 <= ix < self.width and 0 <= iy < self.height and self._cells[iy, ix] >= 50:
                return True
        return False

    def segment_clips_clearance(self, a, b, *, blocked_mask=None) -> bool:
        """Return True if segment a->b hits a wall, dynamic blocked zone, or clearance buffer."""
        ax, ay = self._grid(a)
        bx, by = self._grid(b)
        w, h = self.width, self.height
        ia_x = min(w - 1, max(0, int(math.floor(ax))))
        ia_y = min(h - 1, max(0, int(math.floor(ay))))
        ib_x = min(w - 1, max(0, int(math.floor(bx))))
        ib_y = min(h - 1, max(0, int(math.floor(by))))
        extra = 0.08 / self.resolution if self._rect is not None else 0.0
        safe_band = self._inscribed_radius + extra
        d_a = min(float(self._occ_dist[ia_y, ia_x]), safe_band)
        d_b = min(float(self._occ_dist[ib_y, ib_x]), safe_band)
        steps = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) * 2.0)))
        for i in range(1, steps):
            t = i / steps
            ix = int(math.floor(ax + t * (bx - ax)))
            iy = int(math.floor(ay + t * (by - ay)))
            if 0 <= ix < w and 0 <= iy < h:
                if self._cells[iy, ix] >= 50:
                    return True
                if blocked_mask is not None and blocked_mask[iy, ix]:
                    return True
                req_d = d_a + t * (d_b - d_a)
                if req_d > 0.0 and float(self._occ_dist[iy, ix]) + 1e-4 < req_d:
                    return True
        return False

    @staticmethod
    def _pull_string(points, segment_blocked):
        """Greedy clearance-preserving line-of-sight string-pulling (removes 8-grid staircase bends)."""
        if len(points) <= 2:
            return list(points)
        out = [points[0]]
        i = 0
        last = len(points) - 1
        while i < last:
            # Find farthest reachable waypoint j > i whose direct segment stays clear.
            j = last
            while j > i + 1 and segment_blocked(points[i], points[j]):
                j -= 1
            out.append(points[j])
            i = j
        return out

    @staticmethod
    def _simplify_polyline(points, eps_m, *, segment_hits_occupied=None):
        """Douglas-Peucker simplification preserving exact start/end and avoiding wall clipping."""
        if len(points) <= 2 or eps_m <= 0:
            return list(points)
        keep = [False] * len(points)
        keep[0] = keep[-1] = True
        stack = [(0, len(points) - 1)]
        eps2 = eps_m * eps_m
        while stack:
            i0, i1 = stack.pop()
            if i1 <= i0 + 1:
                continue
            ax, ay = points[i0]
            bx, by = points[i1]
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            best_d2 = -1.0
            best_i = -1
            for i in range(i0 + 1, i1):
                px, py = points[i]
                if len2 > 1e-12:
                    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
                    cx, cy = ax + t * dx, ay + t * dy
                else:
                    cx, cy = ax, ay
                d2 = (px - cx) ** 2 + (py - cy) ** 2
                if d2 > best_d2:
                    best_d2 = d2
                    best_i = i
            clips_wall = (
                segment_hits_occupied is not None
                and segment_hits_occupied(points[i0], points[i1])
            )
            if (best_d2 > eps2 or clips_wall) and best_i > 0:
                keep[best_i] = True
                stack.append((i0, best_i))
                stack.append((best_i, i1))
        return [p for p, k in zip(points, keep) if k]

    def _plan_soft(self, start, goal, *, start_yaw=None, blocked_zones=()):
        """Soft-cost A* reference trajectory guided by passability, speed, and turn kinematics.

        Treats the saved map as a three-tier guidance field (full-speed center = 1x,
        passable tight clearance = 1..4.5x, impassable gap narrower than chassis
        half-width = 60..120x, corridor-gap unknown = 4.5x, deep unknown = 14x,
        static occupied = 2000x, dynamic blocked zones = 120x) plus kinematics-scaled
        heading-change penalties and turn-envelope clearance checks.
        """
        a = self._grid(start)
        b = self._grid(goal)
        sx = min(self.width - 1, max(0, int(math.floor(a[0]))))
        sy = min(self.height - 1, max(0, int(math.floor(a[1]))))
        gx = min(self.width - 1, max(0, int(math.floor(b[0]))))
        gy = min(self.height - 1, max(0, int(math.floor(b[1]))))
        w = self.width
        h = self.height
        size = w * h
        source = sy * w + sx
        target = gy * w + gx
        if source == target:
            return [tuple(start), tuple(goal)]

        blocked_mask = None
        if blocked_zones:
            mask = np.zeros((h, w), dtype=bool)
            for bx, by, radius_m in blocked_zones:
                if radius_m <= 0:
                    continue
                gx_z, gy_z = self._grid((bx, by))
                r_cells = radius_m / self.resolution
                x0 = max(0, int(math.floor(gx_z - r_cells)))
                x1 = min(w, int(math.ceil(gx_z + r_cells)) + 1)
                y0 = max(0, int(math.floor(gy_z - r_cells)))
                y1 = min(h, int(math.ceil(gy_z + r_cells)) + 1)
                if x0 >= x1 or y0 >= y1:
                    continue
                xs = (np.arange(x0, x1, dtype=np.float64) + 0.5) - gx_z
                ys = (np.arange(y0, y1, dtype=np.float64) + 0.5) - gy_z
                mask[y0:y1, x0:x1] |= (xs[None, :] ** 2 + ys[:, None] ** 2) <= (r_cells * r_cells)
            if mask.any():
                # Keep a 0.32 m safety disk around start and goal reachable.
                keep_r = 0.32 / self.resolution
                for px_g, py_g in (a, b):
                    x0 = max(0, int(math.floor(px_g - keep_r)))
                    x1 = min(w, int(math.ceil(px_g + keep_r)) + 1)
                    y0 = max(0, int(math.floor(py_g - keep_r)))
                    y1 = min(h, int(math.ceil(py_g + keep_r)) + 1)
                    if x0 >= x1 or y0 >= y1:
                        continue
                    xs = (np.arange(x0, x1, dtype=np.float64) + 0.5) - px_g
                    ys = (np.arange(y0, y1, dtype=np.float64) + 0.5) - py_g
                    mask[y0:y1, x0:x1] &= (xs[None, :] ** 2 + ys[:, None] ** 2) > (keep_r * keep_r)
                if mask.any():
                    blocked_mask = mask

        if blocked_mask is not None:
            cost_grid = list(self._soft_base_cost)
            for idx in np.flatnonzero(blocked_mask.ravel()).tolist():
                if cost_grid[idx] < 120.0:
                    cost_grid[idx] = 120.0
        else:
            cost_grid = self._soft_base_cost

        occ_dist_flat = self._occ_dist_flat
        turn_r = self._radius
        turn_cost_90 = self._turn_cost_90
        start_turn_pen = None
        if start_yaw is not None and type(start_yaw) in (int, float) and math.isfinite(start_yaw):
            grid_yaw = float(start_yaw) - self._yaw
            start_turn_scale = min(1.5, 0.5 * turn_cost_90)
            src_occ = occ_dist_flat[source]
            tight_start_scale = 36.0 * (1.0 - src_occ / turn_r) if src_occ < turn_r else 0.0
            start_turn_pen = tuple(
                (abs(math.atan2(math.sin(ang - grid_yaw), math.cos(ang - grid_yaw))) / (math.pi * 0.5))
                * (
                    start_turn_scale
                    + (
                        tight_start_scale
                        if abs(math.atan2(math.sin(ang - grid_yaw), math.cos(ang - grid_yaw))) > math.radians(50)
                        else 0.0
                    )
                )
                for ang in _STEP_ANGLES
            )

        costs = [math.inf] * size
        parents = [-1] * size
        parent_dir = [-1] * size
        costs[source] = 0.0
        diag_delta = math.sqrt(2.0) - 1.0
        queue = [(math.hypot(gx - sx, gy - sy), 0.0, source)]
        max_expansions = min(size, 250_000)
        expanded = 0
        found = False
        heappop = heapq.heappop
        heappush = heapq.heappush
        turn_table = _TURN_FACTOR
        step_lens = _STEP_LEN
        steps_8 = _STEPS
        while queue and expanded < max_expansions:
            _, cost, node = heappop(queue)
            if node == target:
                found = True
                break
            if cost != costs[node]:
                continue
            expanded += 1
            y, x = divmod(node, w)
            pdir = parent_dir[node]
            node_occ = occ_dist_flat[node]
            tight_turn = node_occ < turn_r
            turn_row = turn_table[pdir] if pdir >= 0 else None
            for d_idx in range(8):
                dx, dy = steps_8[d_idx]
                nx = x + dx
                ny = y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    nxt = ny * w + nx
                    step = step_lens[d_idx] * cost_grid[nxt]
                    if turn_row is not None:
                        tf = turn_row[d_idx]
                        if tf > 0.0:
                            step += tf * turn_cost_90
                            if tight_turn:
                                step += (6.0 if tf >= 1.0 else 2.5) * (1.0 - node_occ / turn_r)
                    elif start_turn_pen is not None:
                        step += start_turn_pen[d_idx]
                    new_cost = cost + step
                    if new_cost < costs[nxt]:
                        costs[nxt] = new_cost
                        parents[nxt] = node
                        parent_dir[nxt] = d_idx
                        hx = nx - gx if nx >= gx else gx - nx
                        hy = ny - gy if ny >= gy else gy - ny
                        heuristic = (hx if hx >= hy else hy) + diag_delta * (hy if hx >= hy else hx)
                        heappush(queue, (new_cost + heuristic, new_cost, nxt))

        if not found:
            raise ValueError("no passable route found in navigation map")
        nodes = [target]
        while nodes[-1] != source:
            nodes.append(parents[nodes[-1]])
        nodes.reverse()
        world_pts = [tuple(start)] + [
            self._world(((n % w) + .5, (n // w) + .5)) for n in nodes[1:-1]
        ] + [tuple(goal)]
        seg_blocked = (
            (lambda p0, p1: self.segment_clips_clearance(p0, p1, blocked_mask=blocked_mask))
            if blocked_mask is not None else self.segment_clips_clearance
        )
        pulled = self._pull_string(world_pts, seg_blocked)
        return self._simplify_polyline(
            pulled, max(0.15, 1.5 * self.resolution),
            segment_hits_occupied=seg_blocked,
        )

    @staticmethod
    def path_enters_blocked_zones(path, blocked_zones, *, margin_m=0.05):
        """Return True if any interior sample of `path` enters a dynamic blocked zone.

        When the robot starts inside a freshly stamped zone right in front of a
        closed door, turning away to take an alternate corridor is allowed; only
        moving deeper toward the zone center (through the blocked passage) counts
        as entering it.
        """
        if not blocked_zones or not path or len(path) < 2:
            return False
        start = path[0]
        goal = path[-1]
        zone_limits = []
        for bx, by, radius_m in blocked_zones:
            if radius_m <= 0:
                continue
            start_dist = math.hypot(start[0] - bx, start[1] - by)
            thresh = radius_m + margin_m
            if start_dist <= thresh:
                # Started inside this zone's outer halo: allow backing/turning away,
                # flag only if the path pushes closer toward the blocked center.
                zone_limits.append((bx, by, start_dist - 0.10, True))
            else:
                zone_limits.append((bx, by, thresh, False))
        if not zone_limits:
            return False
        for seg_a, seg_b in zip(path[:-1], path[1:]):
            seg_len = math.hypot(seg_b[0] - seg_a[0], seg_b[1] - seg_a[1])
            steps = max(1, int(math.ceil(seg_len / 0.15)))
            for i in range(steps + 1):
                t = i / steps
                px = seg_a[0] + t * (seg_b[0] - seg_a[0])
                py = seg_a[1] + t * (seg_b[1] - seg_a[1])
                if math.hypot(px - start[0], py - start[1]) < 0.35:
                    continue
                if math.hypot(px - goal[0], py - goal[1]) < 0.35:
                    continue
                for bx, by, limit, inside_start in zone_limits:
                    dist = math.hypot(px - bx, py - by)
                    if (dist < limit) if inside_start else (dist <= limit):
                        return True
        return False

    def plan_reference(self, start, goal, start_yaw=None, *, blocked_zones=()):
        """Plan a passability-, speed-, and turn-aware global reference trajectory.

        Returns `(path, used_soft_fallback)`. Uses soft-cost A* directly so real
        walls and physically impassable gaps are avoided while stale static specks
        or wall-hugging starts never deadlock navigation.
        """
        path = self._plan_soft(start, goal, start_yaw=start_yaw, blocked_zones=blocked_zones)
        used_soft = not self.has_margin(start, 0.0)
        return path, used_soft

    def lookahead_geometric(self, position, path, index, distance_m):
        """Pure-Pursuit geometric lookahead along `path` without static-map veto.

        Projects `position` onto nearby forward segments of `path`, walks ahead
        by `distance_m`, and returns `(target_xy, new_index, cross_track_m)`.
        """
        if _number(distance_m) <= 0 or not 0 <= index < len(path):
            raise ValueError("invalid path lookahead")
        px, py = _number(position[0]), _number(position[1])
        if len(path) == 1:
            end = path[0]
            return end, 0, math.hypot(end[0] - px, end[1] - py)

        # Search a forward window of segments around `index` to avoid jumping across loops.
        seg_start = max(0, index - 1)
        seg_end = min(len(path) - 2, max(seg_start, index + 8))
        best_d2 = math.inf
        best_seg = seg_start
        best_t = 0.0
        best_pt = path[seg_start]
        for seg in range(seg_start, seg_end + 1):
            ax, ay = path[seg]
            bx, by = path[seg + 1]
            dx, dy = bx - ax, by - ay
            len2 = dx * dx + dy * dy
            if len2 > 1e-12:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
            else:
                t = 0.0
            cx, cy = ax + t * dx, ay + t * dy
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_seg = seg
                best_t = t
                best_pt = (cx, cy)

        cross_track = math.sqrt(best_d2)
        # Walk forward along the polyline by `distance_m` from `best_pt`.
        remaining = distance_m
        cur = best_pt
        cur_seg = best_seg
        while cur_seg < len(path) - 1:
            nxt = path[cur_seg + 1]
            seg_rem = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
            if seg_rem >= remaining and seg_rem > 1e-9:
                frac = remaining / seg_rem
                target = (cur[0] + frac * (nxt[0] - cur[0]), cur[1] + frac * (nxt[1] - cur[1]))
                return target, cur_seg + 1, cross_track
            remaining -= seg_rem
            cur = nxt
            cur_seg += 1
        return path[-1], len(path) - 1, cross_track
