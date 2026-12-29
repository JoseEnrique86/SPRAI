"""Three-dimensional view of a ship with its parameters.

The hull is generated from the main dimensions and the coefficients: its volume, waterplane,
midship section and centreline plane have the areas given by Cb, Cf, Cm and CC. The rest of the
shape (bow, stern, deck, superstructure) is only illustrative.

Axes: x from the stern forward, y to port, z upwards from the waterline.
"""
import math

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb

from common import GRAV
from lang import tr

INK, QUIET, LINE, WAVE, ACTIVE = "#16212b", "#5b6873", "#3f5363", "#1f6fc4", "#d4500c"
EVENT = "#b0186a"
RED, HULL, DECK, HOUSE, HATCH, FUNNEL, SEA = "#a8402f", "#2f4a63", "#7f9286", "#eef0ee", "#b9a88a", "#d98a2b", "#8fc3e6"
NARROW = 5.9                    # width under which the labels do not fit in one row [in]
HOME = (303.0, 23.0)            # azimuth and elevation of the camera [deg]
# Camera of each view: azimuth, elevation and perspective (0 = parallel projection)
VIEWS = {"3D": (*HOME, 1.0), "Bow": (0.0, 0.0, 0.0), "Stern": (180.0, 0.0, 0.0), "Port": (90.0, 0.0, 0.0),
         "Starboard": (270.0, 0.0, 0.0), "Top": (270.0, 90.0, 0.0), "Bottom": (270.0, -90.0, 0.0)}


################################################################################################
#                                          HULL FORM                                           #
################################################################################################
def _exponent(c):
    """n of the curve x^n + y^n = 1 whose quarter has an area coefficient c."""
    low, high = 0.3, 200.0
    for _ in range(50):
        n = math.sqrt(low * high)
        if math.gamma(1 + 1 / n) ** 2 / math.gamma(1 + 2 / n) < c:
            low = n
        else:
            high = n
    return n


def _ends(u, c, share):
    """Curve along the ship, 1 amidships and 0 at both ends, with area coefficient c.

    share: part of the missing area that is lost at the stern.
    """
    t = np.abs(2 * u - 1)
    aft, fore = (_exponent(1 - min(2 * part * (1 - c), .65)) for part in (share, 1 - share))
    n = np.where(u < .5, aft, fore)
    return np.maximum(1 - t ** n, 0) ** (1 / n)


class Hull:
    """Mesh of the hull. Stations u in [0, 1] and points along each half section."""

    def __init__(self, v, stations=81, points=19):
        self.v, L, B, T = v, v["L"], v["B"], v["T"]
        a = np.linspace(0, np.pi, stations)
        u = self.u = (1 - np.cos(a)) / 2                    # stations closer to each other at the ends
        self.b = B / 2 * _ends(u, v["Cf"], .3)              # half breadth at the waterline
        self.d = T * _ends(u, v["CC"], .72)                 # draught of the centreline
        t = np.abs(2 * u - 1)

        # section coefficient: Cm amidships, lower towards the ends until the volume is Cb L B T
        def sections(end):
            return v["Cm"] - (v["Cm"] - end) * t ** 1.6

        def volume(end):
            return np.trapezoid(2 * self.b * self.d * sections(end), u * L) / (L * B * T)
        low, high = .2, .995
        for _ in range(40):
            end = (low + high) / 2
            low, high = (end, high) if volume(end) < v["Cb"] else (low, end)
        self.c = sections(end)
        self.volume = volume(end)

        s = np.linspace(0, np.pi / 2, points)
        n = np.array([_exponent(c) for c in self.c])[:, None]
        # half sections, from the keel to the waterline
        y = self.b[:, None] * np.sin(s) ** (2 / n)
        z = -self.d[:, None] * np.cos(s) ** (2 / n)
        self.under = np.stack([np.broadcast_to(u[:, None] * L, y.shape), y, z], -1)

        # above the waterline: flare, sheer, raked stem and transom
        self.D = 0.62 * T + 0.018 * L
        sheer = self.D * (1 + .55 * np.clip((u - .8) / .2, 0, 1) ** 1.6 + .06 * np.clip((.2 - u) / .2, 0, 1))
        full = np.where(u < .5, .74 + .26 * (1 - np.clip((.3 - u) / .3, 0, 1) ** 2.2),
                        np.maximum(1 - np.clip((u - .68) / .32, 0, 1) ** 2.3, 0) ** .8)
        deck = np.maximum(B / 2 * full, self.b)
        h = np.linspace(0, 1, 9)[None, :]
        rise = np.where(u[:, None] < .5, h ** .45, h ** 1.5)
        y = self.b[:, None] + (deck - self.b)[:, None] * rise
        z = sheer[:, None] * h
        x = u[:, None] * L + .05 * L * h * np.clip((u[:, None] - .7) / .3, 0, 1) ** 2 \
            - .02 * L * h * np.clip((.2 - u[:, None]) / .2, 0, 1) ** 2
        self.above = np.stack([x, y, z], -1)

    def section(self, half=True):
        """Midship section at the waterline and below."""
        k = len(self.u) // 2
        p = self.under[k]
        return np.concatenate([p, (p * [1, -1, 1])[::-1]])

    def waterplane(self):
        p = self.under[:, -1]
        return np.concatenate([p, (p * [1, -1, 1])[::-1]])

    def centreplane(self):
        L = self.v["L"]
        x = self.u * L
        return np.concatenate([np.stack([x, 0 * x, -self.d], -1), [[L, 0, 0], [0, 0, 0]]])


def _quads(grid):
    """Quadrilaterals [n,4,3] of a grid of points of the port side, with outward normals."""
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    port = np.stack([d, c, b, a], 2).reshape(-1, 4, 3)
    starboard = (port * [1, -1, 1])[:, ::-1]
    return np.concatenate([port, starboard])


def _box(x0, x1, half, z0, z1):
    p = np.array([[x, y, z] for x in (x0, x1) for y in (-half, half) for z in (z0, z1)])
    return p[[[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [1, 5, 7, 3]]]


################################################################################################
#                                            VIEW                                              #
################################################################################################
class View:
    """Draws a ship on a Matplotlib figure. The camera can be turned."""

    def __init__(self, figure):
        self.figure = figure
        self.azimuth, self.elevation, self.perspective = VIEWS["3D"]
        self.zoom = 1.0
        self.ship = self.active = None
        self.points = []

    def show(self, v, active=None, points=()):
        """points: other points of the ship to mark, as (name, (x, y, z))."""
        if self.ship is None or self.ship.v != v:
            self.ship = Hull(v)
        self.active, self.points = active, list(points)
        self.draw()

    def turn(self, azimuth, elevation):
        self.azimuth += azimuth
        self.elevation = min(max(self.elevation + elevation, -90), 90)
        self.draw()

    def scale(self, factor):
        self.zoom = min(max(self.zoom * factor, .6), 4)
        self.draw()

    def home(self):
        self.move_to("3D")(1)

    def view(self):
        """Name of the view where the camera is, or None."""
        camera = self.azimuth % 360, self.elevation, self.perspective
        return next((name for name, place in VIEWS.items() if np.allclose(camera, place)), None)

    def move_to(self, name):
        """Way of the camera to a view: a function that draws each point of it, from 0 to 1."""
        start = np.array([self.azimuth, self.elevation, self.perspective, self.zoom])
        change = np.array([*VIEWS[name], 1.0]) - start
        change[0] = (change[0] + 180) % 360 - 180           # the short way round

        def at(t):
            self.azimuth, self.elevation, self.perspective, self.zoom = (
                (*VIEWS[name], 1.0) if t == 1 else (float(x) for x in start + t * change))
            self.draw()
        return at

    ## projection ---------------------------------------------------------------------------------
    def _camera(self):
        v, a, e = self.ship.v, math.radians(self.azimuth), math.radians(self.elevation)
        self.centre = np.array([.5 * v["L"], 0, 0])
        size = max(v["L"], 2.5 * v["B"])
        back = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right = np.array([-math.sin(a), math.cos(a), 0])
        self.axes3 = np.stack([right, np.cross(back, right), back])
        self.distance = 2.1 * size / max(self.perspective, 1e-4)
        self.eye = self.centre + self.distance * back
        light = np.array([-.3, .62, .9]) @ self.axes3      # it follows the camera, from the upper left
        self.light = light / np.linalg.norm(light)
        self.half = light + back
        self.half = self.half / np.linalg.norm(self.half)

    def _sees(self, axis):
        """Whether an axis (0, 1, 2) is seen with some length, and not from its end."""
        return np.linalg.norm(self.axes3[:2, axis]) > .1

    def project(self, p):
        q = (np.asarray(p, float) - self.centre) @ self.axes3.T
        return q[..., :2] * (self.distance / (self.distance - q[..., 2]))[..., None]

    def _faces(self, faces, colour, z, alpha=1.0, shine=.18, both=False):
        """Shaded faces, the ones that look at the camera, from back to front."""
        normal = np.cross(faces[:, 2] - faces[:, 0], faces[:, 3] - faces[:, 1])
        length = np.linalg.norm(normal, axis=1)
        faces, normal = faces[length > 0], normal[length > 0] / length[length > 0, None]
        ray = self.eye - faces.mean(1)
        front = (normal * ray).sum(1) > 0
        if both:
            normal = np.where(front[:, None], normal, -normal)
        else:
            faces, normal, ray = faces[front], normal[front], ray[front]
        order = np.argsort(-np.linalg.norm(ray, axis=1))
        diffuse = np.clip(normal @ self.light, 0, 1)
        shade = .55 + .6 * diffuse
        rgb = np.clip(np.array(to_rgb(colour)) * shade[:, None]
                      + shine * np.clip(normal @ self.half, 0, 1)[:, None] ** 30, 0, 1)
        rgba = np.column_stack([rgb, np.full(len(rgb), alpha)])[order]
        self.ax.add_collection(PolyCollection(self.project(faces[order]), facecolors=rgba, zorder=z,
                                              edgecolors=rgba if alpha == 1 else "none", linewidths=.5))

    def _polygon(self, points, z, **style):
        self.ax.add_collection(PolyCollection([self.project(points)], zorder=z, **style))

    def _lines(self, segments, z, **style):
        self.ax.add_collection(LineCollection([self.project(s) for s in segments], zorder=z, **style))

    ## drawing ------------------------------------------------------------------------------------
    def draw(self):
        if self.ship is None:
            return
        self.figure.clear()
        ax = self.ax = self.figure.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        self._camera()
        ship = self.ship
        self.extent = [*ship.above[[0, -1], -1], *ship.under[::8, 0], *ship.under[::8, -1]]

        ghost = self.active in ("Cb", "Cf", "Cm", "CC", "Xb", "Zb", "XG", "YG", "ZG", "GMT", "GML")
        body = .3 if ghost else 1.0
        # What is beyond the water is drawn first, and the water over it. From the side or from below,
        # the hull hides the deck and the lower part of what is on it.
        above, side = self.elevation >= 0, self.elevation < 2
        self._faces(_quads(ship.under), ACTIVE if self.active == "Cb" else RED, 1 if above else 4.4,
                    .75 if self.active == "Cb" else body)
        self._planes(2)
        self._water(3 if above else 4.2)
        self._faces(_quads(ship.above), HULL, 4, body)
        aft = ship.above[0]
        self._faces(np.stack([aft[:-1], aft[1:], aft[1:] * [1, -1, 1], aft[:-1] * [1, -1, 1]], 1)[:, ::-1], HULL, 4, body)
        edge = ship.above[:, -1]
        strip = np.stack([edge[:-1], edge[1:], edge[1:] * [1, -1, 1], edge[:-1] * [1, -1, 1]], 1)[:, ::-1]
        self._faces(strip, DECK, 3.3 if side else 5, body, shine=0)
        self._lines([edge, edge * [1, -1, 1]], 3.35 if side else 5.1, colors=INK, linewidths=.7, alpha=max(body, .5))
        self._superstructure(3.4 if side else 6, body if body == 1 else .14)
        self._dimensions()

        self.extent += [place for _, place in self.points]
        self._waves()
        self._fit()
        self._labels()
        self._axes()

    def _axes(self):
        """Directions of the axes, in the corner."""
        width, height = self.figure.get_size_inches() * 72
        origin = 36 / width, (.125 if self.points else .04) + (52 if self.points else 42) / height
        for i, (name, colour) in enumerate((("X", "#c0392b"), ("Y", "#0a7d43"), ("Z", WAVE))):
            if self._sees(i):
                way = self.axes3[:2, i]
                self.ax.annotate("", origin, xytext=22 * way, xycoords="axes fraction", textcoords="offset points", zorder=12,
                                 arrowprops=dict(arrowstyle="<|-", color=colour, lw=1.4, mutation_scale=8, shrinkA=0, shrinkB=0))
                self.ax.annotate(name, origin, xytext=way * (22 + 7 / np.linalg.norm(way)), xycoords="axes fraction",
                                 textcoords="offset points", fontsize=8, fontweight="bold", color=colour, ha="center",
                                 va="center", zorder=12)

    def _fit(self):
        """Everything that has been drawn, between the labels above and the coefficients below."""
        p = self.project(self.extent)
        low, high = p.min(0), p.max(0)
        width, height = self.figure.get_size_inches()
        left, right, bottom, top = .09, .84 if width < NARROW else .9, .2 if self.points else .13, .72 if width < NARROW else .84
        scale = max((high[0] - low[0]) / (right - left) / width, (high[1] - low[1]) / (top - bottom) / height) / self.zoom
        x, y = (low + high) / 2 - scale * np.array([width * ((left + right) / 2 - .5),
                                                      height * ((bottom + top) / 2 - .5)])
        self.ax.set_xlim(x - scale * width / 2, x + scale * width / 2)
        self.ax.set_ylim(y - scale * height / 2, y + scale * height / 2)

    def _planes(self, z):
        """The area measured by the coefficient that is being edited."""
        plane = {"Cf": self.ship.waterplane, "Cm": self.ship.section, "CC": self.ship.centreplane}.get(self.active)
        if plane:
            self._polygon(plane(), 7, facecolors=ACTIVE, edgecolors=ACTIVE, alpha=.6, linewidths=1.5)

    def _water(self, z):
        v = self.ship.v
        L, W = v["L"], max(.42 * v["L"], 1.6 * v["B"])
        x0, x1 = -.28 * L, 1.3 * L
        self._polygon([[x0, -W, 0], [x1, -W, 0], [x1, W, 0], [x0, W, 0]], z, facecolors=SEA, alpha=.36, edgecolors="none")
        lines = [[[x, -W, 0], [x, W, 0]] for x in np.linspace(x0, x1, 17)]
        lines += [[[x0, y, 0], [x1, y, 0]] for y in np.linspace(-W, W, 9)]
        self._lines(lines, z, colors="white", linewidths=.6, alpha=.55)
        self._polygon(self.ship.waterplane(), z + .1, facecolors="none", edgecolors="white", linewidths=1.2)
        if abs(self.elevation) < 1:                         # from the side, the water is a line and what is under it
            self.ax.axhspan(-9 * L, 0, facecolor=SEA, alpha=.25, zorder=.5)
            self.ax.axhline(0, color=WAVE, lw=.8, zorder=4.5)

    def _superstructure(self, z, alpha):
        v, D = self.ship.v, self.ship.D
        L, B = v["L"], v["B"]
        h = min(.42 * B, .075 * L)
        boxes = [(_box(.30 * L + i * .125 * L, .30 * L + i * .125 * L + .1 * L, .34 * B, D, D + .25 * h), HATCH)
                 for i in range(4)]
        boxes += [(_box(.09 * L, .2 * L, .4 * B, D, D + h), HOUSE),
                  (_box(.15 * L, .195 * L, .48 * B, D + h, D + 1.35 * h), HOUSE),
                  (_box(.1 * L, .135 * L, .11 * B, D + h, D + 1.75 * h), FUNNEL)]
        self.extent += [p for b, _ in boxes for p in b[-1]]
        far = [-np.linalg.norm(self.eye - b.mean((0, 1))) for b, _ in boxes]
        level = [b[..., 2].min() for b, _ in boxes]
        order = sorted(range(len(boxes)), key=lambda i: (round(level[i], 6), far[i]))
        for k, i in enumerate(order):
            self._faces(boxes[i][0], boxes[i][1], z + .01 * k, alpha, shine=0)
        # windows of the bridge
        x, y, low, high = .1955 * L, .46 * B, D + 1.14 * h, D + 1.26 * h
        if np.dot([1, 0, 0], self.eye - [x, 0, low]) > 0 and alpha == 1:
            self._polygon([[x, -y, low], [x, y, low], [x, y, high], [x, -y, high]], z + .5, facecolors=INK)

    ## parameters ----------------------------------------------------------------------------------
    def _style(self, *names):
        on = self.active in names
        return (ACTIVE, 1.8, "bold") if on else (LINE, 1.0, "normal")

    def _text(self, xy, text, colour, weight, side=0, va="center"):
        """side: 0 on the point, 1 to its right, -1 to its left."""
        self.ax.annotate(text, xy, xytext=(8 * side, 0), textcoords="offset points", fontsize=8.5, color=colour,
                         fontweight=weight, zorder=12, ha=["center", "left", "right"][side], va=va,
                         bbox=dict(fc="white", ec="none", alpha=.82, boxstyle="round,pad=.15"))

    def _dimension(self, a, b, name, guides=(), where=.5, away=None):
        """Dimension line between two points of the space, with its value.

        away: point of the space from which the text moves away, to one side of the line.
        """
        colour, width, weight = self._style(name)
        self.extent += [a, b]
        p, q = self.project([a, b])
        self.ax.annotate("", p, q, zorder=9, arrowprops=dict(
            arrowstyle="<|-|>", color=colour, lw=width, mutation_scale=9, shrinkA=0, shrinkB=0))
        self._lines(guides, 3.5, colors=colour, linewidths=.8, alpha=.8)
        place, side = p + where * (q - p), 0
        if away is not None:
            side = 1 if place[0] > self.project(away)[0] else -1
        self._text(place, f"{name} = {self.ship.v[name]:g} m", colour, weight, side)

    def _dimensions(self):
        v = self.ship.v
        L, B, T = v["L"], v["B"], v["T"]
        side = 1 if math.sin(math.radians(self.azimuth)) > 0 else -1       # side of the camera
        self.end = 1 if math.cos(math.radians(self.azimuth)) > 0 else -1   # end of the camera
        near = L if self.end > 0 else 0
        low = abs(self.elevation) < 12                       # from the side, the dimensions go under the keel
        step = .055 * L if low else max(.5 * B, .06 * L)

        def row(x, k):
            return [x, 0, -T - k * step] if low else [x, side * (.5 * B + k * step), 0]
        if self._sees(0):
            rows = sorted([(v["Xb"], "Xb"), (v["XG"], "XG"), (v["Xp"], "Xp"), (L, "L")], key=lambda r: r[0])
            for k, (x, name) in enumerate(rows):
                self._dimension(row(0, k + .7), row(x, k + .7), name, [[[x, 0, 0], row(x, k + .85)]], where=.38 + .08 * k)
            self._lines([[[0, 0, 0], row(0, 3.85)]], 3.5, colors=LINE, linewidths=.8, alpha=.8)
        if self._sees(1):
            x, z = (near, -T - .22 * B) if low else (near + self.end * .07 * L, 0)
            self._dimension([x, -B / 2, z], [x, B / 2, z], "B",
                            [[[near, s * B / 2, 0], [x, s * B / 2, z]] if low else
                             [[.5 * L, s * B / 2, 0], [x, s * B / 2, 0]] for s in (-1, 1)],
                            away=None if low else [.5 * L, 0, 0])
        if self._sees(2):
            if not low:
                x, y = near, side * .5 * B
                guide = [near + (.5 * L - near) * .2, 0, -T]
            elif abs(self.axes3[0, 0]) > .5:
                x, y = near + self.end * .05 * L, 0
                guide = [near + (.5 * L - near) * .4, 0, -T]
            else:
                x, y = near, math.copysign(.62 * B, self.axes3[0, 1])
                guide = [near, 0, -T]
            self._dimension([x, y, 0], [x, y, -T], "T", [[guide, [x, y, -T]]], away=[.5 * L, 0, 0])

    def _labels(self):
        """Values of points and coefficients around the ship, joined to their place."""
        v = self.ship.v
        points = [("B", (v["Xb"], 0, v["Zb"]), tr("Centre of buoyancy") + f"\nZb = {v['Zb']:g} m", ("Xb", "Zb")),
                  ("G", (v["XG"], v["YG"], v["ZG"]),
                   tr("Centre of gravity") + f"\nYG = {v['YG']:g} m, ZG = {v['ZG']:g} m", ("XG", "YG", "ZG")),
                  ("M", (v["XG"], v["YG"], v["ZG"] + v["GMT"]),
                   tr("Metacentre") + f"\nGMT = {v['GMT']:g} m, GML = {v['GML']:g} m", ("GMT", "GML")),
                  ("P", (v["Xp"], v["Yp"], v["Zp"]),
                   tr("Calculation point") + f"\nYp = {v['Yp']:g} m, Zp = {v['Zp']:g} m", ("Xp", "Yp", "Zp"))]
        # one row of labels over the ship, in the order of the points on the screen
        points.sort(key=lambda p: (round(self.project(p[1])[0], 3), -p[1][2]))
        colours = {"B": "#1f6fc4", "G": "#191919", "M": "#7a3fc0", "P": "#0a7d43"}
        narrow = self.figure.get_size_inches()[0] < NARROW
        place_of = [(.26, .94), (.26, .83), (.74, .83), (.74, .94)] if narrow else [(.13 + .247 * k, .925) for k in range(4)]
        for k, (letter, place, text, names) in enumerate(points):
            on = self.active in names
            colour, xy = ACTIVE if on else colours[letter], self.project(place)
            self.ax.plot(*xy, "o", ms=7 if on else 5.5, color=colour, mec="white", mew=1, zorder=11)
            self.ax.annotate(text, xy, xycoords="data", xytext=place_of[k], textcoords="axes fraction",
                             fontsize=8.5, color=colour, fontweight="bold" if on else "normal", ha="center", va="center",
                             zorder=12, bbox=dict(fc="white", ec=colour, lw=.8, boxstyle="round,pad=.3"),
                             arrowprops=dict(arrowstyle="-", color=colour, lw=1.3 if on else .8, shrinkB=3))
        # and another one under it for the points of the events
        for k, (name, place) in enumerate(sorted(self.points, key=lambda p: self.project(p[1])[0])):
            xy = self.project(place)
            self.ax.plot(*xy, "D", ms=6, color=EVENT, mec="white", mew=1, zorder=11)
            self.ax.annotate(f"{name}\n({place[0]:g}, {place[1]:g}, {place[2]:g}) m", xy, xycoords="data",
                             xytext=((k + .5) / len(self.points), .125), textcoords="axes fraction", fontsize=8.5,
                             color=EVENT, ha="center", va="center", zorder=12,
                             bbox=dict(fc="white", ec=EVENT, lw=.8, boxstyle="round,pad=.3"),
                             arrowprops=dict(arrowstyle="-", color=EVENT, lw=.8, shrinkB=3))
        texts = [(f"{n} = {v[n]:g}", n) for n in ("Cb", "Cf", "Cm", "CC")]
        texts.append((f"Fn = {v['Fn']:g}   ({v['Fn'] * math.sqrt(GRAV * v['L']):.3g} m/s)", "Fn"))
        for k, (text, name) in enumerate(texts):
            colour, _, weight = self._style(name)
            self.ax.text(.025 + .155 * k, .04, text, transform=self.ax.transAxes, fontsize=7 if narrow else 9, zorder=12, ha="left",
                         va="center", color=colour if weight == "bold" else INK, fontweight=weight)

    def _waves(self):
        """Headings: the waves travel towards 0 deg = bow, 180 deg = stern, 90 deg = port."""
        v = self.ship.v
        L, B = v["L"], v["B"]
        main = v["Dir"]
        for angle, end, text in ((180, 1, tr("180° head seas")), (0, -1, tr("0° following seas"))):
            if not self._sees(0) or main >= 0 and abs((main - angle + 180) % 360 - 180) < 25:
                continue                                    # seen from its end, or the main direction is there
            x = (1.32 if end > 0 else -.32) * L if end == self.end else (1.2 if end > 0 else -.2) * L
            # in the views along the axes, the arrows leave the place to the dimensions
            low, high = abs(self.elevation) < 12, abs(self.elevation) > 60
            y = -math.copysign(1.1 * B, math.sin(math.radians(self.azimuth))) if high else 0
            tail, head = [x, y, .07 * L * low], [x - end * .12 * L, y, .07 * L * low]
            p, q = self.project([tail, head])
            self.extent += [tail]
            self.ax.annotate("", q, p, zorder=9, arrowprops=dict(arrowstyle="-|>", color=WAVE, lw=2.2, mutation_scale=14))
            place = (p + q) / 2 + [0, .02 * L] if low or high else p
            self._text(place, text, WAVE, "normal", va="top" if end == self.end and not (low or high) else "bottom")
        if v["Dir"] >= 0:
            a = math.radians(v["Dir"])
            way = np.array([math.cos(a), math.sin(a), 0])
            head = np.array([.5 * L, 0, 0]) - way * (.62 * L * abs(way[0]) + 1.1 * B * abs(way[1]))
            tail = head - .16 * L * way
            p, q = self.project([tail, head])
            if np.linalg.norm(q - p) < .02 * L:
                return
            self.extent += [tail]
            self.ax.annotate("", q, p, zorder=9.5, arrowprops=dict(
                arrowstyle="-|>", color=ACTIVE, lw=2.6, mutation_scale=16))
            self._text(p, f"Dir = {v['Dir']:g}°", ACTIVE, "bold")
