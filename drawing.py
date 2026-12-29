"""Schematic drawing of a ship with its parameters (texts in Spanish).

The shapes are generated from the coefficients of the ship. They are not the real hull.
"""
import math

import numpy as np

INK, QUIET, AXIS, WATER, HULL, TOP, ACTIVE = "#191919", "#666666", "#8a8a8a", "#257de0", "#cfe2f8", "#ececec", "#d4500c"


def _exponent(c):
    """n of the curve x^n + y^n = 1 whose quarter has an area coefficient c."""
    low, high = 0.3, 200.0
    for _ in range(60):
        n = math.sqrt(low * high)
        if math.gamma(1 + 1 / n) ** 2 / math.gamma(1 + 2 / n) < c:
            low = n
        else:
            high = n
    return n


def _curve(c, points=60):
    """Quarter of curve of area coefficient c: t from 0 to 1 and ordinate from 1 to 0."""
    n = _exponent(min(max(c, 0.3), 0.999))
    a = np.linspace(0, math.pi / 2, points)
    return np.sin(a) ** (2 / n), np.cos(a) ** (2 / n)


def _both_ends(c, L, share):
    """Ordinate along the ship, 1 amidships. share: part of the missing area lost at the stern."""
    ta, ya = _curve(1 - 2 * share * (1 - c))
    tf, yf = _curve(1 - 2 * (1 - share) * (1 - c))
    return np.concatenate([L / 2 * (1 - ta[::-1]), L / 2 * (1 + tf)]), np.concatenate([ya[::-1], yf])


class _Pen:
    def __init__(self, ax, active):
        self.ax, self.active = ax, active
        ax.set_axis_off()

    def _style(self, names):
        on = self.active in names
        return dict(color=ACTIVE if on else INK, fontweight="bold" if on else "normal"), ACTIVE if on else AXIS

    def dimension(self, a, b, text, *names, side=None):
        """Dimension line from a to b. side: horizontal alignment of the text of a vertical one."""
        style, colour = self._style(names)
        self.ax.annotate("", a, b, arrowprops=dict(arrowstyle="<->", color=colour, lw=1.6 if style["color"] == ACTIVE else .9,
                                                   shrinkA=0, shrinkB=0))
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        offset, ha, va = ((0, 1), "center", "bottom") if side is None else ((4 if side == "left" else -4, 0), side, "center")
        self.ax.annotate(text, middle, xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=8, **style)

    def point(self, x, y, letter, *names, side="left", text=None):
        style, _ = self._style(names)
        colour = style["color"]
        self.ax.plot([x], [y], "o", ms=5, color=colour, mec="white", mew=.8, zorder=5)
        self.ax.annotate(text or letter, (x, y), xytext=(6 if side == "left" else -6, 0), textcoords="offset points",
                         ha=side, va="center", fontsize=8, zorder=6,
                         bbox=dict(fc="white", ec="none", alpha=.65, pad=.6), **{**style, "fontweight": "bold"})

    def text(self, x, y, text, *names, **kw):
        self.ax.text(x, y, text, fontsize=8, **{**dict(ha="center", va="center"), **self._style(names)[0], **kw})

    def guide(self, x, y0, y1):
        self.ax.plot([x, x], [y0, y1], color=AXIS, lw=.6, ls=":")


def draw_ship(figure, v, active=None):
    """v: value of every column of the ship table. active: parameter to highlight."""
    figure.clear()
    grid = figure.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[1.35, 1])
    _profile(_Pen(figure.add_subplot(grid[0, :]), active), v)
    _plan(_Pen(figure.add_subplot(grid[1, 0]), active), v)
    _section(_Pen(figure.add_subplot(grid[1, 1]), active), v)


def _profile(pen, v):
    ax, L, T = pen.ax, v["L"], v["T"]
    deck = .75 * T
    x, depth = _both_ends(v["CC"], L, .7)
    ax.fill(x, -T * depth, color=HULL, lw=0)
    ax.fill([0, L, 1.035 * L, .85 * L, .3 * L, -.015 * L], [0, 0, 1.3 * deck, deck, deck, 1.05 * deck], color=TOP, lw=0)
    ax.fill([.07 * L, .07 * L, .2 * L, .2 * L], [deck, 2.1 * deck, 2.1 * deck, deck], color=TOP, lw=0)
    ax.plot(np.concatenate([[-.015 * L], x, [1.035 * L, .85 * L, .3 * L, -.015 * L]]),
            np.concatenate([[1.05 * deck], -T * depth, [1.3 * deck, deck, deck, 1.05 * deck]]), color=INK, lw=1.3)
    ax.plot([.07 * L, .07 * L, .2 * L, .2 * L], [deck, 2.1 * deck, 2.1 * deck, deck], color=INK, lw=1)
    ax.plot([-.1 * L, 1.14 * L], [0, 0], color=WATER, lw=1)

    levels = [-1.5 * T, -1.95 * T, -2.4 * T]
    for x, name, y in ((v["Xb"], "Xb", levels[0]), (v["XG"], "XG", levels[1]), (L, "L", levels[2])):
        pen.guide(x, y, 0)
        pen.dimension((0, y), (x, y), f"{name} = {v[name]:g} m", name)
    pen.guide(0, levels[-1], 0)
    top = max(2.3 * deck, v["Zp"] + .5 * T)
    pen.guide(v["Xp"], v["Zp"], top)
    pen.guide(0, 0, top)
    pen.dimension((0, top), (v["Xp"], top), f"Xp = {v['Xp']:g} m", "Xp")
    pen.dimension((1.07 * L, 0), (1.07 * L, -T), f"T = {v['T']:g} m", "T", side="left")
    pen.point(v["Xb"], v["Zb"], "B", "Zb", text=f"B   Zb = {v['Zb']:g} m")
    pen.point(v["XG"], v["ZG"], "G", "ZG", text=f"G   ZG = {v['ZG']:g} m")
    pen.point(v["Xp"], v["Zp"], "P", "Zp", side="right", text=f"Zp = {v['Zp']:g} m   P")
    pen.text(.2 * L, -.5 * T, f"CC = {v['CC']:g}", "CC")
    pen.text(.77 * L, -.5 * T, f"Cb = {v['Cb']:g}", "Cb")
    pen.text(.35 * L, top + .75 * T, f"GML = {v['GML']:g} m", "GML", va="bottom")
    pen.text(.68 * L, top + .75 * T, f"Fn = {v['Fn']:g}   (V = {v['Fn'] * math.sqrt(9.8065 * L):.3g} m/s)", "Fn", va="bottom")
    ax.set_xlim(min(-.1 * L, v["Xp"] - .1 * L), max(1.2 * L, v["Xp"] + .1 * L))
    ax.set_ylim(min(-2.5 * T, v["Zp"] - .2 * T), top + 1.25 * T)


def _plan(pen, v):
    ax, L, B = pen.ax, v["L"], v["B"]
    x, y = _both_ends(v["Cf"], L, .25)
    ax.fill(np.concatenate([x, x[::-1]]), B / 2 * np.concatenate([y, -y[::-1]]), fc=HULL, ec=INK, lw=1.3)
    ax.plot([-.03 * L, 1.03 * L], [0, 0], color=AXIS, lw=.7, ls="-.")
    pen.dimension((.5 * L, -B / 2), (.5 * L, B / 2), "", "B", side="left")
    pen.text(.52 * L, .22 * B, f"B = {B:g} m", "B", ha="left")
    pen.text(.22 * L, .22 * B, f"Cf = {v['Cf']:g}", "Cf")
    if v["YG"]:
        pen.point(v["XG"], v["YG"], "G", "YG", side="right", text=f"YG = {v['YG']:g} m   G")
    if v["Yp"]:
        pen.point(v["Xp"], v["Yp"], "P", "Yp", text=f"P   Yp = {v['Yp']:g} m")
    arrow = dict(arrowstyle="-|>", color=WATER, lw=1.4)
    for tail, head, label in ((1.22, 1.07, "180°\nmar de proa"), (-.22, -.07, "0°\nmar de popa")):
        ax.annotate("", (head * L, 0), (tail * L, 0), arrowprops=arrow)
        pen.text((tail + head) / 2 * L, -.16 * B, label, color=QUIET, va="top")
    if v["Dir"] >= 0:
        # the waves travel towards (cos, sin), with y positive to port: at 90° they come from starboard
        c, s = math.cos(math.radians(v["Dir"])), math.sin(math.radians(v["Dir"]))
        if abs(s) > .05:
            tip, tail = (.5 * L, -.7 * s * B), ((.5 - .2 * c) * L, -1.15 * s * B)
            ax.annotate("", tip, tail, arrowprops={**arrow, "color": ACTIVE})
            pen.text(*tail, f"  Dir = {v['Dir']:g}°  ", "Dir", color=ACTIVE, ha="right" if c > 0 else "left")
    ax.set_xlim(-.3 * L, 1.3 * L)
    ax.set_ylim(-1.3 * B, (1.3 if v["Dir"] > 180 else .75) * B)


def _section(pen, v):
    ax, B, T = pen.ax, v["B"], v["T"]
    deck, (y, z) = .75 * T, _curve(v["Cm"])
    y, z = B / 2 * np.concatenate([-y[::-1], y]), -T * np.concatenate([z[::-1], z])
    ax.fill(y, z, color=HULL, lw=0)
    ax.fill([-B / 2, B / 2, B / 2, -B / 2], [0, 0, deck, deck], color=TOP, lw=0)
    ax.plot([-B / 2, *y, B / 2, -B / 2], [deck, *z, deck, deck], color=INK, lw=1.3)
    ax.plot([-.7 * B, .7 * B], [0, 0], color=WATER, lw=1)
    M = v["ZG"] + v["GMT"]
    pen.point(v["YG"], v["ZG"], "G", "ZG", side="right")
    pen.point(0, v["Zb"], "B", "Zb", side="right")
    pen.point(v["YG"], M, "M", "GMT", side="left")
    pen.text(.2 * B, -.75 * T, f"Cm = {v['Cm']:g}", "Cm")
    top = max(deck, M + .15 * T)
    pen.text(0, top + .05 * T, f"GMT = {v['GMT']:g} m", "GMT", va="bottom")
    ax.set_xlim(-.75 * B, .75 * B)
    ax.set_ylim(-1.15 * T, top + .35 * T)
    ax.set_aspect("equal")
