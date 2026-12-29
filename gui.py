"""Graphic interface of SPRAI."""
import csv
import os
import sys
import traceback

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6 import QtCore, QtGui
from PySide6 import QtWidgets as W

import common as cm
import drawing
import estimate
import logo
import main as program
import predict as prd
import save as sv
import seakeeping as sk
import style
from lang import LANGUAGES, language, message, set_language, tr

# colour, line and marker of each heading: always the same, whatever headings are shown
STYLES = [("#257de0", "-", "o"), ("#f47230", "--", "s"), ("#00b894", "-", "^"), ("#f2a600", "--", "D"),
          ("#ee7fac", "-", "v"), ("#008a17", "--", "P"), ("#6a4ce2", "-", "X")]
GRID, AXIS = "#e7ebef", "#c2ccd4"
INK, QUIET = style.INK, style.QUIET

FIELDS = {
    "L": "Length at the waterline [m]",
    "B": "Breadth at the waterline [m]",
    "T": "Draught [m]",
    "Cb": "Block coefficient",
    "Cf": "Waterplane coefficient",
    "Cm": "Midship section coefficient",
    "CC": "Centreline plane coefficient",
    "Xb": "Centre of buoyancy, X from the stern [m]",
    "Zb": "Centre of buoyancy, Z from the waterline [m]",
    "XG": "Centre of gravity, X from the stern [m]",
    "YG": "Centre of gravity, Y [m]",
    "ZG": "Centre of gravity, Z from the waterline [m]",
    "GMT": "Transverse metacentric height [m]",
    "GML": "Longitudinal metacentric height [m]",
    "Fn": "Froude number (0 = no speed)",
    "beta": "Heading (not used: the seven headings are computed)",
    "Mod": "Spectrum: 1 Pierson-Moskowitz, 2 JONSWAP",
    "Dir": "Main wave direction [°] (-1 = no spreading)",
    "Tp": "Peak period [s]",
    "Hs": "Significant wave height [m]",
    "Xp": "Calculation point, X from the stern [m]",
    "Yp": "Calculation point, Y [m]",
    "Zp": "Calculation point, Z from the waterline [m]"}
EXAMPLE = [175, 25.4, 9.5, .572, .711, .97, .9, 84.98, -4.2, 84.98, 0, 0, 1, 220, 0, 180, 1, -1, 10, 3,
           84.98, 0, 0]

_DOFS = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]
_FORCES = ["Force X", "Force Y", "Force Z", "Moment X", "Moment Y", "Moment Z"]
FORMATS = {"csv": "CSV (SPRAI tables)", "wamit": "WAMIT (.1, .3, .4 and .hst)",
           "hydrostar": "HydroStar (text for ARIANE)"}
_TERMS = [t[0] + "," + t[1] for t in cm.TERMS]
SEA_STATE = ["Mod", "Dir", "Tp", "Hs"]
ESTIMATED = ("They are approximate, for a preliminary stage, and the results depend on them. Write the real values when you "
             "know them, above all GMT, which has a great effect on roll.")
CONTACT = ("José Enrique Gutiérrez Romero", "Universidad Politécnica de Cartagena (UPCT)", "jose.gutierrez@upct.es")


VIEW_TIPS = {"3D": "Perspective", "Bow": "Plane YZ, seen from the bow", "Stern": "Plane YZ, seen from the stern",
             "Port": "Plane XZ, seen from port", "Starboard": "Plane XZ, seen from starboard",
             "Top": "Plane XY, seen from above", "Bottom": "Plane XY, seen from below"}
MOTION = 450                                              # time of the turn to another view [ms]


def _number(text):
    return float(text.replace(",", "."))


def _numbers(texts):
    """The values that are numbers, from the texts by column name."""
    out = {}
    for name, text in texts.items():
        try:
            out[name] = _number(text)
        except ValueError:
            pass
    return out


def _formula(name):
    """How a value is estimated: formula, source and mean error."""
    _, formula, source, error = estimate.FORMULAS[name]
    return f"{name} = {formula}  ({tr(source)}{', ' + tr('mean error') + ' ' + error if error else ''})"


def _column_unit(name):
    return " [m]" if "[m]" in FIELDS[name] else ""


def _short(name):
    return tr(name).split(" (")[0].lower()


# six motions, six loads, and the terms of the matrices in the order of their rows
_SIX = [(("The 6 motions", None), range(6))]
_SIX_LOADS = [(("The 3 forces and the 3 moments", None), range(6))]
_SIX_TERMS = [(("Rows {a} and {b}: {x} and {y}", (a, b)), range(k, k + 6))
              for a, b, k in ((1, 2, 0), (3, 4, 6), (5, 6, 12))]


def _group_name(name):
    text, rows = name
    if rows is None:
        return tr(text)
    a, b = rows
    return tr(text, a=a, b=b, x=_short(_DOFS[a - 1]), y=_short(_DOFS[b - 1]))


def _unit(i, linear, angular):
    return linear if i < 3 else angular


def _matrix_unit(k, base):
    i, j = (int(c) - 1 for c in cm.TERMS[k])
    return base + ["", "·m", "·m²"][(i > 2) + (j > 2)]


# name -> (components, function(results, ship, component) -> [heading, frequency], unit(component))
CURVES = {
    "RAO": (_DOFS, lambda r, s, k: np.abs(r.rao[s, :, :, k]), lambda k: _unit(k, "m/m", "rad/m")),
    "RAO phase": (_DOFS, lambda r, s, k: np.degrees(np.angle(r.rao[s, :, :, k])), lambda k: "°"),
    "Response spectrum": (_DOFS, lambda r, s, k: np.abs(r.rao[s, :, :, k]) ** 2 * r.Sw[s],
                              lambda k: _unit(k, "m²·s", "rad²·s")),
    "Wave spectrum": (["Waves"], lambda r, s, k: r.Sw[s], lambda k: "m²·s"),
    "Excitation loads": (_FORCES, lambda r, s, k: np.abs(r.F[s, :, :, k]),
                              lambda k: _unit(k, "N/m", "N·m/m")),
    "Phase of the loads": (_FORCES, lambda r, s, k: np.degrees(np.angle(r.F[s, :, :, k])), lambda k: "°"),
    "Added mass": (_TERMS, lambda r, s, k: _term(r.A, s, k), lambda k: _matrix_unit(k, "kg")),
    "Damping": (_TERMS, lambda r, s, k: _term(r.D, s, k), lambda k: _matrix_unit(k, "kg/s")),
}


def _term(M, s, k):
    i, j = (int(c) - 1 for c in cm.TERMS[k])
    return M[s, :, :, i, j]


# window of results -> (magnitudes, groups of six components)
VIEWS = {"Motions": (["RAO", "RAO phase", "Response spectrum"], _SIX),
         "Excitation loads": (["Excitation loads", "Phase of the loads"], _SIX_LOADS),
         "Added mass": (["Added mass"], _SIX_TERMS),
         "Damping": (["Damping"], _SIX_TERMS),
         "Waves": (["Wave spectrum"], [])}


def summary(r, s):
    """Rows of the table of seakeeping magnitudes: (name, unit, values by heading)."""
    rows = []
    for title, data, lin, ang in ((tr("Significant motion"), r.mov_sig, "m", "rad"),
                                  (tr("Maximum motion in 3 h"), r.mov_max, "m", "rad"),
                                  (tr("RMS acceleration"), r.acc_rms, "m/s²", "rad/s²")):
        rows += [(f"{title}: {_short(d)}", _unit(i, lin, ang), data[s, :, i]) for i, d in enumerate(_DOFS)]
    rows += [(tr("Subjective magnitude (SM)"), "", r.sm[s]),
             (tr("Motion sickness incidence (MSI) after 2 h"), "%", r.msi[s])]
    for e in r.events:
        if e["ship"] == s:
            name = f"{tr(sk.EVENTS[e['kind']][0])} ({e['x']:g}, {e['y']:g}, {e['z']:g}) m"
            rows += [(f"{name}: {tr('probability')}", "%", 100 * np.array(e["probability"])),
                     (f"{name}: {tr('events')}", "1/h", e["per_hour"])]
    return rows + [(tr("Wave energy considered"), "%", 100 * r.energy[s])]


def fill_summary(table, r, s):
    rows = summary(r, s) if r else []
    table.setRowCount(len(rows))
    for i, (name, unit, values) in enumerate(rows):
        for j, text in enumerate([name, unit] + [f"{v:.3g}" for v in values]):
            table.setItem(i, j, W.QTableWidgetItem(text))
    table.resizeColumnsToContents()


def _summary_table():
    t = _table(0, [tr("Quantity"), tr("Unit")] + [f"{a}°" for a in cm.ANGLES])
    t.verticalHeader().hide()
    return t


def _table(rows=0, columns=(), editable=False):
    t = W.QTableWidget(rows, len(columns))
    t.setHorizontalHeaderLabels(list(columns))
    if not editable:
        t.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
    return t


def _button(text, action, name=""):
    b = W.QPushButton(text)
    b.setObjectName(name)
    b.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(lambda *_: action())
    return b


def _label(text, name, wrap=False):
    label = W.QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


def _scroll(widget):
    """The widget fills the area, and can be scrolled when the screen is too small for it."""
    area = W.QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.viewport().setAutoFillBackground(False)
    return area


def _fit(window, width, height):
    """Give a window this size, or what the screen allows."""
    free = window.screen().availableGeometry()
    window.resize(min(width, free.width() - 30), min(height, free.height() - 60))


def _line(text, name):
    """Label of one line, which does not make the window wider."""
    label = _label(text, name)
    label.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
    return label


class Centred(W.QStyledItemDelegate):
    """Cells with their text in the centre, also while it is written."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.displayAlignment = QtCore.Qt.AlignmentFlag.AlignCenter

    def createEditor(self, parent, option, index):
        edit = super().createEditor(parent, option, index)
        edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        return edit


class Card(W.QFrame):
    """White box with a title."""

    def __init__(self, title=""):
        super().__init__()
        self.setObjectName("card")
        self.box = W.QVBoxLayout(self)
        self.box.setContentsMargins(16, 12, 16, 14)
        self.head = _label(title, "heading")
        self.head.setVisible(bool(title))
        self.box.addWidget(self.head)

    def title(self):
        return self.head.text()

    def setTitle(self, text):
        self.head.setText(text)
        self.head.setVisible(True)


class Pages(W.QWidget):
    """Side bar with the pages of the program."""

    def __init__(self, language_name, change_language):
        super().__init__()
        line = W.QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(0)
        side = W.QFrame()
        side.setObjectName("side")
        side.setFixedWidth(184)
        self.box = W.QVBoxLayout(side)
        self.box.setContentsMargins(12, 18, 12, 14)
        head, texts, picture = W.QHBoxLayout(), W.QVBoxLayout(), W.QLabel()
        pixmap = QtGui.QPixmap.fromImage(logo.image(132))
        pixmap.setDevicePixelRatio(3)
        picture.setPixmap(pixmap)
        head.addWidget(picture)
        texts.setSpacing(0)
        texts.addWidget(_label("SPRAI", "brand"))
        texts.addWidget(_label(cm.VERSION, "version"))
        head.addLayout(texts)
        head.addStretch()
        self.box.addLayout(head)
        self.box.addSpacing(18)
        self.group = W.QButtonGroup(self)
        self.buttons, self.stack = [], W.QStackedWidget()
        self.box.addStretch()
        self.language = _button(language_name, change_language, "language")
        self.box.addWidget(self.language)
        line.addWidget(side)
        line.addWidget(self.stack, 1)

    def add(self, page, text):
        k = len(self.buttons)
        button = _button(text, lambda: self.setCurrentIndex(k), "nav")
        button.setCheckable(True)
        button.setChecked(k == 0)
        self.group.addButton(button)
        self.buttons.append(button)
        self.box.insertWidget(self.box.count() - 2, button)
        page.setObjectName("page")
        self.stack.addWidget(_scroll(page))

    def setCurrentIndex(self, k):
        self.buttons[k].setChecked(True)
        self.stack.setCurrentIndex(k)

    def currentIndex(self):
        return self.stack.currentIndex()

    def tabText(self, k):
        return self.buttons[k].text()


class Toolbar(NavigationToolbar2QT):
    toolitems = [t for t in NavigationToolbar2QT.toolitems if t[0] in ("Home", "Pan", "Zoom", "Save")]


def _page(title, subtitle):
    """Empty page: (page, layout, line of the title, where the main buttons go)."""
    page = W.QWidget()
    box, line, texts = W.QVBoxLayout(page), W.QHBoxLayout(), W.QVBoxLayout()
    box.setContentsMargins(20, 14, 20, 16)
    box.setSpacing(12)
    texts.setSpacing(1)
    texts.addWidget(_label(title, "title"))
    texts.addWidget(_label(subtitle, "subtitle"))
    line.addLayout(texts, 1)
    box.addLayout(line)
    return page, box, line


class RangeCheck(W.QWidget):
    """Parameters of a ship compared with the range of the ships used to train the networks."""
    GOOD, BAD = style.GOOD, style.BAD

    def __init__(self, columns=1):
        super().__init__()
        self.columns, self.labels = columns, {}
        self.grid = W.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setVerticalSpacing(4 if columns > 1 else 8)

    def show_ship(self, ship, limits):
        """Returns the names of the parameters outside the range."""
        out = cm.training_check(ship, limits)
        for k, (name, value, low, high, inside) in enumerate(out):
            if name not in self.labels:
                self.labels[name] = W.QLabel()
                self.grid.addWidget(self.labels[name], k // self.columns, k % self.columns)
            mark, colour = {True: ("✓", self.GOOD), False: ("✗", self.BAD), None: ("–", QUIET)}[inside]
            text = "" if value is None else f" = {value:.3g}"
            span = f"{low:g} … {high:g}"
            if name == "Fn":
                span = tr("0 or {range}", range=span)
            self.labels[name].setText(
                f"<span style='color: {colour}'><b>{mark} {name}{text}</b></span>{'<br>' if self.columns > 1 else ' &nbsp; '}"
                f"<span style='color: {QUIET}; font-size: 11px'>{span}</span>")
        return [name for name, *_, inside in out if inside is False]


class ShipDialog(W.QDialog):
    """Data of a ship, checked before using them. What is not known can be estimated."""

    def __init__(self, parent, values, limits, estimated=(), new=True):
        """values: texts by column name. estimated: names of the columns to estimate."""
        super().__init__(parent)
        self.values, self.limits, self.edits, self.checks = dict(values), limits, {}, {}
        content = W.QWidget()
        content.setObjectName("page")
        self.text = tr("Add ship") if new else tr("Save changes")
        self.setWindowTitle(tr("Add ship") if new else tr("Edit ship"))
        box, top = W.QVBoxLayout(self), W.QHBoxLayout(content)
        top.setContentsMargins(0, 0, 0, 0)
        box.setContentsMargins(18, 16, 18, 16)
        box.setSpacing(12)
        data, form = Card(tr("Ship data")), W.QGridLayout()
        form.setVerticalSpacing(5)
        form.setHorizontalSpacing(10)
        self.type = W.QComboBox()
        self.type.addItem(tr("Choose a type to estimate Cb"))
        self.type.addItems([f"{tr(name)}  (Cb = {cb:g})" for name, cb in estimate.SHIP_TYPES.items()])
        self.type.activated.connect(self._use_type)
        form.addWidget(W.QLabel(tr("Ship type")), 0, 0, 1, 2)
        form.addWidget(self.type, 0, 2)
        self.all = _button(tr("Estimate all"), self._estimate_all)
        self.all.setToolTip(tr("Estimate everything that can be obtained from L, B, T, Cb and ZG"))
        form.addWidget(self.all, 0, 3)
        for k, name in enumerate(cm.HULL, 1):
            edit = self.edits[name] = W.QLineEdit(values[name])
            edit.setFixedWidth(92)
            edit.textChanged.connect(self._check)
            form.addWidget(_label(name, "heading"), k, 0)
            form.addWidget(edit, k, 1)
            form.addWidget(W.QLabel(tr(FIELDS[name])), k, 2)
            if name in estimate.FORMULAS:
                check = self.checks[name] = W.QCheckBox(tr("Estimate"))
                check.setChecked(name in estimated)
                check.setToolTip(_formula(name))
                check.toggled.connect(self._check)
                form.addWidget(check, k, 3)
        data.box.addLayout(form)
        data.box.addStretch()
        top.addWidget(data)
        card = Card(tr("Training range of the networks"))
        self.range = RangeCheck()
        card.box.addWidget(self.range)
        card.box.addSpacing(8)
        self.notice = _label("", "notice", wrap=True)     # only when something is estimated
        card.box.addWidget(self.notice)
        card.box.addStretch()
        card.setFixedWidth(330)
        top.addWidget(card)
        box.addWidget(_scroll(content), 1)
        self.state = W.QLabel()
        self.state.setWordWrap(True)
        self.state.setMinimumHeight(36)
        line = W.QHBoxLayout()
        line.addWidget(self.state, 1)
        line.addWidget(_button(tr("Cancel"), self.reject))
        self.add = _button("", self.accept, "primary")
        self.add.setDefault(True)
        line.addWidget(self.add)
        box.addLayout(line)
        self._check()
        size = content.sizeHint()
        _fit(self, size.width() + 40, size.height() + 90)

    def _use_type(self, k):
        if k > 0:
            self.edits["Cb"].setText(f"{list(estimate.SHIP_TYPES.values())[k - 1]:g}")

    def _estimate_all(self):
        for check in self.checks.values():
            check.setChecked(True)

    def estimated(self):
        return {name for name, check in self.checks.items() if check.isChecked()}

    def _check(self, *_):
        names = self.estimated()
        self.values.update({name: edit.text().strip() for name, edit in self.edits.items()})
        found = estimate.fill(_numbers(self.values), names)
        for name in self.checks:
            self.edits[name].setEnabled(name not in names)
            if name in names:
                self.values[name] = f"{found[name]:.4g}" if name in found else ""
                self.edits[name].blockSignals(True)
                self.edits[name].setText(self.values[name])
                self.edits[name].blockSignals(False)
        numbers = _numbers(self.values)
        self.notice.setVisible(bool(names))
        self.notice.setText(f"<b>{tr('Data estimated with formulas')}</b><br>{tr(ESTIMATED)}<br><br>"
                            + "<br>".join(_formula(name) for name in estimate.FORMULAS if name in names))
        outside = self.range.show_ship(numbers, self.limits)
        try:
            cm.Ships([[numbers[c] for c in cm.COLUMNS]])
            valid = True
        except (KeyError, cm.SpraiError):
            valid = False
        if not valid:
            text, colour = tr("A value is missing or is not valid."), style.BAD
        elif outside:
            text, colour = tr("Outside the range used to train the networks: {names}. The prediction may not be reliable.",
                              names=", ".join(outside)), style.BAD
        elif numbers["GMT"] <= 0:
            text, colour = tr("GMT is not positive: the ship is not stable. Check ZG."), style.BAD
        else:
            text, colour = tr("The ship is within the range used to train the networks."), style.GOOD
        self.state.setText(text)
        self.state.setStyleSheet(f"font-weight: 600; color: {colour}")
        self.add.setText(tr("Continue anyway") if valid and outside else self.text)
        self.add.setEnabled(valid)


class Banner(W.QFrame):
    """Presentation of the program: logo, name, what it is and what it does."""

    def __init__(self):
        super().__init__()
        box, texts = W.QHBoxLayout(self), W.QVBoxLayout()
        box.setContentsMargins(214, 16, 28, 18)
        box.addLayout(texts)
        for text, style in (
                ("SPRAI", "font-size: 38px; font-weight: 800; letter-spacing: 6px; color: white"),
                (tr("Seakeeping prediction with AI"),
                 "font-size: 17px; font-weight: 600; color: #8fe9f2"),
                (tr("SPRAI predicts how a conventional monohull ship behaves in waves, with or without forward speed. "
                    "Neural networks trained with a boundary element code (BEM) give the hydrodynamic coefficients "
                    "from the main dimensions of the ship, and the program solves its motions in seconds. "
                    "Its networks are read from your folder: better networks, better engine."),
                 "font-size: 13px; color: #e3eef6")):
            label = W.QLabel(text)
            label.setWordWrap(True)
            label.setStyleSheet(style)
            texts.addWidget(label)
        cards = W.QHBoxLayout()
        cards.setSpacing(12)
        texts.addSpacing(6)
        texts.addLayout(cards)
        for title, text in (
                (tr("Hydrodynamics"), tr("Added mass, damping and wave loads at 7 headings")),
                (tr("Motions"), tr("RAOs of the 6 motions at any point of the ship")),
                (tr("Behaviour at sea"), tr("Accelerations, motion sickness, deck wetness, slamming and propeller emergence")),
                (tr("Results"), tr("Plots, tables and files for WAMIT, HydroStar and CSV"))):
            card = W.QLabel(f"<b style='color: #ffb347'>{title}</b><br>{text}")
            card.setWordWrap(True)
            card.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
            card.setStyleSheet("font-size: 12px; color: white; background: rgba(255, 255, 255, 28); "
                               "border-radius: 8px; padding: 8px")
            cards.addWidget(card, 1)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        shape = QtGui.QPainterPath()
        shape.addRoundedRect(QtCore.QRectF(self.rect()), 12, 12)
        p.setClipPath(shape)
        sky = QtGui.QLinearGradient(0, 0, width, height)
        sky.setColorAt(0, QtGui.QColor("#0a1c30"))
        sky.setColorAt(1, QtGui.QColor("#155a86"))
        p.fillRect(self.rect(), sky)
        x = np.linspace(0, width, 200)
        for level, length, phase in ((.62, 520, 0), (.74, 390, 2), (.86, 610, 4)):
            y = height * level + 12 * np.sin(2 * np.pi * x / length + phase)
            wave = QtGui.QPolygonF([QtCore.QPointF(a, b) for a, b in zip(x, y)]
                                   + [QtCore.QPointF(width, height), QtCore.QPointF(0, height)])
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor(47, 196, 214, 26))
            p.drawPolygon(wave)
        size = min(170, height - 24)
        logo.paint(p, QtCore.QRectF(22 + (170 - size) / 2, (height - size) / 2, size, size))


class Window(W.QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings or QtCore.QSettings("SPRAI", "SPRAI")
        self.results = None
        self.limits = cm.LIMITS
        style.apply(W.QApplication.instance())
        _fit(self, 1280, 820)
        self.setWindowIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(logo.image())))
        set_language(self.settings.value("language", "en"))
        self._build()
        QtGui.QShortcut(QtGui.QKeySequence("F1"), self, lambda: self.tabs.setCurrentIndex(3))
        self.set_ships([EXAMPLE])
        folder = self.settings.value("pesos", "")
        if folder and os.path.isdir(folder):
            self.set_folder(folder)

    def _build(self):
        """All the widgets, in the current language."""
        self.setWindowTitle(f"SPRAI {cm.VERSION} · {tr('Seakeeping prediction with AI')}")
        other = "es" if language() == "en" else "en"
        self.tabs = Pages(LANGUAGES[other], lambda: self.change_language(other))
        self.language_button = self.tabs.language
        self.tabs.add(self._home_tab(), tr("Home and Networks"))
        self.tabs.add(self._ships_tab(), tr("Ship and sea"))
        self.tabs.add(self._results_tab(), tr("Results"))
        self.tabs.add(self._help_tab(), tr("Help"))
        self.setCentralWidget(self.tabs)

    def change_language(self, code):
        """Build the window again in other language, keeping the data and what is shown."""
        rows = [self._inputs(n) for n in range(self.ship_table.rowCount())]
        events, same_sea = self.ship_events, self.same_sea.isChecked()
        row, column = self._row(), max(self.ship_table.currentColumn(), 0)
        folder, camera = self.folder.text(), (self.view.azimuth, self.view.elevation, self.view.zoom)
        tab, shown = self.tabs.currentIndex(), [w.currentIndex() for w in (self.ship, self.views, self.kind, self.part)]
        checks = [c.isChecked() for c in self.headings + [self.as_table]]
        set_language(code)
        self.settings.setValue("language", code)
        self._build()

        self.set_ships(rows)
        self.ship_events = events
        self.same_sea.setChecked(same_sea)
        self.view.azimuth, self.view.elevation, self.view.zoom = camera
        self.ship_table.setCurrentCell(row, column)
        self._show_ship(row)
        self._sketch(cm.COLUMNS[column])
        if folder:
            self.set_folder(folder)
        if self.results is not None:
            self.show_results(self.results, shown[0])
        for widget, index in zip((self.views, self.kind, self.part), shown[1:]):
            widget.setCurrentIndex(index)
        for check, on in zip(self.headings + [self.as_table], checks):
            check.setChecked(on)
        self.tabs.setCurrentIndex(tab)

    ## messages ----------------------------------------------------------------------------------
    def error(self, text):
        W.QMessageBox.warning(self, "SPRAI", text)

    def attempt(self, function, *args):
        """Run an action and show its error, if any. Returns None when it fails."""
        W.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            return function(*args)
        except (cm.SpraiError, OSError) as e:
            message = str(e)
        except Exception:
            message = tr("Unexpected error:") + "\n\n" + traceback.format_exc()
        finally:
            W.QApplication.restoreOverrideCursor()
        self.error(message)
        return None

    ## 1. home and networks -------------------------------------------------------------------------------
    def _home_tab(self):
        page, outer = W.QWidget(), W.QVBoxLayout()
        page.setLayout(outer)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(12)
        outer.addWidget(Banner())
        page.setMinimumHeight(560)
        card = Card(tr("Networks"))
        box = card.box
        outer.addWidget(card, 1)
        box.addWidget(_label(tr("Folder with the weights of the networks (.h5). To improve the prediction, "
                                "replace the files or choose another folder."), "subtitle"))
        line = W.QHBoxLayout()
        self.folder = W.QLineEdit()
        self.folder.setPlaceholderText(tr("Local or network path"))
        self.folder.returnPressed.connect(lambda: self.set_folder(self.folder.text()))
        line.addWidget(self.folder)
        line.addWidget(_button(tr("Choose folder…"), self.choose_folder, "primary"))
        line.addWidget(_button(tr("Check"), lambda: self.set_folder(self.folder.text())))
        line.addWidget(_button(tr("Create redes.json"), self.create_config))
        box.addLayout(line)
        self.net_state = W.QLabel(tr("No folder has been chosen yet."))
        box.addWidget(self.net_state)
        self.net_table = _table(0, [tr("Use"), tr("File"), tr("State"), tr("Detail")])
        self.net_table.horizontalHeader().setStretchLastSection(True)
        self.net_table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        self.net_table.verticalHeader().hide()
        self.net_table.setShowGrid(False)
        box.addWidget(self.net_table)
        return page

    def choose_folder(self):
        folder = W.QFileDialog.getExistingDirectory(self, tr("Weights folder"), self.folder.text())
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder):
        folder = folder.strip().strip('"')
        self.folder.setText(folder)
        states = self.attempt(prd.check_folder, folder)
        self.net_table.setRowCount(0)
        self.limits = cm.LIMITS if states is None else prd.read_config(folder)[1]
        self._check_ranges()
        if states is None:
            self.net_state.setText(tr("The folder cannot be used."))
            return
        self.settings.setValue("pesos", folder)
        self.net_table.setRowCount(len(states))
        for i, (group, name, state, detail) in enumerate(states):
            for j, text in enumerate(("Fn = 0" if group == "fn0" else "Fn > 0", name, tr(state), detail)):
                self.net_table.setItem(i, j, W.QTableWidgetItem(text))
        self.net_table.resizeColumnsToContents()
        texts = []
        for group, label in (("fn0", "Fn = 0"), ("fn", "Fn > 0")):
            mine = [s for s in states if s[0] == group]
            good = sum(s[2] == "correct" for s in mine)
            texts.append(tr("{case}: {n} of {m} networks correct", case=label, n=good, m=len(mine))
                         + ("" if good == len(mine) else " " + tr("(it cannot compute)")))
        self.net_state.setText("   |   ".join(texts))

    def create_config(self):
        folder = self.folder.text()
        if not os.path.isdir(folder):
            return self.error(tr("Choose the weights folder first."))
        path = os.path.join(folder, prd.CONFIG_NAME)
        if os.path.exists(path):
            return self.error(tr("The folder already has a redes.json. It has not been changed."))
        if self.attempt(prd.write_config, folder):
            W.QMessageBox.information(self, "SPRAI", tr("redes.json has been created with the current "
                                                        "configuration. Edit it only if the names, the inputs "
                                                        "or the outputs change."))

    ## 2. ships ----------------------------------------------------------------------------------
    # The table keeps one row per ship with every column of the input file. The columns of the sea
    # and the calculation point are hidden, and edited in the panel for the selected ship.
    def _ships_tab(self):
        page, box, head = _page(tr("Ship and sea"), tr("Define the ships, the sea and the points to study."))
        page.setMinimumHeight(700)
        compute = _button(tr("Compute"), self.compute, "primary")
        compute.setDefault(True)
        head.addWidget(compute)
        top = W.QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(self._parameters_panel())
        self.sketch = Figure(facecolor="white", dpi=100)
        self.sketch_canvas = FigureCanvasQTAgg(self.sketch)
        self.view, self.grip = drawing.View(self.sketch), None
        for event in ("button_press_event", "button_release_event", "motion_notify_event", "scroll_event",
                      "resize_event"):
            self.sketch_canvas.mpl_connect(event, self._turn)
        self.sketch_box, line = Card(), W.QHBoxLayout()
        line.setSpacing(4)
        line.addWidget(self.sketch_box.head, 1)
        self.view_buttons = {}
        for name, tip in VIEW_TIPS.items():
            button = self.view_buttons[name] = _button(tr(name), lambda n=name: self._go_to(n), "view")
            button.setCheckable(True)
            button.setToolTip(tr(tip))
            line.addWidget(button)
        self.sketch_box.box.addLayout(line)
        self.motion = QtCore.QTimer(self.sketch_canvas, interval=10)
        self.motion.timeout.connect(self._move)
        self._mark_view()
        self.sketch_box.box.addWidget(self.sketch_canvas, 1)
        self.sketch_box.box.addWidget(_line(tr("Drag to turn, wheel to zoom, double click for the 3D view. Illustrative hull, "
                                               "generated from the coefficients."), "quiet"))
        top.addWidget(self.sketch_box, 1)
        box.addLayout(top, 1)

        card, line = Card(), W.QHBoxLayout()
        for text, action in ((tr("Add ship…"), self.add_ship), (tr("Edit ship…"), self.edit_ship),
                             (tr("Remove ship"), self.remove_ship), (tr("Import CSV…"), self.import_ships),
                             (tr("Save CSV…"), self.export_ships)):
            line.addWidget(_button(text, action))
        self.range_state = W.QLabel()
        self.range_state.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        line.addSpacing(8)
        line.addWidget(self.range_state, 1)
        card.box.addLayout(line)
        table = self.ship_table = _table(0, [c + _column_unit(c) for c in cm.COLUMNS], editable=True)
        for i, name in enumerate(cm.COLUMNS):
            tip = tr(FIELDS[name])
            if name in estimate.FORMULAS:
                tip += "\n" + tr("Leave it empty to estimate it:") + " " + _formula(name)
            table.horizontalHeaderItem(i).setToolTip(tip)
            table.setColumnHidden(i, name not in cm.HULL)
        table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setMinimumSectionSize(44)
        table.setFixedHeight(134)
        table.setItemDelegate(Centred(table))
        table.itemChanged.connect(self._ship_changed)
        table.currentCellChanged.connect(self._cell_selected)
        card.box.addWidget(table)
        self.estimate_note = _line("", "quiet")
        self.estimate_note.linkActivated.connect(lambda _: self.tabs.setCurrentIndex(3))
        card.box.addWidget(self.estimate_note)
        box.addWidget(card)
        return page

    def _parameters_panel(self):
        panel, area, inside = Card(), W.QScrollArea(), W.QWidget()
        inside.setObjectName("clear")
        box = W.QVBoxLayout(inside)
        box.setContentsMargins(0, 0, 6, 0)
        box.setSpacing(7)
        area.setWidget(inside)
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.viewport().setAutoFillBackground(False)
        panel.box.addWidget(area)
        panel.setFixedWidth(392)
        self.fields = {}                                  # column of the ship table -> editor

        def heading(text):
            label = _label(text, "heading")
            if box.count():
                box.addSpacing(5)
            box.addWidget(label)
            return label

        def editor(tip):
            edit = W.QLineEdit()
            edit.setMinimumWidth(40)
            edit.setToolTip(tip)
            return edit

        def fill(grid, names):
            for k, (name, label) in enumerate(names.items()):
                if name == "Mod":
                    edit = W.QComboBox()
                    edit.setMinimumWidth(148)
                    edit.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
                    edit.addItems(list(cm.SPECTRA.values()))
                    edit.activated.connect(lambda i: self._set_parameter("Mod", str(i + 1)))
                else:
                    edit = editor(tr(FIELDS[name]))
                    edit.textEdited.connect(lambda text, n=name: self._set_parameter(n, text))
                self.fields[name] = edit
                grid.addWidget(W.QLabel(label), k // 2, 2 * (k % 2))
                grid.addWidget(edit, k // 2, 2 * (k % 2) + 1)

        heading(tr("Sea"))
        grid = W.QGridLayout()
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(3, 2)
        fill(grid, {"Mod": tr("Spectrum"), "Dir": tr("Direction [°]"), "Hs": "Hs [m]", "Tp": "Tp [s]"})
        box.addLayout(grid)
        self.same_sea = W.QCheckBox(tr("The same sea for all the ships"))
        self.same_sea.clicked.connect(self._share_sea)
        box.addWidget(self.same_sea)

        self.point_title = heading("")
        line = W.QHBoxLayout()
        for name in ("Xp", "Yp", "Zp"):
            self.fields[name] = editor(tr(FIELDS[name]))
            self.fields[name].textEdited.connect(lambda text, n=name: self._set_parameter(n, text))
            line.addWidget(W.QLabel(f"{name} [m]"))
            line.addWidget(self.fields[name])
        box.addLayout(line)

        self.event_title = heading("")
        self.event_editors, grid = {}, W.QGridLayout()
        for j, text in enumerate(("X [m]", "Y [m]", "Z [m]"), 1):
            grid.addWidget(W.QLabel(text), 0, j)
        for i, (kind, (label, height, sign)) in enumerate(sk.EVENTS.items(), 1):
            check = W.QCheckBox(tr(label))
            check.clicked.connect(self._store_events)
            edits = [editor(tr("From the stern, positive forward")),
                     editor(tr("From the centreline, positive to port")),
                     editor(tr("From the waterline, positive upwards.") + " " + tr(
                         "It is the freeboard at that point." if sign > 0 else
                         "The {height} at that point, with negative sign.", height=tr(height)))]
            edits[2].setPlaceholderText("> 0" if sign > 0 else "< 0")
            grid.addWidget(check, i, 0)
            for j, edit in enumerate(edits, 1):
                edit.textEdited.connect(lambda _, c=check: (c.setChecked(True), self._store_events()))
                grid.addWidget(edit, i, j)
            self.event_editors[kind] = (check, edits)
        for j in (1, 2, 3):
            grid.setColumnStretch(j, 1)
        box.addLayout(grid)

        self.range_title = heading("")
        self.range = RangeCheck(3)
        box.addWidget(self.range)
        box.addStretch()
        return panel

    def _check_ranges(self):
        """Compare the ships with those used for training: the selected one in the panel, all in the table."""
        table, out = self.ship_table, []
        table.blockSignals(True)
        for n in range(table.rowCount()):
            values = _numbers(self._values(n))
            bad = [r for r in cm.training_check(values, self.limits) if r[-1] is False]
            if bad:
                out.append(str(n + 1))
            notes = {}                                    # column -> why it is marked
            for name, value, low, high, _ in bad:
                for column in name.split("/") if name in ("L/B", "B/T") else [name.split("/")[0]]:
                    notes.setdefault(column, []).append(
                        tr("{name} = {value:.3g}, training range {low:g} to {high:g}", name=name, value=value, low=low, high=high))
            for i, column in enumerate(cm.HULL):
                item, guess = table.item(n, i), n < len(self.estimated) and column in self.estimated[n]
                if item:
                    if guess:
                        notes.setdefault(column, []).append(tr("Estimated:") + " " + _formula(column))
                    font = item.font()
                    font.setItalic(guess)
                    item.setFont(font)
                    wrong = any(column in r[0].split("/") for r in bad)
                    item.setBackground(QtGui.QColor("#ffe9d1") if wrong else QtGui.QBrush())
                    item.setForeground(QtGui.QColor("#8a3208" if wrong else style.TEAL if guess else INK))
                    item.setToolTip("\n".join(notes.get(column, [])))
        table.blockSignals(False)
        ships = ", ".join(str(n + 1) for n, names in enumerate(self.estimated) if names)
        self.estimate_note.setStyleSheet(style.NOTICE if ships else "")
        self.estimate_note.setText(
            tr("<b>Ship {ships}: data estimated with formulas</b> (in blue italics). They are approximate, and the results "
               "depend on them.", ships=ships)
            + f" <a href='help' style='color: {style.TEAL}'>{tr('See the formulas')}</a>" if ships else
            tr("If you do not know a value, empty its cell and it will be estimated with a formula."))
        if table.rowCount():
            self.range.show_ship(_numbers(self._values(self._row())), self.limits)
        self.range_state.setText(tr("⚠ Outside the training range: ship {list}", list=", ".join(out)) if out else
                                 tr("✓ All the ships are within the training range"))
        self.range_state.setStyleSheet(f"color: {RangeCheck.BAD if out else RangeCheck.GOOD}")

    def _row(self):
        return max(self.ship_table.currentRow(), 0)

    def _set_parameter(self, name, text):
        rows = range(self.ship_table.rowCount()) if name in SEA_STATE and self.same_sea.isChecked() else [self._row()]
        for n in rows:
            self.ship_table.item(n, cm.COLUMNS.index(name)).setText(text)
        self._sketch(name)

    def _share_sea(self, on):
        if on:
            values = self._values(self._row())
            for name in SEA_STATE:
                self._set_parameter(name, values[name])

    def _store_events(self, *_):
        self.ship_events[self._row()] = {
            kind: (check.isChecked(), [e.text() for e in edits]) for kind, (check, edits) in self.event_editors.items()}
        self._sketch()

    def _usual_events(self, values):
        """Usual points. The height of the deck and the depth of the propeller have to be given."""
        try:
            L, T = _number(values["L"]), _number(values["T"])
        except ValueError:
            return {kind: (False, [""] * 3) for kind in sk.EVENTS}
        return {"deck": (False, [f"{L:g}", "0", ""]), "slam": (False, [f"{.9 * L:g}", "0", f"{-T:g}"]),
                "prop": (False, ["0", "0", ""])}

    def _values(self, n):
        items = [self.ship_table.item(n, i) for i in range(len(cm.COLUMNS))]
        return {c: i.text().strip() if i else "" for c, i in zip(cm.COLUMNS, items)}

    def _inputs(self, n):
        """Texts of a ship, without those that are estimated."""
        return ["" if c in self.estimated[n] else text for c, text in self._values(n).items()]

    def _estimate(self, n):
        """Write the estimated values of a ship again."""
        found = estimate.fill(_numbers(self._values(n)), self.estimated[n])
        self.ship_table.blockSignals(True)
        for name in self.estimated[n]:
            self.ship_table.item(n, cm.COLUMNS.index(name)).setText(f"{found[name]:.4g}" if name in found else "")
        self.ship_table.blockSignals(False)

    def _cell_selected(self, row, column, old_row=-1, *_):
        if row < 0 or row >= len(self.ship_events):
            return
        if row != old_row:
            self._show_ship(row)
        self._sketch(cm.COLUMNS[column] if column >= 0 else None)

    def _ship_changed(self, item):
        if item.row() == self._row() and item.row() < len(self.ship_events) and item.column() < len(cm.HULL):
            name = cm.COLUMNS[item.column()]
            if name in estimate.FORMULAS:                 # an empty cell is estimated
                (self.estimated[item.row()].discard if item.text().strip() else self.estimated[item.row()].add)(name)
            self._estimate(item.row())
            self._sketch(name)
            self._check_ranges()

    def _show_ship(self, n):
        """Show in the panel the parameters of a ship."""
        values = self._values(n)
        for name, edit in self.fields.items():
            if name == "Mod":
                edit.setCurrentIndex(1 if values["Mod"] == "2" else 0)
            else:
                edit.setText(values[name])
        for kind, (check, edits) in self.event_editors.items():
            on, texts = self.ship_events[n][kind]
            check.setChecked(on)
            for edit, text in zip(edits, texts):
                edit.setText(text)
        self.point_title.setText(tr("Calculation point of ship {n}", n=n + 1))
        self.event_title.setText(tr("Events of ship {n}", n=n + 1))
        self.range_title.setText(tr("Training range, ship {n}", n=n + 1))
        self.sketch_box.setTitle(tr("Ship {n}", n=n + 1))
        self._check_ranges()

    def _sketch(self, active=None):
        """Drawing of the selected ship. While a value is not valid the last drawing is kept."""
        try:
            values = {c: _number(text) for c, text in self._values(self._row()).items()}
            cm.Ships([list(values.values())])
        except (ValueError, cm.SpraiError):
            return
        points = []
        for kind, (on, texts) in self.ship_events[self._row()].items():
            try:
                if on:
                    points.append((tr(sk.EVENTS[kind][0]), tuple(map(_number, texts))))
            except ValueError:
                pass                                      # it is still being written
        self.view.show(values, active, points)
        self.sketch_canvas.draw_idle()

    def _go_to(self, name):
        """Turn the ship until the camera is in a view."""
        self.way, self.clock = self.view.move_to(name), QtCore.QElapsedTimer()
        self.clock.start()
        self.motion.start()
        self._mark_view(name)

    def _move(self):
        t = min(self.clock.elapsed() / MOTION, 1)
        if t == 1:
            self.motion.stop()
        self.way(t * t * (3 - 2 * t))                     # it starts and stops slowly
        self.sketch_canvas.draw_idle()

    def _mark_view(self, name=None):
        name = name or self.view.view()
        for n, button in self.view_buttons.items():
            button.setChecked(n == name)

    def _turn(self, event):
        """Mouse on the drawing of the ship."""
        if event.name in ("scroll_event", "button_press_event"):
            self.motion.stop()
        if event.name == "scroll_event":
            self.view.scale(1.15 ** event.step)
        elif event.name == "resize_event":
            self.view.draw()
        elif event.name == "button_press_event" and event.dblclick:
            self.view.home()
        elif event.name == "motion_notify_event" and self.grip:
            x, y = self.grip
            self.grip = event.x, event.y
            self.view.turn(.4 * (x - event.x), .3 * (y - event.y))
        else:
            self.grip = (event.x, event.y) if event.name == "button_press_event" else None
            return
        if not self.motion.isActive():
            self._mark_view()
        self.sketch_canvas.draw_idle()

    def set_ships(self, table, events=()):
        self.ship_events, self.estimated = [], []
        self.ship_table.setRowCount(0)
        for row in table:
            self._append(row)
        for e in events:
            texts = [f"{e[k]:g}" for k in "xyz"]
            self.ship_events[e["ship"]][e["kind"]] = (True, texts)
        rows = [self._values(n) for n in range(len(table))]
        self.same_sea.setChecked(all(r[c] == rows[0][c] for r in rows for c in SEA_STATE))
        self._select(0)

    def _select(self, n):
        self.ship_table.setCurrentCell(n, 0)
        self._show_ship(n)
        self._sketch()

    def _append(self, row, events=None):
        n = self.ship_table.rowCount()
        self.ship_table.insertRow(n)
        self.ship_table.setVerticalHeaderItem(n, W.QTableWidgetItem(tr("Ship {n}", n=n + 1)))
        self.ship_table.blockSignals(True)
        for i, v in enumerate(row):
            text = v if isinstance(v, str) else "" if np.isnan(v) else f"{v:.10g}"
            self.ship_table.setItem(n, i, W.QTableWidgetItem(text))
        self.ship_table.blockSignals(False)
        self.estimated.append({c for c, text in self._values(n).items() if not text and c in estimate.FORMULAS})
        self._estimate(n)
        self.ship_events.append(events or self._usual_events(self._values(n)))

    def _ask_ship(self, new):
        """Data of a ship, starting from the current one: its texts, with "" in what is estimated, or None."""
        n = self._row()
        old = self._values(n)
        dialog = ShipDialog(self, old, self.limits, self.estimated[n], new)
        if not dialog.exec():
            return None
        values = dialog.values
        if old["Xp"] == old["XG"]:                        # the calculation point stays at the centre of gravity
            values["Xp"] = values["XG"]
        same = all(values[c] == old[c] for c in ("L", "T"))
        return ["" if c in dialog.estimated() else text for c, text in values.items()], same

    def add_ship(self):
        """Ask for the data of a new ship, and check them before adding it."""
        n, answer = self._row(), self._ask_ship(True)
        if answer:
            self._append(answer[0], dict(self.ship_events[n]) if answer[1] else None)
            self._select(self.ship_table.rowCount() - 1)

    def edit_ship(self):
        n, answer = self._row(), self._ask_ship(False)
        if answer:
            self.ship_table.blockSignals(True)
            for i, text in enumerate(answer[0]):
                self.ship_table.item(n, i).setText(text)
            self.ship_table.blockSignals(False)
            self.estimated[n] = {c for c, text in zip(cm.COLUMNS, answer[0]) if not text and c in estimate.FORMULAS}
            self._estimate(n)
            if not answer[1]:
                self.ship_events[n] = self._usual_events(self._values(n))
            self._select(n)

    def remove_ship(self):
        if self.ship_table.rowCount() > 1:
            n = self._row()
            del self.ship_events[n], self.estimated[n]
            self.ship_table.removeRow(n)
            for i in range(self.ship_table.rowCount()):
                self.ship_table.setVerticalHeaderItem(i, W.QTableWidgetItem(tr("Ship {n}", n=i + 1)))
            self._select(min(n, self.ship_table.rowCount() - 1))

    def ships(self):
        table = []
        for n in range(self.ship_table.rowCount()):
            row = []
            for name, text in zip(cm.COLUMNS, self._inputs(n)):
                try:
                    row.append(np.nan if name in self.estimated[n] else _number(text))
                except ValueError:
                    raise cm.SpraiError(tr("Ship {n}: {name} is not a number.", n=n + 1, name=name)) from None
            table.append(row)
        return cm.Ships(table)

    def events(self):
        """Events to study, as arguments of seakeeping.add_event."""
        out = []
        for n, events in enumerate(self.ship_events):
            for kind, (on, texts) in events.items():
                if on:
                    try:
                        out.append((n, kind, *map(_number, texts)))
                    except ValueError:
                        raise cm.SpraiError(tr("Ship {n}, {event}: a coordinate is missing (X, Y or Z).",
                                               n=n + 1, event=tr(sk.EVENTS[kind][0]).lower())) from None
        return out

    def import_ships(self):
        path = W.QFileDialog.getOpenFileName(self, tr("Ship file"), "", "CSV (*.csv)")[0]
        ships = self.attempt(cm.read_inputs, path) if path else None
        if ships:
            self.set_ships(ships.inputs())

    def export_ships(self):
        ships = self.attempt(self.ships)
        path = W.QFileDialog.getSaveFileName(self, tr("Save ships"), "input.csv", "CSV (*.csv)")[0] if ships else ""
        if path:
            self.attempt(self._write_ships, path, ships)

    @staticmethod
    def _write_ships(path, ships):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([cm.COLUMNS] + [["" if np.isnan(v) else f"{v:.10g}" for v in row]
                                                    for row in ships.inputs()])

    def compute(self):
        if not self.folder.text():
            self.tabs.setCurrentIndex(0)
            return self.error(tr("Choose the weights folder first."))
        r = self.attempt(self._compute)
        if r is not None:
            self.show_results(r, self._row())

    def _compute(self):
        events = self.events()
        r = program.run(self.ships(), self.folder.text())
        for event in events:
            sk.add_event(r, *event)
        return r

    ## 3. results --------------------------------------------------------------------------------
    def _results_tab(self):
        page, outer, head = _page(tr("Results"), tr("Motions, hydrodynamic coefficients and behaviour at sea."))
        page.setMinimumHeight(580)
        head.addWidget(_button(tr("Open saved case…"), self.open_case))
        head.addWidget(_button(tr("Save results…"), self.save, "primary"))
        box = W.QHBoxLayout()
        box.setSpacing(12)
        outer.addLayout(box, 1)
        side = Card()
        left = side.box
        self.ship, self.kind, self.part = W.QComboBox(), W.QComboBox(), W.QComboBox()
        for label, combo in ((tr("Ship"), self.ship), (tr("Quantity"), self.kind), (tr("Components"), self.part)):
            left.addWidget(_label(label, "heading"))
            left.addWidget(combo)
            left.addSpacing(5)
        left.addWidget(_label(tr("Headings (180° = head seas)"), "heading"))
        self.headings = []
        for a, (colour, dash, marker) in zip(cm.ANGLES, STYLES):
            check = W.QCheckBox(f"{a}°")
            check.setIcon(self._line_icon(colour, dash))
            check.setIconSize(QtCore.QSize(34, 12))
            check.setChecked(True)
            check.toggled.connect(self.draw)
            self.headings.append(check)
            left.addWidget(check)
        self.as_table = W.QCheckBox(tr("Show the data in a table"))
        self.as_table.toggled.connect(self.draw)
        left.addSpacing(10)
        left.addWidget(self.as_table)
        left.addWidget(_label(tr("Double click on a plot to enlarge it or to return to the six."), "quiet", wrap=True))
        left.addStretch()
        side.setFixedWidth(250)
        box.addWidget(side)

        card = Card()
        right = card.box
        self.notice = W.QLabel(tr("There are no results yet. Compute a case or open a saved one."))
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        area = W.QScrollArea()
        area.setWidget(self.notice)
        area.setWidgetResizable(True)
        area.setMaximumHeight(44)
        self.notice.setObjectName("quiet")
        area.viewport().setAutoFillBackground(False)
        self.notice.setAutoFillBackground(False)
        self.views = W.QTabBar()
        self.views.setDrawBase(False)
        self.views.setExpanding(False)
        for name in [*VIEWS, "Seakeeping data"]:
            self.views.addTab(tr(name))
        right.addWidget(self.views)
        right.addWidget(area)
        self.figure = Figure(facecolor="white", dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect("button_press_event", self._zoom)
        plot, inner = W.QWidget(), W.QVBoxLayout()
        plot.setLayout(inner)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(self.canvas, 1)
        inner.addWidget(Toolbar(self.canvas, plot, coordinates=False))
        self.data_table = _table()
        self.sum_table = _summary_table()
        self.stack = W.QStackedWidget()
        for widget in (plot, self.data_table, self.sum_table):
            self.stack.addWidget(widget)
        right.addWidget(self.stack, 1)
        box.addWidget(card, 1)

        self.views.currentChanged.connect(self._fill_kinds)
        self.kind.currentIndexChanged.connect(self.draw)
        self.ship.currentIndexChanged.connect(self.draw)
        self.part.currentIndexChanged.connect(self.draw)
        self._fill_kinds()
        return page

    @staticmethod
    def _line_icon(colour, dash):
        pixmap = QtGui.QPixmap(34, 12)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        style = QtCore.Qt.PenStyle.SolidLine if dash == "-" else QtCore.Qt.PenStyle.DashLine
        painter.setPen(QtGui.QPen(QtGui.QColor(colour), 3, style))
        painter.drawLine(1, 6, 33, 6)
        painter.end()
        return QtGui.QIcon(pixmap)

    def _fill_kinds(self, *_):
        """Magnitudes and components of the chosen window."""
        kinds, groups = [*VIEWS.values(), ([], [])][self.views.currentIndex()]
        self.kinds = kinds
        self.parts = [list(components) for _, components in groups]
        names = CURVES[kinds[0]][0] if kinds else []
        self.parts += [[k] for k in range(len(names))]
        for combo, texts in ((self.kind, [tr(k) for k in kinds]),
                             (self.part, [_group_name(name) for name, _ in groups] + [tr(n) for n in names])):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(texts)
            combo.setEnabled(len(texts) > 1)
            combo.blockSignals(False)
        self.draw()

    def show_results(self, r, ship=0):
        self.results = r
        self.ship.blockSignals(True)
        self.ship.clear()
        self.ship.addItems([tr('Ship {n}', n=i + 1) + f" (L = {L:g} m, Fn = {fn:g})"
                            for i, (L, fn) in enumerate(zip(r.ships.L, r.ships.Fn))])
        self.ship.setCurrentIndex(ship)
        self.ship.blockSignals(False)
        self.notice.setText("\n".join("⚠ " + message(w) for w in r.warnings)
                            or tr("Computed on {date}, without warnings.", date=r.date))
        self.tabs.setCurrentIndex(2)
        self.draw()

    def draw(self, *_):
        self.figure.clear()
        self.lines = []                                   # (axes, line)
        r, s, name = self.results, self.ship.currentIndex(), self.kinds[self.kind.currentIndex()] if self.kinds else ""
        self.stack.setCurrentIndex(1 if self.as_table.isChecked() and name else 0 if name else 2)
        self.as_table.setEnabled(bool(name))
        if r is None or s < 0:
            self.canvas.draw_idle()
            return
        if not name:
            fill_summary(self.sum_table, r, s)
            return
        names, function, unit = CURVES[name]
        shown = self.parts[self.part.currentIndex()]
        curves = [(f"{tr(names[k])} [{unit(k)}]", function(r, s, k)) for k in shown]
        self._fill_data(r.w[s], curves)
        many = len(shown) > 1
        axes = self.figure.subplots(2 if many else 1, 3 if many else 1, squeeze=False, sharex=True).flat
        for ax, k, (title, values) in zip(axes, shown, curves):
            ax.component = k
            for h, check in enumerate(self.headings):
                if check.isChecked():
                    colour, dash, marker = STYLES[h]
                    self.lines += [(ax, line) for line in ax.plot(
                        r.w[s], values[h], color=colour, ls=dash, lw=1.6 if many else 2, marker=marker,
                        ms=0 if many else 4, mec="white", mew=.7, label=f"{cm.ANGLES[h]}°")]
            ax.set_title(title, loc="left", color=INK, fontsize=9 if many else 11, fontweight="bold")
            ax.grid(color=GRID, lw=.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=QUIET, labelsize=8 if many else 9)
            ax.ticklabel_format(axis="y", scilimits=(-3, 4), useMathText=True)
            ax.yaxis.get_offset_text().set(color=QUIET, fontsize=8)
            ax.yaxis.set_offset_position("right" if many else "left")
            if ax.get_subplotspec().is_last_row():
                ax.set_xlabel(tr("Wave frequency [rad/s]"), color=QUIET, fontsize=8 if many else 9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
        self.figure.suptitle(f"{tr(name)} · {self.ship.currentText()}", x=.01, ha="left", color=INK, fontsize=11)
        if self.lines:
            first = [line for ax, line in self.lines if ax is self.lines[0][0]]
            self.figure.legend(handles=first, loc="outside lower center", ncols=len(first), frameon=False,
                               fontsize=9, labelcolor=INK)
        self.canvas.draw_idle()

    def _zoom(self, event):
        """Double click: from the six plots to one of them, and back."""
        if not event.dblclick or event.inaxes is None or len(self.parts) < 2:
            return
        now, k = self.parts[self.part.currentIndex()], event.inaxes.component
        self.part.setCurrentIndex(self.parts.index([k]) if len(now) > 1
                                  else next(i for i, p in enumerate(self.parts) if k in p))

    def _hover(self, event):
        best = None
        for ax, line in self.lines:
            if ax is event.inaxes:
                points = ax.transData.transform(np.column_stack(line.get_data()))
                d = np.hypot(*(points - [event.x, event.y]).T)
                if np.isfinite(d).any() and (best is None or np.nanmin(d) < best[0]):
                    best = (np.nanmin(d), line, int(np.nanargmin(d)))
        if best is None or best[0] > 15:
            return W.QToolTip.hideText()
        x, y = (v[best[2]] for v in best[1].get_data())
        W.QToolTip.showText(QtGui.QCursor.pos(), f"{tr('Heading')} {best[1].get_label()}\n{x:.4g} rad/s\n{y:.4g}",
                            self.canvas)

    def _fill_data(self, w, curves):
        t = self.data_table
        t.clear()
        t.setRowCount(cm.NFREQS)
        t.setColumnCount(1 + cm.NHEADS * len(curves))
        t.setHorizontalHeaderLabels(["ω [rad/s]"] + [f"{title}\n{a}°" for title, _ in curves for a in cm.ANGLES])
        for f in range(cm.NFREQS):
            for j, v in enumerate([w[f]] + [v for _, values in curves for v in values[:, f]]):
                t.setItem(f, j, W.QTableWidgetItem(f"{v:.5g}" if np.isfinite(v) else tr("not valid")))
        t.resizeColumnsToContents()

    def ask_formats(self):
        """Formats chosen by the user, or None if the dialog is cancelled."""
        dialog, box = W.QDialog(self), W.QVBoxLayout()
        dialog.setWindowTitle(tr("Save results"))
        dialog.setLayout(box)
        box.addWidget(W.QLabel(tr("Formats to save:")))
        saved, checks = self.settings.value("formatos", "csv").split("-"), {}
        for name, text in FORMATS.items():
            checks[name] = W.QCheckBox(tr(text))
            checks[name].setChecked(name in saved)
            box.addWidget(checks[name])
        box.addWidget(W.QLabel(tr("case.npz is always saved too, to open the case again in SPRAI.")))
        buttons = W.QDialogButtonBox()
        buttons.addButton(tr("Choose folder…"), W.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("Cancel"), W.QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)
        self.format_dialog = dialog
        if not dialog.exec():
            return None
        chosen = [name for name, check in checks.items() if check.isChecked()]
        self.settings.setValue("formatos", "-".join(chosen))
        return chosen

    def save(self):
        if self.results is None:
            return self.error(tr("There are no results to save yet."))
        formats = self.ask_formats()
        if formats is None:
            return
        parent = W.QFileDialog.getExistingDirectory(self, tr("Folder where the results will be saved"),
                                                    self.settings.value("salida", ""))
        folder = self.attempt(sv.save_all, self.results, parent, None, formats) if parent else None
        if folder:
            self.settings.setValue("salida", parent)
            W.QMessageBox.information(self, "SPRAI", tr("Results saved in") + f":\n{folder}")

    def open_case(self):
        path = W.QFileDialog.getOpenFileName(self, tr("Saved case"), self.settings.value("salida", ""),
                                             tr("SPRAI case") + " (*.npz)")[0]
        r = self.attempt(sv.load_case, path) if path else None
        if r is not None:
            self.set_ships(r.ships.inputs(), r.events)
            self.show_results(r)


    ## 4. help -----------------------------------------------------------------------------------
    def _help_tab(self):
        page, box, _ = _page(tr("Help"), tr("How to use SPRAI in five steps. F1 opens this page."))
        columns, left, right = W.QHBoxLayout(), W.QVBoxLayout(), W.QVBoxLayout()
        columns.setSpacing(12)
        columns.addLayout(left, 3)
        columns.addLayout(right, 2)
        box.addLayout(columns)
        box.addStretch()

        def card(where, title, rows, number=False):
            c, grid = Card(title), W.QGridLayout()
            grid.setVerticalSpacing(10)
            grid.setHorizontalSpacing(12)
            grid.setColumnStretch(1, 1)
            for k, (name, text) in enumerate(rows):
                if number:
                    grid.addWidget(_label(str(k + 1), "step"), k, 0, QtCore.Qt.AlignmentFlag.AlignTop)
                grid.addWidget(_label(f"<b>{name}</b><br>{text}", "", wrap=True), k, 1)
            c.box.addLayout(grid)
            where.addWidget(c)

        card(left, tr("Quick guide"), [
            (tr("Choose the networks"), tr("In Home and Networks, choose the folder with the .h5 files. The table says which "
                                           "ones are correct, missing or not valid.")),
            (tr("Define the ships"), tr("In Ship and sea, add a ship or edit the one that is there. Write L, B, T, Cb and ZG, "
                                        "and mark Estimate in what you do not know. The program says if the ship is within "
                                        "the training range.")),
            (tr("Define the sea and the points"), tr("Choose the spectrum, its direction (-1 = no spreading), Hs and Tp. The "
                                                     "motions are given at the calculation point. The events (deck wetness, "
                                                     "slamming and propeller emergence) are optional.")),
            (tr("Compute"), tr("Press Compute. All the ships of the table are computed, and the results open.")),
            (tr("Study and save the results"), tr("Choose the ship, the quantity and the components. A double click enlarges a "
                                                  "plot. Save results writes files for CSV, WAMIT or HydroStar, and "
                                                  "case.npz, which SPRAI can open again.")),
        ], number=True)
        card(left, tr("Frequent messages"), [
            (tr("Outside the training range"), tr("The ship can be computed, but the prediction may not be reliable.")),
            (tr("Encounter frequency that is not valid (9999.9)"), tr("Those points are left out of the results.")),
            (tr("Only part of the wave energy is integrated"), tr("The motions at those headings are below the real ones.")),
            (tr("GMT is not positive"), tr("The ship is not stable. Check ZG, or write the real GMT.")),
            (tr("Missing networks"), tr("The files must have the expected names. If yours are different, press Create "
                                        "redes.json and write them there.")),
        ])
        contact = Card(tr("Contact"))
        text = _label(f"<b>{CONTACT[0]}</b><br>{CONTACT[1]}<br><br>"
                      f"<a href='mailto:{CONTACT[2]}' style='color: {style.TEAL}'>{CONTACT[2]}</a>", "", wrap=True)
        text.setOpenExternalLinks(True)
        text.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextBrowserInteraction)
        contact.box.addWidget(text)
        right.addWidget(contact)
        card(right, tr("Axes and signs"), [
            ("X", tr("From the stern, positive forward")),
            ("Y", tr("From the centreline, positive to port")),
            ("Z", tr("From the waterline, positive upwards. In the events, Z is positive for deck wetness and negative for "
                     "slamming and the propeller.")),
            (tr("Heading"), tr("180° head seas, 90° waves towards port, 0° following seas")),
        ])
        card(right, tr("Data estimated with formulas"), [
            (tr("They are indicative"), tr(ESTIMATED)),
            ("Cb", tr("Mean of the training ships of the same type")),
            *((name, _formula(name).partition(" = ")[2]) for name in estimate.FORMULAS)])
        left.addStretch()
        right.addStretch()
        return page


def main():
    app = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    window = Window()
    window.showMaximized()                                # it fills the screen, whatever its resolution
    return app.exec()
