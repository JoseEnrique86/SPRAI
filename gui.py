"""Graphic interface of SPRAI (texts in Spanish)."""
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
import main as program
import predict as prd
import save as sv
import seakeeping as sk

# colour, line and marker of each heading: always the same, whatever headings are shown
STYLES = [("#257de0", "-", "o"), ("#f47230", "--", "s"), ("#00b894", "-", "^"), ("#f2a600", "--", "D"),
          ("#ee7fac", "-", "v"), ("#008a17", "--", "P"), ("#6a4ce2", "-", "X")]
INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

FIELDS = {
    "L": "Eslora en la flotación [m]", "B": "Manga en la flotación [m]", "T": "Calado [m]",
    "Cb": "Coeficiente de bloque", "Cf": "Coeficiente de la flotación",
    "Cm": "Coeficiente de la maestra", "CC": "Coeficiente del plano de crujía",
    "Xb": "Centro de carena, X desde popa [m]", "Zb": "Centro de carena, Z desde la flotación [m]",
    "XG": "Centro de gravedad, X desde popa [m]", "YG": "Centro de gravedad, Y [m]",
    "ZG": "Centro de gravedad, Z desde la flotación [m]",
    "GMT": "Altura metacéntrica transversal [m]", "GML": "Altura metacéntrica longitudinal [m]",
    "Fn": "Número de Froude (0 = parado)", "beta": "Rumbo (no se usa: se calculan los siete)",
    "Mod": "Espectro: 1 Pierson-Moskowitz, 2 JONSWAP",
    "Dir": "Dirección principal del oleaje [°] (-1 = sin dispersión)",
    "Tp": "Periodo de pico [s]", "Hs": "Altura significativa [m]",
    "Xp": "Punto de cálculo, X desde popa [m]", "Yp": "Punto de cálculo, Y [m]",
    "Zp": "Punto de cálculo, Z desde la flotación [m]"}
EXAMPLE = [175, 25.4, 9.5, .572, .711, .97, .9, 84.98, -4.2, 84.98, 0, 0, 1, 220, 0, 180, 1, -1, 10, 3,
           84.98, 0, 0]

_DOFS = ["Avance (surge)", "Desvío (sway)", "Arfada (heave)", "Balance (roll)", "Cabeceo (pitch)",
         "Guiñada (yaw)"]
_FORCES = ["Fuerza X", "Fuerza Y", "Fuerza Z", "Momento X", "Momento Y", "Momento Z"]
FORMATS = {"csv": "CSV (tablas de SPRAI)", "wamit": "WAMIT (.1, .3, .4 y .hst)",
           "hydrostar": "HydroStar (texto para ARIANE)"}
_TERMS = [t[0] + "," + t[1] for t in cm.TERMS]


def _short(name):
    return name.split(" (")[0].lower()


# six motions, six loads, and the terms of the matrices in the order of their rows
_SIX = [("Los 6 movimientos", range(6))]
_SIX_LOADS = [("Las 3 fuerzas y los 3 momentos", range(6))]
_SIX_TERMS = [(f"Filas {a} y {b}: {_short(_DOFS[a - 1])} y {_short(_DOFS[b - 1])}", range(k, k + 6)) for a, b, k in ((1, 2, 0), (3, 4, 6), (5, 6, 12))]


def _unit(i, linear, angular):
    return linear if i < 3 else angular


def _matrix_unit(k, base):
    i, j = (int(c) - 1 for c in cm.TERMS[k])
    return base + ["", "·m", "·m²"][(i > 2) + (j > 2)]


# name -> (components, function(results, ship, component) -> [heading, frequency], unit(component))
CURVES = {
    "RAO": (_DOFS, lambda r, s, k: np.abs(r.rao[s, :, :, k]), lambda k: _unit(k, "m/m", "rad/m")),
    "Fase de la RAO": (_DOFS, lambda r, s, k: np.degrees(np.angle(r.rao[s, :, :, k])), lambda k: "°"),
    "Espectro de respuesta": (_DOFS, lambda r, s, k: np.abs(r.rao[s, :, :, k]) ** 2 * r.Sw[s],
                              lambda k: _unit(k, "m²·s", "rad²·s")),
    "Espectro de oleaje": (["Oleaje"], lambda r, s, k: r.Sw[s], lambda k: "m²·s"),
    "Fuerzas de excitación": (_FORCES, lambda r, s, k: np.abs(r.F[s, :, :, k]),
                              lambda k: _unit(k, "N/m", "N·m/m")),
    "Fase de las fuerzas": (_FORCES, lambda r, s, k: np.degrees(np.angle(r.F[s, :, :, k])), lambda k: "°"),
    "Masa añadida": (_TERMS, lambda r, s, k: _term(r.A, s, k), lambda k: _matrix_unit(k, "kg")),
    "Amortiguamiento": (_TERMS, lambda r, s, k: _term(r.D, s, k), lambda k: _matrix_unit(k, "kg/s")),
}


def _term(M, s, k):
    i, j = (int(c) - 1 for c in cm.TERMS[k])
    return M[s, :, :, i, j]


# window of results -> (magnitudes, groups of six components)
VIEWS = {"Movimientos": (["RAO", "Fase de la RAO", "Espectro de respuesta"], _SIX),
         "Fuerzas de excitación": (["Fuerzas de excitación", "Fase de las fuerzas"], _SIX_LOADS),
         "Masa añadida": (["Masa añadida"], _SIX_TERMS),
         "Amortiguamiento": (["Amortiguamiento"], _SIX_TERMS),
         "Oleaje": (["Espectro de oleaje"], [])}


def summary(r, s):
    """Rows of the table of seakeeping magnitudes: (name, unit, values by heading)."""
    rows = []
    for title, data, lin, ang in (("Movimiento significativo", r.mov_sig, "m", "rad"),
                                  ("Movimiento máximo en 3 h", r.mov_max, "m", "rad"),
                                  ("Aceleración RMS", r.acc_rms, "m/s²", "rad/s²")):
        rows += [(f"{title}: {_short(d)}", _unit(i, lin, ang), data[s, :, i]) for i, d in enumerate(_DOFS)]
    rows += [("Magnitud subjetiva (SM)", "", r.sm[s]),
             ("Índice de mareo (MSI) a las 2 h", "%", r.msi[s])]
    for e in r.events:
        if e["ship"] == s:
            name = f"{sk.EVENTS[e['kind']][0]} en X = {e['x']:g} m"
            rows += [(f"{name}: probabilidad", "%", 100 * np.array(e["probability"])),
                     (f"{name}: sucesos", "1/h", e["per_hour"])]
    return rows + [("Energía del oleaje considerada", "%", 100 * r.energy[s])]


def fill_summary(table, r, s):
    rows = summary(r, s) if r else []
    table.setRowCount(len(rows))
    for i, (name, unit, values) in enumerate(rows):
        for j, text in enumerate([name, unit] + [f"{v:.3g}" for v in values]):
            table.setItem(i, j, W.QTableWidgetItem(text))
    table.resizeColumnsToContents()


def _summary_table():
    t = _table(0, ["Magnitud", "Unidad"] + [f"{a}°" for a in cm.ANGLES])
    t.verticalHeader().hide()
    return t


def _table(rows=0, columns=(), editable=False):
    t = W.QTableWidget(rows, len(columns))
    t.setHorizontalHeaderLabels(list(columns))
    if not editable:
        t.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
    return t


def _button(text, action):
    b = W.QPushButton(text)
    b.clicked.connect(lambda *_: action())
    return b


class Window(W.QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings or QtCore.QSettings("SPRAI", "SPRAI")
        self.results = None
        self.setWindowTitle(f"SPRAI {cm.VERSION} · Comportamiento en la mar")
        self.resize(1180, 760)
        self.tabs = W.QTabWidget()
        self.tabs.addTab(self._networks_tab(), "1. Redes")
        self.tabs.addTab(self._ships_tab(), "2. Buque y mar")
        self.tabs.addTab(self._results_tab(), "3. Resultados")
        self.setCentralWidget(self.tabs)
        self.set_ships([EXAMPLE])
        folder = self.settings.value("pesos", "")
        if folder and os.path.isdir(folder):
            self.set_folder(folder)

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
            message = "Error inesperado:\n\n" + traceback.format_exc()
        finally:
            W.QApplication.restoreOverrideCursor()
        self.error(message)
        return None

    ## 1. networks -------------------------------------------------------------------------------
    def _networks_tab(self):
        page, box = W.QWidget(), W.QVBoxLayout()
        page.setLayout(box)
        box.addWidget(W.QLabel("Carpeta con los pesos de las redes (.h5). Para mejorar el cálculo, sustituye "
                               "los ficheros o elige otra carpeta."))
        line = W.QHBoxLayout()
        self.folder = W.QLineEdit()
        self.folder.setPlaceholderText("Ruta local o de red")
        self.folder.returnPressed.connect(lambda: self.set_folder(self.folder.text()))
        line.addWidget(self.folder)
        line.addWidget(_button("Elegir carpeta…", self.choose_folder))
        line.addWidget(_button("Comprobar", lambda: self.set_folder(self.folder.text())))
        line.addWidget(_button("Crear redes.json", self.create_config))
        box.addLayout(line)
        self.net_state = W.QLabel("Todavía no hay ninguna carpeta elegida.")
        box.addWidget(self.net_state)
        self.net_table = _table(0, ["Uso", "Fichero", "Estado", "Detalle"])
        self.net_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.net_table)
        return page

    def choose_folder(self):
        folder = W.QFileDialog.getExistingDirectory(self, "Carpeta de pesos", self.folder.text())
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder):
        folder = folder.strip().strip('"')
        self.folder.setText(folder)
        states = self.attempt(prd.check_folder, folder)
        self.net_table.setRowCount(0)
        if states is None:
            self.net_state.setText("La carpeta no se puede usar.")
            return
        self.settings.setValue("pesos", folder)
        self.net_table.setRowCount(len(states))
        for i, (group, name, state, detail) in enumerate(states):
            for j, text in enumerate(("Fn = 0" if group == "fn0" else "Fn > 0", name, state, detail)):
                self.net_table.setItem(i, j, W.QTableWidgetItem(text))
        self.net_table.resizeColumnsToContents()
        texts = []
        for group, label in (("fn0", "Fn = 0"), ("fn", "Fn > 0")):
            mine = [s for s in states if s[0] == group]
            good = sum(s[2] == "correcta" for s in mine)
            texts.append(f"{label}: {good} de {len(mine)} redes correctas"
                         + ("" if good == len(mine) else " (no se puede calcular)"))
        self.net_state.setText("   |   ".join(texts))

    def create_config(self):
        folder = self.folder.text()
        if not os.path.isdir(folder):
            return self.error("Elige antes la carpeta de pesos.")
        path = os.path.join(folder, prd.CONFIG_NAME)
        if os.path.exists(path):
            return self.error("La carpeta ya tiene un redes.json. No se ha cambiado.")
        if self.attempt(prd.write_config, folder):
            W.QMessageBox.information(self, "SPRAI", "Se ha creado redes.json con la configuración actual. "
                                      "Edítalo solo si cambian los nombres, las entradas o las salidas.")

    ## 2. ships ----------------------------------------------------------------------------------
    def _ships_tab(self):
        page, box = W.QWidget(), W.QVBoxLayout()
        page.setLayout(box)
        line = W.QHBoxLayout()
        for text, action in (("Importar CSV…", self.import_ships), ("Guardar CSV…", self.export_ships),
                             ("Añadir buque", self.add_ship), ("Quitar buque", self.remove_ship)):
            line.addWidget(_button(text, action))
        line.addStretch()
        compute = _button("Calcular", self.compute)
        compute.setDefault(True)
        line.addWidget(compute)
        box.addLayout(line)
        self.ship_table = _table(len(cm.COLUMNS), [], editable=True)
        self.ship_table.setVerticalHeaderLabels([f"{c}   {FIELDS[c]}" for c in cm.COLUMNS])
        # the sea and the calculation point are edited in the panel, for the selected ship
        for name in cm.SEA + ["beta"]:
            self.ship_table.setRowHidden(cm.COLUMNS.index(name), True)
        split = W.QSplitter()
        split.addWidget(self.ship_table)
        split.addWidget(self._sea_panel())
        split.setSizes([400, 760])
        box.addWidget(split, 1)
        self.ship_table.itemChanged.connect(self._ship_changed)
        self.ship_table.currentCellChanged.connect(self._ship_selected)
        return page

    ## seakeeping panel ---------------------------------------------------------------------------
    def _sea_panel(self):
        panel, box = W.QGroupBox("Comportamiento en la mar a partir de las RAOs"), W.QVBoxLayout()
        panel.setLayout(box)
        self.fields = {}                                  # column of the ship table -> editor

        def field(name, tip):
            edit = W.QLineEdit()
            edit.setToolTip(tip)
            edit.setMaximumWidth(80)
            return edit

        line = W.QHBoxLayout()
        self.sea_ship = W.QComboBox()
        self.sea_ship.activated.connect(self._select_column)
        line.addWidget(W.QLabel("Buque"))
        line.addWidget(self.sea_ship)
        self.sea_state = W.QLabel()
        line.addWidget(self.sea_state, 1)
        box.addLayout(line)

        grid = W.QGridLayout()
        self.fields["Mod"] = W.QComboBox()
        self.fields["Mod"].addItems(list(cm.SPECTRA.values()))
        self.fields["Mod"].activated.connect(lambda i: self._set_cell("Mod", str(i + 1)))
        labels = {"Mod": "Espectro", "Hs": "Hs [m]", "Tp": "Tp [s]", "Dir": "Dirección [°]",
                  "Xp": "Punto X [m]", "Yp": "Punto Y [m]", "Zp": "Punto Z [m]"}
        for k, (name, label) in enumerate(labels.items()):
            if name != "Mod":
                self.fields[name] = field(name, FIELDS[name])
                self.fields[name].textEdited.connect(lambda text, n=name: self._set_cell(n, text))
            row, column = (0, k) if k < 4 else (1, k - 3)
            grid.addWidget(W.QLabel(label), row, 2 * column)
            grid.addWidget(self.fields[name], row, 2 * column + 1)
        grid.addWidget(W.QLabel("Punto de cálculo"), 1, 0, 1, 2)
        box.addLayout(grid)

        # events that depend on the vertical motion relative to the wave
        self.events, grid = {}, W.QGridLayout()
        headers = ["Sucesos", "X desde popa [m]", "Altura [m]", "Velocidad umbral [m/s]"]
        for j, text in enumerate(headers):
            grid.addWidget(W.QLabel(text), 0, j)
        for i, (kind, (label, height)) in enumerate(sk.EVENTS.items(), 1):
            check = W.QCheckBox(f"{label} ({height})")
            edits = [field("", "Posición donde se estudia"), field("", height.capitalize() + " en esa posición")]
            if kind == "slam":
                edits.append(field("", "Velocidad relativa a partir de la cual hay impacto"))
            grid.addWidget(check, i, 0)
            for j, edit in enumerate(edits, 1):
                edit.textEdited.connect(lambda _, c=check: c.setChecked(True))
                grid.addWidget(edit, i, j)
            self.events[kind] = (check, edits)
        grid.setColumnStretch(4, 1)
        box.addLayout(grid)
        box.addWidget(_button("Calcular comportamiento", self.compute_sea))
        self.sea_table = _summary_table()
        box.addWidget(self.sea_table, 1)
        return panel

    def _set_cell(self, name, text):
        self.ship_table.item(cm.COLUMNS.index(name), self.sea_ship.currentIndex()).setText(text)

    def _select_column(self, n):
        self.ship_table.setCurrentCell(max(self.ship_table.currentRow(), 0), n)
        self._show_sea(n)

    def _ship_selected(self, row, column, *_):
        if column >= 0 and column != self.sea_ship.currentIndex():
            self._show_sea(column)

    def _ship_changed(self, item):
        if item.column() == self.sea_ship.currentIndex():
            self._sea_status()

    def _show_sea(self, n):
        """Show in the panel the sea, the point and the results of a ship."""
        self.sea_ship.setCurrentIndex(n)
        values = dict(zip(cm.COLUMNS, self._texts(n)))
        for name, edit in self.fields.items():
            if name == "Mod":
                edit.setCurrentIndex(1 if values["Mod"] == "2" else 0)
            else:
                edit.setText(values[name])
        old = {e["kind"]: e for e in self.results.events if e["ship"] == n} if self.results else {}
        try:
            L, T = (float(values[c].replace(",", ".")) for c in "LT")
        except ValueError:
            L, T = 0.0, 0.0
        # usual positions; the freeboard and the immersion of the propeller have to be given
        usual = {"deck": [f"{L:g}", ""], "prop": ["0", ""],
                 "slam": [f"{.9 * L:g}", f"{T:g}", f"{.093 * np.sqrt(cm.GRAV * max(L, 0)):.3g}"]}
        for kind, (check, edits) in self.events.items():
            texts = [f"{old[kind][k]:g}" for k in ("x", "height", "velocity")] if kind in old else usual[kind]
            check.setChecked(kind in old)
            for edit, text in zip(edits, texts):
                edit.setText(text)
        fill_summary(self.sea_table, self.results if self._computed(n) else None, n)
        self._sea_status()

    def _computed(self, n):
        """True if there are RAOs for the ship as it is now in the table."""
        try:
            row = [float(t.replace(",", ".")) for t in self._texts(n)[:len(cm.HULL)]]
        except ValueError:
            return False
        r = self.results
        return r is not None and n < len(r.ships) and np.allclose(row, r.ships.table[n, :len(row)], rtol=1e-9)

    def _sea_status(self):
        ready = self._computed(self.sea_ship.currentIndex())
        self.sea_state.setText("RAOs calculadas" if ready else "Sin RAOs para estos datos: se calcularán con las redes")

    def compute_sea(self):
        """Seakeeping of the selected ship. The networks are used only if the RAOs are missing."""
        n = self.sea_ship.currentIndex()

        def number(edit, what):
            try:
                return float(edit.text().replace(",", "."))
            except ValueError:
                raise cm.SpraiError(f"{what}: falta un número.") from None

        def work():
            wanted = [(kind, *(number(e, sk.EVENTS[kind][0]) for e in edits))
                      for kind, (check, edits) in self.events.items() if check.isChecked()]
            ships, old = self.ships(), self.results
            if old is not None and len(old.ships) == len(ships) and all(map(self._computed, range(len(ships)))):
                r = sk.recompute(old, cm.Ships(np.hstack([old.ships.table[:, :len(cm.HULL)],
                                                          ships.table[:, len(cm.HULL):]])))
            elif not self.folder.text():
                raise cm.SpraiError("Elige antes la carpeta de pesos.")
            else:
                r = program.run(ships, self.folder.text())
            if old is not None:                           # events of the other ships
                for e in old.events:
                    if e["ship"] != n and e["ship"] < len(ships):
                        sk.add_event(r, e["ship"], e["kind"], e["x"], e["height"], e["velocity"])
            for event in wanted:
                sk.add_event(r, n, *event)
            return r

        r = self.attempt(work)
        if r is not None:
            self.show_results(r, n)
            self.tabs.setCurrentIndex(1)

    def set_ships(self, table):
        self.ship_table.setColumnCount(0)
        for row in table:
            self._append(row)
        self._refresh_ships(0)

    def _refresh_ships(self, n):
        self.sea_ship.clear()
        self.sea_ship.addItems([f"Buque {i}" for i in range(self.ship_table.columnCount())])
        self._select_column(n)

    def _append(self, row):
        n = self.ship_table.columnCount()
        self.ship_table.insertColumn(n)
        self.ship_table.setHorizontalHeaderItem(n, W.QTableWidgetItem(f"Buque {n}"))
        for i, v in enumerate(row):
            self.ship_table.setItem(i, n, W.QTableWidgetItem(v if isinstance(v, str) else f"{v:.10g}"))

    def _texts(self, column):
        items = [self.ship_table.item(i, column) for i in range(len(cm.COLUMNS))]
        return [i.text().strip() if i else "" for i in items]

    def add_ship(self):
        """A copy of the current ship, or the example."""
        n = self.ship_table.columnCount()
        self._append(self._texts(max(self.ship_table.currentColumn(), 0)) if n else EXAMPLE)
        self._refresh_ships(n)

    def remove_ship(self):
        n = self.ship_table.columnCount()
        if n > 1:
            c = self.ship_table.currentColumn()
            self.ship_table.removeColumn(c if c >= 0 else n - 1)
            for i in range(n - 1):
                self.ship_table.setHorizontalHeaderItem(i, W.QTableWidgetItem(f"Buque {i}"))
            self._refresh_ships(min(max(c, 0), n - 2))

    def ships(self):
        table = []
        for n in range(self.ship_table.columnCount()):
            row = []
            for name, text in zip(cm.COLUMNS, self._texts(n)):
                try:
                    row.append(float(text.replace(",", ".")))
                except ValueError:
                    raise cm.SpraiError(f"Buque {n}: {name} no es un número.") from None
            table.append(row)
        return cm.Ships(table)

    def import_ships(self):
        path = W.QFileDialog.getOpenFileName(self, "Fichero de buques", "", "CSV (*.csv)")[0]
        ships = self.attempt(cm.read_inputs, path) if path else None
        if ships:
            self.set_ships(ships.table)

    def export_ships(self):
        ships = self.attempt(self.ships)
        path = W.QFileDialog.getSaveFileName(self, "Guardar buques", "input.csv", "CSV (*.csv)")[0] if ships else ""
        if path:
            self.attempt(self._write_ships, path, ships)

    @staticmethod
    def _write_ships(path, ships):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([cm.COLUMNS] + [[f"{v:.10g}" for v in row] for row in ships.table])

    def compute(self):
        if not self.folder.text():
            self.tabs.setCurrentIndex(0)
            return self.error("Elige antes la carpeta de pesos.")
        r = self.attempt(lambda: program.run(self.ships(), self.folder.text()))
        if r is not None:
            self.show_results(r)

    ## 3. results --------------------------------------------------------------------------------
    def _results_tab(self):
        page, box = W.QWidget(), W.QHBoxLayout()
        page.setLayout(box)
        left = W.QVBoxLayout()
        self.ship, self.kind, self.part = W.QComboBox(), W.QComboBox(), W.QComboBox()
        for label, combo in (("Buque", self.ship), ("Magnitud", self.kind), ("Componentes", self.part)):
            left.addWidget(W.QLabel(label))
            left.addWidget(combo)
        left.addWidget(W.QLabel("Rumbos (180° = mar de proa)"))
        self.headings = []
        for a, (colour, dash, marker) in zip(cm.ANGLES, STYLES):
            check = W.QCheckBox(f"{a}°")
            check.setIcon(self._line_icon(colour, dash))
            check.setIconSize(QtCore.QSize(34, 12))
            check.setChecked(True)
            check.toggled.connect(self.draw)
            self.headings.append(check)
            left.addWidget(check)
        self.as_table = W.QCheckBox("Ver los datos en tabla")
        self.as_table.toggled.connect(self.draw)
        left.addSpacing(10)
        left.addWidget(self.as_table)
        hint = W.QLabel("Doble clic en una gráfica para ampliarla o volver a las seis.")
        hint.setWordWrap(True)
        left.addWidget(hint)
        left.addStretch()
        left.addWidget(_button("Guardar resultados…", self.save))
        left.addWidget(_button("Abrir caso guardado…", self.open_case))
        side = W.QWidget()
        side.setLayout(left)
        side.setFixedWidth(230)
        box.addWidget(side)

        right = W.QVBoxLayout()
        self.notice = W.QLabel("Todavía no hay resultados. Calcula un caso o abre uno guardado.")
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        area = W.QScrollArea()
        area.setWidget(self.notice)
        area.setWidgetResizable(True)
        area.setMaximumHeight(52)
        right.addWidget(area)
        self.views = W.QTabBar()
        for name in [*VIEWS, "Comportamiento"]:
            self.views.addTab(name)
        right.addWidget(self.views)
        self.figure = Figure(facecolor="white", dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect("button_press_event", self._zoom)
        plot, inner = W.QWidget(), W.QVBoxLayout()
        plot.setLayout(inner)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(self.canvas, 1)
        inner.addWidget(NavigationToolbar2QT(self.canvas, plot))
        self.data_table = _table()
        self.sum_table = _summary_table()
        self.stack = W.QStackedWidget()
        for widget in (plot, self.data_table, self.sum_table):
            self.stack.addWidget(widget)
        right.addWidget(self.stack, 1)
        box.addLayout(right, 1)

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
        kinds, groups = VIEWS.get(self.views.tabText(self.views.currentIndex()), ([], []))
        self.parts = [list(components) for _, components in groups]
        names = CURVES[kinds[0]][0] if kinds else []
        self.parts += [[k] for k in range(len(names))]
        for combo, texts in ((self.kind, kinds), (self.part, [name for name, _ in groups] + names)):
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
        self.ship.addItems([f"Buque {i}  (L = {L:g} m, Fn = {fn:g})"
                            for i, (L, fn) in enumerate(zip(r.ships.L, r.ships.Fn))])
        self.ship.setCurrentIndex(ship)
        self.ship.blockSignals(False)
        self.notice.setText("\n".join("⚠ " + w for w in r.warnings) or f"Calculado el {r.date}, sin avisos.")
        self.tabs.setCurrentIndex(2)
        self._show_sea(ship)
        self.draw()

    def draw(self, *_):
        self.figure.clear()
        self.lines = []                                   # (axes, line)
        r, s, name = self.results, self.ship.currentIndex(), self.kind.currentText()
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
        curves = [(f"{names[k]} [{unit(k)}]", function(r, s, k)) for k in shown]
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
                ax.set_xlabel("Frecuencia de la ola [rad/s]", color=QUIET, fontsize=8 if many else 9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
        self.figure.suptitle(f"{name} · {self.ship.currentText()}", x=.01, ha="left", color=INK, fontsize=11)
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
        W.QToolTip.showText(QtGui.QCursor.pos(), f"Rumbo {best[1].get_label()}\n{x:.4g} rad/s\n{y:.4g}", self.canvas)

    def _fill_data(self, w, curves):
        t = self.data_table
        t.clear()
        t.setRowCount(cm.NFREQS)
        t.setColumnCount(1 + cm.NHEADS * len(curves))
        t.setHorizontalHeaderLabels(["ω [rad/s]"] + [f"{title}\n{a}°" for title, _ in curves for a in cm.ANGLES])
        for f in range(cm.NFREQS):
            for j, v in enumerate([w[f]] + [v for _, values in curves for v in values[:, f]]):
                t.setItem(f, j, W.QTableWidgetItem(f"{v:.5g}" if np.isfinite(v) else "no válido"))
        t.resizeColumnsToContents()

    def ask_formats(self):
        """Formats chosen by the user, or None if the dialog is cancelled."""
        dialog, box = W.QDialog(self), W.QVBoxLayout()
        dialog.setWindowTitle("Guardar resultados")
        dialog.setLayout(box)
        box.addWidget(W.QLabel("Formatos que se guardan:"))
        saved, checks = self.settings.value("formatos", "csv").split("-"), {}
        for name, text in FORMATS.items():
            checks[name] = W.QCheckBox(text)
            checks[name].setChecked(name in saved)
            box.addWidget(checks[name])
        box.addWidget(W.QLabel("Siempre se guarda además caso.npz, para volver a abrir el cálculo en SPRAI."))
        buttons = W.QDialogButtonBox()
        buttons.addButton("Elegir carpeta…", W.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Cancelar", W.QDialogButtonBox.ButtonRole.RejectRole)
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
            return self.error("Todavía no hay resultados que guardar.")
        formats = self.ask_formats()
        if formats is None:
            return
        parent = W.QFileDialog.getExistingDirectory(self, "Carpeta donde guardar los resultados",
                                                    self.settings.value("salida", ""))
        folder = self.attempt(sv.save_all, self.results, parent, None, formats) if parent else None
        if folder:
            self.settings.setValue("salida", parent)
            W.QMessageBox.information(self, "SPRAI", f"Resultados guardados en:\n{folder}")

    def open_case(self):
        path = W.QFileDialog.getOpenFileName(self, "Caso guardado", self.settings.value("salida", ""),
                                             "Caso de SPRAI (*.npz)")[0]
        r = self.attempt(sv.load_case, path) if path else None
        if r is not None:
            self.set_ships(r.ships.table)
            self.show_results(r)


def main():
    app = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    window = Window()
    window.show()
    return app.exec()
