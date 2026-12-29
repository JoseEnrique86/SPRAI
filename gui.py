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
_TERMS = [t[0] + "," + t[1] for t in cm.TERMS]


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
    "Masa añadida": (_TERMS, lambda r, s, k: _term(r.A, s, k), lambda k: _matrix_unit(k, "kg")),
    "Amortiguamiento": (_TERMS, lambda r, s, k: _term(r.D, s, k), lambda k: _matrix_unit(k, "kg/s")),
}


def _term(M, s, k):
    i, j = (int(c) - 1 for c in cm.TERMS[k])
    return M[s, :, :, i, j]


def summary(r, s):
    """Rows of the table of seakeeping magnitudes: (name, unit, values by heading)."""
    rows = []
    for title, data, lin, ang in (("Movimiento significativo", r.mov_sig, "m", "rad"),
                                  ("Movimiento máximo en 3 h", r.mov_max, "m", "rad"),
                                  ("Aceleración RMS", r.acc_rms, "m/s²", "rad/s²")):
        rows += [(f"{title}: {d}", _unit(i, lin, ang), data[s, :, i]) for i, d in enumerate(_DOFS)]
    return rows + [("Magnitud subjetiva (SM)", "", r.sm[s]),
                   ("Índice de mareo (MSI) a las 2 h", "%", r.msi[s]),
                   ("Energía del oleaje considerada", "%", 100 * r.energy[s])]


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
        box.addWidget(self.ship_table)
        return page

    def set_ships(self, table):
        self.ship_table.setColumnCount(0)
        for row in table:
            self._append(row)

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

    def remove_ship(self):
        n = self.ship_table.columnCount()
        if n > 1:
            c = self.ship_table.currentColumn()
            self.ship_table.removeColumn(c if c >= 0 else n - 1)
            for i in range(n - 1):
                self.ship_table.setHorizontalHeaderItem(i, W.QTableWidgetItem(f"Buque {i}"))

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
        self.kind.addItems(CURVES)
        for label, combo in (("Buque", self.ship), ("Magnitud", self.kind), ("Componente", self.part)):
            left.addWidget(W.QLabel(label))
            left.addWidget(combo)
        left.addWidget(W.QLabel("Rumbos (180° = mar de proa)"))
        self.headings = []
        for a, (colour, _, _) in zip(cm.ANGLES, STYLES):
            check = W.QCheckBox(f"{a}°")
            pixmap = QtGui.QPixmap(12, 12)
            pixmap.fill(QtGui.QColor(colour))
            check.setIcon(QtGui.QIcon(pixmap))
            check.setChecked(True)
            check.toggled.connect(self.draw)
            self.headings.append(check)
            left.addWidget(check)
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
        area.setMaximumHeight(84)
        right.addWidget(area)
        self.figure = Figure(facecolor="white", dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        plot, inner = W.QWidget(), W.QVBoxLayout()
        plot.setLayout(inner)
        inner.addWidget(self.canvas, 1)
        inner.addWidget(NavigationToolbar2QT(self.canvas, plot))
        self.data_table = _table()
        self.sum_table = _table(0, ["Magnitud", "Unidad"] + [f"{a}°" for a in cm.ANGLES])
        views = W.QTabWidget()
        views.addTab(plot, "Gráfica")
        views.addTab(self.data_table, "Datos")
        views.addTab(self.sum_table, "Resumen de comportamiento")
        self.views = views
        right.addWidget(views, 1)
        box.addLayout(right, 1)

        self.kind.currentTextChanged.connect(self._fill_parts)
        self.ship.currentIndexChanged.connect(self.draw)
        self.part.currentIndexChanged.connect(self.draw)
        self._fill_parts()
        return page

    def _fill_parts(self, *_):
        old = self.part.currentText()
        self.part.blockSignals(True)
        self.part.clear()
        self.part.addItems(CURVES[self.kind.currentText()][0])
        self.part.setCurrentIndex(max(self.part.findText(old), 0))
        self.part.blockSignals(False)
        self.draw()

    def show_results(self, r):
        self.results = r
        self.ship.blockSignals(True)
        self.ship.clear()
        self.ship.addItems([f"Buque {i}  (L = {L:g} m, Fn = {fn:g})"
                            for i, (L, fn) in enumerate(zip(r.ships.L, r.ships.Fn))])
        self.ship.blockSignals(False)
        self.notice.setText("\n".join("⚠ " + w for w in r.warnings) or f"Calculado el {r.date}, sin avisos.")
        self.tabs.setCurrentIndex(2)
        self.draw()

    def draw(self, *_):
        self.figure.clear()
        self.lines, self.tip = [], None
        r, s, k = self.results, self.ship.currentIndex(), self.part.currentIndex()
        if r is None or s < 0 or k < 0:
            self.canvas.draw_idle()
            return
        names, function, unit = CURVES[self.kind.currentText()]
        values = function(r, s, k)
        title = self.kind.currentText() + ("" if len(names) == 1 else f": {names[k]}")
        ax = self.figure.add_subplot()
        for h, check in enumerate(self.headings):
            if check.isChecked():
                colour, dash, marker = STYLES[h]
                self.lines += ax.plot(r.w[s], values[h], color=colour, ls=dash, lw=2, marker=marker, ms=4,
                                      mec="white", mew=.7, label=f"{cm.ANGLES[h]}°")
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_xlabel("Frecuencia de la ola [rad/s]", color=QUIET, fontsize=9)
        ax.set_ylabel(unit(k), color=QUIET, fontsize=9)
        ax.grid(color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=QUIET, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        if self.lines:
            ax.legend(title="Rumbo", frameon=False, fontsize=9, title_fontsize=9, labelcolor=INK, loc="center left", bbox_to_anchor=(1, .5))
        self.tip = ax.annotate("", (0, 0), xytext=(10, 10), textcoords="offset points", color=INK, fontsize=9, zorder=9,
                               bbox=dict(boxstyle="round", fc="white", ec=AXIS), visible=False)
        self.tip.set_in_layout(False)
        self.canvas.draw_idle()
        self._fill_tables(r, s, values, title, unit(k))

    def _hover(self, event):
        if not self.lines or self.tip is None:
            return
        shown = self.tip.get_visible()
        self.tip.set_visible(False)
        if event.inaxes:
            best = None
            for line in self.lines:
                points = event.inaxes.transData.transform(np.column_stack(line.get_data()))
                d = np.hypot(*(points - [event.x, event.y]).T)
                if np.isfinite(d).any() and (best is None or np.nanmin(d) < best[0]):
                    best = (np.nanmin(d), line, int(np.nanargmin(d)))
            if best and best[0] < 15:
                x, y = (v[best[2]] for v in best[1].get_data())
                right = event.x > self.canvas.width() * self.canvas.device_pixel_ratio * .6
                self.tip.xy = (x, y)
                self.tip.set_position((-10 if right else 10, 10))
                self.tip.set_ha("right" if right else "left")
                self.tip.set_text(f"Rumbo {best[1].get_label()}\n{x:.4g} rad/s\n{y:.4g}")
                self.tip.set_visible(True)
        if shown or self.tip.get_visible():
            self.canvas.draw_idle()

    def _fill_tables(self, r, s, values, title, unit):
        t = self.data_table
        t.setColumnCount(cm.NHEADS + 1)
        t.setRowCount(cm.NFREQS)
        t.setHorizontalHeaderLabels(["ω [rad/s]"] + [f"{a}° [{unit}]" for a in cm.ANGLES])
        for f in range(cm.NFREQS):
            for j, v in enumerate([r.w[s, f], *values[:, f]]):
                t.setItem(f, j, W.QTableWidgetItem(f"{v:.5g}" if np.isfinite(v) else "no válido"))
        rows = summary(r, s)
        self.sum_table.setRowCount(len(rows))
        for i, (name, u, vals) in enumerate(rows):
            for j, text in enumerate([name, u] + [f"{v:.4g}" for v in vals]):
                self.sum_table.setItem(i, j, W.QTableWidgetItem(text))
        self.sum_table.resizeColumnsToContents()

    def save(self):
        if self.results is None:
            return self.error("Todavía no hay resultados que guardar.")
        parent = W.QFileDialog.getExistingDirectory(self, "Carpeta donde guardar los resultados",
                                                    self.settings.value("salida", ""))
        folder = self.attempt(sv.save_all, self.results, parent) if parent else None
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
