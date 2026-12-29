"""The interface completes a case, from the inputs to the saved results."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from test_sprai import ROOT, weights  # noqa: E402,F401
import common as cm  # noqa: E402
import gui  # noqa: E402
import save as sv  # noqa: E402


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = gui.Window(settings)
    w.errors = []
    monkeypatch.setattr(w, "error", w.errors.append)
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: None)
    w.show()
    app.processEvents()
    yield w
    w.close()


def test_whole_case(window, weights, tmp_path, monkeypatch):  # noqa: F811
    w = window
    w.compute()
    assert "carpeta de pesos" in w.errors.pop()
    w.set_folder(weights)
    assert "18 de 18" in w.net_state.text() and "47 de 47" in w.net_state.text()

    dialog = QtWidgets.QFileDialog
    monkeypatch.setattr(dialog, "getOpenFileName", lambda *a: (os.path.join(ROOT, "input_example.csv"), ""))
    w.import_ships()
    w.ship_table.item(0, 0).setText("170,5")            # decimal comma
    w.compute()
    assert not w.errors and w.results.ships.L[0] == 170.5 and w.tabs.currentIndex() == 2

    for s in range(3):
        w.ship.setCurrentIndex(s)
        for v in range(w.views.count()):
            w.views.setCurrentIndex(v)
            for kind in range(max(w.kind.count(), 1)):
                w.kind.setCurrentIndex(kind)
                for k in range(w.part.count()):
                    w.part.setCurrentIndex(k)
                    assert len(w.figure.axes) == len(w.parts[k])
    assert w.sum_table.rowCount() == 21

    # motions, loads and coefficients are shown six at a time, and every term appears once
    six = {w.views.tabText(v): v for v in range(w.views.count())}
    for name, pages in (("Movimientos", 1), ("Fuerzas de excitación", 1), ("Masa añadida", 3), ("Amortiguamiento", 3)):
        w.views.setCurrentIndex(six[name])
        assert [len(p) for p in w.parts[:pages]] == [6] * pages
        assert sum(w.parts[:pages], []) == list(range(6 * pages))
    w.views.setCurrentIndex(0)
    w.headings[3].setChecked(False)
    assert len(w.figure.axes) == 6 and len(w.lines) == 36
    w.canvas.draw()
    ax, line = w.lines[-1]
    x, y = ax.transData.transform((line.get_xdata()[5], line.get_ydata()[5]))
    tips = []
    monkeypatch.setattr(QtWidgets.QToolTip, "showText", lambda pos, text, *a: tips.append(text))
    w._hover(MouseEvent("motion_notify_event", w.canvas, x, y))
    assert "Rumbo" in tips[0]
    for expected in (1, 6):
        click = MouseEvent("button_press_event", w.canvas, x, y, button=1, dblclick=True)
        w._zoom(click)
        w.canvas.draw()
        assert len(w.figure.axes) == expected
        x, y = w.figure.axes[0].transAxes.transform((.5, .5))
    w.as_table.setChecked(True)
    assert w.stack.currentWidget() is w.data_table and w.data_table.columnCount() == 1 + 7 * 6

    monkeypatch.setattr(w, "ask_formats", lambda: ["csv", "wamit", "hydrostar"])
    monkeypatch.setattr(dialog, "getExistingDirectory", lambda *a: str(tmp_path))
    w.save()
    folder = next(tmp_path.glob("SPRAI_*"))
    assert {"WAMIT", "HydroStar", "RAOs"} <= {p.name for p in folder.iterdir()}
    before = w.results
    monkeypatch.setattr(dialog, "getOpenFileName", lambda *a: (str(folder / sv.CASE_NAME), ""))
    w.open_case()
    assert w.results is not before
    np.testing.assert_allclose(w.results.rao, before.rao)
    assert not w.errors


def test_seakeeping_panel(window, weights, monkeypatch):  # noqa: F811
    w = window
    w.set_folder(weights)
    w.set_ships(cm.read_inputs(os.path.join(ROOT, "input_example.csv")).table)
    assert w.sea_table.rowCount() == 0 and "Sin RAOs" in w.sea_state.text()
    w.ship_table.setCurrentCell(0, 2)                    # the panel follows the selected ship
    assert w.sea_ship.currentIndex() == 2 and w.fields["Dir"].text() == "170"
    w._select_column(1)
    w.compute_sea()                                      # no RAOs yet: the networks are used
    first = w.results
    assert w.tabs.currentIndex() == 1 and w.sea_state.text() == "RAOs calculadas"

    calls = []
    monkeypatch.setattr(gui.program, "run", lambda *a: calls.append(a))
    w.fields["Hs"].setText("6")
    w.fields["Hs"].textEdited.emit("6")
    w.events["deck"][1][1].setText("5")
    w.events["deck"][0].setChecked(True)
    w.compute_sea()
    assert not calls and not w.errors                    # only the sea has changed
    np.testing.assert_allclose(w.results.mov_sig[1], 2 * first.mov_sig[1])
    np.testing.assert_allclose(w.results.mov_sig[0], first.mov_sig[0])
    assert w.sea_table.rowCount() == 23 and [e["ship"] for e in w.results.events] == [1]
    w._select_column(0)
    assert w.sea_table.rowCount() == 21
    w.compute_sea()                                      # the events of the other ship are kept
    assert [e["ship"] for e in w.results.events] == [1]

    w.events["prop"][0].setChecked(True)
    w.compute_sea()
    assert "Emersión" in w.errors.pop()
    w.events["prop"][0].setChecked(False)
    w.ship_table.item(1, 0).setText("26")                # another hull: the networks are needed
    assert "Sin RAOs" in w.sea_state.text()
    w.compute_sea()
    assert len(calls) == 1


def test_format_dialog(window):
    def accept():
        for box in window.format_dialog.findChildren(QtWidgets.QCheckBox):
            box.setChecked("CSV" not in box.text())
        window.format_dialog.accept()
    QtCore.QTimer.singleShot(0, accept)
    assert window.ask_formats() == ["wamit", "hydrostar"]
    QtCore.QTimer.singleShot(0, lambda: window.format_dialog.reject())
    assert window.ask_formats() is None


def test_errors_are_shown(window, tmp_path):
    window.set_folder(str(tmp_path / "no"))
    assert "No existe" in window.errors.pop()
    window.set_folder(str(tmp_path))
    window.compute()
    assert "Faltan 18 redes" in window.errors.pop()
    window.ship_table.item(1, 0).setText("ancho")
    window.compute()
    assert window.errors.pop() == "Buque 0: B no es un número."
    window.add_ship()
    window.remove_ship()
    assert window.ship_table.columnCount() == 1 and cm.COLUMNS
