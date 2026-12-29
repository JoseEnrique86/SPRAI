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
        for kind in gui.CURVES:
            w.kind.setCurrentText(kind)
            for k in range(w.part.count()):
                w.part.setCurrentIndex(k)
    w.kind.setCurrentText("RAO")
    w.headings[3].setChecked(False)
    assert len(w.lines) == 6
    w.canvas.draw()
    x, y = w.figure.axes[0].transData.transform((w.lines[-1].get_xdata()[5], w.lines[-1].get_ydata()[5]))
    w._hover(MouseEvent("motion_notify_event", w.canvas, x, y))
    assert w.tip.get_visible() and "Rumbo" in w.tip.get_text()

    monkeypatch.setattr(dialog, "getExistingDirectory", lambda *a: str(tmp_path))
    w.save()
    case = next(tmp_path.glob("SPRAI_*")) / sv.CASE_NAME
    before = w.results
    monkeypatch.setattr(dialog, "getOpenFileName", lambda *a: (str(case), ""))
    w.open_case()
    assert w.results is not before
    np.testing.assert_allclose(w.results.rao, before.rao)
    assert not w.errors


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
