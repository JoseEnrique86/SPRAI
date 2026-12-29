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
    monkeypatch.setattr(gui.ShipDialog, "exec", lambda dialog: 1)      # accepted as it is
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: None)
    w.show()
    app.processEvents()
    yield w
    w.close()


def test_whole_case(window, weights, tmp_path, monkeypatch):  # noqa: F811
    w = window
    w.compute()
    assert "weights folder" in w.errors.pop()
    w.set_folder(weights)
    assert "18 of 18" in w.net_state.text() and "47 of 47" in w.net_state.text()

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
    for name, pages in (("Motions", 1), ("Excitation loads", 1), ("Added mass", 3), ("Damping", 3)):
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
    assert "Heading" in tips[0]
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


def test_parameters_of_each_ship(window, weights):  # noqa: F811
    w = window
    w.set_folder(weights)
    w.set_ships(cm.read_inputs(os.path.join(ROOT, "input_example.csv")).table)
    column = cm.COLUMNS.index

    def write(edit, text):
        edit.setText(text)
        edit.textEdited.emit(text)
    w.ship_table.setCurrentCell(2, 0)                    # the panel follows the selected ship
    assert w.fields["Dir"].text() == "170" and w.sketch_box.title() == "Ship 3"
    assert not w.same_sea.isChecked()                    # this file has different seas
    write(w.fields["Hs"], "2,5")
    write(w.fields["Xp"], "50")
    assert [w.ship_table.item(n, column("Hs")).text() for n in range(3)] == ["3", "3", "2,5"]
    w.same_sea.click()
    write(w.fields["Tp"], "9")
    s = w.ships()
    assert s.Hs.tolist() == [2.5] * 3 and s.Tp.tolist() == [9] * 3 and s.Dir.tolist() == [170] * 3
    assert s.Xp.tolist() == [84.98, 150, 50]             # the point belongs to each ship

    w.ship_table.setCurrentCell(1, 0)
    check, edits = w.event_editors["deck"]
    write(edits[2], "5")
    assert check.isChecked() and any("(175, 0, 5) m" in t.get_text() for t in w.sketch.axes[0].texts)
    w.ship_table.setCurrentCell(0, 0)
    assert not check.isChecked() and edits[2].text() == ""
    w.compute()
    assert not w.errors and [(e["ship"], e["z"]) for e in w.results.events] == [(1, 5)]
    w.ship.setCurrentIndex(1)
    w.views.setCurrentIndex(w.views.count() - 1)
    assert w.sum_table.rowCount() == 23

    w.set_ships(w.results.ships.table, w.results.events)  # as when a case is opened
    assert w.same_sea.isChecked() and w.events() == [(1, "deck", 175, 0, 5)]
    w.ship_table.setCurrentCell(0, 0)
    w.remove_ship()                                      # events stay with their ship
    assert w.events() == [(0, "deck", 175, 0, 5)]
    w.add_ship()
    assert len(w.events()) == 2 and w.ship_table.verticalHeaderItem(1).text() == "Ship 2"
    write(w.event_editors["prop"][1][0], "3")
    w.compute()
    assert "Ship 3, propeller" in w.errors.pop()


def test_ships_are_checked_before_adding_them(window, weights, monkeypatch, tmp_path):  # noqa: F811
    import json
    import shutil
    w = window
    assert w.range_state.text().startswith("✓")

    def fill(dialog):                                    # what the user does in the window of a new ship
        assert dialog.add.isEnabled() and dialog.add.text() == "Add ship"
        dialog.edits["B"].setText("x")
        assert not dialog.add.isEnabled()
        dialog.edits["B"].setText("50")
        assert dialog.add.isEnabled() and dialog.add.text() == "Add ship"
        dialog.edits["T"].setText("9")
        assert dialog.add.text() == "Continue anyway" and "B/T" in dialog.state.text()
        dialog.edits["XG"].setText("80")
        return answer
    monkeypatch.setattr(gui.ShipDialog, "exec", fill)
    answer = 0
    w.add_ship()
    assert w.ship_table.rowCount() == 1                  # cancelled
    answer = 1
    w.add_ship()
    s = w.ships()
    assert s.B.tolist() == [25.4, 50] and s.Xp.tolist() == [84.98, 80]
    assert w.range_state.text().endswith("ship 2") and "✗ B/T" in w.range.labels["B/T"].text()
    assert w.ship_events[1]["slam"][1][2] == "-9"        # the usual points of the new ship
    column = cm.COLUMNS.index
    marked = [c for c in cm.HULL if "training range" in w.ship_table.item(1, column(c)).toolTip()]
    assert marked == ["B", "T"]

    folder = str(tmp_path / "p")                         # other networks, trained with other ships
    shutil.copytree(weights, folder)
    path = gui.prd.write_config(folder)
    data = json.load(open(path, encoding="utf-8"))
    data["limites"]["B/T"] = [1, 6]
    json.dump(data, open(path, "w", encoding="utf-8"))
    w.set_folder(folder)
    assert w.range_state.text().startswith("✓") and not w.ship_table.item(1, column("B")).toolTip()
    w.ship_table.item(1, column("Cb")).setText("0,95")
    assert w.range_state.text().endswith("ship 2") and "✗ Cb" in w.range.labels["Cb"].text()


def test_unknown_data_are_estimated(window, weights, monkeypatch, tmp_path):  # noqa: F811
    w, column = window, cm.COLUMNS.index

    def cell(n, name):
        return w.ship_table.item(n, column(name))
    cell(0, "CC").setText("")                            # an empty cell is estimated
    assert w.estimated == [{"CC"}] and float(cell(0, "CC").text()) == pytest.approx(.668 + .306 * .572 / .711, abs=1e-3)
    assert cell(0, "CC").font().italic() and "0.306" in cell(0, "CC").toolTip()
    assert "Ship 1: data" in w.estimate_note.text() and "approximate" in w.estimate_note.text()
    w.estimate_note.linkActivated.emit("help")
    assert w.tabs.currentIndex() == 3
    cell(0, "Cf").setText("0.8")                         # and it follows the others
    assert float(cell(0, "CC").text()) == pytest.approx(.668 + .306 * .572 / .8, abs=1e-3)

    def fill(dialog):
        assert dialog.checks["CC"].isChecked() and not dialog.edits["CC"].isEnabled()
        assert "CC = 0.668 + 0.306" in dialog.notice.text() and "Cm =" not in dialog.notice.text()
        dialog.type.setCurrentIndex(1)
        dialog._use_type(1)
        for name, text in (("L", "200"), ("B", "32"), ("T", "12"), ("GMT", "")):
            dialog.edits[name].setText(text)
        assert not dialog.add.isEnabled()                # GMT is missing
        dialog._estimate_all()
        assert dialog.add.isEnabled() and dialog.edits["Cb"].text() == "0.76"
        dialog.checks["Xb"].setChecked(False)
        dialog.edits["Xb"].setText("101")
        assert dialog.edits["XG"].text() == "101"
        return 1
    monkeypatch.setattr(gui.ShipDialog, "exec", fill)
    w.add_ship()
    assert w.estimated[1] == set(gui.estimate.FORMULAS) - {"Xb"}
    ships = w.ships()
    assert ships.XG[1] == 101 and ships.Cm[1] > .9 and ships.estimated[0] == ["CC"]
    w._write_ships(str(tmp_path / "s.csv"), ships)       # they are still estimated in the file and in the case
    w.set_ships(cm.read_inputs(str(tmp_path / "s.csv")).inputs())
    assert w.estimated == [{"CC"}, set(gui.estimate.FORMULAS) - {"Xb"}]
    w.set_folder(weights)
    w.compute()
    assert not w.errors and "Ship 1: data estimated with formulas: CC = 0.8868" in w.notice.text()
    sv.save_case(w.results, str(tmp_path / "case.npz"))
    assert sv.load_case(str(tmp_path / "case.npz")).ships.estimated == ships.estimated
    w.change_language("es")
    assert w.estimated[0] == {"CC"} and w.windowTitle().endswith("con IA")
    w.change_language("en")
    w.ship_table.setCurrentCell(0, 0)
    cell(0, "CC").setText("0.9")
    assert "Ship 2: data" in w.estimate_note.text()
    assert w.estimated[0] == set() and not cell(0, "CC").font().italic()
    monkeypatch.setattr(gui.ShipDialog, "exec", lambda d: d.edits["B"].setText("30") or 1)
    w.edit_ship()
    assert w.ships().B.tolist() == [30, 32]
    w.remove_ship()
    assert len(w.estimated) == 1 and w.ships().B.tolist() == [32]


def test_window_fits_the_screen(window, monkeypatch):
    app = QtWidgets.QApplication.instance()
    shown = []
    monkeypatch.setattr(gui, "Window", lambda: window)
    monkeypatch.setattr(window, "showMaximized", lambda: shown.append(1))
    monkeypatch.setattr(app, "exec", lambda: 0, raising=False)
    assert gui.main() == 0 and shown
    free = window.screen().availableGeometry()
    dialog = gui.ShipDialog(window, window._values(0), window.limits)
    for w in (window, dialog):
        assert w.width() <= free.width() and w.height() <= free.height()
    for code in ("es", "en"):                            # a laptop of 1366 x 768 with its text at 125 %
        window.change_language(code)
        hint = window.minimumSizeHint()
        assert hint.width() <= 1093 and hint.height() <= 580


def test_help(window):
    from PySide6 import QtTest
    QtTest.QTest.keyClick(window, QtCore.Qt.Key.Key_F1)
    page = window.tabs.stack.currentWidget()
    texts = " ".join(label.text() for label in page.findChildren(QtWidgets.QLabel))
    assert window.tabs.tabText(window.tabs.currentIndex()) == "Help"
    assert "mailto:jose.gutierrez@upct.es" in texts and "José Enrique Gutiérrez Romero" in texts


def test_drawing_follows_the_ship(window):
    def texts():
        return {t.get_text(): t.get_color() for t in window.sketch.axes[0].texts}
    active, normal = gui.drawing.ACTIVE, gui.drawing.INK
    window.ship_table.setCurrentCell(0, cm.COLUMNS.index("T"))
    assert texts()["T = 9.5 m"] == active and texts()["Cf = 0.711"] == normal
    window.ship_table.item(0, 2).setText("8,2")
    assert "T = 8.2 m" in texts()
    window.ship_table.item(0, 2).setText("x")            # the last drawing is kept
    assert "T = 8.2 m" in texts()
    for name in cm.HULL + cm.SEA:                        # every parameter can be highlighted
        window.view.show(window.view.ship.v, name)
    for angle in range(0, 360, 45):
        window.view.turn(45, 10 if angle < 180 else -10)

    view, canvas = window.view, window.sketch_canvas
    view.home()
    for name, x, kw in (("button_press_event", 100, {"button": 1}), ("motion_notify_event", 150, {}),
                        ("button_release_event", 150, {"button": 1}), ("motion_notify_event", 300, {})):
        event = MouseEvent(name, canvas, x, 100, **kw)
        canvas.callbacks.process(name, event)
    assert view.azimuth == gui.drawing.HOME[0] - 20 and view.elevation == gui.drawing.HOME[1]
    canvas.callbacks.process("scroll_event", MouseEvent("scroll_event", canvas, 9, 9, step=1))
    assert view.zoom > 1
    canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", canvas, 9, 9, button=1, dblclick=True))
    assert (view.azimuth, view.elevation) == gui.drawing.HOME and view.zoom == 1


def test_views_parallel_to_the_axes(window):
    def wait():
        while window.motion.isActive():
            QtWidgets.QApplication.processEvents()
    view = window.view
    window.fields["Dir"].setText("90")
    window.fields["Dir"].textEdited.emit("90")
    seen = {"Bow": ([0, 1, 0], [0, 0, 1]), "Stern": ([0, -1, 0], [0, 0, 1]), "Port": ([-1, 0, 0], [0, 0, 1]),
            "Starboard": ([1, 0, 0], [0, 0, 1]), "Top": ([1, 0, 0], [0, 1, 0]), "Bottom": ([1, 0, 0], [0, -1, 0])}
    for name, (right, up) in seen.items():
        window.view_buttons[name].click()
        assert window.motion.isActive() or view.view() == name
        wait()
        assert view.view() == name and [n for n, b in window.view_buttons.items() if b.isChecked()] == [name]
        # parallel projection: the size does not depend on the depth, and the axes are those of the screen
        move = view.project([[9, 5, 3]]) - view.project([[9, 5, 3] - np.array(right) * 2 - np.array(up)])
        assert move[0] == pytest.approx([2, 1], abs=1e-3)
        size = {"L = 175 m"} if name in ("Port", "Starboard", "Top", "Bottom") else {"B = 25.4 m", "T = 9.5 m"}
        assert size <= {t.get_text() for t in window.sketch.axes[0].texts}
    view.turn(10, 10)
    window._mark_view()
    assert view.view() is None and not any(b.isChecked() for b in window.view_buttons.values())
    window.view_buttons["3D"].click()
    wait()
    assert view.view() == "3D" and window.view_buttons["3D"].isChecked()


def test_ship_cells_are_centred(window):
    table, centre = window.ship_table, QtCore.Qt.AlignmentFlag.AlignCenter
    option, index = QtWidgets.QStyleOptionViewItem(), table.model().index(0, 0)
    table.itemDelegate().initStyleOption(option, index)
    assert option.displayAlignment == centre
    assert table.itemDelegate().createEditor(table, option, index).alignment() == centre


@pytest.mark.parametrize("size", [dict(L=175, B=25.4, T=9.5, Cb=.572, Cf=.711, Cm=.97, CC=.9),
                                  dict(L=60, B=17.2, T=6, Cb=.683, Cf=.878, Cm=.963, CC=.9),
                                  dict(L=300, B=50, T=18, Cb=.84, Cf=.91, Cm=.995, CC=.97),
                                  dict(L=30, B=9, T=3, Cb=.45, Cf=.75, Cm=.75, CC=.85)])
def test_hull_has_the_given_coefficients(size):
    hull = gui.drawing.Hull(size)
    L, B, T = size["L"], size["B"], size["T"]

    def area(p, i, j):                                   # of a closed polygon
        x, y = p[:, i], p[:, j]
        return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    assert area(hull.waterplane(), 0, 1) == pytest.approx(size["Cf"] * L * B, rel=.01)
    assert area(hull.centreplane(), 0, 2) == pytest.approx(size["CC"] * L * T, rel=.01)
    assert area(hull.section(), 1, 2) == pytest.approx(size["Cm"] * B * T, rel=.015)
    # volume of the mesh, from the areas of its sections
    y, z = hull.under[..., 1], hull.under[..., 2]
    sections = np.trapezoid(2 * y, z, axis=1)
    assert np.trapezoid(sections, hull.u * L) == pytest.approx(size["Cb"] * L * B * T, rel=.015)


def test_language(window, weights):  # noqa: F811
    w = window
    assert w.tabs.tabText(1) == "Ship and sea" and w.language_button.text() == "Español"
    w.set_folder(weights)
    w.set_ships(cm.read_inputs(os.path.join(ROOT, "input_example.csv")).table)
    w.ship_table.setCurrentCell(1, 3)
    w.fields["Hs"].setText("4")
    w.fields["Hs"].textEdited.emit("4")
    w.event_editors["deck"][1][2].setText("6")
    w.event_editors["deck"][1][2].textEdited.emit("6")
    w.compute()
    w.views.setCurrentIndex(3)
    w.part.setCurrentIndex(2)
    w.headings[0].setChecked(False)
    before, table = w.results, w.ships().table
    try:
        w.language_button.click()
        assert w.tabs.tabText(0) == "Inicio y Redes" and w.tabs.tabText(1) == "Buque y mar" and w.language_button.text() == "English"
        assert "Buque 2" in w.notice.text() and "18 de 18" in w.net_state.text()
        assert "Amortiguamiento" in w.figure.get_suptitle() and "Filas 5 y 6" in w.part.currentText()
        # nothing is lost
        assert w.results is before and w.events() == [(1, "deck", 175, 0, 6)] and w.fields["Hs"].text() == "4"
        np.testing.assert_array_equal(w.ships().table, table)
        assert (w.tabs.currentIndex(), w.views.currentIndex(), w.ship_table.currentRow()) == (2, 3, 1)
        assert not w.headings[0].isChecked() and w.headings[1].isChecked()
        assert gui.Window(w.settings).tabs.tabText(2) == "Resultados"      # it is remembered
    finally:
        w.language_button.click()
    assert w.tabs.tabText(2) == "Results" and not w.errors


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
    assert "does not exist" in window.errors.pop()
    window.set_folder(str(tmp_path))
    window.compute()
    assert "18 networks are missing" in window.errors.pop()
    window.ship_table.item(0, 1).setText("ancho")
    window.compute()
    assert window.errors.pop() == "Ship 1: B is not a number."
    window.add_ship()
    window.remove_ship()
    assert window.ship_table.rowCount() == 1
