"""Tests with networks of random weights: they check the program, not the physical values."""
import json
import os
import sys

import h5py
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import common as cm  # noqa: E402
import main  # noqa: E402
import predict as prd  # noqa: E402
import random_weights as rw  # noqa: E402
import save as sv  # noqa: E402
import seakeeping as sk  # noqa: E402

BASE = dict(L=175, B=25.4, T=9.5, Cb=.572, Cf=.711, Cm=.97, CC=.9, Xb=84.98, Zb=-4.2, XG=84.98,
            YG=0, ZG=0, GMT=1, GML=220, Fn=0, beta=180, Mod=1, Dir=-1, Tp=10, Hs=3, Xp=84.98, Yp=0, Zp=0)


def ship(**kw):
    return [{**BASE, **kw}[c] for c in cm.COLUMNS]


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("pesos"))
    rw.main(folder)
    return folder


def run(weights, *rows):
    return main.run(cm.Ships(rows), weights)


def same(a, b, s=0, t=0):
    for k in cm.ARRAYS:
        np.testing.assert_allclose(getattr(a, k)[s], getattr(b, k)[t], rtol=1e-9, atol=1e-12, err_msg=k)


## ships do not affect each other, whatever their order, number or speed
def test_mixed_ships_equal_single_ships(weights):
    rows = [ship(Fn=.2), ship(L=100, Fn=0), ship(L=60, Fn=.1, Yp=3), ship(L=80, Fn=0)] * 3
    r = run(weights, *rows)
    for s, row in enumerate(rows[:4]):
        same(r, run(weights, row), s)
        same(r, r, s, s + 8)


def test_frequencies_scale_with_length(weights):
    r = run(weights, ship(L=100), ship(L=100, Fn=.1))
    np.testing.assert_allclose(r.w[0] * 10, cm.FREQUENCIES1)
    np.testing.assert_allclose(r.w[1] * 10, cm.FREQUENCIES2)
    V = .1 * np.sqrt(cm.GRAV * 100)
    np.testing.assert_allclose(r.we[1, 6], r.w[1] + r.w[1] ** 2 * V / cm.GRAV)   # head seas
    np.testing.assert_allclose(r.we[1, 3], r.w[1])                               # beam seas


def test_invalid_encounter_frequency_is_marked_and_ignored(weights):
    r = run(weights, ship(Fn=.3))
    bad = ~r.valid[0]
    assert bad.sum(1).tolist() == [12, 8, 0, 0, 0, 0, 0]
    assert (r.we[0][bad] == cm.INVALID_FREQ).all()
    assert np.isnan(r.rao[0][bad]).all() and np.isfinite(r.rao[0][~bad]).all()
    for k in ("m0", "m2", "m4", "mov_sig", "mov_max", "acc_rms", "sm", "msi"):
        assert np.isfinite(getattr(r, k)).all(), k
    assert any("no válida" in w for w in r.warnings)


def test_energy_fraction_warns_when_the_sea_is_cut(weights):
    r = run(weights, ship(Fn=.3, Tp=5))
    assert r.energy[0, 0] < .95 and r.energy[0, 6] == 1
    assert any("solo se integra parte" in w for w in r.warnings)


## wave spectrum
def test_spectrum_type_and_energy(weights):
    r = run(weights, ship(Mod=1), ship(Mod=2))
    w = 2 * np.pi / 10
    k = np.argmin(abs(r.w[0] - w))
    assert r.Sw[1, 0, k] > 1.5 * r.Sw[0, 0, k]      # JONSWAP has a higher peak
    fine = cm.Results(cm.Ships([ship(Mod=1), ship(Mod=2)]))
    fine.w = np.tile(np.linspace(.2, 6, 5000), (2, 1))
    sk.wave_spectrum(fine)
    hs = 4 * np.sqrt(np.trapezoid(fine.Sw[:, 0], fine.w))
    np.testing.assert_allclose(hs, 3, rtol=.02)


@pytest.mark.parametrize("Dir,expected", [(180, [0, 0, 0, 0, .25, .75, 1]), (90, [0, .25, .75, 1, .75, .25, 0]),
                                          (270, [0, .25, .75, 1, .75, .25, 0])])
def test_spreading_uses_degrees(Dir, expected):
    def spectrum(**kw):
        r = cm.Results(cm.Ships([ship(**kw)]))
        r.w = np.full((1, 2), .7)
        return sk.wave_spectrum(r).Sw[0, :, 0]
    if Dir == 270:
        expected = [0] * 3 + [0] + [0] * 3      # waves from the other side
    np.testing.assert_allclose(spectrum(Dir=Dir) / spectrum()[0], np.array(expected) * 2 / np.pi, atol=1e-12)


## rigid body relations
def test_translations_are_consistent():
    rng = np.random.default_rng(0)
    M, a, b = rng.normal(size=(6, 6)), rng.normal(size=3), rng.normal(size=3)
    Fa, Xb = rng.normal(size=6) + 1j, rng.normal(size=6) + 0j
    np.testing.assert_allclose(sk.translate_matrix(b, a, sk.translate_matrix(a, b, M)), M)
    # same force: M_a X_a = F_a  <=>  M_b X_b = F_b, with the moment moved as M_b = M_a - r x F
    Xa = sk.translate_raos(b, a, Xb)
    np.testing.assert_allclose(sk.translate_matrix(a, b, M) @ Xb, sk.translate_forces(a, b, M @ Xa, -1))
    np.testing.assert_allclose(sk.translate_forces(b, a, sk.translate_forces(a, b, Fa)), Fa)


def test_occurrences_use_the_period():
    # motion with period 10 s: 360 oscillations per hour
    assert sk.occurrences_per_hour(1.0, (2 * np.pi / 10) ** 2, 1.0) == pytest.approx(360)


## networks
def test_replacing_a_network_changes_the_engine(weights, tmp_path):
    import shutil
    folder = str(tmp_path / "p")
    shutil.copytree(weights, folder)
    before = run(folder, ship())
    # other number of layers and neurons, same name
    rw.write_network(os.path.join(folder, "AM.h5"), [9, 12, 18], ["relu", "sigmoid"], np.random.default_rng(9))
    after = run(folder, ship())
    assert not np.allclose(before.A, after.A) and np.allclose(before.D, after.D)
    assert before.networks != after.networks


def test_config_file_changes_names_and_input_order(weights, tmp_path):
    import shutil
    folder = str(tmp_path / "p")
    shutil.copytree(weights, folder)
    before = run(folder, ship(Cb=.2), )
    path = prd.write_config(folder)
    data = json.load(open(path, encoding="utf-8"))
    spec = next(s for s in data["redes"] if s["fichero"] == "AM.h5")
    spec["fichero"], spec["entradas"] = "nueva.h5", spec["entradas"][::-1]
    data["limites"]["Cb"] = [.1, .9]
    json.dump(data, open(path, "w", encoding="utf-8"))
    os.remove(os.path.join(folder, "AM.h5"))
    shutil.copy(os.path.join(weights, "AM.h5"), os.path.join(folder, "nueva.h5"))
    with h5py.File(os.path.join(folder, "nueva.h5"), "r+") as f:
        k = f["model_weights/dense/dense/kernel:0"]
        k[...] = k[()][::-1]
    after = run(folder, ship(Cb=.2))
    same(before, after)
    assert any("Cb" in w for w in before.warnings) and not any("Cb" in w for w in after.warnings)


def test_only_the_needed_networks_are_required(weights, tmp_path):
    import shutil
    for s in prd.default_networks():
        if s["grupo"] == "fn0":
            shutil.copy(os.path.join(weights, s["fichero"]), tmp_path)
    run(str(tmp_path), ship())
    with pytest.raises(cm.SpraiError, match="Faltan 47 redes"):
        run(str(tmp_path), ship(Fn=.1))
    states = [s[2] for s in prd.check_folder(str(tmp_path))]
    assert states.count("correcta") == 18 and states.count("falta") == 47


def test_wrong_networks_are_explained(tmp_path):
    p = str(tmp_path / "AM.h5")
    rw.write_network(p, [8, 5, 18], ["relu", "linear"], np.random.default_rng(0))
    assert "8 entradas" in prd.check_folder(str(tmp_path))[0][3]
    rw.write_network(p, [9, 5, 18], ["swish", "linear"], np.random.default_rng(0))
    assert "swish" in prd.check_folder(str(tmp_path))[0][3]
    open(p, "w").write("x")
    assert "no es un fichero .h5" in prd.check_folder(str(tmp_path))[0][3]
    with h5py.File(p, "w") as f:
        f["a"] = 1
    assert "arquitectura" in prd.check_folder(str(tmp_path))[0][3]


## input and output files
def test_input_formats(tmp_path):
    p = tmp_path / "i.csv"
    row = ship(Cb=.6)
    p.write_text(",".join(cm.COLUMNS) + "\n" + ",".join(map(str, row)) + "\n")
    a = cm.read_inputs(str(p)).table
    p.write_text(";".join(cm.COLUMNS[::-1]) + "\n" + ";".join(str(v).replace(".", ",") for v in row[::-1]) + "\n",
                 encoding="utf-8-sig")
    np.testing.assert_array_equal(a, cm.read_inputs(str(p)).table)
    p.write_text("a,b\n1,2\n")
    with pytest.raises(cm.SpraiError, match="23 columnas"):
        cm.read_inputs(str(p))
    with pytest.raises(cm.SpraiError, match="No existe"):
        cm.read_inputs(str(tmp_path / "no.csv"))
    with pytest.raises(cm.SpraiError, match="Mod"):
        cm.Ships([ship(Mod=3)])


def test_saved_files_and_reopened_case(weights, tmp_path):
    r = run(weights, ship(), ship(L=60, Fn=.3), ship(L=30))
    folder = sv.save_all(r, str(tmp_path), "caso")
    assert sv.save_all(r, str(tmp_path), "caso") == folder + "_2"      # nothing is overwritten
    for s in range(3):
        text = open(os.path.join(folder, "RAOs", f"RAOS_ship_{s}.csv")).read()
        t = np.array([[float(x) for x in line.split(";")]
                      for line in text.split("RAO SWAY:\n")[1].split("\n")[1:31]])
        np.testing.assert_allclose(t[:, 0], r.w[s])
        np.testing.assert_allclose(t[:, 1:].T, np.abs(r.rao[s, :, :, 1]))
        text = open(os.path.join(folder, "Seakeeping magnitudes", f"Movements_ship_{s}.csv")).read()
        v = [float(x) for x in text.split("RMS acceleration Sway:\n")[1].split("\n")[1].split(";")]
        np.testing.assert_allclose(v, r.acc_rms[s, :, 1])
    back = sv.load_case(os.path.join(folder, sv.CASE_NAME))
    for s in range(3):
        same(r, back, s, s)
    assert back.networks == r.networks and back.warnings == r.warnings


def test_command_line(weights, tmp_path, capsys):
    example = os.path.join(ROOT, "input_example.csv")
    assert main.main(["--pesos", weights, "--entrada", example, "--salida", str(tmp_path)]) == 0
    assert main.main(["--pesos", weights, "--entrada", "no.csv", "--salida", str(tmp_path)]) == 1
    assert "No existe" in capsys.readouterr().err
