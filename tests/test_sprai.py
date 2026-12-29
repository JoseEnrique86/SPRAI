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
from lang import message as cm_text, set_language  # noqa: E402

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
    assert any("not valid" in cm_text(w) for w in r.warnings)


def test_energy_fraction_warns_when_the_sea_is_cut(weights):
    r = run(weights, ship(Fn=.3, Tp=5))
    assert r.energy[0, 0] < .95 and r.energy[0, 6] == 1
    assert any("only part of the wave energy" in cm_text(w) for w in r.warnings)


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
    np.testing.assert_allclose(sk.translate_matrix(a, b, M) @ Xb, sk.translate_forces(a, b, M @ Xa))
    np.testing.assert_allclose(sk.translate_forces(b, a, sk.translate_forces(a, b, Fa)), Fa)


def test_moments_of_applied_forces():
    # the moment about each point, from its definition: sum of (q - point) x f
    rng = np.random.default_rng(1)
    q, f, a, b = rng.normal(size=(20, 3)), rng.normal(size=(20, 3)), rng.normal(size=3), rng.normal(size=3)

    def loads(point):
        return np.concatenate([f.sum(0), np.cross(q - point, f).sum(0)])
    np.testing.assert_allclose(sk.translate_forces(a, b, loads(a)), loads(b))
    # S175: an upward force amidships, 2.52 m ahead of the centre of buoyancy, raises the bow
    up = sk.translate_forces([87.5, 0, 0], [84.98, 0, -4.2], np.array([0, 0, 1000., 0, 0, 0]))
    np.testing.assert_allclose(up[3:], [0, -2520, 0], atol=1e-9)      # positive pitch: bow down


def test_each_load_uses_its_own_network(weights):
    folder_nets = {n.name: (n, s) for n, s in prd.load_models(weights, "fn0")}
    r = run(weights, ship())
    L, T, w = 175, 9.5, cm.FREQUENCIES1
    x = np.array([[25.4 / L, T / L, .572, .711, .97, .9, 84.98 / L, -4.2 / T, v] for v in w])
    k, w2 = r.w[0] ** 2 / cm.GRAV, r.w[0] ** 2
    for i, name, heads, scale in ((4, "MeY_{}.h5", range(7), r.ships.Iyy[0] * w2 * k),
                                  (0, "FeX_{}_90.h5", [3], r.ships.mass[0] * w2)):
        c, s = (folder_nets[name.format(p)][0].predict(x) for p in ("Cos", "Sin"))
        for column, h in enumerate(heads):
            np.testing.assert_allclose(r.F[0, h, :, i], (c + 1j * s)[:, column] * scale)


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
    assert any("Cb" in cm_text(w) for w in before.warnings) and not any("Cb" in cm_text(w) for w in after.warnings)


def test_training_range():
    def outside(**kw):
        return [c[0] for c in cm.training_check(dict(zip(cm.COLUMNS, ship(**kw))), None) if c[-1] is False]
    assert outside() == [] and outside(Fn=0) == [] and outside(Fn=.3) == []
    assert outside(Fn=.01) == ["Fn"] and outside(Fn=.31) == ["Fn"]
    assert outside(L=25.4 * 8, Xb=95) == [] and outside(L=25.4 * 8.1, Xb=95) == ["L/B"]
    assert outside(Xb=60) == ["Xb/L"] and outside(Zb=-1) == ["Zb/T"] and outside(T=4, Zb=-1.8) == ["B/T"]
    assert [c[1] for c in cm.training_check({"L": 100, "B": 0}) if c[0] in ("L/B", "Cb")] == [None, None]


def test_estimates_agree_with_the_assessment_ships():
    import estimate
    import fit_coefficients as fit
    fits = fit.fits()
    np.testing.assert_allclose(fits["CC"], [.668, .306], atol=1e-3)     # the constants of estimate.py
    np.testing.assert_allclose(fits["Cm"], [.983, -2.018], atol=1e-3)
    np.testing.assert_allclose(fits["Cf"], [.739, .314, -.0224], atol=1e-3)
    for b, t, cb, cf, cmid, cc, zb, gmt, gml in fit.ASSESSMENT:          # ships that are not in the fits
        v = {"L": 1, "B": b, "T": t, "Cb": cb, "ZG": 0}
        e = estimate.fill({**v, "Cf": cf}, ["CC", "Zb", "GMT", "GML"])
        assert abs(e["CC"] - cc) < .06 and abs(e["Zb"] / t - zb) < .03
        assert abs(e["GMT"] - gmt) < .02 and abs(e["GML"] - gml) < .12 * gml
        for name, value in estimate.fill(v, estimate.FORMULAS).items():
            low, high = cm.LIMITS.get(name, (-np.inf, np.inf))
            assert low <= value <= high
    assert set(estimate.fill({"L": 1, "B": .2}, estimate.FORMULAS)) == {"Xb", "XG"}


def test_empty_cells_of_the_ship_file(tmp_path):
    path = str(tmp_path / "s.csv")
    rows = [",".join(cm.COLUMNS), "175,25.4,9.5,0.572,,,,,,,0,0,,,0,180,1,-1,10,3,85,0,0"]
    open(path, "w").write("\n".join(rows))
    s = cm.read_inputs(path)
    assert np.isfinite(s.table).all() and len(s.estimated[0]) == 8 and np.isnan(s.inputs()).sum() == 8
    assert any("estimated with formulas" in cm_text(w) for w in s.warnings())
    open(path, "w").write("\n".join([rows[0], rows[1].replace("0.572", "")]))
    with pytest.raises(cm.SpraiError, match="Cb"):       # it depends on the type of ship
        cm.read_inputs(path)
    assert any("not stable" in cm_text(w) for w in cm.Ships([ship(GMT=-1)]).warnings())


def test_only_the_needed_networks_are_required(weights, tmp_path):
    import shutil
    for s in prd.default_networks():
        if s["grupo"] == "fn0":
            shutil.copy(os.path.join(weights, s["fichero"]), tmp_path)
    run(str(tmp_path), ship())
    with pytest.raises(cm.SpraiError, match="47 networks are missing"):
        run(str(tmp_path), ship(Fn=.1))
    states = [s[2] for s in prd.check_folder(str(tmp_path))]
    assert states.count("correct") == 18 and states.count("missing") == 47


def test_wrong_networks_are_explained(tmp_path):
    p = str(tmp_path / "AM.h5")
    rw.write_network(p, [8, 5, 18], ["relu", "linear"], np.random.default_rng(0))
    assert "8 inputs" in prd.check_folder(str(tmp_path))[0][3]
    rw.write_network(p, [9, 5, 18], ["swish", "linear"], np.random.default_rng(0))
    assert "swish" in prd.check_folder(str(tmp_path))[0][3]
    open(p, "w").write("x")
    assert "not a valid .h5" in prd.check_folder(str(tmp_path))[0][3]
    with h5py.File(p, "w") as f:
        f["a"] = 1
    assert "architecture" in prd.check_folder(str(tmp_path))[0][3]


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
    with pytest.raises(cm.SpraiError, match="23 columns"):
        cm.read_inputs(str(p))
    with pytest.raises(cm.SpraiError, match="does not exist"):
        cm.read_inputs(str(tmp_path / "no.csv"))
    with pytest.raises(cm.SpraiError, match="Mod"):
        cm.Ships([ship(Mod=3)])


def test_saved_files_and_reopened_case(weights, tmp_path):
    r = run(weights, ship(), ship(L=60, Fn=.3), ship(L=30))
    folder = sv.save_all(r, str(tmp_path), "caso")
    assert sv.save_all(r, str(tmp_path), "caso") == folder + "_2"      # nothing is overwritten
    for s in range(3):
        text = open(os.path.join(folder, "RAOs", f"RAOS_ship_{s + 1}.csv")).read()
        t = np.array([[float(x) for x in line.split(";")]
                      for line in text.split("RAO SWAY:\n")[1].split("\n")[1:31]])
        np.testing.assert_allclose(t[:, 0], r.w[s])
        np.testing.assert_allclose(t[:, 1:].T, np.abs(r.rao[s, :, :, 1]))
        text = open(os.path.join(folder, "Seakeeping magnitudes", f"Movements_ship_{s + 1}.csv")).read()
        v = [float(x) for x in text.split("RMS acceleration Sway:\n")[1].split("\n")[1].split(";")]
        np.testing.assert_allclose(v, r.acc_rms[s, :, 1])
    back = sv.load_case(os.path.join(folder, sv.CASE_NAME))
    for s in range(3):
        same(r, back, s, s)
    assert back.networks == r.networks and back.warnings == r.warnings


def test_wamit_files_satisfy_the_equation_of_motion(weights, tmp_path):
    r = run(weights, ship(Xp=150, Zp=5, Yp=2), ship(Fn=.2, Xb=80))
    folder = os.path.join(sv.save_all(r, str(tmp_path), formats=["wamit"]), "WAMIT")
    p = sk.points(r.ships)
    M = sk.translate_matrix(p["cg"], p["origin"], sk.mass_matrix(r.ships)) / cm.RHO
    for s, base in ((0, "ship_1"), (1, "ship_2_heading_000"), (1, "ship_2_heading_150")):
        C = np.loadtxt(os.path.join(folder, f"ship_{s + 1}.hst"))[:, 2].reshape(6, 6) * cm.GRAV
        one, three, four = (np.loadtxt(os.path.join(folder, base + e)) for e in (".1", ".3", ".4"))
        np.testing.assert_allclose(three[:, 3] * np.exp(1j * np.radians(three[:, 4])),
                                   three[:, 5] + 1j * three[:, 6], atol=1e-5 * three[:, 3].max())
        periods = one[::18, 0]
        assert len(periods) == (r.valid[s, 0].sum() if base.endswith("000") else 30)
        n = len(three) // 6 // len(periods)
        assert n == (7 if s == 0 else 1)
        X = (four[:, 5] + 1j * four[:, 6]).reshape(-1, n, 6)
        F = (three[:, 5] + 1j * three[:, 6]).reshape(-1, n, 6) * cm.GRAV
        for k, T in enumerate(periods):
            A, B = np.zeros((6, 6)), np.zeros((6, 6))
            rows = one[18 * k:18 * k + 18]
            i, j = rows[:, 1].astype(int) - 1, rows[:, 2].astype(int) - 1
            A[i, j], B[i, j] = rows[:, 3], rows[:, 4]
            w = 2 * np.pi / T
            left = (-w ** 2 * (M[s] + A - 1j * B) + C) @ X[k].T        # exp(+iwt), B/(rho w)
            np.testing.assert_allclose(left, F[k].T, atol=1e-3 * np.abs(F[k]).max())


def test_hydrostar_phases_of_a_ship_that_follows_the_wave(weights, tmp_path):
    """In long head waves the ship moves with the water. The HydroStar example published by Orcina
    gives, for 180 degrees and 0.1 rad/s: XP = 270.6, ZP = 360.0 and RYP = 270.8 degrees."""
    r = run(weights, ship(Xp=87.5))
    k = r.w[0] ** 2 / cm.GRAV
    # wave exp(-ikx - iwt): the water moves (-i, 0, 1) and the slope is -ik (bow down: +ik)
    r.rao[0, 6] = np.stack([-1j * np.ones(30), 0 * k, 1 + 0 * k, 0 * k, 1j * k, 0 * k], -1)
    folder = os.path.join(sv.save_all(r, str(tmp_path), formats=["hydrostar"]), "HydroStar")
    lines = open(os.path.join(folder, "ship_1_RAO.DAT")).read().split("\n")
    assert lines[1].split() == ["7", "30"] and lines[3 + 33 * 6].strip() == "180.000"
    v = np.array([line.split() for line in lines[5 + 33 * 6:35 + 33 * 6]], float)
    assert (np.diff(v[:, 0]) > 0).all()
    np.testing.assert_allclose(v[:, [1, 2]], [[1, 270]] * 30)                      # surge
    np.testing.assert_allclose(v[:, [7, 8]], [[1, 0]] * 30)                        # heave
    np.testing.assert_allclose(v[:, 11], np.degrees(np.sort(k)), atol=1e-4)        # pitch
    np.testing.assert_allclose(v[:, 12], 270)
    text = open(os.path.join(folder, "ship_1_coefficients.out")).read()
    A = sv.at_origin(r)[0][0, 0, np.argmin(r.w[0])]
    block = text.split("Added-mass matrix")[1].split("\n")[2:8]
    np.testing.assert_allclose([[float(x) for x in b.split()[1:]] for b in block], A, rtol=1e-4)


def test_events_of_a_ship_that_follows_the_wave(weights):
    r = run(weights, ship(Fn=.1))
    r.rao[:] = 0                                         # fixed ship: relative motion = wave
    m0, m2 = sk.relative_moments(r, 0, 175.0)
    np.testing.assert_allclose(m0, r.energy[0] * m0.max(), rtol=1e-6)
    e = sk.add_event(r, 0, "deck", 175, 0, 3)
    np.testing.assert_allclose(e["probability"], np.exp(-4.5 / m0))
    np.testing.assert_allclose(e["per_hour"], 3600 * np.exp(-4.5 / m0) * np.sqrt(m2 / m0) / 2 / np.pi)
    k = r.w[0] ** 2 / cm.GRAV                            # head waves, bow following the wave
    r.rao[0, 6, :, 2] = np.exp(-1j * k * 87.5)
    assert sk.relative_moments(r, 0, 175.0)[0][6] < 1e-20
    assert sk.add_event(r, 0, "slam", 175, 0, -3)["probability"][6] == 0
    for kind, z, word in (("deck", 0, "positive"), ("slam", 3, "negative"), ("prop", 3, "negative")):
        with pytest.raises(cm.SpraiError, match=word):
            sk.add_event(r, 0, kind, 175, 0, z)


def test_transverse_position_of_an_event(weights):
    r = run(weights, ship(Fn=.1))
    k, beam = r.w[0] ** 2 / cm.GRAV, 3                   # waves towards port, at 90 degrees
    assert cm.ANGLES[beam] == 90
    r.rao[:] = 0
    r.rao[0, beam, :, 2] = np.exp(1j * k * 10)           # the port side follows the wave, the other one does not
    x = r.ships.L[0] / 2
    assert sk.relative_moments(r, 0, x, 10.0)[0][beam] < 1e-20 < sk.relative_moments(r, 0, x, -10.0)[0][beam]
    r.rao[:] = 0
    r.rao[0, beam, :, 3] = 1                             # positive roll raises the port side
    r.rao[0, beam, :, 2] = np.exp(1j * k * 10) - (10 - r.ships.Yp[0])
    assert sk.relative_moments(r, 0, x, 10.0)[0][beam] < 1e-20


def test_event_of_an_old_case(weights, tmp_path):
    r = run(weights, ship())
    e = sk.add_event(r, 0, "slam", 157.5, 0, -9.5)
    assert e["velocity"] == pytest.approx(.093 * np.sqrt(9.81 * 175), rel=1e-3)
    del e["y"], e["z"]
    e["height"] = 9.5
    path = str(tmp_path / "case.npz")
    sv.save_case(r, path)
    assert [sv.load_case(path).events[0][c] for c in "xyz"] == [157.5, 0, -9.5]


def test_command_line(weights, tmp_path, capsys):
    example = os.path.join(ROOT, "input_example.csv")
    # the names of the previous versions are still valid
    assert main.main(["--pesos", weights, "--entrada", example, "--salida", str(tmp_path)]) == 0
    assert "Results saved in" in capsys.readouterr().out
    options = ["--weights", weights, "--output", str(tmp_path)]
    assert main.main([*options, "--input", example, "--formats", "dwg"]) == 1
    assert "dwg" in capsys.readouterr().err
    assert main.main([*options, "--input", "no.csv"]) == 1
    assert "does not exist" in capsys.readouterr().err
    try:
        assert main.main([*options, "--input", example, "--formats", "wamit,hydrostar", "--language", "es"]) == 0
    finally:
        set_language("en")
    assert "Resultados guardados en" in capsys.readouterr().out
    notes = [p.read_text(encoding="utf-8") for p in tmp_path.rglob("README.txt")]
    assert len(notes) == 2 and all("Punto de referencia" in n and "Buque 2" in n for n in notes)


def test_case_of_a_previous_version(weights, tmp_path):
    r = run(weights, ship())
    info = {"version": "2.2.0", "fecha": "2026-12-29T12:00:00", "avisos": ["Buque 1: aviso"], "sucesos": [], "redes": []}
    path = str(tmp_path / "caso.npz")
    np.savez(path, ships=r.ships.table, info=np.array(json.dumps(info)), **{k: getattr(r, k) for k in cm.ARRAYS})
    back = sv.load_case(path)
    assert back.date == info["fecha"] and cm_text(back.warnings[0]) == "Buque 1: aviso"


def test_every_text_is_translated():
    import ast
    import glob
    import string
    import drawing
    import estimate
    import re
    used = {x for pair in sk.EVENTS.values() for x in pair[:2]} | set(estimate.SHIP_TYPES) | set(drawing.VIEWS)
    used |= {f[2] for f in estimate.FORMULAS.values() if re.match("[a-z]", f[2])} | set(sv.WAMIT_NOTES + sv.HYDROSTAR_NOTES)
    for path in glob.glob(os.path.join(ROOT, "*.py")):
        for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
            # tr("...") and the stored messages ["...", dict(...)]
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "tr":
                first = node.args[0]
            elif isinstance(node, ast.List) and len(node.elts) == 2 and isinstance(node.elts[1], ast.Call):
                first = node.elts[0]
            else:
                continue
            for text in (first.body, first.orelse) if isinstance(first, ast.IfExp) else (first,):
                if isinstance(text, ast.Constant):
                    used.add(text.value)
    from lang import ES
    assert used - set(ES) == set()

    def fields(text):
        return sorted(f[1:3] for f in string.Formatter().parse(text) if f[1] is not None)
    for english, spanish in ES.items():
        assert fields(english) == fields(spanish), english
