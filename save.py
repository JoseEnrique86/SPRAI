"""Saving of the results: CSV, WAMIT and HydroStar files, and one file to reopen the case."""
import dataclasses
import datetime
import json
import os

import numpy as np

import common as cm
import seakeeping as sk
from lang import message, tr

CASE_NAME = "case.npz"
_HEADINGS = ";".join(str(a) for a in cm.ANGLES)


def _write(path, blocks):
    """blocks: list of (title, header, 2D array). Several blocks share the file, as in v1."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for title, header, table in blocks:
            if title:
                f.write(title + ":\n")
            f.write(header + "\n")
            np.savetxt(f, np.atleast_2d(table), delimiter=";", fmt="%.10g")


def _by_heading(w, values):
    """Columns: wave frequency and one column per heading. values: [h,f]"""
    return np.column_stack([w, values.T])


def at_origin(r):
    """A, D, K and RAOs at the origin (midship, centreline, waterline), the point of the loads."""
    p = sk.points(r.ships)
    cb, origin = p["cb"][:, None, None], p["origin"][:, None, None]
    return (sk.translate_matrix(cb, origin, r.A), sk.translate_matrix(cb, origin, r.D),
            sk.translate_matrix(p["cg"], p["origin"], r.K),
            sk.translate_raos(p["p"][:, None, None], origin, r.rao))


################################################################################################
#                                         CSV                                                  #
################################################################################################
def save_csv(r, folder):
    A, D, K, _ = at_origin(r)
    header = "Freq[rad/s];" + _HEADINGS

    def path(*parts):
        full = os.path.join(folder, *parts)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        return full

    for s in range(len(r.ships)):
        w = r.w[s]
        for M, sub, one, title in ((A, "Added Masses", "added_masses_ship_", "Added Mass "),
                                   (D, "Damping", "damping_ship_", "Damping ")):
            _write(path(sub, f"{one}{s + 1}.csv"),
                   [(title + t, header, _by_heading(w, M[s, :, :, int(t[0]) - 1, int(t[1]) - 1]))
                    for t in cm.TERMS])
        _write(path("forces", f"Forces_ship_{s + 1}.csv"),
               [(t, header, _by_heading(w, np.abs(r.F[s, :, :, i]))) for i, t in enumerate(
                   ["Forces X", "Forces Y", "Forces Z", "Moment X", "Moment Y", "Moment Z"])])
        _write(path("stiffness", f"Stiffness_ship_{s + 1}.csv"),
               [("", ";".join(f"K{i}{j}" for i in range(3, 7) for j in range(3, 7)),
                 K[s, 2:, 2:].reshape(1, -1))])
        blocks = []
        for i, d in enumerate(cm.DOF):
            blocks.append((f"RAO {d.upper()}", header, _by_heading(w, np.abs(r.rao[s, :, :, i]))))
            blocks.append((f"PHASE {d.upper()}", header, _by_heading(w, np.angle(r.rao[s, :, :, i]))))
        _write(path("RAOs", f"RAOS_ship_{s + 1}.csv"), blocks)
        _write(path("Encounter frequency", f"Encounter_frequency_{s + 1}.csv"),
               [("", header, _by_heading(w, r.we[s]))])
        _write(path("Wave Spectrum", f"Wave_spectrum_{s + 1}.csv"), [("", header, _by_heading(w, r.Sw[s]))])
        _write(path("Spectral moments", f"Spectral_moments_ship_{s + 1}.csv"),
               [(f"Spectral moments Order {n} {d}", _HEADINGS, getattr(r, f"m{n}")[s, :, i])
                for i, d in enumerate(cm.DOF) for n in (0, 2, 4)])
        blocks = []
        for i, d in enumerate(cm.DOF):
            blocks += [(f"Significant movement {d}", _HEADINGS, r.mov_sig[s, :, i]),
                       (f"Max movement {d}", _HEADINGS, r.mov_max[s, :, i]),
                       (f"RMS acceleration {d}", _HEADINGS, r.acc_rms[s, :, i])]
        blocks += [("Subjective Magnitude (SM)", _HEADINGS, r.sm[s]),
                   ("Motion Sickness Incidence (MSI)", _HEADINGS, r.msi[s]),
                   ("Fraction of wave energy considered", _HEADINGS, r.energy[s])]
        _write(path("Seakeeping magnitudes", f"Movements_ship_{s + 1}.csv"), blocks)
        blocks = []
        for e in (e for e in r.events if e["ship"] == s):
            name = f"{sk.EVENTS[e['kind']][0]} (x = {e['x']:g} m, y = {e['y']:g} m, z = {e['z']:g} m)"
            if e["velocity"]:
                name += f", threshold velocity {e['velocity']:.3g} m/s"
            blocks += [(f"Probability {name}", _HEADINGS, e["probability"]),
                       (f"Events per hour {name}", _HEADINGS, e["per_hour"])]
        if blocks:
            _write(path("Seakeeping magnitudes", f"Events_ship_{s + 1}.csv"), blocks)


################################################################################################
#                                        WAMIT                                                 #
################################################################################################
def _phase(z):
    """Phase in degrees; zero for a null load or motion."""
    return float(np.degrees(np.angle(z))) if abs(z) > 0 else 0.0


def _cases(r, s):
    """Sets of files of a ship: (suffix, headings). With speed, matrices depend on the heading."""
    if r.ships.Fn[s] == 0:
        return [("", range(cm.NHEADS))]
    return [(f"_heading_{a:03d}", [h]) for h, a in enumerate(cm.ANGLES)]


def save_wamit(r, folder):
    """WAMIT numeric output files .1, .3, .4 and .hst, made dimensionless with ULEN = 1.

    WAMIT uses exp(+i w t), so loads and RAOs are the complex conjugates of those of SPRAI.
    """
    folder = os.path.join(folder, "WAMIT")
    os.makedirs(folder)
    A, D, K, X = at_origin(r)
    A, D, K = A / cm.RHO, D / cm.RHO, K / (cm.RHO * cm.GRAV)
    F = np.conj(r.F) / (cm.RHO * cm.GRAV)
    X = np.conj(X)

    for s in range(len(r.ships)):
        for suffix, heads in _cases(r, s):
            base = os.path.join(folder, f"ship_{s + 1}{suffix}")
            # with the longest period first
            points = [(f, h) for f in np.argsort(r.w[s]) for h in heads if r.valid[s, h, f]]
            with open(base + ".1", "w", newline="\n") as out:
                for f, h in points:
                    if h == heads[0]:
                        w = r.we[s, h, f]
                        for t in cm.TERMS:
                            i, j = int(t[0]) - 1, int(t[1]) - 1
                            out.write(f" {2 * np.pi / w:13.6E} {i + 1:5d} {j + 1:5d} "
                                      f"{A[s, h, f, i, j]:13.6E} {D[s, h, f, i, j] / w:13.6E}\n")
            for extension, Z in ((".3", F), (".4", X)):
                with open(base + extension, "w", newline="\n") as out:
                    for f, h in points:
                        for i in range(6):
                            z = Z[s, h, f, i]
                            out.write(f" {2 * np.pi / r.we[s, h, f]:13.6E} {cm.ANGLES[h]:13.6E} {i + 1:5d} "
                                      f"{abs(z):13.6E} {_phase(z):13.6E} {z.real:13.6E} {z.imag:13.6E}\n")
        with open(os.path.join(folder, f"ship_{s + 1}.hst"), "w", newline="\n") as out:
            for i in range(6):
                for j in range(6):
                    out.write(f" {i + 1:5d} {j + 1:5d} {K[s, i, j]:13.6E}\n")
    _notes(folder, r, WAMIT_NOTES)


################################################################################################
#                                      HYDROSTAR                                               #
################################################################################################
def save_hydrostar(r, folder):
    """HydroStar text files "for ARIANE": RAO.DAT and the listing of coefficients and loads."""
    folder = os.path.join(folder, "HydroStar")
    os.makedirs(folder)
    A, D, _, X = at_origin(r)
    # RAO.DAT: x forward, y to starboard, z down; the phase leads the trough of the wave.
    # In those axes the trough is the highest wave elevation, hence the change of sign.
    R = -X * np.array([1, -1, -1, 1, -1, -1])
    R[..., 3:] *= 180 / np.pi
    order = [0, 1, 5, 2, 3, 4]
    names = ["X", "Y", "RZ", "Z", "RX", "RY"]

    for s in range(len(r.ships)):
        freqs = np.argsort(r.w[s])
        speed = r.ships.Fn[s] * np.sqrt(cm.GRAV * r.ships.L[s])
        good = [[f for f in freqs if r.valid[s, h, f]] for h in range(cm.NHEADS)]
        with open(os.path.join(folder, f"ship_{s + 1}_RAO.DAT"), "w", newline="\n") as out:
            out.write(f"# RAO.DAT pour ARIANE --- corps No 1\n{cm.NHEADS:5d}{cm.NFREQS:5d}\n")
            for h, angle in enumerate(cm.ANGLES):
                out.write(f"# L'incidence : {h + 1}\n{angle:9.3f}\n    WFR "
                          + " ".join(f"{n + 'A':>9} {n + 'P':>9}" for n in names) + "\n")
                for f in freqs:
                    # all the headings need the same number of rows
                    z = np.where(r.valid[s, h, f], R[s, h, f], 0.0)
                    out.write(f"{r.w[s, f]:7.4f} " + " ".join(
                        f"{abs(z[i]):9.4f} {-_phase(z[i]) % 360:9.4f}" for i in order) + "\n")

        for suffix, heads in _cases(r, s):
            with open(os.path.join(folder, f"ship_{s + 1}{suffix}_coefficients.out"), "w", newline="\n") as out:
                for f in good[heads[0]]:
                    out.write(f"\n               Wave frequence     : {r.w[s, f]:7.4f} r/s\n")
                    if speed:
                        out.write(f"               Encounter frequence: {r.we[s, heads[0], f]:7.4f} r/s\n")
                    out.write(f"               Advancing speed    : {speed:7.3f} m/s\n"
                              "               Waterdepth         : infinite\n")
                    for title, M in (("Added-mass", A), ("Radiation damping", D)):
                        out.write(f"\n {title} matrix (dimensionnelle) - corps :   1  1\n  "
                                  + "".join(f"{j:13d}" for j in range(1, 7)) + "\n")
                        for i in range(6):
                            out.write(f" {i + 1}" + "".join(f"{v:13.5E}" for v in M[s, heads[0], f, i]) + "\n")
                    out.write("\n          First order diffraction loadings (dimensionnels) on corps  1\n")
                    for h in heads:
                        out.write(f"            (Freq: {r.w[s, f]:7.4f} r/s  Incidence : {cm.ANGLES[h]:5.1f} deg  "
                                  f"V: {speed:6.3f} m/s)\n              Amplitude    Phase\n")
                        for i in range(6):
                            z = r.F[s, h, f, i]
                            out.write(f" {i + 1}{abs(z):13.5E} {-_phase(z) % 360:9.3f}\n")
    _notes(folder, r, HYDROSTAR_NOTES)


_COMMON_NOTES = """Reference point of matrices, loads and RAOs: midship, centreline and waterline.
Phase of the incident wave measured at that same point. Heading: 180 = head seas, 0 = following seas.
Water of density {rho:g} kg/m3, gravity {g:g} m/s2, infinite depth.
Points with an encounter frequency that is not valid (9999.9) {invalid}.
"""
WAMIT_NOTES = ("are not written", """
Axes: x forward, y to port, z upwards. Time dependence exp(+iwt).
ULEN = 1 m.
  .1    PER I J A(I,J) B(I,J)          A/rho, B/(rho w)
  .3    PER BETA I MOD PHA RE IM       F/(rho g)
  .4    PER BETA I MOD PHA RE IM       m/m and rad/m
  .hst  I J C(I,J)                     C/(rho g), including the weight
PER is the period in seconds. Without speed it is the period of the wave.

WAMIT does not consider forward speed. With Fn > 0 there is a set of files for each heading, and PER
is the encounter period. Wave frequency and encounter frequency [rad/s]:
""")
HYDROSTAR_NOTES = ("have zeros in RAO.DAT and are not written in the .out", """
HydroStar text format "pour ARIANE".
RAO.DAT: x forward, y to starboard, z downwards. Translations in m/m and rotations in degrees/m. The
  phase, in degrees, is the lead relative to the wave trough. WFR is the wave frequency [rad/s].
_coefficients.out: x forward, y to port, z upwards. SI units. The phase of the loads, in degrees, is
  the lead relative to the wave crest. With Fn > 0 there is a file for each heading.
Wave frequency and encounter frequency [rad/s] of the ships with speed:
""")


def _notes(folder, r, notes):
    invalid, text = notes
    with open(os.path.join(folder, "README.txt"), "w", encoding="utf-8") as f:
        f.write(tr(_COMMON_NOTES, rho=cm.RHO, g=cm.GRAV, invalid=tr(invalid)) + tr(text))
        for s in np.where(r.ships.Fn > 0)[0]:
            f.write("\n" + tr("Ship {n}", n=s + 1) + f"\n{tr('wave'):>9}"
                    + "".join(f"{a} {tr('deg')}".rjust(12) for a in cm.ANGLES) + "\n")
            for k in np.argsort(r.w[s]):
                f.write(f"{r.w[s, k]:9.5f}" + "".join(
                    f"{v:12.5f}" if ok else tr("not valid").rjust(12)
                    for v, ok in zip(r.we[s, :, k], r.valid[s, :, k])) + "\n")


FORMATS = {"csv": save_csv, "wamit": save_wamit, "hydrostar": save_hydrostar}


def save_all(r, parent, name=None, formats=("csv",)):
    """Save the results in a new folder inside parent. Nothing is ever removed.

    formats: any of FORMATS. The file to reopen the case is always saved.
    """
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        raise cm.SpraiError(tr("Unknown format: {names}. The available ones are: {formats}",
                               names=", ".join(unknown), formats=", ".join(FORMATS)))
    base = name or "SPRAI_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder, n = os.path.join(parent, base), 1
    while os.path.exists(folder):
        n += 1
        folder = os.path.join(parent, f"{base}_{n}")
    os.makedirs(folder)

    for f in formats:
        FORMATS[f](r, folder)
    save_case(r, os.path.join(folder, CASE_NAME))
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
        json.dump({**_info(r), "warnings": [message(w) for w in r.warnings]}, f, indent=1, ensure_ascii=False)
    return folder


def _info(r):
    return {"version": cm.VERSION, "date": r.date, "ships": len(r.ships),
            "warnings": r.warnings, "events": r.events, "networks": r.networks, "estimated": r.ships.estimated}


def save_case(r, path):
    np.savez_compressed(path, ships=r.ships.table, info=np.array(json.dumps(_info(r))),
                        **{k: getattr(r, k) for k in cm.ARRAYS})


def load_case(path):
    """Reopen a case saved before."""
    try:
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            # names used until version 2.2
            for old, new in (("fecha", "date"), ("avisos", "warnings"), ("sucesos", "events"), ("redes", "networks")):
                info.setdefault(new, info.get(old, []))
            for e in info["events"]:                        # until 2.3 the height was given instead of the point
                if "z" not in e:
                    e.update(y=0.0, z=sk.EVENTS[e["kind"]][2] * e.pop("height"))
            r = cm.Results(cm.Ships(z["ships"]), **{k: z[k] for k in cm.ARRAYS})
    except (OSError, KeyError, ValueError):
        raise cm.SpraiError(tr("{file} is not a case saved by SPRAI.", file=os.path.basename(path))) from None
    r.ships.estimated = info.get("estimated", r.ships.estimated)
    return dataclasses.replace(r, date=info["date"], warnings=info["warnings"],
                               networks=info["networks"], events=info["events"])
