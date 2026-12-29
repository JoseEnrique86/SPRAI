"""Saving of the results: CSV files for the user and one file to reopen the case."""
import dataclasses
import datetime
import json
import os

import numpy as np

import common as cm
import seakeeping as sk

CASE_NAME = "caso.npz"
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


def save_all(r, parent, name=None):
    """Save the results in a new folder inside parent. Nothing is ever removed."""
    base = name or "SPRAI_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder, n = os.path.join(parent, base), 1
    while os.path.exists(folder):
        n += 1
        folder = os.path.join(parent, f"{base}_{n}")
    os.makedirs(folder)

    p = sk.points(r.ships)
    # matrices are given at the origin (midship, waterline), the same point as the wave loads
    A = sk.translate_matrix(p["cb"][:, None, None], p["origin"][:, None, None], r.A)
    D = sk.translate_matrix(p["cb"][:, None, None], p["origin"][:, None, None], r.D)
    K = sk.translate_matrix(p["cg"], p["origin"], r.K)
    header = "Freq[rad/s];" + _HEADINGS

    def path(*parts):
        full = os.path.join(folder, *parts)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        return full

    for s in range(len(r.ships)):
        w = r.w[s]
        for M, sub, one, title in ((A, "Added Masses", "added_masses_ship_", "Added Mass "),
                                   (D, "Damping", "damping_ship_", "Damping ")):
            _write(path(sub, f"{one}{s}.csv"),
                   [(title + t, header, _by_heading(w, M[s, :, :, int(t[0]) - 1, int(t[1]) - 1]))
                    for t in cm.TERMS])
        _write(path("forces", f"Forces_ship_{s}.csv"),
               [(t, header, _by_heading(w, np.abs(r.F[s, :, :, i]))) for i, t in enumerate(
                   ["Forces X", "Forces Y", "Forces Z", "Moment X", "Moment Y", "Moment Z"])])
        _write(path("stiffness", f"Stiffness_ship_{s}.csv"),
               [("", ";".join(f"K{i}{j}" for i in range(3, 7) for j in range(3, 7)),
                 K[s, 2:, 2:].reshape(1, -1))])
        blocks = []
        for i, d in enumerate(cm.DOF):
            blocks.append((f"RAO {d.upper()}", header, _by_heading(w, np.abs(r.rao[s, :, :, i]))))
            blocks.append((f"PHASE {d.upper()}", header, _by_heading(w, np.angle(r.rao[s, :, :, i]))))
        _write(path("RAOs", f"RAOS_ship_{s}.csv"), blocks)
        _write(path("Encounter frequency", f"Encounter_frequency_{s}.csv"),
               [("", header, _by_heading(w, r.we[s]))])
        _write(path("Wave Spectrum", f"Wave_spectrum_{s}.csv"), [("", header, _by_heading(w, r.Sw[s]))])
        _write(path("Spectral moments", f"Spectral_moments_ship_{s}.csv"),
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
        _write(path("Seakeeping magnitudes", f"Movements_ship_{s}.csv"), blocks)

    save_case(r, os.path.join(folder, CASE_NAME))
    with open(os.path.join(folder, "informe.json"), "w", encoding="utf-8") as f:
        json.dump(_info(r), f, indent=1, ensure_ascii=False)
    return folder


def _info(r):
    return {"version": cm.VERSION, "fecha": r.date, "buques": len(r.ships),
            "avisos": r.warnings, "redes": r.networks}


def save_case(r, path):
    np.savez_compressed(path, ships=r.ships.table, info=np.array(json.dumps(_info(r))),
                        **{k: getattr(r, k) for k in cm.ARRAYS})


def load_case(path):
    """Reopen a case saved before."""
    try:
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            r = cm.Results(cm.Ships(z["ships"]), **{k: z[k] for k in cm.ARRAYS})
    except (OSError, KeyError, ValueError):
        raise cm.SpraiError(f"{os.path.basename(path)} no es un caso guardado por SPRAI.") from None
    return dataclasses.replace(r, date=info["fecha"], warnings=info["avisos"], networks=info["redes"])
