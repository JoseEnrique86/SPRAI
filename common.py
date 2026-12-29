"""Shared variables of SPRAI: constants, headings, frequencies, ship inputs and results."""
import csv
import datetime
import os
from dataclasses import dataclass, field

import numpy as np

################################################################################################
#                                     CONSTANTS                                                #
################################################################################################
VERSION = "2.1.0"

RHO = 1025.0    # fluid density [kg/m3]
GRAV = 9.8065   # gravity acceleration [m/s2]

ANGLES = np.array([0, 30, 60, 90, 120, 150, 180])  # headings predicted by the networks [deg]

# Wave frequencies used by the networks. They belong to a ship of unit length (L = 1 m);
# full scale frequencies are obtained by scaling the wavelength with the ship length.
# Fn = 0
FREQUENCIES1 = np.array([
    35.11069577, 30.4150108, 26.82716115, 23.99646339, 21.70611818, 19.81488428, 18.22680012,
    16.87438526, 15.70880383, 14.69384131, 13.8020746, 13.01235689, 12.30811929, 11.67619565,
    11.10599167, 10.58888616, 10.11779215, 9.686830152, 9.291081454, 8.926399616, 8.589264609,
    8.276668835, 7.986027149, 7.715105209, 7.461961917, 7.224902844, 7.002442252, 6.793271924,
    6.596235422, 6.410306694])
# Fn > 0
FREQUENCIES2 = np.array([
    4.532771333, 4.749086774, 4.965402214, 5.258445329, 5.551488443, 5.743139613,
    5.934790783, 6.172548739, 6.410306694, 6.716222924, 7.022139153, 7.4365647,
    7.850990247, 8.063330302, 8.275670356, 8.526672149, 8.777673942, 9.080701049,
    9.383728155, 9.759656493, 10.13558483, 10.61928086, 11.10297689, 11.75824121,
    12.41350553, 13.37369353, 14.33388152, 15.9446147, 16.74998129, 17.55534788])

NHEADS = len(ANGLES)
NFREQS = len(FREQUENCIES1)

# Mark of a non valid encounter frequency. Below MIN_ENCOUNTER (unit length ship) the networks
# were not trained: the point is marked and left out of every result.
INVALID_FREQ = 9999.9
MIN_ENCOUNTER = 1.0

PEAK_PARAM = 3.3        # JONSWAP peak parameter
STORM_SECONDS = 10800   # duration used for the maximum expected movement [s]
SPECTRA = {1: "Pierson-Moskowitz", 2: "JONSWAP"}

# --- Conventions kept from the first version, pending confirmation -----------------------------
# Loads whose sine and cosine networks are exchanged, as (degree of freedom, heading).
SWAP_SIN_COS = [(4, 0), (4, 30), (0, 90)]
# Sign of r x F when the wave moments are moved from the origin to the centre of buoyancy.
# +1: as in the first version.  -1: M_B = M_A - r x F, with r = B - A.
MOMENT_SHIFT_SIGN = +1.0

################################################################################################
#                                     NAMES                                                    #
################################################################################################
DOF = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]

# non zero terms of the added mass and damping matrices, in the order used by the networks
TERMS = ["11", "13", "15", "22", "24", "26", "31", "33", "35",
         "42", "44", "46", "51", "53", "55", "62", "64", "66"]

HULL = ["L", "B", "T", "Cb", "Cf", "Cm", "CC", "Xb", "Zb", "XG", "YG", "ZG", "GMT", "GML", "Fn"]
SEA = ["Mod", "Dir", "Tp", "Hs", "Xp", "Yp", "Zp"]     # they do not change the networks' results
COLUMNS = HULL + ["beta"] + SEA

# Range of the ships used for training (Romero-Tello et al. 2025, table 10)
LIMITS = {"L/B": (2.36, 10.0), "B/T": (1.59, 9.04), "Cb": (0.33, 0.89), "Cf": (0.63, 0.95),
          "Cm": (0.48, 0.99), "CC": (0.70, 0.99), "Fn": (0.025, 0.30)}


class SpraiError(Exception):
    """Error with a message that can be shown to the user (in Spanish)."""


################################################################################################
#                                     SHIP INPUTS                                              #
################################################################################################
class Ships:
    """Ship inputs, one row per ship. Every column of COLUMNS is an attribute."""

    def __init__(self, table):
        table = np.atleast_2d(np.asarray(table, dtype=float))
        if table.size == 0:
            raise SpraiError("No hay ningún buque que calcular.")
        if table.shape[1] != len(COLUMNS):
            raise SpraiError(f"Se esperaban {len(COLUMNS)} columnas y hay {table.shape[1]}. "
                             "El orden es: " + ", ".join(COLUMNS))
        self.table = table
        for i, name in enumerate(COLUMNS):
            setattr(self, name, table[:, i])
        self._check()
        self.mass = self.L * self.B * self.T * self.Cb * RHO  # [kg]
        # principal inertias (estimate) [kg m2]
        self.Ixx = self.mass * (self.B / 4) ** 2
        self.Iyy = self.mass * (self.L / 4) ** 2
        self.Izz = self.mass * 0.09 * (self.B ** 2 + self.L ** 2)

    def __len__(self):
        return len(self.table)

    def _check(self):
        for i, row in enumerate(self.table):
            where = f"Buque {i}: "
            if not np.all(np.isfinite(row)):
                bad = [c for c, v in zip(COLUMNS, row) if not np.isfinite(v)]
                raise SpraiError(where + "falta un valor numérico en " + ", ".join(bad))
            for name in ("L", "B", "T", "Cb", "Tp"):
                if getattr(self, name)[i] <= 0:
                    raise SpraiError(where + f"{name} debe ser mayor que cero.")
            if self.Fn[i] < 0 or self.Hs[i] < 0:
                raise SpraiError(where + "Fn y Hs no pueden ser negativos.")
            if self.Mod[i] not in SPECTRA:
                raise SpraiError(where + "Mod debe ser 1 (Pierson-Moskowitz) o 2 (JONSWAP).")

    def warnings(self, limits=None):
        """Ship parameters outside the training range, as a list of messages."""
        limits = limits or LIMITS
        out = []
        for i in range(len(self)):
            values = {"L/B": self.L[i] / self.B[i], "B/T": self.B[i] / self.T[i],
                      "Cb": self.Cb[i], "Cf": self.Cf[i], "Cm": self.Cm[i], "CC": self.CC[i]}
            if self.Fn[i] > 0:
                values["Fn"] = self.Fn[i]
            for name, value in values.items():
                if name in limits and not limits[name][0] <= value <= limits[name][1]:
                    out.append(f"Buque {i}: {name} = {value:.3g} está fuera del rango de "
                               f"entrenamiento ({limits[name][0]:g} a {limits[name][1]:g}).")
            if self.Xb[i] < 0:
                out.append(f"Buque {i}: Xb es negativo. Se mide desde popa, no desde la "
                           "sección media.")
        return out


def read_inputs(path):
    """Read the ship file. Accepts comma, or semicolon with decimal comma (Spanish Excel)."""
    if not os.path.isfile(path):
        raise SpraiError(f"No existe el fichero de buques: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    delimiter = ";" if ";" in text.split("\n", 1)[0] else ","
    rows = [r for r in csv.reader(text.splitlines(), delimiter=delimiter) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise SpraiError("El fichero de buques no contiene datos.")
    header = [h.strip().lower() for h in rows[0]]
    order = list(range(len(COLUMNS)))
    if sorted(header) == sorted(c.lower() for c in COLUMNS):
        order = [header.index(c.lower()) for c in COLUMNS]
    table = []
    for n, row in enumerate(rows[1:]):
        if len(row) != len(COLUMNS):
            raise SpraiError(f"Buque {n}: se esperaban {len(COLUMNS)} columnas y hay {len(row)}.")
        try:
            values = [float(c.replace(",", ".") if delimiter == ";" else c) for c in row]
        except ValueError as e:
            raise SpraiError(f"Buque {n}: hay un valor que no es un número ({e}).") from None
        table.append([values[k] for k in order])
    return Ships(table)


################################################################################################
#                                     RESULTS                                                  #
################################################################################################
@dataclass
class Results:
    """All results. s = ship, h = heading, f = frequency, i, j = degree of freedom.

    Ships keep the order of the input file, whatever their Froude number.
    Complex loads and RAOs are cosine + 1j * sine.
    """
    ships: Ships
    w: np.ndarray = None         # [s,f]      wave frequency, full scale [rad/s]
    we: np.ndarray = None        # [s,h,f]    encounter frequency, full scale [rad/s]
    valid: np.ndarray = None     # [s,h,f]    False where the encounter frequency is not valid
    A: np.ndarray = None         # [s,h,f,i,j] added mass at the centre of buoyancy
    D: np.ndarray = None         # [s,h,f,i,j] damping at the centre of buoyancy
    F: np.ndarray = None         # [s,h,f,i]  wave loads at the origin (midship, waterline)
    K: np.ndarray = None         # [s,i,j]    hydrostatic stiffness at the centre of gravity
    rao: np.ndarray = None       # [s,h,f,i]  complex RAO at (Xp, Yp, Zp)
    Sw: np.ndarray = None        # [s,h,f]    wave spectrum
    m0: np.ndarray = None        # [s,h,i]    spectral moments
    m2: np.ndarray = None
    m4: np.ndarray = None
    energy: np.ndarray = None    # [s,h]      fraction of the wave energy at valid frequencies
    mov_sig: np.ndarray = None   # [s,h,i]
    mov_max: np.ndarray = None   # [s,h,i]
    acc_rms: np.ndarray = None   # [s,h,i]
    sm: np.ndarray = None        # [s,h]
    msi: np.ndarray = None       # [s,h]
    events: list = field(default_factory=list)     # deck wetness, slamming and propeller emergence
    networks: list = field(default_factory=list)   # files used: name and sha256
    warnings: list = field(default_factory=list)
    date: str = field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))


ARRAYS = ["w", "we", "valid", "A", "D", "F", "K", "rao", "Sw", "m0", "m2", "m4", "energy",
          "mov_sig", "mov_max", "acc_rms", "sm", "msi"]
