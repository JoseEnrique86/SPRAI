"""Shared variables of SPRAI: constants, headings, frequencies, ship inputs and results."""
import csv
import datetime
import os
from dataclasses import dataclass, field

import numpy as np

import estimate
from lang import tr

################################################################################################
#                                     CONSTANTS                                                #
################################################################################################
VERSION = "3.1.0"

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

# Range of the ships used for training. L/B and B/T: variations of the parent ships (section 4.1 of
# Romero-Tello et al. 2022 and section 4 of Romero-Tello et al. 2025). CC and Fn: table 10 of 2025.
# The others: table 2 of 2022. A redes.json in the weights folder can change them ("limites").
LIMITS = {"L/B": (1.5, 8.0), "B/T": (1.0, 5.5), "Cb": (0.331, 0.891), "Cf": (0.625, 0.946), "Cm": (0.475, 0.995),
          "CC": (0.70, 0.99), "Xb/L": (0.391, 0.554), "Zb/T": (-0.485, -0.276), "Fn": (0.025, 0.30)}


class SpraiError(Exception):
    """Error with a message that can be shown to the user."""


def training_check(ship, limits=None):
    """Compare a ship with those used for training: list of (name, value, low, high, inside).

    ship: values by column name. What cannot be computed has None in value and inside. Fn = 0 has its own networks.
    """
    out = []
    for name, (low, high) in (limits or LIMITS).items():
        top, _, bottom = name.partition("/")
        try:
            value = float(ship[top]) / (float(ship[bottom]) if bottom else 1.0)
        except (KeyError, ValueError, ZeroDivisionError):
            out.append((name, None, low, high, None))
            continue
        slack = 1e-9 * max(abs(low), abs(high))
        inside = low - slack <= value <= high + slack or (name == "Fn" and value == 0)
        out.append((name, value, low, high, bool(inside)))
    return out


################################################################################################
#                                     SHIP INPUTS                                              #
################################################################################################
class Ships:
    """Ship inputs, one row per ship. Every column of COLUMNS is an attribute.

    The columns of estimate.FORMULAS can be missing (nan): they are estimated from the others.
    estimated: names of the columns estimated, by ship.
    """

    def __init__(self, table):
        table = np.atleast_2d(np.array(table, dtype=float))
        if table.size == 0:
            raise SpraiError(tr("There are no ships to compute."))
        if table.shape[1] != len(COLUMNS):
            raise SpraiError(tr("{n} columns were expected and there are {m}. The order is: {names}",
                                n=len(COLUMNS), m=table.shape[1],
                                names=", ".join(COLUMNS)))
        self.table, self.estimated = table, []
        for row in table:
            names = [c for c, v in zip(COLUMNS, row) if c in estimate.FORMULAS and np.isnan(v)]
            self.estimated.append(names)
            for name, value in estimate.fill(dict(zip(COLUMNS, row)), names).items():
                row[COLUMNS.index(name)] = value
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

    def inputs(self):
        """The table as it was given, with nan in what was estimated."""
        out = self.table.copy()
        for row, names in zip(out, self.estimated):
            row[[COLUMNS.index(c) for c in names]] = np.nan
        return out

    def _check(self):
        for i, row in enumerate(self.table):
            where = tr("Ship {n}: ", n=i + 1)
            if not np.all(np.isfinite(row)):
                bad = [c for c, v in zip(COLUMNS, row) if not np.isfinite(v)]
                raise SpraiError(where + tr("a number is missing in {names}", names=", ".join(bad)))
            for name in ("L", "B", "T", "Cb", "Tp"):
                if getattr(self, name)[i] <= 0:
                    raise SpraiError(where + tr("{name} must be greater than zero.", name=name))
            if self.Fn[i] < 0 or self.Hs[i] < 0:
                raise SpraiError(where + tr("Fn and Hs cannot be negative."))
            if self.Mod[i] not in SPECTRA:
                raise SpraiError(where + tr("Mod must be 1 (Pierson-Moskowitz) or 2 (JONSWAP)."))

    def warnings(self, limits=None):
        """Ship parameters outside the training range, as a list of messages [text, values]."""
        out = []
        for i, row in enumerate(self.table):
            if self.estimated[i]:
                out.append(["Ship {n}: data estimated with formulas: {names}. They are approximate, and the results depend on them.", dict(n=i + 1, names=", ".join(
                    f"{c} = {row[COLUMNS.index(c)]:.4g}" for c in self.estimated[i]))])
            if self.GMT[i] <= 0:
                out.append(["Ship {n}: GMT is not positive ({value:.3g} m). The ship is not stable and its roll has no "
                            "meaning. Check ZG.", dict(n=i + 1, value=float(self.GMT[i]))])
            for name, value, low, high, inside in training_check(dict(zip(COLUMNS, row)), limits):
                if inside is False and not (name == "Xb/L" and value < 0):
                    out.append(["Ship {n}: {name} = {value:.3g} is outside the training range ({low:g} to {high:g}).",
                                dict(n=i + 1, name=name, value=value, low=float(low), high=float(high))])
            if self.Xb[i] < 0:
                out.append(["Ship {n}: Xb is negative. It is measured from the stern, not from midship.",
                            dict(n=i + 1)])
        return out


def read_inputs(path):
    """Read the ship file. Accepts comma, or semicolon with decimal comma (Spanish Excel).

    An empty cell is a missing value: it is estimated if there is a formula for it.
    """
    if not os.path.isfile(path):
        raise SpraiError(tr("The ship file does not exist: {path}", path=path))
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    delimiter = ";" if ";" in text.split("\n", 1)[0] else ","
    rows = [r for r in csv.reader(text.splitlines(), delimiter=delimiter) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise SpraiError(tr("The ship file has no data."))
    header = [h.strip().lower() for h in rows[0]]
    order = list(range(len(COLUMNS)))
    if sorted(header) == sorted(c.lower() for c in COLUMNS):
        order = [header.index(c.lower()) for c in COLUMNS]
    table = []
    for n, row in enumerate(rows[1:]):
        if len(row) != len(COLUMNS):
            raise SpraiError(tr("Ship {n}: {m} columns were expected and there are {k}.",
                                n=n + 1, m=len(COLUMNS), k=len(row)))
        try:
            values = [float(c.replace(",", ".") if delimiter == ";" else c) if c.strip() else np.nan for c in row]
        except ValueError as e:
            raise SpraiError(tr("Ship {n}: there is a value that is not a number ({error}).",
                                n=n + 1, error=e)) from None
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
