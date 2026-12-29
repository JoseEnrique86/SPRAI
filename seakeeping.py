"""Seakeeping computation: RAOs, wave spectrum, spectral moments and seakeeping magnitudes."""
import dataclasses
import math

import numpy as np

import common as cm

################################################################################################
#                                  CHANGE OF REFERENCE POINT                                   #
################################################################################################
def _skew(r):
    """S such that S @ w = r x w. r: [...,3]"""
    r = np.asarray(r, dtype=float)
    S = np.zeros(r.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -r[..., 2], r[..., 1]
    S[..., 1, 0], S[..., 1, 2] = r[..., 2], -r[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -r[..., 1], r[..., 0]
    return S


def translate_matrix(a, b, M):
    """Move a 6x6 matrix (mass, damping or stiffness) from point a to point b."""
    S = _skew(np.asarray(b, dtype=float) - np.asarray(a, dtype=float))
    T = np.zeros(S.shape[:-2] + (6, 6))
    T[..., range(6), range(6)] = 1.0
    T[..., :3, 3:] = S
    return np.swapaxes(T, -1, -2) @ M @ T


def translate_forces(a, b, F, sign=None):
    """Move wave loads [...,6] from point a to point b. See cm.MOMENT_SHIFT_SIGN."""
    sign = cm.MOMENT_SHIFT_SIGN if sign is None else sign
    r = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    out = np.array(F)
    out[..., 3:] = F[..., 3:] + sign * np.cross(np.broadcast_to(r, F[..., :3].shape), F[..., :3])
    return out


def translate_raos(a, b, X):
    """Move complex motions [...,6] from point a to point b of the rigid ship."""
    r = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    out = np.array(X)
    out[..., :3] = X[..., :3] + np.cross(X[..., 3:], np.broadcast_to(r, X[..., :3].shape))
    return out


def points(ships):
    """Reference points of each ship [s,3], measured from the stern at the waterline."""
    zero = np.zeros(len(ships))
    return {"origin": np.stack([ships.L / 2, zero, zero], -1),  # origin of the BEM database: midship
            "cb": np.stack([ships.Xb, zero, ships.Zb], -1),
            "cg": np.stack([ships.XG, ships.YG, ships.ZG], -1),
            "p": np.stack([ships.Xp, ships.Yp, ships.Zp], -1)}


################################################################################################
#                                          RAOS                                                #
################################################################################################
def stiffness(ships):
    """Hydrostatic stiffness at the centre of gravity [s,6,6]."""
    K = np.zeros((len(ships), 6, 6))
    weight = cm.GRAV * ships.mass
    K[:, 2, 2] = ships.Cf * ships.B * ships.L * cm.RHO * cm.GRAV
    K[:, 3, 3] = weight * ships.GMT
    K[:, 4, 4] = weight * ships.GML
    # the centre of flotation is assumed to be at the centre of buoyancy: K35 = K53 = 0
    K[:, 3, 5] = K[:, 5, 3] = weight * (0.5 * ships.L - ships.Xb)
    return K


def mass_matrix(ships):
    """Mass matrix at the centre of gravity [s,6,6]."""
    M = np.zeros((len(ships), 6, 6))
    for i, v in enumerate([ships.mass] * 3 + [ships.Ixx, ships.Iyy, ships.Izz]):
        M[:, i, i] = v
    return M


def compute_raos(r):
    """Solve [-we^2 (M + A) - i we D + K] X = F at the centre of buoyancy.

    With X = Xc + i Xs and F = Fc + i Fs. The ship responds at the encounter frequency, which is
    the wave frequency when Fn = 0.
    """
    ships, p = r.ships, points(r.ships)
    r.K = stiffness(ships)
    K = translate_matrix(p["cg"], p["cb"], r.K)[:, None, None]
    M = translate_matrix(p["cg"], p["cb"], mass_matrix(ships))[:, None, None]
    F = translate_forces(p["origin"][:, None, None], p["cb"][:, None, None], r.F)

    we = r.we[..., None, None]
    system = -we ** 2 * (M + r.A) - 1j * we * r.D + K
    X = np.full(r.F.shape, np.nan, dtype=complex)
    try:
        X[r.valid] = np.linalg.solve(system[r.valid], F[r.valid][..., None])[..., 0]
    except np.linalg.LinAlgError:
        raise cm.SpraiError("La ecuación del movimiento no tiene solución para estos datos. "
                            "Revisa el buque y las redes.") from None
    r.rao = translate_raos(p["cb"][:, None, None], p["p"][:, None, None], X)
    return r


################################################################################################
#                                       WAVE SPECTRUM                                          #
################################################################################################
def wave_spectrum(r):
    """Wave spectrum [s,h,f] in terms of the wave frequency.

    Mod: 1 Pierson-Moskowitz, 2 JONSWAP.
    Dir: main wave direction [deg]; -1 for long crested waves coming from every heading in turn.
    """
    ships = r.ships
    Hs, wp = ships.Hs[:, None], 2 * np.pi / ships.Tp[:, None]
    pm = 5 / 16 * Hs ** 2 * wp ** 4 * r.w ** -5 * np.exp(-1.25 * (r.w / wp) ** -4)
    sigma = np.where(r.w <= wp, 0.07, 0.09)
    peak = cm.PEAK_PARAM ** np.exp(-0.5 * ((r.w - wp) / (sigma * wp)) ** 2)
    jonswap = (1 - 0.287 * np.log(cm.PEAK_PARAM)) * pm * peak
    S = np.where(ships.Mod[:, None] == 2, jonswap, pm)

    # cosine squared spreading function
    diff = np.abs((ships.Dir[:, None] - cm.ANGLES + 180) % 360 - 180)
    spread = np.where(diff <= 90, 2 / np.pi * np.cos(np.radians(diff)) ** 2, 0.0)
    spread = np.where(ships.Dir[:, None] == -1, 1.0, spread)
    r.Sw = S[:, None, :] * spread[:, :, None]
    return r


def _integrate(y, w, valid):
    """Trapezoidal rule over the wave frequency (last axis), only between valid points."""
    ok = valid[..., 1:] & valid[..., :-1]
    area = 0.5 * (y[..., 1:] + y[..., :-1]) * np.abs(np.diff(w, axis=-1))
    return np.where(ok, area, 0.0).sum(-1)


ENERGY_WARNING = "en estos rumbos solo se integra parte de la energía del oleaje"


def spectral_moments(r):
    """Moments of order 0, 2 and 4 of the motion spectra [s,h,i].

    The energy is integrated over the wave frequency, S(we) dwe = S(w) dw, and velocities and
    accelerations use the encounter frequency.
    """
    w, valid = r.w[:, None, :], r.valid
    S = np.moveaxis(np.abs(r.rao) ** 2, -1, 0) * r.Sw                # [i,s,h,f]
    for order in (0, 2, 4):
        m = _integrate(S * r.we ** order, w, valid)
        setattr(r, f"m{order}", np.moveaxis(m, 0, -1))
    total = _integrate(r.Sw, w, np.ones_like(valid))
    part = _integrate(r.Sw, w, valid)
    r.energy = np.divide(part, total, out=np.ones_like(part), where=total > 0)
    for s in range(len(r.ships)):
        low = [f"{a}° ({100 * e:.0f} %)" for a, e in zip(cm.ANGLES, r.energy[s]) if e < 0.95]
        if low:
            r.warnings.append(f"Buque {s}: {ENERGY_WARNING}, y los movimientos quedan por debajo "
                              "de lo real: " + ", ".join(low) + ".")
    return r


################################################################################################
#                                   SEAKEEPING MAGNITUDES                                      #
################################################################################################
def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def magnitudes(r):
    """Significant and maximum motions, RMS accelerations, subjective magnitude and MSI."""
    r.mov_sig = 2 * np.sqrt(r.m0)
    # number of cycles during the storm
    cycles = cm.STORM_SECONDS / (2 * np.pi) * np.sqrt(_ratio(r.m2, r.m0))
    r.mov_max = np.sqrt(2 * np.log(np.maximum(cycles, 1.0))) * np.sqrt(r.m0)
    r.acc_rms = np.sqrt(r.m4)

    # heave acceleration at the calculation point
    m2, m4 = r.m2[..., 2], r.m4[..., 2]
    moving = (m2 > 0) & (m4 > 0)
    we = np.sqrt(_ratio(m4, m2))
    we = np.where(moving, we, 1.0)
    # subjective magnitude
    A = (1 - np.exp(-1.65 * we ** 2)) * (75.6 - 49.6 * np.log(we) + 13.5 * np.log(we) ** 2)
    r.sm = np.where(moving, A * (2 * np.sqrt(m4) / cm.GRAV) ** 1.43, 0.0)
    # motion sickness incidence after 2 hours [%]
    fe = np.log10(we / (2 * np.pi))
    mu = 0.654 + 3.697 * fe + 2.32 * fe ** 2
    acc = 0.798 * np.sqrt(np.where(moving, m4, 1.0)) / cm.GRAV
    r.msi = np.where(moving, 100 * phi((np.log10(acc) - mu) / 0.4), 0.0)
    return r


def phi(x):
    """Cumulative normal distribution."""
    return 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(np.asarray(x) / math.sqrt(2)))


def compute(r):
    """Whole computation, once the networks have been evaluated."""
    for step in (compute_raos, wave_spectrum, spectral_moments, magnitudes):
        step(r)
    return r


def recompute(r, ships):
    """New results for other sea states or calculation points, without evaluating the networks.

    ships must have the hulls and speeds of r.
    """
    n = len(cm.HULL)
    if not np.array_equal(ships.table[:, :n], r.ships.table[:, :n]):
        raise cm.SpraiError("El buque ha cambiado: hay que volver a calcular con las redes.")
    kept = [w for w in r.warnings if ENERGY_WARNING not in w]
    return compute(dataclasses.replace(r, ships=ships, warnings=kept, events=[]))


################################################################################################
#            PROBABILITY OF DECK WETNESS, SLAMMING AND PROPELLER EMERGENCE                     #
################################################################################################
# m0 and m2 are the moments of the relative vertical motion at the point studied.
def occurrences_per_hour(m0, m2, probability):
    """Expected number of events in one hour: the mean zero crossing period is 2 pi sqrt(m0/m2)."""
    period = 2 * np.pi * np.sqrt(m0 / m2)
    return 3600 * probability / period


def water_on_deck(m0, freeboard):
    return np.exp(-0.5 * freeboard ** 2 / m0)


def slamming(draught, velocity, m0, m2):
    """draught: ship draught at the bow. velocity: threshold velocity for slamming."""
    return np.exp(-0.5 * draught ** 2 / m0) * np.exp(-0.5 * velocity ** 2 / m2)


def propeller_emergence(m0, depth):
    return np.exp(-0.5 * depth ** 2 / m0)


# name -> (label, meaning of "height")
EVENTS = {"deck": ("Embarque de agua", "francobordo"), "slam": ("Slamming", "calado"),
          "prop": ("Emersión de la hélice", "inmersión")}


def relative_moments(r, s, x):
    """Moments 0 and 2 [h] of the vertical motion relative to the wave, at x [m] from the stern.

    The incident wave is exp(i k x cos(beta) - i we t), with its phase measured at midship.
    """
    ships = r.ships
    here = points(ships)["p"][s]
    z = translate_raos(here, np.array([x, 0.0, 0.0]), r.rao[s])[..., 2]
    k = r.w[s] ** 2 / cm.GRAV
    wave = np.exp(1j * k * (x - ships.L[s] / 2) * np.cos(np.radians(cm.ANGLES))[:, None])
    S = np.abs(z - wave) ** 2 * r.Sw[s]
    return [_integrate(S * r.we[s] ** n, r.w[s], r.valid[s]) for n in (0, 2)]


def add_event(r, s, kind, x, height, velocity=0.0):
    """Probability per wave encounter and events per hour, by heading. Stored in r.events."""
    if height <= 0:
        raise cm.SpraiError(f"{EVENTS[kind][0]}: {EVENTS[kind][1]} debe ser mayor que cero.")
    m0, m2 = relative_moments(r, s, x)
    moving = (m0 > 0) & (m2 > 0)
    a, b = np.where(moving, m0, 1.0), np.where(moving, m2, 1.0)
    p = {"deck": lambda: water_on_deck(a, height), "slam": lambda: slamming(height, velocity, a, b),
         "prop": lambda: propeller_emergence(a, height)}[kind]()
    p = np.where(moving, p, 0.0)
    event = {"ship": int(s), "kind": kind, "x": float(x), "height": float(height),
             "velocity": float(velocity), "probability": p.tolist(),
             "per_hour": np.where(moving, occurrences_per_hour(a, b, p), 0.0).tolist()}
    r.events.append(event)
    return event
