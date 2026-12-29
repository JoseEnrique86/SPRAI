"""Regressions of estimate.py for Cf, Cm and CC, with their data. Run it to see the fits and their errors.

    python tools/fit_coefficients.py

Data of the parent ships of Romero-Tello et al. 2025 (doi 10.1007/s40722-025-00395-9), read from its figures:
- Figure 1 gives the pairs (Cb, Cf) and (Cm, CC) of each ship, and appendix A its L/B and Cb.
- Figure 3 has one point per ship with L/B = 1.5 and B/T = 1, the largest volume of its series. There the
  volume gives Cb and the areas give Cm and CC, which joins the pairs of figure 1. It was possible
  without doubt for 27 ships. Five of them have a twin with the same Cb, within 0.004, and Cf may be that
  of the twin. Four are also in table 8 of Romero-Tello et al. 2022, and agree. The container ship of that
  table has been added.
"""
import numpy as np

# Cb, Cf, Cm, CC
JOINED = np.array([
    (0.331, 0.852, 0.475, 0.772), (0.396, 0.656, 0.758, 0.823), (0.403, 0.702, 0.667, 0.837), (0.418, 0.763, 0.618, 0.871),
    (0.433, 0.667, 0.661, 0.993), (0.439, 0.886, 0.776, 0.790), (0.441, 0.740, 0.795, 0.696), (0.473, 0.900, 0.564, 0.937),
    (0.490, 0.794, 0.748, 0.860), (0.499, 0.827, 0.812, 0.952), (0.503, 0.851, 0.749, 0.781), (0.512, 0.660, 0.880, 0.982),
    (0.514, 0.752, 0.851, 0.861), (0.533, 0.887, 0.656, 0.861), (0.552, 0.713, 0.984, 0.929), (0.566, 0.704, 0.878, 0.975),
    (0.581, 0.775, 0.866, 0.876), (0.585, 0.813, 0.751, 0.924), (0.596, 0.778, 0.898, 0.850), (0.654, 0.902, 0.912, 0.781),
    (0.683, 0.879, 0.962, 0.849), (0.744, 0.826, 0.968, 0.978), (0.756, 0.878, 0.981, 0.938), (0.796, 0.945, 0.932, 0.890),
    (0.826, 0.880, 0.991, 0.971), (0.834, 0.918, 0.991, 0.937), (0.845, 0.946, 0.979, 0.917), (0.871, 0.929, 0.994, 0.956),
])
# Cb, Cm of other ships whose Cf is not certain
MORE_CM = np.array([
    (0.621, 0.991), (0.619, 0.931), (0.706, 0.975), (0.705, 0.978), (0.529, 0.975), (0.528, 0.829),
])
# L/B, Cb, Cf. L/B is known to belong to a ship with the same Cb, rounded to two decimals
WATERPLANE = np.array([
    (4.76, 0.331, 0.852), (6.61, 0.369, 0.713), (6.78, 0.396, 0.656), (6.16, 0.399, 0.800), (6.00, 0.403, 0.702),
    (6.25, 0.417, 0.752), (4.81, 0.418, 0.763), (6.89, 0.419, 0.721), (10.00, 0.427, 0.746), (9.16, 0.433, 0.667),
    (4.35, 0.439, 0.886), (3.53, 0.441, 0.740), (6.39, 0.447, 0.740), (6.12, 0.447, 0.654), (4.12, 0.469, 0.855),
    (4.08, 0.473, 0.900), (5.90, 0.490, 0.794), (3.23, 0.499, 0.827), (6.25, 0.503, 0.851), (6.35, 0.509, 0.807),
    (3.89, 0.512, 0.660), (5.85, 0.514, 0.752), (7.06, 0.527, 0.627), (4.01, 0.528, 0.684), (6.24, 0.529, 0.693),
    (3.64, 0.533, 0.887), (6.64, 0.552, 0.713), (4.49, 0.559, 0.701), (7.04, 0.561, 0.751), (9.14, 0.566, 0.704),
    (7.14, 0.569, 0.786), (7.82, 0.581, 0.775), (6.55, 0.585, 0.813), (2.48, 0.587, 0.651), (8.43, 0.596, 0.778),
    (3.86, 0.609, 0.900), (6.89, 0.610, 0.708), (2.92, 0.619, 0.890), (3.64, 0.621, 0.916), (2.36, 0.654, 0.902),
    (3.50, 0.683, 0.879), (5.70, 0.695, 0.787), (5.52, 0.705, 0.846), (5.86, 0.706, 0.783), (6.39, 0.738, 0.819),
    (5.20, 0.744, 0.826), (6.75, 0.749, 0.851), (6.67, 0.754, 0.724), (6.19, 0.756, 0.878), (6.49, 0.758, 0.861),
    (6.77, 0.765, 0.853), (6.46, 0.787, 0.836), (3.14, 0.796, 0.945), (5.73, 0.811, 0.817), (5.86, 0.826, 0.880),
    (5.95, 0.834, 0.918), (3.66, 0.845, 0.946), (5.95, 0.871, 0.929), (5.84, 0.874, 0.911), (6.33, 0.891, 0.927),
])
# Assessment ships of 2025, not used in the fits (tables 8 and 9, and figure 12 for CC):
# B/L, T/L, Cb, Cf, Cm, CC, Zb/T, GMT/L, GML/L, with the centre of gravity at the waterline
ASSESSMENT = np.array([
    (.299, .083, .683, .881, .986, .851, -.426, .0675, 1.0745), (.265, .090, .540, .903, .650, .872, -.341, .0686, 1.3254),
    (.162, .066, .862, .953, .998, .939, -.474, .0041, 1.2612), (.355, .137, .615, .847, .812, .858, -.398, .0381, .6078),
    (.370, .096, .466, .827, .667, .797, -.330, .1341, 1.1988), (.179, .089, .645, .877, .917, .899, -.408, .0032, 1.0475),
])


def fit(name, x, y, weights=None):
    """Least squares with a constant. The error is that of each point when it is left out of the fit."""
    X = np.column_stack([np.ones(len(y)), x])
    s = np.sqrt(np.ones(len(y)) if weights is None else weights)
    hat = (X * s[:, None]) @ np.linalg.pinv(X * s[:, None])
    c = np.linalg.pinv(X * s[:, None]) @ (y * s)
    error = np.abs(y - X @ c) / (1 - np.diag(hat))
    r2 = 1 - np.sum((s * (y - X @ c)) ** 2) / np.sum((s * (y - np.average(y, weights=s ** 2))) ** 2)
    print(f"{name}: {np.round(c, 4)}  n = {len(y)}, R2 = {r2:.2f}, mean error = {np.average(error, weights=s ** 2):.3f}, "
          f"largest = {error.max():.3f}")
    return c


def fits():
    cb, cf, cm, cc = JOINED.T
    out = {"CC": fit("CC on Cb/Cf", cb / cf, cc)}
    both = np.vstack([JOINED[:, [0, 2]], MORE_CM])
    out["Cm"] = fit("Cm on (1 - Cb)^3.5", (1 - both[:, 0]) ** 3.5, both[:, 1])
    # ships with the same rounded Cb cannot be told apart: their means are used
    key = np.round(WATERPLANE[:, 1] + 1e-9, 2)
    means = np.array([WATERPLANE[key == k].mean(0) for k in np.unique(key)])
    out["Cf"] = fit("Cf on Cb and L/B", means[:, [1, 0]], means[:, 2], np.array([np.sum(key == k) for k in np.unique(key)]))
    return out


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import estimate
    fits()
    print("\nAssessment ships, estimated from L, B, T, Cb and ZG: mean and largest error")
    found = []
    for b, t, cb, *_ in ASSESSMENT:
        e = estimate.fill({"L": 1, "B": b, "T": t, "Cb": cb, "ZG": 0}, estimate.FORMULAS)
        found.append([e["Cf"], e["Cm"], e["CC"], e["Zb"] / t, e["GMT"], e["GML"]])
    for name, error in zip(("Cf", "Cm", "CC", "Zb/T", "GMT/L", "GML/L"), np.abs(np.array(found) - ASSESSMENT[:, 3:]).T):
        print(f"{name:6} {error.mean():.3f} {error.max():.3f}")
