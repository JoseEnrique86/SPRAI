"""Estimates of the ship data that are not known at the preliminary stage.

They only need L, B, T, Cb and the height of the centre of gravity ZG. Regressions marked [R] were fitted
to the parent ships of Romero-Tello et al. (2025). tools/fit_coefficients.py has the data and the errors.
"""
# Mean block coefficient of the parent ships of each type (Romero-Tello et al. 2025, appendix A)
SHIP_TYPES = {"Bulk carrier": .76, "Cargo vessel": .69, "Container ship": .56, "Cruise ship": .59,
              "Frigate or patrol vessel": .45, "LNG carrier": .76, "Ro-Ro": .53, "Supply vessel": .49,
              "Tanker": .85, "Trawler": .51, "Tug": .60, "Yacht": .44}


def _between(value, low, high):
    return min(max(value, low), high)


def _cf(v):
    return _between(.739 + .314 * v["Cb"] - .0224 * v["L"] / v["B"], max(.625, v["Cb"] / .98), max(.946, v["Cb"]))


def _cm(v):
    return _between(.983 - 2.018 * max(1 - v["Cb"], 0) ** 3.5, v["Cb"] / .901, .995)


def _cc(v):
    return _between(.668 + .306 * v["Cb"] / v["Cf"], max(.70, v["Cb"]), .99)


def _zb(v):
    return v["T"] * ((2.5 - v["Cb"] / v["Cf"]) / 3 - 1)


def _gmt(v):
    return (.1216 * v["Cf"] - .0410) * v["B"] ** 2 / (v["T"] * v["Cb"]) + v["Zb"] - v["ZG"]


def _gml(v):
    return (.350 * v["Cf"] ** 2 - .405 * v["Cf"] + .146) * v["L"] ** 2 / (v["T"] * v["Cb"]) + v["Zb"] - v["ZG"]


# In the order in which they are computed: name -> (function, formula shown to the user, its source, mean error).
# The errors are those of tools/fit_coefficients.py: Cf, Cm and CC with each ship left out of the fit, and Zb, GMT
# and GML with the assessment ships of 2025, when Cf is estimated too.
FORMULAS = {
    "Cf": (_cf, "0.739 + 0.314·Cb − 0.0224·L/B", "regression", "0.04"),                       # [R]
    "Cm": (_cm, "0.983 − 2.018·(1 − Cb)^3.5", "regression", "0.05"),                         # [R] form of the HSVA formula
    "CC": (_cc, "0.668 + 0.306·Cb/Cf", "regression", "0.05"),                                # [R]
    "Xb": (lambda v: .487 * v["L"], "0.487·L", "mean of the training ships", "0.03·L"),      # [R]
    "Zb": (_zb, "T·[(2.5 − Cb/Cf)/3 − 1]", "Morrish", "0.02·T"),
    "XG": (lambda v: v["Xb"], "Xb", "ship without trim", ""),
    "GMT": (_gmt, "(0.1216·Cf − 0.041)·B²/(T·Cb) + Zb − ZG", "D'Arcangelo", "0.008·L"),
    "GML": (_gml, "(0.35·Cf² − 0.405·Cf + 0.146)·L²/(T·Cb) + Zb − ZG", "D'Arcangelo", "0.17·L"),
}


def fill(ship, names):
    """Values of the columns in names, from the others. ship: numbers by column name.

    What cannot be computed, because a number is missing, is left out.
    """
    v, out = dict(ship), {}
    for name in names:
        v.pop(name, None)
    for name, (function, *_) in FORMULAS.items():
        if name in names:
            try:
                out[name] = v[name] = float(function(v))
            except (KeyError, ZeroDivisionError):
                pass
    return out
