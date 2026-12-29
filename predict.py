"""Neural networks: reading of the weights and prediction of the hydrodynamic coefficients.

The .h5 files written by Keras are read directly, TensorFlow is not needed.
"""
import hashlib
import json
import os

import h5py
import numpy as np

import common as cm
from lang import tr

################################################################################################
#                       NETWORKS EXPECTED IN THE WEIGHTS FOLDER                                #
################################################################################################
# Inputs of the networks. "we" is the encounter frequency and "w" the wave frequency, both for
# a ship of unit length.
INPUT_NAMES = ["B/L", "T/L", "Cb", "Cf", "Cm", "CC", "Xb/L", "Zb/T", "Fn", "we", "w"]

_HULL = INPUT_NAMES[:8]
_NO_CC = [n for n in _HULL if n != "CC"]
_NO_CF = [n for n in _HULL if n != "Cf"]

CONFIG_NAME = "redes.json"


def _loads(prefix, headings):
    return [f"{prefix}@{h}" for h in headings]


def default_networks():
    """Description of the 18 networks for Fn = 0 and the 47 networks for Fn > 0."""
    nets = []

    def add(group, name, inputs, outputs):
        nets.append({"grupo": group, "fichero": name + ".h5",
                     "entradas": list(inputs), "salidas": list(outputs)})

    h060, h30150, h120180 = [0, 30, 60], [30, 60, 90, 120, 150], [120, 150, 180]
    hall = list(cm.ANGLES)

    ## Fn = 0
    inp = _HULL + ["w"]
    add("fn0", "AM", inp, ["a" + t for t in cm.TERMS])
    add("fn0", "D", inp, ["b" + t for t in cm.TERMS])
    for part in ("Cos", "Sin"):
        c = part.lower()
        add("fn0", f"FeX_{part}_0-60", inp, _loads("fx_" + c, h060))
        add("fn0", f"FeX_{part}_90", inp, _loads("fx_" + c, [90]))
        add("fn0", f"FeX_{part}_120-180", inp, _loads("fx_" + c, h120180))
        add("fn0", f"FeY_{part}_30-150", inp, _loads("fy_" + c, h30150))
        add("fn0", f"FeZ_{part}", inp, _loads("fz_" + c, hall))
        add("fn0", f"MeX_{part}_30-150", inp, _loads("mx_" + c, h30150))
        add("fn0", f"MeY_{part}", inp, _loads("my_" + c, hall))
        add("fn0", f"MeZ_{part}_30-150", inp, _loads("mz_" + c, h30150))

    ## Fn > 0
    eight = ["11", "13", "22", "24", "31", "33", "42", "44"]
    # AM_8dof also predicts a11, a13 and a31, but those are taken from AM_11-13-31
    add("fn", "AM_11-13-31", _NO_CC + ["we"], ["a11", "a13", "a31"])
    add("fn", "AM_8dof", _HULL + ["we"],
        ["-" if t in ("11", "13", "31") else "a" + t for t in eight])
    add("fn", "D_8dof", _HULL + ["we"], ["b" + t for t in eight])
    for letter, name in (("a", "AM"), ("b", "D")):
        for t in ("15", "35", "51", "53", "55"):
            add("fn", name + t, _NO_CC + ["Fn", "we"], [letter + t])
        for t in ("26", "62", "66"):
            add("fn", name + t, _NO_CF + ["Fn", "we"], [letter + t])
        for t in ("46", "64"):
            add("fn", name + t, _HULL + ["Fn", "we"], [letter + t])
    inp = _HULL + ["Fn", "w"]
    for part in ("Cos", "Sin"):
        c = part.lower()
        add("fn", f"FeX_Din_{part}_0-60", inp, _loads("fx_" + c, h060))
        add("fn", f"FeX_Din_{part}_90", inp, _loads("fx_" + c, [90]))
        add("fn", f"FeX_Din_{part}_120-180", inp, _loads("fx_" + c, h120180))
        add("fn", f"FeY_Din_{part}_30-150", inp, _loads("fy_" + c, h30150))
        add("fn", f"FeZ_Din_{part}", inp, _loads("fz_" + c, hall))
        add("fn", f"MeX_Din_{part}_30-60", inp, _loads("mx_" + c, [30, 60]))
        add("fn", f"MeX_Din_{part}_90", inp, _loads("mx_" + c, [90]))
        add("fn", f"MeX_Din_{part}_120-150", inp, _loads("mx_" + c, [120, 150]))
        add("fn", f"MeY_Din_{part}_0-60", inp, _loads("my_" + c, h060))
        add("fn", f"MeY_Din_{part}_90", inp, _loads("my_" + c, [90]))
        add("fn", f"MeY_Din_{part}_120-180", inp, _loads("my_" + c, h120180))
        add("fn", f"MeZ_Din_{part}_30-150", inp, _loads("mz_" + c, h30150))
    return nets


# every output that a group of networks must provide
_AXES = {"fx": cm.ANGLES, "fz": cm.ANGLES, "my": cm.ANGLES,
         "fy": cm.ANGLES[1:-1], "mx": cm.ANGLES[1:-1], "mz": cm.ANGLES[1:-1]}
REQUIRED = ({"a" + t for t in cm.TERMS} | {"b" + t for t in cm.TERMS}
            | {f"{a}_{c}@{h}" for a, hs in _AXES.items() for c in ("cos", "sin") for h in hs})


################################################################################################
#                                  READING OF ONE NETWORK                                      #
################################################################################################
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -700, 700)))


ACTIVATIONS = {"linear": lambda x: x, "sigmoid": _sigmoid, "relu": lambda x: np.maximum(x, 0.0),
               "tanh": np.tanh}
# layers that do nothing when predicting
_PASSIVE = {"InputLayer", "Dropout", "GaussianNoise", "GaussianDropout", "ActivityRegularization"}


class Network:
    """Multilayer perceptron stored by Keras in a .h5 file."""

    def __init__(self, path):
        self.name = os.path.basename(path)
        with open(path, "rb") as f:
            self.sha256 = hashlib.sha256(f.read()).hexdigest()
        try:
            with h5py.File(path, "r") as f:
                self._read(f)
        except OSError:
            raise cm.SpraiError(tr("{file}: it is not a valid .h5 file.", file=self.name)) from None

    def _fail(self, text):
        raise cm.SpraiError(f"{self.name}: {text}")

    def _read(self, f):
        if "model_config" not in f.attrs or "model_weights" not in f:
            self._fail(tr("it only has the weights, without the architecture. Save it with model.save('name.h5')."))
        config = f.attrs["model_config"]
        config = json.loads(config.decode() if isinstance(config, bytes) else config)
        if config["class_name"] not in ("Sequential", "Functional", "Model"):
            self._fail(tr("type of model not supported ({kind}).", kind=config['class_name']))
        layers = config["config"]
        layers = layers["layers"] if isinstance(layers, dict) else layers
        if config["class_name"] != "Sequential":
            self._check_chain(layers)

        self.steps, size = [], None
        for layer in layers:
            kind, conf = layer["class_name"], layer["config"]
            if kind in _PASSIVE:
                continue
            if kind == "Dense":
                w = self._weights(f, conf["name"])
                kernel = w["kernel"].astype(float)
                bias = w["bias"].astype(float) if conf.get("use_bias", True) else 0.0
                if size is None:
                    self.n_inputs = kernel.shape[0]
                elif kernel.shape[0] != size:
                    self._fail(tr("layer {layer} does not fit the previous one.", layer=conf['name']))
                size = kernel.shape[1]
                self.steps.append(("dense", kernel, bias))
                self._activation(conf.get("activation", "linear"))
            elif kind == "BatchNormalization":
                if size is None:
                    self._fail(tr("it starts with a BatchNormalization layer, which is not supported."))
                w = self._weights(f, conf["name"])
                std = np.sqrt(w["moving_variance"].astype(float) + conf["epsilon"])
                scale = w["gamma"].astype(float) / std if "gamma" in w else 1.0 / std
                shift = w["beta"].astype(float) if "beta" in w else 0.0
                self.steps.append(("scale", scale, shift - w["moving_mean"].astype(float) * scale))
            elif kind == "Activation":
                self._activation(conf["activation"])
            elif kind in ("ReLU", "Sigmoid"):
                if any(conf.get(k) for k in ("max_value", "negative_slope", "threshold")):
                    self._fail(tr("layer {layer} uses a variant of ReLU that is not supported.", layer=conf['name']))
                self._activation(kind.lower())
            else:
                self._fail(tr("layer {layer} is of type {kind}, which is not supported.",
                              layer=conf.get('name', ''), kind=kind))
        if size is None:
            self._fail(tr("it has no dense layers."))
        self.n_outputs = size

    def _check_chain(self, layers):
        # a functional model is accepted only when each layer feeds the next one
        previous = None
        for layer in layers:
            text = json.dumps(layer.get("inbound_nodes", []))
            sources = [o["config"]["name"] for o in layers if f'"{o["config"]["name"]}"' in text]
            if sources != ([previous] if previous else []):
                self._fail(tr("the layers are not a simple chain."))
            previous = layer["config"]["name"]

    def _activation(self, name):
        if name not in ACTIVATIONS:
            self._fail(tr("activation function {name} is not supported.", name=name))
        self.steps.append(("activation", ACTIVATIONS[name], None))

    def _weights(self, f, layer):
        group = f["model_weights"][layer]
        out = {}
        for name in group.attrs["weight_names"]:
            name = name.decode() if isinstance(name, bytes) else name
            out[name.split("/")[-1].split(":")[0]] = group[name][()]
        return out

    def predict(self, x):
        for kind, a, b in self.steps:
            if kind == "dense":
                x = x @ a + b
            elif kind == "scale":
                x = x * a + b
            else:
                x = a(x)
        return x


################################################################################################
#                                  READING OF THE WEIGHTS FOLDER                               #
################################################################################################
def read_config(folder):
    """Networks and training limits: from redes.json if it exists, otherwise the default ones."""
    path = os.path.join(folder, CONFIG_NAME)
    if not os.path.isfile(path):
        return default_networks(), dict(cm.LIMITS)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        nets = data.get("redes") or default_networks()
        limits = {**cm.LIMITS, **{k: tuple(v) for k, v in data.get("limites", {}).items()}}
        for n in nets:
            if n["grupo"] not in ("fn0", "fn"):
                raise cm.SpraiError(tr("{config}: the group (grupo) of {file} must be fn0 or fn.",
                                       config=CONFIG_NAME, file=n['fichero']))
            unknown = [e for e in n["entradas"] if e not in INPUT_NAMES]
            unknown += [s for s in n["salidas"] if s != "-" and s not in REQUIRED]
            if unknown:
                raise cm.SpraiError(tr("{config}: unknown names in {file}: {names}", config=CONFIG_NAME,
                                       file=n['fichero'], names=", ".join(unknown)))
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise cm.SpraiError(tr("{config} does not have the expected format ({error!r}).",
                               config=CONFIG_NAME, error=e)) from None
    return nets, limits


def write_config(folder):
    """Write the default redes.json, to be edited by the user."""
    path = os.path.join(folder, CONFIG_NAME)
    data = {"limites": cm.LIMITS, "redes": default_networks()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, default=int)
    return path


def check_folder(folder):
    """State of every expected network: list of (group, file, state, detail).

    state: "correct", "missing" or "not valid".
    """
    if not os.path.isdir(folder):
        raise cm.SpraiError(tr("The weights folder does not exist: {folder}", folder=folder))
    out = []
    for spec in read_config(folder)[0]:
        path = os.path.join(folder, spec["fichero"])
        if not os.path.isfile(path):
            out.append((spec["grupo"], spec["fichero"], "missing", ""))
            continue
        try:
            net = _load(folder, spec)
            out.append((spec["grupo"], spec["fichero"], "correct",
                        tr("{n} inputs, {m} outputs", n=net.n_inputs, m=net.n_outputs)))
        except cm.SpraiError as e:
            out.append((spec["grupo"], spec["fichero"], "not valid", str(e)))
    return out


def _load(folder, spec):
    net = Network(os.path.join(folder, spec["fichero"]))
    if (net.n_inputs, net.n_outputs) != (len(spec["entradas"]), len(spec["salidas"])):
        raise cm.SpraiError(tr("{file}: it has {a} inputs and {b} outputs, and {c} and {d} were expected.",
                               file=net.name, a=net.n_inputs, b=net.n_outputs, c=len(spec['entradas']),
                               d=len(spec['salidas'])))
    return net


def load_models(folder, group):
    """Load the networks of a group ("fn0" or "fn") as a list of (network, description)."""
    if not os.path.isdir(folder):
        raise cm.SpraiError(tr("The weights folder does not exist: {folder}", folder=folder))
    specs = [s for s in read_config(folder)[0] if s["grupo"] == group]
    missing = [s["fichero"] for s in specs if not os.path.isfile(os.path.join(folder, s["fichero"]))]
    label = "Fn = 0" if group == "fn0" else "Fn > 0"
    if missing:
        raise cm.SpraiError(tr("{n} networks are missing for {case}: {names}",
                               n=len(missing), case=label, names=", ".join(missing)))
    absent = REQUIRED - {o for s in specs for o in s["salidas"]}
    if absent:
        raise cm.SpraiError(tr("No network of {case} computes: {names}", case=label, names=", ".join(sorted(absent))))
    return [(_load(folder, s), s) for s in specs]


################################################################################################
#                                     PREDICTION                                               #
################################################################################################
_AXIS_INDEX = {"fx": 0, "fy": 1, "fz": 2, "mx": 3, "my": 4, "mz": 5}


def _run(models, base):
    """Evaluate the networks. base: input name -> array [s,h,f]. Dimensionless A, D and F."""
    shape = np.broadcast_shapes(*(v.shape for v in base.values()))
    A, D = np.zeros(shape + (6, 6)), np.zeros(shape + (6, 6))
    F = np.zeros(shape + (6,), dtype=complex)
    for net, spec in models:
        x = np.stack([np.broadcast_to(base[n], shape) for n in spec["entradas"]], axis=-1)
        y = net.predict(x.reshape(-1, x.shape[-1])).reshape(shape + (-1,))
        for k, out in enumerate(spec["salidas"]):
            if out == "-":
                continue
            if out[0] in "ab":
                (A if out[0] == "a" else D)[..., int(out[1]) - 1, int(out[2]) - 1] = y[..., k]
                continue
            axis, rest = out.split("_")
            part, heading = rest.split("@")
            h, i = int(np.where(cm.ANGLES == int(heading))[0][0]), _AXIS_INDEX[axis]
            F[:, h, :, i] += y[:, h, :, k] * (1j if part == "sin" else 1.0)
    return A, D, F


def _full_scale(ships, idx, A, D, F, k_mat, k_load, w_load, we):
    """Dimensionless to full scale. k_mat, k_load, w_load: reference values, broadcast to [s,h,f]."""
    ref = np.stack([ships.mass[idx]] * 3 + [ships.Ixx[idx], ships.Iyy[idx], ships.Izz[idx]], -1)
    ref = ref[:, None, None, :]                                     # [s,1,1,i]
    rot = np.array([0, 0, 0, 1, 1, 1])
    power = rot[:, None] - rot[None, :]                             # +1: moment row, -1: force row
    scale = ref[..., :, None] * k_mat[..., None, None] ** power
    loads = ref * (w_load ** 2)[..., None] * k_load[..., None] ** rot
    return A * scale, D * scale * we[..., None, None], F * loads


def predict(ships, folder, results):
    """Predict added mass, damping and wave loads of all the ships, with and without speed."""
    n = len(ships)
    shape = (n, cm.NHEADS, cm.NFREQS)
    r = results
    r.w = np.zeros((n, cm.NFREQS))
    r.we = np.zeros(shape)
    r.valid = np.ones(shape, dtype=bool)
    r.A, r.D = np.zeros(shape + (6, 6)), np.zeros(shape + (6, 6))
    r.F = np.zeros(shape + (6,), dtype=complex)

    for group, idx in (("fn0", np.where(ships.Fn == 0)[0]), ("fn", np.where(ships.Fn > 0)[0])):
        if len(idx) == 0:
            continue
        models = load_models(folder, group)
        r.networks += [{"grupo": group, "fichero": net.name, "sha256": net.sha256}
                       for net, _ in models]
        L = ships.L[idx][:, None, None]
        w = (cm.FREQUENCIES1 if group == "fn0" else cm.FREQUENCIES2)[None, None, :]
        fn = ships.Fn[idx][:, None, None]
        cos = np.cos(np.radians(cm.ANGLES))[None, :, None]
        # encounter frequency of the ship of unit length: we = w (1 - w V cos(beta) / g)
        we = w * (1 - w * fn / np.sqrt(cm.GRAV) * cos)
        valid = np.broadcast_to(we >= cm.MIN_ENCOUNTER, we.shape)
        # a non valid frequency is marked, and its results are removed after the prediction
        we_net = np.where(valid, we, cm.INVALID_FREQ)

        def col(v):
            return v[idx][:, None, None]

        base = {"B/L": col(ships.B / ships.L), "T/L": col(ships.T / ships.L), "Cb": col(ships.Cb),
                "Cf": col(ships.Cf), "Cm": col(ships.Cm), "CC": col(ships.CC),
                "Xb/L": col(ships.Xb / ships.L), "Zb/T": col(ships.Zb / ships.T),
                "Fn": fn, "we": we_net, "w": w}
        A, D, F = _run(models, base)

        # full scale: the wavelength is scaled with the ship length
        w_fs, we_fs = w / np.sqrt(L), we / np.sqrt(L)
        k = w_fs ** 2 / cm.GRAV
        if group == "fn0":
            A, D, F = _full_scale(ships, idx, A, D, F, k, k, w_fs, we_fs)
        else:
            kref = 2 * np.pi / L
            A, D, F = _full_scale(ships, idx, A, D, F, kref, k, np.sqrt(kref * cm.GRAV), we_fs)

        for a in (A, D, F):
            a[~valid] = np.nan
        r.w[idx] = w_fs[:, 0, :]
        r.we[idx] = np.where(valid, we_fs, cm.INVALID_FREQ)
        r.valid[idx] = valid
        r.A[idx], r.D[idx], r.F[idx] = A, D, F
        for s, i in enumerate(idx):
            bad = int((~valid[s]).sum())
            if bad:
                r.warnings.append(["Ship {n}: {bad} of {total} points have an encounter frequency that is not "
                                   "valid (marked as {mark:g}).",
                                   dict(n=int(i) + 1, bad=bad, total=int(valid[s].size), mark=cm.INVALID_FREQ)])
    return r
