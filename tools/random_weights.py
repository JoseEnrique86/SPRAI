"""Write a folder with networks of random weights, to test the program without the real ones.

The files have the format of Keras (.h5) and the number of inputs and outputs that SPRAI expects.
Results computed with them have no physical meaning.

    python tools/random_weights.py FOLDER
"""
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import predict as prd  # noqa: E402


def write_network(path, sizes, activations, rng, scale=1.0):
    """Dense network as saved by Keras 2 with model.save('name.h5')."""
    layers = []
    with h5py.File(path, "w") as f:
        weights = f.create_group("model_weights")
        names = []
        for i, (n_in, n_out, act) in enumerate(zip(sizes[:-1], sizes[1:], activations)):
            name = "dense" if i == 0 else f"dense_{i}"
            names.append(name)
            conf = {"name": name, "trainable": True, "dtype": "float32", "units": n_out,
                    "activation": act, "use_bias": True}
            if i == 0:
                conf["batch_input_shape"] = [None, n_in]
            layers.append({"class_name": "Dense", "config": conf})
            limit = scale * np.sqrt(6 / (n_in + n_out))     # Glorot uniform
            group = weights.create_group(name)
            group.attrs["weight_names"] = [f"{name}/kernel:0".encode(), f"{name}/bias:0".encode()]
            group[f"{name}/kernel:0"] = rng.uniform(-limit, limit, (n_in, n_out)).astype("f4")
            group[f"{name}/bias:0"] = rng.uniform(-0.1, 0.1, n_out).astype("f4")
        weights.attrs["layer_names"] = [n.encode() for n in names]
        config = {"class_name": "Sequential", "config": {"name": "sequential", "layers": layers}}
        f.attrs["model_config"] = json.dumps(config).encode()
        f.attrs["keras_version"] = b"2.2.4-tf"
        f.attrs["backend"] = b"tensorflow"


def main(folder, seed=1):
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(seed)
    for spec in prd.default_networks():
        path = os.path.join(folder, spec["fichero"])
        if os.path.exists(path):
            raise SystemExit(f"{path} ya existe. Usa una carpeta vacía para no pisar redes reales.")
        n = int(rng.choice([30, 40, 50]))
        hidden = [str(a) for a in rng.choice(["relu", "sigmoid"], 3)]
        # a positive output keeps the diagonal of added mass and damping positive
        last = "sigmoid" if spec["fichero"].startswith(("AM", "D")) else "linear"
        write_network(path, [len(spec["entradas"]), n, n, n, len(spec["salidas"])],
                      hidden + [last], rng)
    print(f"{len(prd.default_networks())} redes aleatorias en {folder}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
