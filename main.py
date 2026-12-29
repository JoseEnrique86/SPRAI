"""SPRAI: seakeeping prediction based on artificial neural networks.

Without arguments the graphic interface is opened. To compute without interface:
    python main.py --weights FOLDER --input input.csv --output FOLDER
"""
import argparse
import sys

import common as cm
import predict as prd
import save as sv
import seakeeping as sk
from lang import message, set_language, tr


def run(ships, weights):
    """Whole computation of a set of ships with the networks of a folder."""
    r = cm.Results(ships)
    limits = prd.read_config(weights)[1]
    r.warnings += ships.warnings(limits)
    prd.predict(ships, weights, r)
    return sk.compute(r)


def main(argv=None):
    # the Spanish names are those of the previous versions
    parser = argparse.ArgumentParser(prog="SPRAI", description="Seakeeping prediction with neural networks")
    parser.add_argument("--weights", "--pesos", help="folder with the .h5 files of the networks")
    parser.add_argument("--input", "--entrada", default="input.csv", help="ship file (input.csv)")
    parser.add_argument("--output", "--salida", default=".", help="folder where the results are saved")
    parser.add_argument("--formats", "--formatos", default="csv", help="csv, wamit, hydrostar, separated by commas")
    parser.add_argument("--language", "--idioma", default="en", choices=["en", "es"])
    args = parser.parse_args(argv)
    if args.weights is None:
        import gui
        return gui.main()
    set_language(args.language)
    try:
        r = run(cm.read_inputs(args.input), args.weights)
        folder = sv.save_all(r, args.output, formats=args.formats.lower().split(","))
    except (cm.SpraiError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    for text in r.warnings:
        print(tr("Warning:"), message(text))
    print(tr("Results saved in"), folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
