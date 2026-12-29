"""SPRAI: seakeeping prediction based on artificial neural networks.

Without arguments the graphic interface is opened. To compute without interface:
    python main.py --pesos FOLDER --entrada input.csv --salida FOLDER
"""
import argparse
import sys

import common as cm
import predict as prd
import save as sv
import seakeeping as sk


def run(ships, weights):
    """Whole computation of a set of ships with the networks of a folder."""
    r = cm.Results(ships)
    limits = prd.read_config(weights)[1]
    r.warnings += ships.warnings(limits)
    prd.predict(ships, weights, r)
    return sk.compute(r)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="SPRAI", description="Comportamiento en la mar con redes neuronales")
    parser.add_argument("--pesos", help="carpeta con los ficheros .h5 de las redes")
    parser.add_argument("--entrada", default="input.csv", help="fichero de buques (input.csv)")
    parser.add_argument("--salida", default=".", help="carpeta donde se guardan los resultados")
    parser.add_argument("--formatos", default="csv", help="csv, wamit, hydrostar, separados por comas")
    args = parser.parse_args(argv)
    if args.pesos is None:
        import gui
        return gui.main()
    try:
        r = run(cm.read_inputs(args.entrada), args.pesos)
        folder = sv.save_all(r, args.salida, formats=args.formatos.lower().split(","))
    except (cm.SpraiError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    for text in r.warnings:
        print("Aviso:", text)
    print("Resultados guardados en", folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
