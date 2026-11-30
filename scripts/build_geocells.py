"""
Construye las geoceldas semánticas a partir de meta_train.csv.

Uso:
    python scripts/build_geocells.py --min-size 50 --max-size 1500
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoai.geocells import build_geocells, build_geocells_v2, save_cells  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--min-size", type=int, default=50)
    ap.add_argument("--max-size", type=int, default=1500)
    ap.add_argument("--v2", action="store_true",
                    help="geoceldas semánticas de PIGEON (admin 2 + OPTICS/Voronoi); requiere add_subregions.py")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.art, "meta_train.csv"))
    if a.v2:
        if "subregion" not in df.columns:
            sys.exit("Falta la columna 'subregion'. Ejecuta antes: python scripts/add_subregions.py")
        cells, ids = build_geocells_v2(df, a.min_size, a.max_size)
    else:
        cells, ids = build_geocells(df, a.min_size, a.max_size)
    save_cells(cells, os.path.join(a.art, "cells.json"))
    np.save(os.path.join(a.art, "cell_ids_train.npy"), ids)

    per_country = Counter(c["country"] for c in cells)
    print(f"{len(cells)} geoceldas en {len(per_country)} países")
    print("Más celdas:", ", ".join(f"{k}:{v}" for k, v in per_country.most_common(10)))


if __name__ == "__main__":
    main()
