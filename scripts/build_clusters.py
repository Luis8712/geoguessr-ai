"""
Calcula los "clusters de ubicación" de PIGEON (sección 3.5) para el refinamiento
jerárquico: OPTICS sobre las coordenadas de las fotos de cada geocelda.

Uso (unos minutos, solo CPU):
    python scripts/build_clusters.py                       # para el modelo actual (artifacts/)
    python scripts/build_clusters.py --art artifacts_v2    # para el modelo con geoceldas v2
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoai.refine import build_location_clusters  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--min-samples", type=int, default=3, help="OPTICS min_samples (PIGEON: 3)")
    ap.add_argument("--xi", type=float, default=0.15, help="OPTICS xi (PIGEON: 0.15)")
    a = ap.parse_args()

    z = np.load(os.path.join(a.art, "index.npz"))
    lat, lon, cell = z["lat"], z["lon"], z["cell"]
    print(f"{len(lat)} fotos en {len(np.unique(cell))} geoceldas. Agrupando con OPTICS...")
    t0 = time.time()
    cluster = build_location_clusters(lat, lon, cell, a.min_samples, a.xi)
    n = len(np.unique(cluster))
    sizes = np.bincount(cluster)
    print(f"{n} clusters de ubicación ({(sizes > 1).sum()} con 2+ fotos) en {time.time() - t0:.0f} s")
    np.savez_compressed(os.path.join(a.art, "clusters.npz"), cluster=cluster)
    print(f"Guardado {a.art}/clusters.npz. Reinicia el servidor para usar el refinamiento de PIGEON.")


if __name__ == "__main__":
    main()
