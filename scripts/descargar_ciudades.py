"""
Descarga la lista de ciudades de GeoNames (gratis, licencia CC BY 4.0) y arma el
diccionario que usa el lector de carteles: si un cartel dice "LEZHË" o "Shkodër",
eso apunta a Albania aunque el modelo no conozca el idioma.

Uso (una sola vez, tarda 1-2 minutos):
    python scripts/descargar_ciudades.py              # ciudades de más de 5.000 habitantes
    python scripts/descargar_ciudades.py --min 15000  # solo ciudades más grandes (menos falsos positivos)
"""

import argparse
import gzip
import io
import json
import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoai.gazetteer import GAZ_PATH, build_index  # noqa: E402

URL = "https://download.geonames.org/export/dump/cities{n}.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=5000, choices=[500, 1000, 5000, 15000],
                    help="población mínima de las ciudades")
    a = ap.parse_args()

    url = URL.format(n=a.min)
    print(f"Descargando {url} ...")
    with urllib.request.urlopen(url, timeout=120) as r:
        raw = r.read()
    print(f"  {len(raw) / 1e6:.1f} MB descargados")

    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = next(n for n in z.namelist() if n.endswith(".txt"))
        text = z.read(name).decode("utf-8")

    rows = []
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) < 15:
            continue
        rows.append({
            "name": f[1], "ascii": f[2], "alt": f[3].split(",") if f[3] else [],
            "lat": float(f[4]), "lon": float(f[5]), "cc": f[8], "pop": int(f[14] or 0),
        })
    print(f"  {len(rows)} ciudades leídas")

    index = build_index(rows)
    os.makedirs(os.path.dirname(GAZ_PATH), exist_ok=True)
    with gzip.open(GAZ_PATH, "wt", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"Listo: {len(index)} nombres guardados en {GAZ_PATH}")
    print("Reinicia el servidor para que lo use.")


if __name__ == "__main__":
    main()
