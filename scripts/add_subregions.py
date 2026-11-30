"""
Agrega la subregión (admin 2: comuna, condado, distrito...) a los metadatos ya
calculados, leyéndola del train.csv/test.csv de OpenStreetView-5M que ya
descargaste. No recalcula embeddings: solo cruza por coordenadas.

Escribe artifacts_v2/meta_train.csv y artifacts_v2/meta_test.csv (no toca artifacts/).

Uso:
    python scripts/add_subregions.py
"""

import argparse
import glob
import os
import sys

import pandas as pd

SUBREGION_COLS = ["sub-region", "sub_region", "subregion", "admin2", "county", "district"]
CITY_COLS = ["city", "town"]


def find_col(cols, names):
    for n in names:
        if n in cols:
            return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m")
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--out", default="artifacts_v2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for split in ("train", "test"):
        meta_p = os.path.join(a.art, f"meta_{split}.csv")
        if not os.path.exists(meta_p):
            print(f"(no hay {meta_p}, se omite)")
            continue
        csv = [p for p in glob.glob(os.path.join(a.data, "**", "*.csv"), recursive=True)
               if os.path.basename(p).startswith(split)]
        if not csv:
            sys.exit(f"No encontré {split}*.csv en {a.data}")
        cols = pd.read_csv(csv[0], nrows=0).columns
        lat_c = find_col(cols, ["latitude", "lat"])
        lon_c = find_col(cols, ["longitude", "lon", "lng"])
        sub_c = find_col(cols, SUBREGION_COLS)
        city_c = find_col(cols, CITY_COLS)
        if sub_c is None and city_c is None:
            sys.exit(f"El CSV no tiene columna de subregión ni ciudad. Columnas: {list(cols)}")
        use = [c for c in (lat_c, lon_c, sub_c, city_c) if c]
        print(f"Leyendo {csv[0]} (columnas: {use}) ...")
        src = pd.read_csv(csv[0], usecols=use)

        meta = pd.read_csv(meta_p)
        src["subregion"] = src[sub_c] if sub_c else pd.NA
        if city_c:  # sin subregión: usar la ciudad
            empty = src["subregion"].isna() | (src["subregion"].astype(str).str.strip() == "")
            src.loc[empty, "subregion"] = src.loc[empty, city_c]
        src["_k1"], src["_k2"] = src[lat_c].round(6), src[lon_c].round(6)
        src = src.drop_duplicates(["_k1", "_k2"])[["_k1", "_k2", "subregion"]]
        meta["_k1"], meta["_k2"] = meta["lat"].round(6), meta["lon"].round(6)
        meta = meta.merge(src, on=["_k1", "_k2"], how="left").drop(columns=["_k1", "_k2"])
        meta["subregion"] = meta["subregion"].fillna("").astype(str)
        ok = (meta["subregion"] != "").mean()
        out_p = os.path.join(a.out, f"meta_{split}.csv")
        meta.to_csv(out_p, index=False)
        print(f"  {split}: {len(meta)} fotos, {ok:.1%} con subregión, "
              f"{meta['subregion'].nunique()} subregiones distintas -> {out_p}")


if __name__ == "__main__":
    main()
