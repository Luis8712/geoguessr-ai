"""
Calcula los embeddings StreetCLIP de todas las imágenes descargadas
(la red base queda congelada: solo se entrena la cabeza, mucho más barato).

Funciona con OSV-5M o con tu propio dataset:
    --csv propio.csv  con columnas: image (ruta), lat, lon, country, region (opcional)

Uso:
    python scripts/embed_dataset.py --data data/osv5m --split train
    python scripts/embed_dataset.py --data data/osv5m --split test
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoai.backbone import StreetCLIP  # noqa: E402
from geoai.countries import get_countries, lookup  # noqa: E402

LAT = ["latitude", "lat"]
LON = ["longitude", "lon", "lng"]


def col(df, names):
    for n in names:
        if n in df.columns:
            return n
    raise KeyError(f"Falta columna {names}; columnas: {list(df.columns)}")


def load_osv(data, split):
    csv = [p for p in glob.glob(os.path.join(data, "**", "*.csv"), recursive=True)
           if os.path.basename(p).startswith(split)]
    if not csv:
        sys.exit(f"No encontré {split}*.csv en {data}")
    df = pd.read_csv(csv[0], low_memory=False)
    paths = {os.path.splitext(os.path.basename(p))[0]: p for p in
             glob.glob(os.path.join(data, "images", split, "**", "*.jpg"), recursive=True)}
    df["image"] = df["id"].astype(str).map(paths)
    df = df.dropna(subset=["image"])
    print(f"{len(df)} imágenes con metadatos en {split}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/osv5m")
    ap.add_argument("--split", default="train")
    ap.add_argument("--csv", help="dataset propio (image, lat, lon, country, region)")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--all-countries", action="store_true",
                    help="no filtrar a países de GeoGuessr")
    a = ap.parse_args()

    df = pd.read_csv(a.csv) if a.csv else load_osv(a.data, a.split)
    df = df.rename(columns={col(df, LAT): "lat", col(df, LON): "lon"})
    df["country"] = df["country"].astype(str).map(lambda v: (lookup(v).iso2 if lookup(v) else v.upper()))
    if "region" not in df.columns:
        df["region"] = ""
    if not a.all_countries:
        valid = {c.iso2 for c in get_countries(True)}
        before = len(df)
        df = df[df["country"].isin(valid)]
        print(f"Filtrado a países de GeoGuessr: {len(df)}/{before}")
    if a.limit:
        df = df.sample(n=min(a.limit, len(df)), random_state=0)
    df = df.reset_index(drop=True)

    clip = StreetCLIP()
    embs, keep = [], []
    for s in tqdm(range(0, len(df), a.batch), desc="embeddings"):
        chunk = df.iloc[s:s + a.batch]
        imgs, ok = [], []
        for i, p in zip(chunk.index, chunk["image"]):
            try:
                imgs.append(Image.open(p).convert("RGB"))
                ok.append(i)
            except Exception:
                pass
        if imgs:
            embs.append(clip.embed_np(imgs).astype(np.float16))
            keep += ok

    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, f"emb_{a.split}.npy"), np.concatenate(embs))
    df.loc[keep, ["lat", "lon", "country", "region"]].to_csv(
        os.path.join(a.out, f"meta_{a.split}.csv"), index=False)
    print(f"Guardado {len(keep)} embeddings en {a.out}/emb_{a.split}.npy")


if __name__ == "__main__":
    main()
