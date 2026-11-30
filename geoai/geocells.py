"""
Geoceldas semánticas (como PIGEON): en vez de una cuadrícula, el mundo se
divide siguiendo límites administrativos (país -> región) y densidad de datos.

Algoritmo:
1. Agrupa las muestras por (país, región) del dataset.
2. Fusiona celdas con pocas muestras con la celda más cercana del mismo país.
3. Divide celdas enormes con k-means sobre la esfera (así las zonas densas
   como ciudades quedan con celdas pequeñas y las zonas vacías con grandes).
4. El centro de cada celda es el medoide de sus muestras (un punto real con
   cobertura, nunca en medio del mar).
"""

import json
import math

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from .geo import haversine_np, spherical_mean, to_xyz


def build_geocells(df: pd.DataFrame, min_size: int = 50, max_size: int = 2000,
                   seed: int = 0):
    """
    df: columnas lat, lon, country (ISO2) y opcionalmente region.
    Devuelve (cells: list[dict], cell_ids: np.ndarray[int] por fila de df).
    """
    df = df.reset_index(drop=True).copy()
    if "region" not in df or df["region"].isna().all():
        df["region"] = ""
    df["region"] = df["region"].fillna("").astype(str)
    df["country"] = df["country"].fillna("??").astype(str)

    labels = np.empty(len(df), dtype=object)
    for country, g in df.groupby("country"):
        groups = {r: idx.to_numpy() for r, idx in g.groupby("region").groups.items()}
        groups = _merge_small(groups, df, min_size)
        for region, idx in groups.items():
            for sub, sub_idx in _split_big(idx, df, max_size, seed).items():
                labels[sub_idx] = f"{country}|{region}|{sub}"

    uniq = sorted(set(labels))
    lab2id = {l: i for i, l in enumerate(uniq)}
    cell_ids = np.array([lab2id[l] for l in labels], dtype=np.int64)

    cells = []
    lat_all, lon_all = df["lat"].to_numpy(), df["lon"].to_numpy()
    for lab, cid in lab2id.items():
        idx = np.where(cell_ids == cid)[0]
        lat, lon = _medoid(lat_all[idx], lon_all[idx])
        country, region, _ = lab.split("|")
        cells.append({"id": cid, "country": country, "region": region,
                      "lat": lat, "lon": lon, "count": int(len(idx))})
    return cells, cell_ids


def _merge_small(groups, df, min_size):
    groups = dict(groups)
    while len(groups) > 1:
        small = [r for r, idx in groups.items() if len(idx) < min_size]
        if not small:
            break
        r = min(small, key=lambda k: len(groups[k]))
        cen = {k: spherical_mean(df.loc[v, "lat"], df.loc[v, "lon"]) for k, v in groups.items()}
        others = [k for k in groups if k != r]
        best = min(others, key=lambda k: haversine_np(*cen[r], *cen[k]))
        groups[best] = np.concatenate([groups[best], groups.pop(r)])
    return groups


def _split_big(idx, df, max_size, seed):
    if len(idx) <= max_size:
        return {"0": idx}
    k = math.ceil(len(idx) / max_size)
    xyz = to_xyz(df.loc[idx, "lat"].to_numpy(), df.loc[idx, "lon"].to_numpy())
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096).fit(xyz)
    return {str(c): idx[km.labels_ == c] for c in range(k) if (km.labels_ == c).any()}


def _medoid(lats, lons, max_pts=500):
    if len(lats) > max_pts:
        sel = np.random.default_rng(0).choice(len(lats), max_pts, replace=False)
        lats, lons = lats[sel], lons[sel]
    d = haversine_np(lats[:, None], lons[:, None], lats[None, :], lons[None, :]).sum(1)
    i = int(d.argmin())
    return float(lats[i]), float(lons[i])


def save_cells(cells, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cells, f, ensure_ascii=False)


def load_cells(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
