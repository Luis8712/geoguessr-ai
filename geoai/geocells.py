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
    out = {}
    for c in range(k):
        part = idx[km.labels_ == c]
        if not len(part):
            continue
        if len(part) > max_size and len(part) < len(idx):   # k-means reparte desigual: repetir
            for sub, v in _split_big(part, df, max_size, seed + 1).items():
                out[f"{c}.{sub}"] = v
        else:
            out[str(c)] = part
    return out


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


# ---------------------------------------------------------------------------
# Geoceldas semánticas v2, como PIGEON (Haas et al., CVPR 2024, sección 3.1 y algoritmo 1)
# ---------------------------------------------------------------------------
# 1. Se parte del nivel administrativo más fino disponible (admin 2: comuna/condado/distrito).
# 2. Las áreas con pocas fotos se fusionan con la más cercana DE LA MISMA REGIÓN (admin 1);
#    si una región entera queda chica, se fusiona con la región más cercana del mismo país.
#    Nunca se cruzan fronteras de país.
# 3. Las áreas con demasiadas fotos se dividen con OPTICS sobre las coordenadas (los
#    "lugares populares"); los puntos sin cluster van al cluster más cercano, que equivale
#    a una teselación de Voronoi. Si aun así quedan muy grandes, k-means como respaldo.

def _optics_split(idx, df, min_size, max_size, seed, xi=0.15):
    from sklearn.cluster import OPTICS
    lat, lon = df.loc[idx, "lat"].to_numpy(), df.loc[idx, "lon"].to_numpy()
    try:
        labels = OPTICS(min_samples=max(5, min_size // 5), xi=xi, min_cluster_size=min_size,
                        metric="haversine", algorithm="ball_tree").fit(np.radians(np.c_[lat, lon])).labels_
    except Exception:
        labels = np.full(len(idx), -1)
    keep = [l for l in np.unique(labels) if l >= 0 and (labels == l).sum() >= min_size]
    if len(keep) < 2:
        return _split_big(idx, df, max_size, seed)          # sin estructura clara: k-means
    xyz = to_xyz(lat, lon)
    cent = np.stack([xyz[labels == l].mean(0) for l in keep])
    assign = np.argmax(xyz @ cent.T, axis=1)                 # cluster más cercano = Voronoi
    parts = {}
    for j in range(len(keep)):
        sub = idx[assign == j]
        for k, v in _split_big(sub, df, max_size, seed).items():
            parts[f"o{j}{k}"] = v
    return parts


def build_geocells_v2(df: pd.DataFrame, min_size: int = 50, max_size: int = 1500, seed: int = 0):
    """df: lat, lon, country, region y subregion (admin 2). Mismo formato de salida que build_geocells."""
    df = df.reset_index(drop=True).copy()
    for col in ("region", "subregion"):
        if col not in df:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    df["country"] = df["country"].fillna("??").astype(str)

    labels = np.empty(len(df), dtype=object)
    for country, g in df.groupby("country"):
        # 1-2) dentro de cada región, fusionar subregiones chicas
        groups = {}
        for region, gr in g.groupby("region"):
            subs = {s: ix.to_numpy() for s, ix in gr.groupby("subregion").groups.items()}
            for s, ix in _merge_small(subs, df, min_size).items():
                groups[f"{region}|{s}"] = ix
        # regiones que quedaron chicas: fusionar con la más cercana del país
        groups = _merge_small(groups, df, min_size)
        # 3) dividir las grandes con OPTICS + Voronoi
        for key, idx in groups.items():
            parts = _optics_split(idx, df, min_size, max_size, seed) if len(idx) > max_size else {"0": idx}
            for sub, sub_idx in parts.items():
                labels[sub_idx] = f"{country}|{key}|{sub}"

    uniq = sorted(set(labels))
    lab2id = {l: i for i, l in enumerate(uniq)}
    cell_ids = np.array([lab2id[l] for l in labels], dtype=np.int64)
    cells = []
    lat_all, lon_all = df["lat"].to_numpy(), df["lon"].to_numpy()
    for lab, cid in lab2id.items():
        idx = np.where(cell_ids == cid)[0]
        lat, lon = _medoid(lat_all[idx], lon_all[idx])
        country, region, subregion = lab.split("|")[:3]
        cells.append({"id": cid, "country": country, "region": region, "subregion": subregion,
                      "lat": lat, "lon": lon, "count": int(len(idx))})
    return cells, cell_ids
