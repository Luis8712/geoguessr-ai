"""
Refinamiento dentro de las celdas más probables (la etapa de "zoom" de PIGEON):
busca las imágenes de entrenamiento más parecidas (k vecinos por similitud
coseno) dentro de las top celdas y elige el punto con más vecinos parecidos
alrededor, ponderado por la probabilidad de su celda.
"""

import numpy as np

from .geo import haversine_np


class RetrievalIndex:
    def __init__(self, emb: np.ndarray, lat: np.ndarray, lon: np.ndarray, cell: np.ndarray):
        self.emb = emb.astype(np.float32)
        self.lat, self.lon, self.cell = lat, lon, cell
        self.by_cell: dict[int, np.ndarray] = {}
        order = np.argsort(cell, kind="stable")
        bounds = np.flatnonzero(np.diff(cell[order])) + 1
        for chunk in np.split(order, bounds):
            if len(chunk):
                self.by_cell[int(cell[chunk[0]])] = chunk

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["emb"], z["lat"], z["lon"], z["cell"])

    def save(self, path):
        np.savez_compressed(path, emb=self.emb.astype(np.float16), lat=self.lat,
                            lon=self.lon, cell=self.cell)

    def refine(self, query: np.ndarray, top_cells: list[tuple[int, float]],
               k: int = 32, radius_km: float = 25.0):
        """query: embedding normalizado [d]. top_cells: [(cell_id, prob), ...]."""
        cand, prior = [], []
        for cid, p in top_cells:
            idx = self.by_cell.get(int(cid))
            if idx is not None:
                cand.append(idx)
                prior.append(np.full(len(idx), p, dtype=np.float32))
        if not cand:
            return None
        cand, prior = np.concatenate(cand), np.concatenate(prior)
        sims = self.emb[cand] @ query
        top = np.argsort(-sims)[:k]
        idx, s, pr = cand[top], sims[top], prior[top]
        w = np.exp((s - s.max()) * 20) * pr            # similitud * prior de celda
        lat, lon = self.lat[idx], self.lon[idx]
        d = haversine_np(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        density = (np.exp(-(d / radius_km) ** 2) * w[None, :]).sum(1)
        best = int(density.argmax())
        return {"lat": float(lat[best]), "lon": float(lon[best]),
                "neighbors": int(len(idx)), "best_sim": float(s.max())}


# ---------------------------------------------------------------------------
# Refinamiento jerárquico de PIGEON (Haas et al., CVPR 2024, sección 3.5 y tabla 6)
# ---------------------------------------------------------------------------
# Dentro de cada geocelda, las fotos de entrenamiento se agrupan en "clusters de
# ubicación" con OPTICS sobre sus coordenadas. Cada cluster se representa con el
# promedio de los embeddings de sus fotos. En inferencia:
#   1. para cada una de las top-K geoceldas, se elige el cluster cuyo embedding medio
#      está más cerca (distancia euclidiana) del embedding de la consulta,
#   2. softmax con temperatura sobre esas K distancias -> probabilidad de refinamiento,
#   3. se multiplica por la probabilidad de la geocelda y se elige el mejor cluster,
#   4. dentro de ese cluster, la foto más cercana da las coordenadas finales.
# Parámetros de PIGEON: K = 5, temperatura 1.6, tope de 1.000 km, OPTICS min_samples = 3, xi = 0.15.
# La temperatura depende de la escala de los embeddings: calíbrala con scripts/evaluar.py.

PIGEON_TEMP = 1.6
PIGEON_MAX_KM = 1000.0


def build_location_clusters(lat, lon, cell, min_samples: int = 3, xi: float = 0.15, max_points: int = 4000):
    """Devuelve un id de cluster global por foto (OPTICS por geocelda; el ruido queda como cluster propio)."""
    from sklearn.cluster import OPTICS
    lat, lon, cell = np.asarray(lat), np.asarray(lon), np.asarray(cell)
    cluster = np.full(len(lat), -1, dtype=np.int64)
    next_id = 0
    for cid in np.unique(cell):
        idx = np.flatnonzero(cell == cid)
        labels = np.full(len(idx), -1)
        if len(idx) >= max(min_samples, 2) and len(idx) <= max_points:
            X = np.radians(np.c_[lat[idx], lon[idx]])
            try:
                labels = OPTICS(min_samples=min(min_samples, len(idx)), xi=xi,
                                metric="haversine", algorithm="ball_tree").fit(X).labels_
            except Exception:
                labels = np.full(len(idx), -1)
        for lab in np.unique(labels[labels >= 0]):
            cluster[idx[labels == lab]] = next_id
            next_id += 1
        for j in idx[labels < 0]:          # puntos sin cluster: cada uno es su propio "cluster"
            cluster[j] = next_id
            next_id += 1
    return cluster


class ClusterRefiner:
    def __init__(self, emb, lat, lon, cell, cluster, cell_lat=None, cell_lon=None):
        self.emb = np.asarray(emb, dtype=np.float32)
        self.lat, self.lon = np.asarray(lat), np.asarray(lon)
        self.cell, self.cluster = np.asarray(cell), np.asarray(cluster)
        n_cl = int(self.cluster.max()) + 1
        d = self.emb.shape[1]
        order = np.argsort(self.cluster, kind="stable")
        sorted_cl = self.cluster[order]
        starts = np.flatnonzero(np.r_[True, np.diff(sorted_cl) != 0])
        sums = np.zeros((n_cl, d), dtype=np.float32)
        for b in range(0, len(starts), 20000):          # por bloques para no duplicar toda la memoria
            st = starts[b:b + 20001]
            lo, hi = st[0], (st[-1] if b + 20000 < len(starts) else len(order))
            part = np.add.reduceat(self.emb[order[lo:hi]], st[:-1] - lo if b + 20000 < len(starts) else st - lo)
            ids = sorted_cl[st[:len(part)]]
            sums[ids] = part
        counts = np.bincount(self.cluster, minlength=n_cl).astype(np.float32)
        self.cl_mean = sums / np.maximum(counts, 1)[:, None]
        self.cl_cell = np.zeros(n_cl, dtype=np.int64)
        self.cl_cell[self.cluster] = self.cell
        self.cl_by_cell: dict[int, np.ndarray] = {}
        order = np.argsort(self.cl_cell, kind="stable")
        for chunk in np.split(order, np.flatnonzero(np.diff(self.cl_cell[order])) + 1):
            if len(chunk):
                self.cl_by_cell[int(self.cl_cell[chunk[0]])] = chunk
        self.members: dict[int, np.ndarray] = {}
        order = np.argsort(self.cluster, kind="stable")
        for chunk in np.split(order, np.flatnonzero(np.diff(self.cluster[order])) + 1):
            if len(chunk):
                self.members[int(self.cluster[chunk[0]])] = chunk
        self.cell_lat, self.cell_lon = cell_lat, cell_lon

    @classmethod
    def load(cls, index_path, clusters_path, cells=None):
        z = np.load(index_path)
        c = np.load(clusters_path)
        cl, cn = (None, None)
        if cells is not None:
            cl = np.array([x["lat"] for x in cells])
            cn = np.array([x["lon"] for x in cells])
        return cls(z["emb"], z["lat"], z["lon"], z["cell"], c["cluster"], cl, cn)

    def refine(self, query: np.ndarray, top_cells: list[tuple[int, float]],
               temp: float = PIGEON_TEMP, max_km: float = PIGEON_MAX_KM):
        """query: embedding normalizado. top_cells: [(celda, prob), ...] (la primera es la más probable)."""
        q = np.asarray(query, dtype=np.float32)
        cands = []
        for cid, p in top_cells:
            cls_idx = self.cl_by_cell.get(int(cid))
            if cls_idx is None:
                continue
            dist = np.linalg.norm(self.cl_mean[cls_idx] - q, axis=1)
            k = int(np.argmin(dist))
            cands.append((int(cls_idx[k]), float(dist[k]), float(p), int(cid)))
        if not cands:
            return None
        d = np.array([c[1] for c in cands])
        ref = np.exp(-(d - d.min()) / max(temp, 1e-6))
        ref /= ref.sum()
        score = ref * np.array([c[2] for c in cands])
        for j in np.argsort(-score):                 # el mejor cluster que respete el tope de distancia
            cl, _, _, cid = cands[j]
            members = self.members[cl]
            m = members[int(np.argmin(np.linalg.norm(self.emb[members] - q, axis=1)))]
            lat, lon = float(self.lat[m]), float(self.lon[m])
            if max_km and self.cell_lat is not None:
                top = int(top_cells[0][0])
                if haversine_np(lat, lon, self.cell_lat[top], self.cell_lon[top]) > max_km:
                    continue
            return {"lat": lat, "lon": lon, "cell": cid, "cluster": cl,
                    "neighbors": int(len(members)), "method": "pigeon"}
        return None
