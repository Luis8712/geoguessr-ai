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
