"""
Cabeza de geoceldas + pérdida Haversine con suavizado de etiquetas (PIGEON).

En vez de una etiqueta "dura" (solo la celda correcta = 1), cada celda recibe
una probabilidad objetivo que decae con su distancia a la ubicación real:

    q_i  ∝  exp( -(d(real, celda_i) - d(real, celda_correcta)) / tau )

Así, equivocarse por la celda vecina (España -> Portugal) cuesta poco y
equivocarse por otro continente cuesta mucho.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geo import haversine_torch


class GeoHead(nn.Module):
    def __init__(self, in_dim: int, n_cells: int, hidden: int = 1024, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_cells),
        )

    def forward(self, x):
        return self.net(x)


class HaversineSmoothingLoss(nn.Module):
    def __init__(self, cell_lat, cell_lon, tau_km: float = 75.0):
        super().__init__()
        self.register_buffer("clat", torch.as_tensor(cell_lat, dtype=torch.float32))
        self.register_buffer("clon", torch.as_tensor(cell_lon, dtype=torch.float32))
        self.tau = tau_km

    def targets(self, lat, lon, cell_true):
        d = haversine_torch(lat[:, None], lon[:, None], self.clat[None, :], self.clon[None, :])
        d_true = d.gather(1, cell_true[:, None])
        return F.softmax(-(d - d_true) / self.tau, dim=1)

    def forward(self, logits, lat, lon, cell_true):
        q = self.targets(lat, lon, cell_true)
        return -(q * F.log_softmax(logits, dim=1)).sum(1).mean()
