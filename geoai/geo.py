"""Utilidades geográficas: distancia Haversine (numpy y torch) y puntaje GeoGuessr."""

import math

import numpy as np

EARTH_R_KM = 6371.0088


def haversine_np(lat1, lon1, lat2, lon2):
    """Distancia en km. Acepta escalares o arrays (con broadcasting)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_torch(lat1, lon1, lat2, lon2):
    import torch
    lat1, lon1, lat2, lon2 = (torch.deg2rad(t) for t in (lat1, lon1, lat2, lon2))
    a = (torch.sin((lat2 - lat1) / 2) ** 2
         + torch.cos(lat1) * torch.cos(lat2) * torch.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R_KM * torch.asin(torch.sqrt(a.clamp(0.0, 1.0)))


def to_xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def from_xyz(xyz):
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    lat = np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1)))
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    return lat, lon


def spherical_mean(lats, lons, weights=None):
    xyz = to_xyz(np.asarray(lats), np.asarray(lons))
    w = np.ones(len(xyz)) if weights is None else np.asarray(weights, float)
    lat, lon = from_xyz((xyz * w[:, None]).sum(0))
    return float(lat), float(lon)


def geoguessr_score(km: float, map_size_km: float = 14916.862) -> int:
    """Puntaje de GeoGuessr (mapa mundial): 5000 * exp(-10 * d / tamaño_mapa)."""
    return int(round(5000 * math.exp(-10 * km / map_size_km)))
