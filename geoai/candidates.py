"""Elección de la adivinanza a partir de las geoceldas (sin dependencias pesadas)."""

import numpy as np

from .countries import BY_ISO


def region_label(c: dict):
    """'Novara, Piedmont' con geoceldas v2 (subregión + región); solo la región con las v1."""
    reg, sub = (c.get("region") or "").strip(), (c.get("subregion") or "").strip()
    if sub and sub != reg:
        return f"{sub}, {reg}" if reg else sub
    return reg or None


def pick_candidates(cells, cell_p, country_p, refine_fn=None, n=5):
    """
    1) Elige primero el PAÍS más probable (suma de todas sus zonas + zero-shot).
    2) Dentro de ese país, la zona más probable, afinada por vecinos solo con zonas de ese país.
    3) Agrega como alternativas las otras zonas más probables (para el razonador).

    Antes se elegía la zona individual más probable: un país con muchas zonas
    (EE. UU. al 60%) perdía contra una sola zona de otro país (Ontario, Canadá).
    """
    candidates = []
    cell_p = np.asarray(cell_p)
    top_iso = max(country_p, key=country_p.get)
    order = np.argsort(-cell_p)
    in_country = [int(i) for i in order if cells[i]["country"] == top_iso][:5]
    if in_country:
        refined = refine_fn([(i, float(cell_p[i])) for i in in_country]) if refine_fn else None
        c = cells[in_country[0]]
        cand = {"country": c["country"], "region": region_label(c),
                "lat": c["lat"], "lon": c["lon"], "prob": float(cell_p[in_country[0]]),
                "source": "geocelda"}
        if refined:
            cand.update(lat=refined["lat"], lon=refined["lon"], source="geocelda+vecinos")
            if refined.get("cell") is not None:  # la región de la zona donde cayó el punto final
                rc = cells[int(refined["cell"])]
                cand.update(region=region_label(rc), prob=float(cell_p[int(refined["cell"])]))
        candidates.append(cand)
    elif top_iso in BY_ISO:  # p. ej. el texto apunta a un país sin zonas entrenadas
        c = BY_ISO[top_iso]
        candidates.append({"country": top_iso, "region": None, "lat": c.lat, "lon": c.lon,
                           "prob": float(country_p[top_iso]), "source": "texto"})
    used = set(in_country[:1])
    for i in order:
        if len(candidates) >= n:
            break
        i = int(i)
        if i in used:
            continue
        c = cells[i]
        candidates.append({"country": c["country"], "region": region_label(c),
                           "lat": c["lat"], "lon": c["lon"], "prob": float(cell_p[i]),
                           "source": "geocelda"})
    return candidates
