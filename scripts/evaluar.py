"""
Evalúa el modelo entrenado con las fotos de prueba (que nunca vio al entrenar)
y escribe los resultados en RESULTADOS.md, listos para el portafolio.

Uso:
    python scripts/evaluar.py                 # rápido: solo geoceldas
    python scripts/evaluar.py --refinar 3000  # además mide el afinado por vecinos en 3000 fotos
"""

import argparse
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoai.backbone import pick_device  # noqa: E402
from geoai.countries import BY_ISO  # noqa: E402
from geoai.geo import geoguessr_score, haversine_np  # noqa: E402
from geoai.geocells import load_cells  # noqa: E402
from geoai.head import GeoHead  # noqa: E402
from geoai.refine import RetrievalIndex  # noqa: E402

THRESH = [(1, "Calle (< 1 km)"), (25, "Ciudad (< 25 km)"), (200, "Región (< 200 km)"),
          (750, "País (< 750 km)"), (2500, "Continente (< 2500 km)")]


def metrics(d, ok_country):
    return {
        **{name: float((d < t).mean()) for t, name in THRESH},
        "País correcto": float(ok_country.mean()),
        "Distancia mediana (km)": float(np.median(d)),
        "Puntaje GeoGuessr promedio": float(np.mean([geoguessr_score(x) for x in d])),
    }


def fmt(k, v):
    if "km)" in k and "mediana" in k:
        return f"{v:,.0f} km".replace(",", ".")
    if "Puntaje" in k:
        return f"{v:,.0f} / 5.000".replace(",", ".")
    return f"{v:.1%}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--refinar", type=int, default=0, help="nº de fotos para medir el afinado por vecinos")
    ap.add_argument("--out", default="RESULTADOS.md")
    a = ap.parse_args()
    dev = pick_device()

    cells = load_cells(os.path.join(a.art, "cells.json"))
    ck = torch.load(os.path.join(a.art, "head.pt"), map_location="cpu")
    head = GeoHead(ck["in_dim"], len(cells), ck.get("hidden", 1024))
    head.load_state_dict(ck["state_dict"])
    head.to(dev).eval()

    emb = np.load(os.path.join(a.art, "emb_test.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(a.art, "meta_test.csv"))
    n_train = len(pd.read_csv(os.path.join(a.art, "meta_train.csv"), usecols=["lat"]))
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    true_c = meta["country"].astype(str).to_numpy()

    clat = np.array([c["lat"] for c in cells])
    clon = np.array([c["lon"] for c in cells])
    ccountry = np.array([c["country"] for c in cells])

    probs_top = []
    with torch.no_grad():
        for s in range(0, len(emb), 4096):
            p = head(torch.from_numpy(emb[s:s + 4096]).to(dev)).softmax(-1).cpu().numpy()
            top = np.argsort(-p, axis=1)[:, :5]
            probs_top += [(t, row[t]) for row, t in zip(p, top)]
    best = np.array([t[0] for t, _ in probs_top])
    plat, plon, pc = clat[best], clon[best], ccountry[best]
    d = haversine_np(plat, plon, lat, lon)
    m = metrics(d, pc == true_c)
    print(f"Fotos de prueba: {len(d)}")
    for k, v in m.items():
        print(f"  {k:30s} {fmt(k, v)}")

    m_ref = None
    if a.refinar:
        index = RetrievalIndex.load(os.path.join(a.art, "index.npz"))
        n = min(a.refinar, len(d))
        sel = np.random.default_rng(0).choice(len(d), n, replace=False)
        rl, rn = [], []
        for i in sel:
            t, pr = probs_top[i]
            r = index.refine(emb[i] / np.linalg.norm(emb[i]), [(int(c), float(q)) for c, q in zip(t, pr)])
            rl.append(r["lat"] if r else plat[i])
            rn.append(r["lon"] if r else plon[i])
        d_ref = haversine_np(np.array(rl), np.array(rn), lat[sel], lon[sel])
        m_ref = metrics(d_ref, pc[sel] == true_c[sel])
        m_base = metrics(d[sel], pc[sel] == true_c[sel])
        print(f"\nCon afinado por vecinos ({n} fotos):")
        for k, v in m_ref.items():
            print(f"  {k:30s} {fmt(k, v)}")

    # acierto de país por país (con suficientes fotos)
    df = pd.DataFrame({"c": true_c, "ok": pc == true_c, "d": d})
    per = df.groupby("c").agg(n=("ok", "size"), acierto=("ok", "mean"), mediana=("d", "median"))
    per = per[per["n"] >= 100].sort_values("acierto", ascending=False)
    name = lambda iso: BY_ISO[iso].nombre if iso in BY_ISO else iso  # noqa: E731

    lines = [
        "# Resultados de GeoAI",
        "",
        f"Evaluado el {date.today():%d-%m-%Y} con **{len(d):,} fotos de prueba** de OpenStreetView-5M "
        f"que el modelo nunca vio al entrenar (entrenado con {n_train:,} fotos y {len(cells)} geoceldas).".replace(",", "."),
        "",
        "## Precisión general (geoceldas)",
        "",
        "| Métrica | Resultado |",
        "|---|---|",
        *[f"| {k} | {fmt(k, v)} |" for k, v in m.items()],
    ]
    if m_ref:
        lines += [
            "",
            f"## Efecto del afinado por vecinos ({len(sel):,} fotos)".replace(",", "."),
            "",
            "| Métrica | Solo geoceldas | Con afinado |",
            "|---|---|---|",
            *[f"| {k} | {fmt(k, m_base[k])} | {fmt(k, m_ref[k])} |" for k in m_ref],
        ]
    lines += [
        "",
        "## Países con mejor y peor acierto (mínimo 100 fotos de prueba)",
        "",
        "| Mejores | Acierto | | Peores | Acierto |",
        "|---|---|---|---|---|",
    ]
    top, bot = per.head(10), per.tail(10).iloc[::-1]
    for (c1, r1), (c2, r2) in zip(top.iterrows(), bot.iterrows()):
        lines.append(f"| {name(c1)} | {r1.acierto:.0%} | | {name(c2)} | {r2.acierto:.0%} |")
    lines += [
        "",
        "> Nota: estas fotos vienen de OpenStreetView-5M (cámaras distintas a Google Street View), "
        "así que el rendimiento dentro de GeoGuessr puede variar. Las cifras no incluyen el lector "
        "de carteles (OCR) ni el razonador, que solo actúan cuando hay texto o pistas visibles.",
        "",
    ]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nGuardado en {a.out}")


if __name__ == "__main__":
    main()
