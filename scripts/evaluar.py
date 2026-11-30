"""
Evalúa el modelo entrenado con las fotos de prueba (que nunca vio al entrenar)
y escribe los resultados en RESULTADOS.md, listos para el portafolio.

Compara los métodos de ubicación final, con la misma lógica que el servidor
(primero el país, luego la zona dentro de él):
  - geoceldas:  centro de la geocelda elegida
  - vecinos:    afinado por las fotos más parecidas (método original)
  - pigeon:     refinamiento jerárquico por clusters de PIGEON (requiere build_clusters.py)

Con --calibrar, ajusta la temperatura del refinamiento de PIGEON en la mitad de las
fotos de prueba y reporta el resultado en la OTRA mitad (sin hacer trampa), y guarda
la mejor en <art>/refine_config.json para que el servidor la use.

Uso:
    python scripts/evaluar.py --refinar 3000 --calibrar
    python scripts/evaluar.py --art artifacts_v2 --emb-dir artifacts --refinar 3000 --calibrar
"""

import argparse
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoai.backbone import pick_device  # noqa: E402
from geoai.candidates import pick_candidates  # noqa: E402
from geoai.countries import BY_ISO  # noqa: E402
from geoai.geo import geoguessr_score, haversine_np  # noqa: E402
from geoai.geocells import load_cells  # noqa: E402
from geoai.head import GeoHead  # noqa: E402

THRESH = [(1, "Calle (< 1 km)"), (25, "Ciudad (< 25 km)"), (200, "Región (< 200 km)"),
          (750, "País (< 750 km)"), (2500, "Continente (< 2500 km)")]
TEMPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]


def metrics(d, ok_country):
    return {
        **{name: float((d < t).mean()) for t, name in THRESH},
        "País correcto": float(np.mean(ok_country)),
        "Distancia mediana (km)": float(np.median(d)),
        "Puntaje GeoGuessr promedio": float(np.mean([geoguessr_score(x) for x in d])),
    }


def fmt(k, v):
    if "mediana" in k:
        return f"{v:,.0f} km".replace(",", ".")
    if "Puntaje" in k:
        return f"{v:,.0f} / 5.000".replace(",", ".")
    return f"{v:.1%}".replace(".", ",")


def predict(cells, probs, emb, refine):
    """refine(query, tops) -> dict o None. Devuelve lat, lon y país predichos."""
    isos = sorted({c["country"] for c in cells})
    onehot = np.zeros((len(cells), len(isos)), dtype=np.float32)
    for i, c in enumerate(cells):
        onehot[i, isos.index(c["country"])] = 1.0
    by_country = np.asarray(probs) @ onehot            # probabilidad de cada país = suma de sus zonas
    lat, lon, pc = [], [], []
    for p, cp, e in zip(probs, by_country, emb):
        country_p = dict(zip(isos, cp.tolist()))
        fn = (lambda tops, e=e: refine(e, tops)) if refine else None
        best = pick_candidates(cells, p, country_p, fn, n=1)[0]
        lat.append(best["lat"])
        lon.append(best["lon"])
        pc.append(best["country"])
    return np.array(lat), np.array(lon), np.array(pc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--emb-dir", default=None, help="carpeta con emb_test.npy (por defecto, --art)")
    ap.add_argument("--refinar", type=int, default=0, help="nº de fotos para comparar los métodos de afinado")
    ap.add_argument("--calibrar", action="store_true", help="calibrar la temperatura de PIGEON")
    ap.add_argument("--out", default="RESULTADOS.md")
    a = ap.parse_args()
    dev = pick_device()
    emb_dir = a.emb_dir or a.art

    cells = load_cells(os.path.join(a.art, "cells.json"))
    ck = torch.load(os.path.join(a.art, "head.pt"), map_location="cpu")
    head = GeoHead(ck["in_dim"], len(cells), ck.get("hidden", 1024))
    head.load_state_dict(ck["state_dict"])
    head.to(dev).eval()

    emb = np.load(os.path.join(emb_dir, "emb_test.npy")).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    meta_p = os.path.join(a.art, "meta_test.csv")
    meta = pd.read_csv(meta_p if os.path.exists(meta_p) else os.path.join(emb_dir, "meta_test.csv"))
    n_train = len(pd.read_csv(os.path.join(a.art, "meta_train.csv"), usecols=["lat"]))
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    true_c = meta["country"].astype(str).to_numpy()

    with torch.no_grad():
        probs = np.concatenate([head(torch.from_numpy(emb[s:s + 4096]).to(dev)).softmax(-1).cpu().numpy()
                                for s in range(0, len(emb), 4096)])

    # 1) todas las fotos: solo geoceldas (con la elección país -> zona del servidor)
    plat, plon, pc = predict(cells, probs, emb, None)
    d = haversine_np(plat, plon, lat, lon)
    m = metrics(d, pc == true_c)
    print(f"Fotos de prueba: {len(d)}  |  geoceldas: {len(cells)}")
    for k, v in m.items():
        print(f"  {k:30s} {fmt(k, v)}")

    # 2) comparación de métodos de afinado en una muestra
    comp, best_temp = {}, None
    if a.refinar:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(d), min(a.refinar, len(d)), replace=False)
        calib, report = (sel[: len(sel) // 2], sel[len(sel) // 2:]) if a.calibrar else (None, sel)

        def run(idx, refine):
            la, lo, c = predict(cells, probs[idx], emb[idx], refine)
            return metrics(haversine_np(la, lo, lat[idx], lon[idx]), c == true_c[idx])

        comp["Solo geoceldas"] = run(report, None)
        idx_p = os.path.join(a.art, "index.npz")
        if os.path.exists(idx_p):
            from geoai.refine import RetrievalIndex
            ri = RetrievalIndex.load(idx_p)
            comp["Vecinos (original)"] = run(report, lambda e, tops: ri.refine(e, tops))
            del ri
        clu_p = os.path.join(a.art, "clusters.npz")
        if os.path.exists(clu_p):
            from geoai.refine import ClusterRefiner
            cr = ClusterRefiner.load(idx_p, clu_p, cells)
            temp = 1.6
            if a.calibrar:
                scores = {}
                for t in TEMPS:
                    r = run(calib, lambda e, tops, t=t: cr.refine(e, tops, t))
                    scores[t] = r["Puntaje GeoGuessr promedio"]
                    print(f"  calibración T={t:<5} puntaje {r['Puntaje GeoGuessr promedio']:.0f}"
                          f"  mediana {r['Distancia mediana (km)']:.0f} km")
                temp = best_temp = max(scores, key=scores.get)
                with open(os.path.join(a.art, "refine_config.json"), "w", encoding="utf-8") as f:
                    json.dump({"temp": temp, "max_km": 1000.0}, f)
                print(f"  -> mejor temperatura: {temp} (guardada en {a.art}/refine_config.json)")
            comp[f"PIGEON (clusters, T={temp})"] = run(report, lambda e, tops: cr.refine(e, tops, temp))
        print(f"\nComparación de métodos ({len(report)} fotos):")
        for name, r in comp.items():
            print(f"  {name:32s} país {fmt('x', r['País correcto'])}  <25km {fmt('x', r['Ciudad (< 25 km)'])}"
                  f"  mediana {fmt('mediana', r['Distancia mediana (km)'])}"
                  f"  puntaje {r['Puntaje GeoGuessr promedio']:.0f}")

    # 3) por país
    df = pd.DataFrame({"c": true_c, "ok": pc == true_c, "d": d})
    per = df.groupby("c").agg(n=("ok", "size"), acierto=("ok", "mean"), mediana=("d", "median"))
    per = per[per["n"] >= 100].sort_values("acierto", ascending=False)
    name = lambda iso: BY_ISO[iso].nombre if iso in BY_ISO else iso  # noqa: E731

    lines = [
        "# Resultados de GeoAI",
        "",
        f"Evaluado el {date.today():%d-%m-%Y} con **{len(d):,} fotos de prueba** de OpenStreetView-5M "
        f"que el modelo nunca vio al entrenar (entrenado con {n_train:,} fotos y {len(cells)} geoceldas)."
        .replace(",", "."),
        "",
        "## Precisión general (centro de la geocelda)",
        "",
        "| Métrica | Resultado |",
        "|---|---|",
        *[f"| {k} | {fmt(k, v)} |" for k, v in m.items()],
    ]
    if comp:
        names = list(comp)
        lines += [
            "",
            f"## Comparación de métodos de afinado ({len(report):,} fotos)".replace(",", "."),
            "",
            "Refinamiento de PIGEON: Haas et al., *PIGEON: Predicting Image Geolocations*, CVPR 2024, sección 3.5."
            + (f" Temperatura calibrada en otras {len(calib):,} fotos de prueba.".replace(",", ".")
               if best_temp is not None else ""),
            "",
            "| Métrica | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names),
            *[f"| {k} | " + " | ".join(fmt(k, comp[n][k]) for n in names) + " |" for k in m],
        ]
    lines += ["", "## Países con mejor y peor acierto (mínimo 100 fotos de prueba)", "",
              "| Mejores | Acierto | | Peores | Acierto |", "|---|---|---|---|---|"]
    for (c1, r1), (c2, r2) in zip(per.head(10).iterrows(), per.tail(10).iloc[::-1].iterrows()):
        lines.append(f"| {name(c1)} | {r1.acierto:.0%} | | {name(c2)} | {r2.acierto:.0%} |")
    lines += ["", "> Nota: estas fotos vienen de OpenStreetView-5M (cámaras distintas a Google Street View), "
              "así que el rendimiento dentro de GeoGuessr puede variar. Las cifras no incluyen el lector "
              "de carteles (OCR) ni el razonador, que solo actúan cuando hay texto o pistas visibles.", ""]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nGuardado en {a.out}")


if __name__ == "__main__":
    main()
