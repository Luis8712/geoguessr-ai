"""
Pipeline completo:

  4 vistas ─► StreetCLIP ─┬─► zero-shot país (siempre)
                          ├─► cabeza de geoceldas (si la entrenaste)
                          └─► refinamiento por vecinos (si hay índice)
                                  │
                      candidatos + pistas ─► LLM razonador ─► adivinanza + porqué
"""

import json
import os
import time

import numpy as np
import torch

from .backbone import StreetCLIP
from .countries import BY_ISO
from .geocells import load_cells
from .candidates import pick_candidates
from .merge import merge_llm  # noqa: F401
from .gazetteer import get_gazetteer
from .textclues import analyze, apply_boost, clean_texts, title_phrases


class GeoAI:
    def __init__(self, artifacts: str = "artifacts", llm: str = "none",
                 blend: float = 0.5, device: str | None = None, ocr: bool = True):
        self.clip = StreetCLIP(device)
        get_gazetteer()  # carga el diccionario de ciudades al iniciar (si está descargado)
        self.ocr = None
        if ocr:
            try:
                from .ocr import TextReader
                self.ocr = TextReader()
            except Exception as e:  # easyocr no instalado, etc.
                print(f"[GeoAI] Lector de texto desactivado: {e}")
        self.blend = blend
        self.head, self.cells, self.index = None, None, None

        head_p, cells_p = os.path.join(artifacts, "head.pt"), os.path.join(artifacts, "cells.json")
        if os.path.exists(head_p) and os.path.exists(cells_p):
            from .head import GeoHead
            self.cells = load_cells(cells_p)
            ck = torch.load(head_p, map_location="cpu")
            self.head = GeoHead(ck["in_dim"], len(self.cells), ck.get("hidden", 1024))
            self.head.load_state_dict(ck["state_dict"])
            self.head.to(self.clip.device).eval()
            print(f"[GeoAI] Cabeza de geoceldas cargada ({len(self.cells)} celdas)")

        idx_p = os.path.join(artifacts, "index.npz")
        clu_p = os.path.join(artifacts, "clusters.npz")
        self.refine_cfg = {"temp": 1.6, "max_km": 1000.0}
        cfg_p = os.path.join(artifacts, "refine_config.json")
        if os.path.exists(cfg_p):  # temperatura calibrada con scripts/evaluar.py
            with open(cfg_p, encoding="utf-8") as f:
                self.refine_cfg.update(json.load(f))
        if self.head is not None and os.path.exists(idx_p):
            if os.path.exists(clu_p) and os.environ.get("GEOAI_REFINE", "pigeon") == "pigeon":
                from .refine import ClusterRefiner
                self.index = ClusterRefiner.load(idx_p, clu_p, self.cells)
                print(f"[GeoAI] Refinamiento jerárquico de PIGEON ({len(self.index.lat)} imágenes, "
                      f"{len(self.index.cl_mean)} clusters, T={self.refine_cfg['temp']})")
            else:
                from .refine import RetrievalIndex
                self.index = RetrievalIndex.load(idx_p)
                print(f"[GeoAI] Índice de refinamiento cargado ({len(self.index.lat)} imágenes)")

        self.reasoner = None
        if llm and llm != "none":
            try:
                from .reasoner import make_reasoner
                self.reasoner = make_reasoner(llm)
                print(f"[GeoAI] Razonador: {llm}")
            except Exception as e:  # sin paquete, sin API key u Ollama cerrado
                print(f"[GeoAI] Razonador desactivado: {e}")

    @torch.no_grad()
    def predict(self, images, ignore_text: str | None = None) -> dict:
        """ignore_text: título de la pestaña (nombre del mapa) para no leerlo como pista."""
        t0 = time.time()
        emb = self.clip.embed(images)                         # [n, d]
        q = torch.nn.functional.normalize(emb.mean(0, keepdim=True), dim=-1)

        zs = self.clip.country_probs(emb)                     # zero-shot por país

        # Texto en los carteles -> refuerzo por país
        texts, boost, evid = [], {}, []
        ignore = title_phrases(ignore_text)
        if self.ocr is not None:
            try:
                texts = clean_texts(self.ocr.read(images), ignore)
                boost, evid = analyze(texts, ignore_phrases=ignore)
            except Exception as e:
                print(f"[GeoAI] Error del lector de texto: {e}")
        zs = apply_boost(zs, boost)
        candidates = []

        if self.head is not None:
            cell_p = self.head(q).softmax(-1)[0].cpu().numpy()
            if boost:
                cell_p = cell_p * np.exp([boost.get(c["country"], 0.0) for c in self.cells])
                cell_p = cell_p / cell_p.sum()
            head_country: dict[str, float] = {}
            for c, p in zip(self.cells, cell_p):
                head_country[c["country"]] = head_country.get(c["country"], 0.0) + float(p)
            country_p = {k: self.blend * head_country.get(k, 0.0) + (1 - self.blend) * zs.get(k, 0.0)
                         for k in set(zs) | set(head_country)}
            refine_fn = None
            if self.index is not None:
                qv = q[0].cpu().numpy()
                if hasattr(self.index, "cl_mean"):  # refinamiento de PIGEON
                    cfg = self.refine_cfg
                    refine_fn = lambda tops: self.index.refine(qv, tops, cfg["temp"], cfg["max_km"])  # noqa: E731
                else:
                    refine_fn = lambda tops: self.index.refine(qv, tops)  # noqa: E731
            candidates += pick_candidates(self.cells, cell_p, country_p, refine_fn)
        else:
            country_p = zs
            for iso, p in sorted(country_p.items(), key=lambda x: -x[1])[:3]:
                regs = self.clip.zero_shot_regions(emb, iso, k=2)
                if regs:
                    for name, lat, lon, rp in regs:
                        candidates.append({"country": iso, "region": name, "lat": lat, "lon": lon,
                                           "prob": p * rp, "country_prob": p, "region_prob": rp,
                                           "source": "zero-shot región"})
                else:
                    c = BY_ISO[iso]
                    candidates.append({"country": iso, "region": None, "lat": c.lat, "lon": c.lon,
                                       "prob": p, "country_prob": p, "region_prob": 1.0,
                                       "source": "zero-shot país"})
            # Primero el país más probable, y dentro de él la región más probable.
            # (Antes se ordenaba por país×región y un país con muchas regiones, como
            # Brasil al 56%, perdía contra uno sin regiones, como Madagascar al 6%.)
            candidates.sort(key=lambda c: (-c["country_prob"], -c["region_prob"]))

        top_countries = sorted(country_p.items(), key=lambda x: -x[1])[:5]
        best = candidates[0]
        out = {
            "modelo": {
                "paises": [{"iso2": i, "pais": BY_ISO[i].nombre if i in BY_ISO else i, "prob": p}
                           for i, p in top_countries],
                "candidatos": candidates,
                "adivinanza": {"pais_iso2": best["country"], "region": best["region"],
                               "lat": best["lat"], "lon": best["lon"]},
            },
            "n_vistas": len(images),
        }

        out["texto"] = {"leido": [t for t, c in texts][:20], "evidencias": evid}

        final = dict(out["modelo"]["adivinanza"])
        final["pais"] = BY_ISO[best["country"]].nombre if best["country"] in BY_ISO else best["country"]
        top_p = top_countries[0][1] if top_countries else 0.0
        final.update(confianza="alta" if top_p >= 0.6 else "media" if top_p >= 0.3 else "baja",
                     pistas=[{k: e[k] for k in ("pista", "sugiere", "peso")} for e in evid],
                     descartados=[],
                     razonamiento=explain(out, evid))
        if self.reasoner is not None:
            try:
                r = self.reasoner.reason(images, top_countries, candidates, texto=out["texto"])
                # con modelo entrenado, el LLM explica y desempata pero no manda;
                # y nunca puede contradecir una pista fuerte del texto de los carteles
                final = merge_llm(final, r, model_top=[i for i, _ in top_countries],
                                  candidates=candidates, strict=self.head is not None,
                                  text_boost=boost, ocr_texts=[t for t, _ in texts])
            except Exception as e:
                final["razonamiento"] = f"Error del razonador ({e}); se usa la adivinanza del modelo."
        out["final"] = final
        out["maps_url"] = f"https://www.google.com/maps?q={final['lat']},{final['lon']}"
        out["segundos"] = round(time.time() - t0, 2)
        return out


def explain(out: dict, evid: list) -> str:
    """Razonamiento sin LLM: texto leído + modelo visual."""
    paises = out["modelo"]["paises"]
    parts = []
    leido = out.get("texto", {}).get("leido", [])
    if leido:
        parts.append("Texto leído: " + ", ".join(f"'{t}'" for t in leido[:8]) + ".")
    if evid:
        fuertes = [e for e in evid if e["peso"] == "fuerte"]
        parts.append(("Pista decisiva: " + fuertes[0]["pista"] + " → " + fuertes[0]["sugiere"] + ".")
                     if fuertes else f"El texto apunta a: {evid[0]['sugiere']}.")
    elif leido:
        parts.append("El texto no da pistas claras de país.")
    else:
        parts.append("No se encontró texto legible.")
    if paises:
        parts.append("Aspecto visual (StreetCLIP): " +
                     ", ".join(f"{p['pais']} {p['prob']:.0%}" for p in paises[:3]) + ".")
    return " ".join(parts)


def pretty(result: dict) -> str:
    f, m = result["final"], result["modelo"]
    lines = [f"Adivinanza: {f.get('pais')} — {f.get('region') or '?'} "
             f"({f['lat']:.4f}, {f['lon']:.4f}) | confianza {f.get('confianza')}",
             "", "Modelo visual: " + ", ".join(f"{p['pais']} {p['prob']:.0%}" for p in m["paises"])]
    if f.get("pistas"):
        lines += ["", "Pistas:"] + [f"  • [{p.get('peso')}] {p.get('pista')} → {p.get('sugiere')}"
                                    for p in f["pistas"]]
    if f.get("descartados"):
        lines += ["", "Descartados:"] + [f"  ✗ {d.get('pais')}: {d.get('por_que')}" for d in f["descartados"]]
    lines += ["", "Razonamiento:", f.get("razonamiento", ""), "", result["maps_url"],
              f"({result['segundos']} s)"]
    return "\n".join(lines)


def dumps(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2)
