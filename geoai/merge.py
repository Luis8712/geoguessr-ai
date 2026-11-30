"""
Combina la respuesta del LLM (Ollama/Claude) con la del modelo visual.

Modo estricto (cuando hay modelo entrenado): el LLM explica y desempata, pero
no manda. Solo puede cambiar el país si dice confianza "alta" y su país está
entre los 3 primeros del modelo. Si coincide en el país, las coordenadas
siguen siendo las del modelo entrenado (más precisas).
"""

import difflib
import re

from .countries import BY_ISO, lookup

_QUOTED = re.compile(r"[\'\"‘’“”«»]([^\'\"‘’“”«»]{3,40})[\'\"‘’“”«»]")


def _norm(t: str) -> str:
    return re.sub(r"[^\w]+", " ", t.lower()).strip()


def _seen_by_ocr(quote: str, ocr_texts: list[str]) -> bool:
    q = _norm(quote)
    for t in ocr_texts:
        n = _norm(t)
        if q and (q in n or n in q or difflib.SequenceMatcher(None, q, n).ratio() >= 0.75):
            return True
    return False


# Frases con las que el modelo admite que no vio la pista ("no visible directamente,
# pero compatible con el modelo visual"): esa pista no puede pesar más que 'débil'.
_NO_VISTO = re.compile(
    r"no (es |son |está |están |se )?(visible|visibles|se ve|se ven|se aprecia|se distingue|legible|claro|clara)"
    r"|no (se )?(puede|pueden) (ver|leer|distinguir)|no aparece|no hay (una )?vista clara"
    r"|no confirmad|no observad|no se observa|sin ver|no lo veo|no la veo"
    r"|compatible con el modelo|seg[uú]n el modelo visual|probablemente|posiblemente|podr[ií]a haber|supuestamente",
    re.IGNORECASE,
)


def verify_pistas(pistas: list[dict], ocr_texts: list[str] | None = None) -> list[dict]:
    """
    Los modelos chicos a veces 'leen' texto que no está en la foto (en una ronda real
    citó 'Aquitaine' y 'Nantes' en un cartel que decía 'Novara' y 'Malpensa').
    Si una pista cita texto entre comillas que el lector de carteles no encontró,
    se marca como no verificada y baja a peso 'débil'.
    También baja a 'débil' una pista que el propio modelo dice que no vio.
    """
    out = []
    for p in pistas:
        texto = str(p.get("pista", ""))
        quotes = _QUOTED.findall(texto)
        if ocr_texts is not None and quotes and not any(_seen_by_ocr(q, ocr_texts) for q in quotes):
            p = {**p, "peso": "débil", "pista": f"{texto} (texto NO confirmado por el lector de carteles)"}
        elif _NO_VISTO.search(texto) and p.get("peso") != "débil":
            p = {**p, "peso": "débil", "pista": f"{texto} (no se ve en la foto)"}
        out.append(p)
    return out


def _llm_country(r: dict) -> str | None:
    iso = str(r.get("pais_iso2") or "").upper()
    if iso in BY_ISO:
        return iso
    c = lookup(str(r.get("pais") or ""))
    return c.iso2 if c else None


def _valid_coords(r: dict):
    try:
        lat, lon = float(r["lat"]), float(r["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0):
        return lat, lon
    return None


TEXT_STRONG = 2.4  # refuerzo a partir del cual el texto de un cartel se considera prueba fuerte
TEXT_MARGIN = 0.5  # cuánto más tiene que apoyar el texto al país nuevo que al actual


def merge_llm(final: dict, r: dict, model_top: list[str] | None = None,
              candidates: list[dict] | None = None, strict: bool = False,
              text_boost: dict[str, float] | None = None,
              ocr_texts: list[str] | None = None) -> dict:
    """
    final: adivinanza del modelo (pais_iso2, region, lat, lon, pistas...).
    r: JSON del LLM. model_top: ISO de los países más probables del modelo, en orden.
    candidates: candidatos del modelo (para tomar coordenadas si cambia el país).
    """
    out = dict(final)
    model_iso = final.get("pais_iso2")

    # --- explicación: siempre se usa ---
    llm_pistas = [x for x in (r.get("pistas") or []) if isinstance(x, dict)]
    llm_pistas = verify_pistas(llm_pistas, ocr_texts)
    out["pistas"] = list(final.get("pistas") or []) + llm_pistas
    if isinstance(r.get("descartados"), list):
        out["descartados"] = [x for x in r["descartados"] if isinstance(x, dict)]
    if isinstance(r.get("razonamiento"), str) and r["razonamiento"].strip():
        out["razonamiento"] = r["razonamiento"].strip()
    llm_conf = str(r.get("confianza") or "").lower().strip()
    llm_region = r.get("region") if isinstance(r.get("region"), str) and r["region"].strip() else None

    llm_iso = _llm_country(r)
    if not llm_iso or llm_iso == model_iso:
        # coinciden (o el LLM no dio país): se queda todo lo del modelo
        if not out.get("region") and llm_region:
            out["region"] = llm_region
        if llm_iso == model_iso and llm_conf == "alta":
            out["confianza"] = "alta"
        if not strict and llm_iso and (c := _valid_coords(r)):
            out["lat"], out["lon"] = c
        return out

    allowed = set((model_top or [])[:3])
    may_change = (not strict) or (llm_conf == "alta" and (not allowed or llm_iso in allowed))
    nombre = BY_ISO[llm_iso].nombre

    # Con modelo entrenado, el LLM solo puede cambiar el país si el lector de carteles
    # encontró texto que apoye a ese país MÁS que al actual (si no, sus 'lecturas' pueden
    # ser inventadas). Una pista compartida, como "escritura árabe", no alcanza para pasar
    # de Catar a Omán: las dos reciben el mismo refuerzo.
    tb0 = text_boost or {}
    if strict and may_change and tb0.get(llm_iso, 0.0) - tb0.get(model_iso, 0.0) < TEXT_MARGIN:
        out["razonamiento"] = (out.get("razonamiento", "") +
                               f" (El razonador sugirió {nombre}, pero el lector de carteles no encontró "
                               f"texto que lo respalde, así que se mantuvo la respuesta del modelo.)").strip()
        return out

    # El texto de los carteles (ciudades, dominios, alfabeto, letras) manda sobre el LLM
    tb = text_boost or {}
    best_text = max(tb.values(), default=0.0)
    if best_text >= TEXT_STRONG and tb.get(llm_iso, 0.0) < best_text - 1.0:
        out["razonamiento"] = (out.get("razonamiento", "") +
                               f" (El razonador sugirió {nombre}, pero el texto de los carteles apunta a "
                               f"otro país, así que se mantuvo la respuesta del modelo.)").strip()
        return out

    if not may_change:
        out["razonamiento"] = (out.get("razonamiento", "") +
                               f" (El razonador sugirió {nombre} con confianza "
                               f"'{llm_conf or '?'}', pero se mantuvo la respuesta del modelo entrenado.)").strip()
        return out

    # --- el LLM cambia el país ---
    out["pais_iso2"], out["pais"] = llm_iso, nombre
    out["region"] = llm_region
    out["confianza"] = llm_conf or out.get("confianza")
    same = [c for c in (candidates or []) if c.get("country") == llm_iso]
    if strict and same:
        best = max(same, key=lambda c: c.get("prob", 0))
        out["lat"], out["lon"] = best["lat"], best["lon"]
        out["region"] = llm_region or best.get("region")
    elif c := _valid_coords(r):
        out["lat"], out["lon"] = c
    else:
        out["lat"], out["lon"] = BY_ISO[llm_iso].lat, BY_ISO[llm_iso].lon
    if strict:
        out["razonamiento"] = (out.get("razonamiento", "") +
                               f" (Cambiado a {nombre} por el razonador, con confianza alta.)").strip()
    return out
