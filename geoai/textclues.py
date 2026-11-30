"""
Convierte el texto leído en las imágenes (OCR) en evidencia por país.

Tres tipos de pista, de más a menos fuerte:
1. Dominios web y nombres de país escritos (".com.br", "BRASIL", ".cl").
2. Escritura (tailandés, hangul, kana, cirílico, árabe...) y letras propias
   de cada idioma (ã → portugués, ł → polaco, і → ucraniano...).
3. Palabras típicas de la calle ("rua", "utca", "jalan", "straße"...).

Devuelve un "refuerzo" logarítmico por país que se suma al modelo visual.
"""

import re
import unicodedata

from .countries import BY_ISO

# ----------------------------------------------------------------------------
# Escrituras (rango Unicode) -> países que la usan en carteles
# ----------------------------------------------------------------------------
SCRIPTS = {
    "tailandesa": (r"[฀-๿]", ["TH"]),
    "lao": (r"[຀-໿]", ["LA"]),
    "jemer": (r"[ក-៿]", ["KH"]),
    "hangul": (r"[가-힯ᄀ-ᇿ]", ["KR"]),
    "kana japonesa": (r"[぀-ヿ]", ["JP"]),
    "china (hanzi)": (r"[一-鿿]", ["TW", "HK", "MO", "CN", "JP", "SG"]),
    "árabe": (r"[؀-ۿ]", ["AE", "QA", "OM", "JO", "LB", "TN", "EG", "IQ", "PS", "PK", "IL"]),
    "hebrea": (r"[֐-׿]", ["IL"]),
    "devanagari": (r"[ऀ-ॿ]", ["IN", "NP"]),
    "bengalí": (r"[ঀ-৿]", ["BD", "IN"]),
    "tamil": (r"[஀-௿]", ["LK", "IN", "SG", "MY"]),
    "cingalesa": (r"[඀-෿]", ["LK"]),
    "tibetana": (r"[ༀ-࿿]", ["BT"]),
    "georgiana": (r"[Ⴀ-ჿ]", ["GE"]),
    "griega": (r"[Ͱ-Ͽ]", ["GR", "CY"]),
    "cirílica": (r"[Ѐ-ӿ]", ["RU", "UA", "BY", "BG", "RS", "MK", "ME", "BA", "KZ", "KG", "MN"]),
}

# ----------------------------------------------------------------------------
# Letras propias de un idioma -> países (minúsculas)
# ----------------------------------------------------------------------------
LETTERS = [
    ("ãõ", ["BR", "PT", "EE"], "portugués (ã/õ) o estonio (õ)"),
    ("ç", ["BR", "PT", "FR", "TR", "AL", "BE", "CH", "LU", "MC", "AD"], "ç"),
    ("ñ", ["ES", "MX", "AR", "CL", "CO", "PE", "BO", "EC", "UY", "PY", "GT", "CR", "PA", "DO", "PR"], "español (ñ)"),
    ("łśźżąęń", ["PL"], "polaco"),
    ("řěů", ["CZ"], "checo"),
    ("ľĺŕô", ["SK"], "eslovaco"),
    ("őű", ["HU"], "húngaro"),
    ("șță", ["RO"], "rumano"),
    ("ığ", ["TR"], "turco"),
    ("þ", ["IS"], "islandés (þ)"),
    ("ð", ["IS", "FO"], "islandés/feroés (ð)"),
    ("æø", ["DK", "NO", "FO", "GL"], "danés/noruego (æ/ø)"),
    ("å", ["SE", "NO", "DK", "FI", "AX", "FO"], "escandinavo (å)"),
    ("ėųį", ["LT"], "lituano"),
    ("āēīģķļņ", ["LV"], "letón"),
    ("ë", ["AL", "NL", "LU"], "albanés (ë)"),
    ("ë", ["AL"], "albanés: la ë es muy frecuente en albanés"),
    ("ħġ", ["MT"], "maltés"),
    ("đ", ["HR", "RS", "BA", "ME", "VN"], "croata/serbio latino (đ)"),
    ("ć", ["HR", "RS", "BA", "ME", "PL"], "ć"),
    ("ơư", ["VN"], "vietnamita"),
    ("ß", ["DE", "AT", "CH", "LI", "LU"], "alemán (ß)"),
    # cirílico
    ("ыэ", ["RU", "BY", "KZ", "KG"], "ruso (ы/э)"),
    ("ыэ", ["RU"], "ruso, sin letras bielorrusas/kazajas"),
    ("ъ", ["RU", "BG"], "ъ (ruso/búlgaro)"),
    ("їєґ", ["UA"], "ucraniano"),
    ("ў", ["BY"], "bielorruso"),
    ("әғқұһ", ["KZ"], "kazajo"),
    ("ңөү", ["KG", "KZ", "MN"], "kirguís/mongol"),
    ("ѓќѕ", ["MK"], "macedonio"),
    ("ђћ", ["RS", "ME", "BA"], "serbio"),
    ("љњџ", ["RS", "MK", "ME", "BA"], "serbio/macedonio"),
    ("і", ["UA", "BY", "KZ"], "і cirílica"),
]

# ----------------------------------------------------------------------------
# Palabras de la calle -> países (se buscan como palabra o sufijo)
# ----------------------------------------------------------------------------
WORDS = [
    (r"\b(rua|travessa|avenida|loja|farm[aá]cia|prefeitura)\b", ["BR", "PT"], "portugués"),
    (r"\b(calle|carrera|tienda|farmacia|municipalidad|alto|pare)\b",
     ["ES", "MX", "AR", "CL", "CO", "PE", "BO", "EC", "UY", "PY", "GT", "CR", "PA", "DO", "PR"], "español"),
    (r"(stra(ß|ss)e|platz|gasse)\b", ["DE", "AT", "CH", "LI", "LU"], "alemán"),
    (r"\b(rue|boulevard|mairie|pharmacie|allée)\b", ["FR", "BE", "CH", "LU", "MC", "RE", "MQ", "SN", "TN"], "francés"),
    (r"\b(via|viale|piazza|farmacia|comune)\b", ["IT", "SM", "VA", "CH"], "italiano"),
    (r"(straat|laan|plein|gracht|weg)\b", ["NL", "BE", "DE"], "neerlandés/alemán"),
    (r"\b(ulica|ul\.)\b", ["PL", "HR", "SI", "RS", "BA", "ME", "SK", "CZ"], "eslavo (ulica)"),
    (r"\b(utca|út)\b", ["HU"], "húngaro"),
    (r"\b(strada|bulevardul|primăria)\b", ["RO"], "rumano"),
    (r"\b(sokak|sokağı|caddesi|cad\.)\b", ["TR"], "turco"),
    (r"(gatan|vägen|torget)\b", ["SE", "AX"], "sueco"),
    (r"\w{3,}(katu|tie)\b", ["FI"], "finés"),
    (r"(vej|gade)\b", ["DK"], "danés"),
    (r"(veien|vegen|gata)\b", ["NO"], "noruego"),
    (r"\b(iela)\b", ["LV"], "letón"),
    (r"\b(gatvė)\b", ["LT"], "lituano"),
    (r"\b(tänav|maantee)\b", ["EE"], "estonio"),
    (r"\b(rruga)\b", ["AL"], "albanés"),
    (r"\b(jalan|jl\.?|simpang)\b", ["ID", "MY"], "malayo/indonesio"),
    (r"\b(barangay|brgy)\b", ["PH"], "filipino"),
    (r"\b(đường|phố)\b", ["VN"], "vietnamita"),
    (r"\b(soi|thanon)\b", ["TH"], "tailandés transliterado"),
    (r"\b(street|road|avenue|drive|lane)\b",
     ["US", "GB", "IE", "AU", "NZ", "CA", "ZA", "IN", "SG", "MY", "PH", "KE", "NG", "GH", "UG",
      "BW", "NA", "SZ", "LS", "MT", "IM", "JE", "GI", "BM", "VI", "GU", "MP", "AS", "LK", "BD", "HK"],
     "inglés"),
]

# Nombres del país escritos en carteles (en su idioma)
NAMES = {
    "brasil": "BR", "chile": "CL", "argentina": "AR", "méxico": "MX", "mexico": "MX",
    "colombia": "CO", "perú": "PE", "peru": "PE", "bolivia": "BO", "ecuador": "EC",
    "uruguay": "UY", "paraguay": "PY", "guatemala": "GT", "panamá": "PA", "españa": "ES",
    "portugal": "PT", "italia": "IT", "deutschland": "DE", "österreich": "AT", "france": "FR",
    "polska": "PL", "česko": "CZ", "slovensko": "SK", "magyarország": "HU", "românia": "RO",
    "türkiye": "TR", "sverige": "SE", "norge": "NO", "danmark": "DK", "suomi": "FI",
    "eesti": "EE", "latvija": "LV", "lietuva": "LT", "hrvatska": "HR", "slovenija": "SI",
    "shqipëri": "AL", "shqiperia": "AL", "россия": "RU", "україна": "UA", "україни": "UA",
    "беларусь": "BY", "българия": "BG", "србија": "RS", "srbija": "RS", "crna gora": "ME",
    "қазақстан": "KZ", "кыргызстан": "KG", "монгол": "MN", "indonesia": "ID", "malaysia": "MY",
    "philippines": "PH", "pilipinas": "PH", "thailand": "TH", "việt nam": "VN",
    "kenya": "KE", "nigeria": "NG", "ghana": "GH", "uganda": "UG", "rwanda": "RW",
    "botswana": "BW", "namibia": "NA", "south africa": "ZA", "senegal": "SN", "lesotho": "LS",
    "eswatini": "SZ", "tanzania": "TZ", "new zealand": "NZ", "australia": "AU",
    "canada": "CA", "québec": "CA", "quebec": "CA", "ireland": "IE", "éire": "IE",
    "nederland": "NL", "belgique": "BE", "belgië": "BE", "schweiz": "CH", "suisse": "CH",
    "luxembourg": "LU", "ísland": "IS", "malta": "MT", "ελλάδα": "GR", "japan": "JP",
}

_TLD_SPECIAL = {"uk": "GB"}
_TLD_RE = re.compile(r"\b[a-z0-9-]{3,}\.(?:com\.|gov\.|org\.|co\.|net\.|gob\.|edu\.)?([a-z]{2})\b(?!\.\w)")

# Fuerza de cada tipo de pista (en escala logarítmica: +2.3 ≈ ×10)
W_TLD, W_NAME, W_SCRIPT, W_LETTER, W_WORD = 3.0, 3.0, 2.5, 1.6, 1.0
W_CITY = 2.4          # nombre de una ciudad conocida en un cartel (diccionario GeoNames)
W_CITY_MAX = 4.8      # tope por país, para que muchas lecturas dudosas no se acumulen
CITY_DOMINANT = 20    # una ciudad 20 veces más grande que sus homónimas cuenta como única
SCRIPT_PENALTY = -1.5
SCRIPT_MIN_CONF = 0.6  # países sin esa escritura cuando se vio una escritura no latina


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


# ----------------------------------------------------------------------------
# Texto de la interfaz de GeoGuessr (no es parte del lugar): se ignora
# ----------------------------------------------------------------------------
UI_WORDS = {
    "total", "round", "score", "distance", "time", "next", "guess", "pts", "km", "mi",
    "today", "view", "results", "leaderboard", "detect", "all", "clues", "place", "your",
    "pin", "on", "the", "map", "play", "again", "points", "streak", "duels", "health",
    "ronda", "puntos", "distancia", "tiempo", "siguiente", "adivinar", "coloca", "pin",
    "el", "en", "mapa", "resultados", "google", "keyboard", "shortcuts", "terms",
    "report", "a", "error", "data", "©",
}
_NUM_RE = re.compile(r"[\d\s.,:;'/%()+\-x]+")


def _similar(a: str, b: str) -> float:
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()


def is_ui_text(text: str, ignore_phrases: list[str] | None = None) -> bool:
    """True si el texto es de la interfaz de GeoGuessr (marcador, reloj, nombre del mapa...)."""
    t = _norm(text).strip()
    if not t or _NUM_RE.fullmatch(t):
        return True                                   # números, reloj (02:51), puntajes (4,652)
    tokens = re.findall(r"\w+", t)
    if tokens and all(tok in UI_WORDS or tok.isdigit() for tok in tokens):
        return True                                   # "TOTAL", "ROUND 1/5", "Map data ©2026 Google"
    if any(_similar(tok, "geoguessr") >= 0.7 for tok in tokens):
        return True                                   # GEOGUESSR, GEOGUESSB, GEQGUESSR...
    for ph in ignore_phrases or []:                   # nombre del mapa (título de la pestaña)
        ph = _norm(ph).strip()
        if ph and (t in ph or _similar(t, ph) >= 0.75):
            return True
    return False


def title_phrases(title: str | None) -> list[str]:
    """'An Arbitrary Rural World - GeoGuessr' -> ['an arbitrary rural world', ...]"""
    if not title:
        return []
    parts = [p.strip() for p in re.split(r"\s[-|–—]\s", title) if p.strip()]
    return [p for p in parts if _similar(_norm(p), "geoguessr") < 0.7]


def clean_texts(texts, ignore_phrases=None, min_conf: float = 0.45):
    """Quita lecturas poco seguras y el texto de la interfaz del juego."""
    return [(t.strip(), c) for t, c in texts
            if c >= min_conf and len(t.strip()) >= 2 and not is_ui_text(t, ignore_phrases)]


def analyze(texts: list[tuple[str, float]], min_conf: float = 0.45, ignore_phrases=None,
            gazetteer="auto"):
    """
    texts: [(texto, confianza)] leídos por el OCR.
    ignore_phrases: frases a ignorar (p. ej. el nombre del mapa, desde el título de la pestaña).
    Devuelve (boost: dict iso->float, evidencias: list[dict]).
    """
    boost: dict[str, float] = {}
    evid: list[dict] = []

    def add(isos, w, pista, sugiere):
        isos = [i for i in isos if i in BY_ISO]
        if not isos:
            return
        for i in isos:
            boost[i] = boost.get(i, 0.0) + w
        evid.append({"pista": pista, "sugiere": sugiere, "peso": "fuerte" if w >= 2.4 else "medio",
                     "paises": isos})

    good = clean_texts(texts, ignore_phrases, min_conf)
    if not good:
        return boost, evid
    joined = _norm(" ".join(t for t, _ in good))
    nombres = lambda isos: ", ".join(BY_ISO[i].nombre for i in isos if i in BY_ISO)  # noqa: E731

    # 1) dominios
    seen = set()
    for m in _TLD_RE.finditer(joined):
        iso = _TLD_SPECIAL.get(m.group(1), m.group(1).upper())
        if iso in BY_ISO and iso not in seen:
            seen.add(iso)
            add([iso], W_TLD, f"Dominio web '{m.group(0)}'", BY_ISO[iso].nombre)

    # 1b) nombre del país escrito
    for name, iso in NAMES.items():
        if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", joined):
            add([iso], W_NAME, f"Se lee '{name.upper()}'", BY_ISO[iso].nombre)

    # 1c) nombres de ciudades (diccionario GeoNames, si está descargado)
    if gazetteer == "auto":
        from .gazetteer import get_gazetteer
        gazetteer = get_gazetteer()
    if gazetteer is not None:
        city_total: dict[str, float] = {}
        for name, hits in gazetteer.find([t for t, _ in good]):
            top_pop = max(p for _, p in hits) or 1
            # 'Doha' de Catar (345 mil) contra un pueblo de India (7 mil): es Catar
            hits = [(iso, p) for iso, p in hits if p * CITY_DOMINANT >= top_pop]
            isos, label = [], []
            for iso, pop in hits:
                w = W_CITY * max(0.4, pop / top_pop) / (1 if len(hits) == 1 else 1.5)
                w = min(w, W_CITY_MAX - city_total.get(iso, 0.0))
                if w <= 0 or iso not in BY_ISO:
                    continue
                city_total[iso] = city_total.get(iso, 0.0) + w
                boost[iso] = boost.get(iso, 0.0) + w
                isos.append(iso)
                label.append(BY_ISO[iso].nombre)
            if isos:
                evid.append({"pista": f"Se lee '{name.upper()}', nombre de una ciudad",
                             "sugiere": " / ".join(label),
                             "peso": "fuerte" if len(isos) == 1 else "medio", "paises": isos})

    # 2) escrituras no latinas (solo lecturas muy seguras, para no confundir basura con un alfabeto)
    strong = _norm(" ".join(t for t, c in good if c >= SCRIPT_MIN_CONF))
    found_scripts = []
    for sname, (rx, isos) in SCRIPTS.items():
        chars = re.findall(rx, strong)
        if len(chars) >= 3:
            found_scripts.append(set(isos))
            add(isos, W_SCRIPT, f"Escritura {sname} ('{''.join(chars[:6])}')", nombres(isos))
    if found_scripts:
        allowed = set().union(*found_scripts)
        for iso in BY_ISO:
            if iso not in allowed:
                boost[iso] = boost.get(iso, 0.0) + SCRIPT_PENALTY

    # 2b) letras propias
    for letters, isos, label in LETTERS:
        hit = sorted({ch for ch in joined if ch in letters})
        if letters == "ç" and "ë" in joined:
            isos = ["AL"]  # 'ç' junto a 'ë' es albanés, no turco ni francés
        if hit:
            add(isos, W_LETTER, f"Letras {' '.join(hit)} ({label})", nombres(isos))

    # 3) palabras
    for rx, isos, label in WORDS:
        m = re.search(rx, joined)
        if m:
            add(isos, W_WORD, f"Palabra '{m.group(0).strip()}' ({label})",
                nombres(isos) if len(isos) <= 6 else f"países de habla {label}")

    return boost, evid


def apply_boost(probs: dict[str, float], boost: dict[str, float]) -> dict[str, float]:
    """p_nueva ∝ p_visual · exp(refuerzo). Mantiene un piso para países sin probabilidad visual."""
    if not boost:
        return dict(probs)
    import math
    out = {k: max(v, 1e-4) * math.exp(boost.get(k, 0.0)) for k, v in probs.items()}
    for k, b in boost.items():  # países con pista fuerte pero fuera del top visual
        if k not in out:
            out[k] = 1e-4 * math.exp(b)
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}
