"""
Diccionario de ciudades (GeoNames) para reconocer nombres de lugares en carteles.

Se arma con scripts/descargar_ciudades.py y se guarda en data/ciudades.json.gz.
Si el archivo no existe, todo sigue funcionando sin esta pista.
"""

import gzip
import json
import os
import re
import unicodedata

from .countries import BY_ISO

GAZ_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ciudades.json.gz")

# Palabras que también son nombres de ciudades pero aparecen en carteles por otros motivos
STOPWORDS = {
    "stop", "centre", "center", "centro", "city", "park", "parking", "hotel", "bank", "post",
    "nice", "split", "mobile", "reading", "bath", "victoria", "union", "independence", "liberty",
    "salt", "sale", "market", "station", "airport", "school", "church", "police", "taxi",
    "lake", "river", "beach", "port", "north", "south", "east", "west", "nord", "sud", "est",
    "ouest", "norte", "oeste", "plaza", "praia", "santa", "san", "saint", "mount", "monte",
    "villa", "nueva", "nuevo", "new", "old", "grande", "playa", "puerto", "rio", "lago",
    "garden", "valley", "hill", "hills", "bridge", "road", "street", "avenue", "general",
    "progreso", "libertad", "esperanza", "paz", "concordia", "industrial", "colonia",
    "google", "total", "round", "score", "guess", "the", "and", "pizza", "coffee", "shop",
}
MIN_LEN = 4  # nombres más cortos dan demasiados falsos positivos


def norm(s: str) -> str:
    """Minúsculas, sin acentos ni signos: 'LEZHË' -> 'lezhe', 'Laç' -> 'lac'."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ł", "l").replace("ø", "o").replace("đ", "d").replace("ı", "i").replace("ß", "ss")
    return re.sub(r"[^\w]+", " ", s).strip()


def _local_script_names(alts: list[str], cc: str) -> list[str]:
    """
    Nombres alternativos escritos en el alfabeto propio del país (árabe para Catar,
    cirílico para Rusia...). GeoNames trae cientos de nombres por ciudad grande y antes solo
    se guardaban los 8 primeros: 'الدوحة' (Doha) quedaba fuera y solo se encontraba un
    pueblo de Palestina con ese nombre.
    """
    from .textclues import SCRIPTS
    out = []
    for rx, isos in SCRIPTS.values():
        if cc in isos:
            out += [a for a in alts if len(re.findall(rx, a)) >= 2]
    return out


def build_index(rows: list[dict], max_alt: int = 8, max_alt_big: int = 30,
                big_pop: int = 100_000) -> dict[str, list]:
    """rows: dicts con name, ascii, alt, cc, pop. Devuelve {nombre_normalizado: [[iso, pop], ...]}."""
    idx: dict[str, dict[str, int]] = {}
    for r in rows:
        cc = r["cc"]
        if cc not in BY_ISO:
            continue
        names = {r["name"], r["ascii"]}
        alts = [a for a in r.get("alt", []) if a and not a.isdigit()]
        # ciudades grandes: más variantes latinas ('Al Khor', 'Al Khawr'...)
        names.update(alts[:max_alt_big if r["pop"] >= big_pop else max_alt])
        names.update(_local_script_names(alts, cc))
        for n in names:
            k = norm(n)
            if len(k) < MIN_LEN or k in STOPWORDS or k.isdigit():
                continue
            d = idx.setdefault(k, {})
            d[cc] = max(d.get(cc, 0), r["pop"])
    # por nombre, los 3 países donde la ciudad con ese nombre es más grande
    return {k: sorted(v.items(), key=lambda x: -x[1])[:3] for k, v in idx.items()}


class Gazetteer:
    def __init__(self, index: dict[str, list]):
        self.index = index

    @classmethod
    def load(cls, path: str = GAZ_PATH):
        if not os.path.exists(path):
            return None
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def find(self, texts: list[str], max_words: int = 3) -> list[tuple[str, list]]:
        """Busca nombres de ciudades (de 1 a 3 palabras seguidas) en los textos."""
        found, seen = [], set()
        for t in texts:
            words = norm(t).split()
            used = [False] * len(words)  # 'al khor' ya encontrado: no buscar 'khor' solo (Rusia)
            for n in range(max_words, 0, -1):
                for i in range(len(words) - n + 1):
                    if any(used[i:i + n]):
                        continue
                    k = " ".join(words[i:i + n])
                    if len(k) < MIN_LEN:
                        continue
                    hit = self.index.get(k)
                    if hit:
                        used[i:i + n] = [True] * n
                        if k not in seen:
                            seen.add(k)
                            found.append((k, hit))
        return found


_GAZ = None
_LOADED = False


def get_gazetteer():
    """Carga perezosa (una sola vez). None si no se descargó."""
    global _GAZ, _LOADED
    if not _LOADED:
        _LOADED = True
        try:
            _GAZ = Gazetteer.load()
            if _GAZ:
                print(f"[GeoAI] Diccionario de ciudades cargado ({len(_GAZ.index)} nombres)")
        except Exception as e:
            print(f"[GeoAI] No se pudo cargar el diccionario de ciudades: {e}")
    return _GAZ
