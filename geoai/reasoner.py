"""
Razonamiento visual con un LLM multimodal (Claude por defecto).

Recibe las vistas + las hipótesis del modelo visual + las pistas de los países
candidatos, y devuelve JSON con la adivinanza final y el porqué.
"""

import base64
import io
import json
import os
import re

from PIL import Image

from .clues import GENERAL_GUIDE, clues_block
from .countries import get_countries

MODEL = os.environ.get("GEOAI_LLM_MODEL", "claude-sonnet-5-5")

SYSTEM = f"""Eres un jugador profesional de GeoGuessr. Recibes de 1 a 4 capturas de Street View
del mismo lugar (normalmente norte, este, sur y oeste) y debes deducir dónde están.

{GENERAL_GUIDE}

Reglas:
- Basa cada conclusión en algo que REALMENTE se ve en las imágenes; no inventes carteles.
- Si lees texto, transcríbelo en la pista.
- Las hipótesis del modelo visual vienen de un modelo entrenado con cientos de miles de fotos y
  suelen acertar el país. Tu trabajo es VERIFICARLAS con pistas concretas y EXPLICAR.
- Solo elige otro país con confianza "alta" si ves una pista fuerte e inequívoca (texto legible,
  escritura, matrícula, señal o bolardo característico). Si dudas, quédate con el del modelo.
- Usa las "pistas conocidas" de cada país: compáralas con lo que ves y menciona cuáles coinciden.
- Si se te entrega el texto leído por OCR y su análisis, confía en él para el idioma y los nombres
  de ciudades; no adivines el idioma de un cartel por una sola letra.
- NO inventes texto. Cita entre comillas solo palabras que aparezcan en la lista del OCR o que
  leas con total claridad. Si un cartel es ilegible, dilo ("cartel azul ilegible").
- Pon en "pistas" solo lo que SE VE en las fotos. Si algo no se ve (por ejemplo, no hay
  patentes visibles), no lo pongas como pista.
- Ignora la interfaz de GeoGuessr (minimapa, brújula, botones).
- Responde SOLO con un objeto JSON válido, sin texto extra."""

SCHEMA = """{
  "pais_iso2": "XX",
  "pais": "nombre en español",
  "region": "estado/provincia/región probable o null",
  "lat": 0.0,
  "lon": 0.0,
  "confianza": "alta|media|baja",
  "pistas": [{"pista": "lo que se ve", "sugiere": "qué país/zona indica", "peso": "fuerte|medio|débil"}],
  "descartados": [{"pais": "...", "por_que": "..."}],
  "razonamiento": "explicación breve paso a paso de cómo llegaste a la respuesta"
}"""


def _b64(img: Image.Image, max_side: int = 1280) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def parse_json(text: str) -> dict:
    """Extrae el primer objeto JSON de la respuesta (tolera ```json ... ```)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("La respuesta del LLM no contiene JSON")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("JSON incompleto en la respuesta del LLM")


def _texto_block(texto: dict | None) -> str:
    if not texto:
        return ""
    leido = texto.get("leido") or []
    evid = texto.get("evidencias") or []
    if not leido and not evid:
        return "Texto leído por OCR: ninguno legible.\n\n"
    out = "Texto leído por OCR en las imágenes: " + (", ".join(f"'{t}'" for t in leido[:15]) or "ninguno") + "\n"
    if evid:
        out += ("Análisis automático de ese texto (fiable, úsalo):\n" +
                "\n".join(f"- {e['pista']} → {e['sugiere']}" for e in evid[:8]) + "\n")
    return out + "\n"


def build_prompt(top_countries, candidates, texto: dict | None = None) -> str:
    names = {c.iso2: c.nombre for c in get_countries(True)}
    hyp = ", ".join(f"{names.get(i, i)} {p:.0%}" for i, p in top_countries)
    cand = "\n".join(
        f"- {names.get(c['country'], c['country'])}"
        + (f" / {c['region']}" if c.get("region") else "")
        + f": ({c['lat']:.3f}, {c['lon']:.3f}) prob {c['prob']:.0%}"
        for c in candidates[:8])
    isos = list(dict.fromkeys([i for i, _ in top_countries] + [c["country"] for c in candidates]))[:5]
    return (_texto_block(texto) +
            f"Hipótesis del modelo visual (países): {hyp}\n\n"
            f"Ubicaciones candidatas del modelo:\n{cand}\n\n"
            f"Pistas conocidas de esos países:\n{clues_block(isos)}\n\n"
            f"Analiza las imágenes y devuelve este JSON:\n{SCHEMA}\n"
            "Si eliges una de las ubicaciones candidatas, puedes usar sus coordenadas; "
            "si las pistas apuntan a otra zona, da tus propias coordenadas.")


class Reasoner:
    def __init__(self, model: str = MODEL):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def reason(self, images, top_countries, candidates, texto: dict | None = None) -> dict:
        content = []
        dirs = ["Norte", "Este", "Sur", "Oeste"] if len(images) == 4 else None
        for i, im in enumerate(images):
            if dirs:
                content.append({"type": "text", "text": f"Vista {dirs[i]}:"})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg", "data": _b64(im)}})
        content.append({"type": "text", "text": build_prompt(top_countries, candidates, texto)})
        msg = self.client.messages.create(
            model=self.model, max_tokens=2500, system=SYSTEM,
            messages=[{"role": "user", "content": content}])
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return parse_json(text)


# ---------------------------------------------------------------------------
# Opción gratis: modelo de visión local con Ollama (https://ollama.com)
# ---------------------------------------------------------------------------
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("GEOAI_OLLAMA_MODEL", "qwen3-vl:4b-instruct")
OLLAMA_TIMEOUT = float(os.environ.get("GEOAI_OLLAMA_TIMEOUT", "180"))  # segundos (3 min); luego se usa el modelo
OLLAMA_MAX_SIDE = int(os.environ.get("GEOAI_OLLAMA_MAX_SIDE", "512"))  # px; más chico = más rápido
# Contexto: 4 imágenes + pistas no caben en 4096 (Ollama responde "400 Bad Request").
OLLAMA_CTX = int(os.environ.get("GEOAI_OLLAMA_CTX", "8192"))
# Capas del modelo que van a la tarjeta gráfica: vacío = automático (Ollama decide),
# 0 = todo en el procesador, un número intermedio = repartido entre GPU y CPU.
OLLAMA_GPU_LAYERS = os.environ.get("GEOAI_OLLAMA_GPU_LAYERS", "").strip()
# Hilos del procesador para la parte que corre en CPU. Conviene usar la cantidad de
# núcleos físicos (usar todos los hilos lógicos no acelera y a veces va más lento).
OLLAMA_THREADS = int(os.environ.get("GEOAI_OLLAMA_THREADS", "8"))


class OllamaReasoner:
    """Usa la API local de Ollama. Gratis; necesita `ollama pull <modelo>`."""

    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL,
                 max_side: int = OLLAMA_MAX_SIDE, timeout: float = OLLAMA_TIMEOUT):
        self.model, self.url, self.max_side, self.timeout = model, url, max_side, timeout
        self.options = {"temperature": 0.2, "num_ctx": OLLAMA_CTX, "num_thread": OLLAMA_THREADS}
        if OLLAMA_GPU_LAYERS:
            self.options["num_gpu"] = int(OLLAMA_GPU_LAYERS)
        gpu_txt = ("automático" if not OLLAMA_GPU_LAYERS else
                   "todo en CPU" if OLLAMA_GPU_LAYERS == "0" else f"{OLLAMA_GPU_LAYERS} capas en GPU, resto en CPU")
        print(f"[Ollama] {model} | imágenes {max_side}px | contexto {OLLAMA_CTX} | "
              f"GPU: {gpu_txt} | CPU: {OLLAMA_THREADS} hilos | límite {timeout:.0f}s")
        try:
            tags = self._request("GET", "/api/tags", timeout=5)
        except Exception as e:
            raise RuntimeError(f"Ollama no responde en {url}. ¿Está abierto? ({e})") from e
        names = {m.get("name") for m in tags.get("models", [])}
        if model not in names and f"{model}:latest" not in names:
            raise RuntimeError(f"Falta el modelo. Ejecuta:  ollama pull {model}")

    def _request(self, method, path, body=None, timeout=300):
        import urllib.error
        import urllib.request
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:  # mostrar el motivo que da Ollama, no solo el código
            try:
                detail = json.loads(e.read().decode()).get("error", "")
            except Exception:
                detail = ""
            raise RuntimeError(f"Ollama respondió {e.code}: {detail or e.reason}") from e

    def reason(self, images, top_countries, candidates, texto: dict | None = None) -> dict:
        dirs = ["norte", "este", "sur", "oeste"]
        order = (" Las imágenes están en orden: " + ", ".join(dirs) + ".") if len(images) == 4 else ""
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",  # deja el modelo cargado en la GPU entre rondas
            "options": self.options,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(top_countries, candidates, texto) + order,
                 "images": [_b64(im, self.max_side) for im in images]},
            ],
        }
        try:
            r = self._request("POST", "/api/chat", body, timeout=self.timeout)
        except TimeoutError as e:
            raise RuntimeError(f"Ollama tardó más de {self.timeout:.0f} s") from e
        except OSError as e:
            if "timed out" in str(e).lower():
                raise RuntimeError(f"Ollama tardó más de {self.timeout:.0f} s") from e
            raise
        return parse_json(r.get("message", {}).get("content", ""))


def make_reasoner(kind: str):
    """kind: 'claude' | 'ollama' | 'none'"""
    kind = (kind or "none").lower()
    if kind == "claude":
        return Reasoner()
    if kind == "ollama":
        return OllamaReasoner()
    return None
