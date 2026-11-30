"""
Servidor local que recibe las capturas (de la extensión o de la web) y
devuelve la adivinanza con su razonamiento.

    python server.py                # http://127.0.0.1:8765
    python server.py --no-llm       # solo modelo visual

Endpoints:
    GET  /          página para subir imágenes a mano
    GET  /health
    POST /predict   JSON {"images": ["data:image/jpeg;base64,...", ...]}
                    o multipart con campos "images"
"""

import argparse
import base64
import io
import re
import threading
import time
import uuid

from flask import Flask, jsonify, request
from PIL import Image

app = Flask(__name__)
_STATE = {"ai": None, "factory": None}
_LOCK = threading.Lock()      # el modelo se usa de a una ronda a la vez
_JOBS: dict[str, dict] = {}   # trabajos en segundo plano (para la extensión)

PAGE = """<!doctype html><html lang="es"><meta charset="utf-8"><title>GeoAI</title>
<style>body{font-family:system-ui;max-width:820px;margin:40px auto;padding:0 16px;background:#111;color:#eee}
button{padding:10px 18px;font-size:16px;cursor:pointer}pre{white-space:pre-wrap;background:#1c1c1c;padding:16px;border-radius:8px}
a{color:#7cf}</style>
<h1>GeoAI 🌍</h1><p>Sube 1–4 capturas del mismo lugar (idealmente N, E, S, O).</p>
<input type="file" id="f" accept="image/*" multiple> <button onclick="go()">Adivinar</button>
<div id="o"></div>
<script>
async function go(){
  const fd=new FormData(); for(const x of document.getElementById('f').files) fd.append('images',x);
  const o=document.getElementById('o'); o.innerHTML='<p>Analizando…</p>';
  const r=await (await fetch('/predict',{method:'POST',body:fd})).json();
  if(r.error){o.innerHTML='<pre>'+r.error+'</pre>';return}
  const f=r.final, esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
  o.innerHTML=`<h2>${esc(f.pais)} — ${esc(f.region||'?')}</h2>
  <p>(${f.lat.toFixed(4)}, ${f.lon.toFixed(4)}) · confianza ${esc(f.confianza)} · <a target=_blank href="${r.maps_url}">ver en mapa</a></p>
  <h3>Pistas</h3><ul>${(f.pistas||[]).map(p=>`<li><b>[${esc(p.peso)}]</b> ${esc(p.pista)} → ${esc(p.sugiere)}</li>`).join('')}</ul>
  <h3>Descartados</h3><ul>${(f.descartados||[]).map(d=>`<li>${esc(d.pais)}: ${esc(d.por_que)}</li>`).join('')}</ul>
  <h3>Razonamiento</h3><pre>${esc(f.razonamiento)}</pre>
  <h3>Modelo visual</h3><p>${r.modelo.paises.map(p=>esc(p.pais)+' '+(p.prob*100).toFixed(0)+'%').join(', ')}</p>`;
}
</script></html>"""


def get_ai():
    if _STATE["ai"] is None:
        _STATE["ai"] = _STATE["factory"]()
    return _STATE["ai"]


def decode_data_url(s: str) -> Image.Image:
    s = re.sub(r"^data:image/[a-zA-Z+]+;base64,", "", s)
    return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


@app.after_request
def cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.get("/")
def index():
    return PAGE


@app.get("/health")
def health():
    return {"ok": True, "cargado": _STATE["ai"] is not None}


def _read_request():
    """Devuelve (imágenes, texto a ignorar) desde JSON o multipart."""
    ignore = None
    if request.files:
        images = [Image.open(f.stream).convert("RGB") for f in request.files.getlist("images")]
    else:
        data = request.get_json(force=True) or {}
        images = [decode_data_url(s) for s in data.get("images", [])]
        ignore = data.get("ignore")  # título de la pestaña = nombre del mapa
    return images[:4], ignore


def _run(images, ignore):
    with _LOCK:
        return get_ai().predict(images, ignore_text=ignore)


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    """Espera la respuesta completa (la usa la página web y la terminal)."""
    if request.method == "OPTIONS":
        return "", 204
    try:
        images, ignore = _read_request()
        if not images:
            return jsonify(error="No llegaron imágenes"), 400
        return jsonify(_run(images, ignore))
    except Exception as e:
        app.logger.exception("predict")
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.route("/jobs", methods=["POST", "OPTIONS"])
def create_job():
    """
    Para la extensión: responde al instante con un id y analiza en segundo plano.
    Chrome corta las peticiones de la extensión que tardan más de ~30 s, y con
    Ollama una ronda puede tardar más; así ninguna petición queda esperando.
    """
    if request.method == "OPTIONS":
        return "", 204
    try:
        images, ignore = _read_request()
    except Exception as e:
        return jsonify(error=f"{type(e).__name__}: {e}"), 400
    if not images:
        return jsonify(error="No llegaron imágenes"), 400

    now = time.time()
    for k in [k for k, j in _JOBS.items() if now - j["t"] > 600]:  # limpia trabajos viejos
        _JOBS.pop(k, None)
    job_id = uuid.uuid4().hex
    _JOBS[job_id] = {"status": "pendiente", "t": now}

    def work():
        try:
            _JOBS[job_id].update(status="listo", result=_run(images, ignore))
        except Exception as e:
            app.logger.exception("job")
            _JOBS[job_id].update(status="error", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return jsonify(id=job_id)


@app.get("/jobs/<job_id>")
def get_job(job_id):
    job = _JOBS.get(job_id)
    if job is None:
        return jsonify(status="error", error="Trabajo no encontrado (¿se reinició el servidor?)"), 404
    out = {"status": job["status"], "segundos": round(time.time() - job["t"], 1)}
    if job["status"] == "listo":
        out["result"] = job["result"]
        _JOBS.pop(job_id, None)
    elif job["status"] == "error":
        out["error"] = job["error"]
        _JOBS.pop(job_id, None)
    return jsonify(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--llm", choices=["ollama", "claude", "none"], default="none",
                    help="quién explica: ollama (gratis, local), claude (de pago) o none")
    ap.add_argument("--no-llm", action="store_true", help="igual que --llm none")
    ap.add_argument("--no-ocr", action="store_true", help="no leer el texto de los carteles")
    a = ap.parse_args()

    from geoai.pipeline import GeoAI
    llm = "none" if a.no_llm else a.llm
    _STATE["factory"] = lambda: GeoAI(a.artifacts, llm=llm, ocr=not a.no_ocr)
    print("Cargando modelos (la primera vez descarga StreetCLIP, ~1.7 GB)…")
    get_ai()
    print(f"Listo en http://{a.host}:{a.port}")
    app.run(a.host, a.port, threaded=True)


if __name__ == "__main__":
    main()
