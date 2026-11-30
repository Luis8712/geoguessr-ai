"""Pruebas que no necesitan GPU, torch ni internet:  python -m pytest tests  (o python tests/test_offline.py)"""

import base64
import io
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geoai.clues import CLUES, clues_block, clues_for  # noqa: E402
from geoai.countries import ALL_COUNTRIES, BY_ISO, lookup  # noqa: E402
from geoai.geo import geoguessr_score, haversine_np  # noqa: E402
from geoai.geocells import build_geocells  # noqa: E402
from geoai.reasoner import build_prompt, parse_json  # noqa: E402
from geoai.refine import RetrievalIndex  # noqa: E402
from geoai.regions import REGIONS  # noqa: E402


def test_countries_and_clues():
    isos = [c.iso2 for c in ALL_COUNTRIES]
    assert len(isos) == len(set(isos)), "ISO duplicado"
    assert len(ALL_COUNTRIES) >= 120
    for c in ALL_COUNTRIES:
        assert -90 <= c.lat <= 90 and -180 <= c.lon <= 180, c
        assert c.drive in ("L", "R", None)
        assert c.iso2 in CLUES, f"faltan pistas para {c.iso2}"
    assert set(REGIONS) <= set(BY_ISO)
    assert lookup("Chile").iso2 == "CL" and lookup("méxico").iso2 == "MX" and lookup("czech republic").iso2 == "CZ"
    assert "izquierda" in " ".join(clues_for("JP")) and ".uk" in " ".join(clues_for("GB"))
    assert "Japón" in clues_block(["JP", "XX"])


def test_haversine_and_score():
    d = haversine_np(-33.45, -70.67, -34.61, -58.38)  # Santiago -> Buenos Aires
    assert 1100 < d < 1160
    assert geoguessr_score(0) == 5000 and geoguessr_score(20000) < 10


def synthetic_df(n_per=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for iso, region, lat, lon, n in [("CL", "Santiago", -33.45, -70.67, n_per * 3),
                                     ("CL", "Magallanes", -53.2, -70.9, 20),
                                     ("CL", "Biobio", -37.5, -72.5, n_per),
                                     ("AR", "Mendoza", -32.9, -68.8, n_per),
                                     ("JP", "Kanto", 35.7, 139.7, n_per)]:
        for _ in range(n):
            rows.append((lat + rng.normal(0, .3), lon + rng.normal(0, .3), iso, region))
    return pd.DataFrame(rows, columns=["lat", "lon", "country", "region"])


def test_geocells():
    df = synthetic_df()
    cells, ids = build_geocells(df, min_size=50, max_size=400)
    assert len(ids) == len(df) and ids.max() == len(cells) - 1
    assert sum(c["count"] for c in cells) == len(df)
    assert all(c["count"] >= 50 for c in cells)          # Magallanes (20) se fusionó
    assert all(c["count"] <= 400 for c in cells)         # Santiago (900) se dividió
    assert {c["country"] for c in cells} == {"CL", "AR", "JP"}
    for c in cells:                                      # cada celda solo tiene su país
        assert set(df.loc[ids == c["id"], "country"]) == {c["country"]}


def test_refine():
    df = synthetic_df()
    cells, ids = build_geocells(df, 50, 400)
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(len(df), 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    idx = RetrievalIndex(emb, df.lat.to_numpy(), df.lon.to_numpy(), ids)
    target = 123
    r = idx.refine(emb[target], [(int(ids[target]), 0.9)], k=8)
    assert haversine_np(r["lat"], r["lon"], df.lat[target], df.lon[target]) < 150
    assert idx.refine(emb[0], [(99999, 1.0)]) is None


def test_reasoner_helpers():
    assert parse_json('```json\n{"a": {"b": "x}"}, "c": 1}\n```')["c"] == 1
    assert parse_json('Claro: {"pais_iso2": "CL", "lat": -33.4} listo')["pais_iso2"] == "CL"
    p = build_prompt([("CL", .6), ("AR", .3)],
                     [{"country": "CL", "region": "Santiago", "lat": -33.4, "lon": -70.6, "prob": .5}])
    assert "Chile" in p and "Santiago" in p and "pais_iso2" in p


def test_server_with_fake_model():
    import server

    class Fake:
        def predict(self, imgs, ignore_text=None):
            return {"final": {"pais": "Chile", "lat": -33.4, "lon": -70.6}, "n": len(imgs),
                    "ignore": ignore_text}

    server._STATE.update(ai=Fake(), factory=None)
    c = server.app.test_client()
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "green").save(buf, "JPEG")
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    r = c.post("/predict", json={"images": [data_url] * 4, "ignore": "Mapa X - GeoGuessr"})
    assert r.status_code == 200 and r.get_json()["n"] == 4 and r.get_json()["ignore"] == "Mapa X - GeoGuessr"
    assert r.headers["Access-Control-Allow-Origin"] == "*"
    buf.seek(0)
    r = c.post("/predict", data={"images": (buf, "a.jpg")}, content_type="multipart/form-data")
    assert r.get_json()["n"] == 1
    assert c.post("/predict", json={"images": []}).status_code == 400
    assert c.get("/").status_code == 200 and c.get("/health").get_json()["ok"]


def test_merge_llm():
    from geoai.merge import merge_llm
    base = {"pais_iso2": "AR", "pais": "Argentina", "region": None, "lat": -34.0, "lon": -64.0,
            "confianza": "media", "pistas": [], "descartados": [], "razonamiento": "x"}
    out = merge_llm(base, {"pais_iso2": "cl", "lat": "-33.4", "lon": "-70.6", "pistas": [{"pista": "a"}, "basura"]})
    assert out["pais"] == "Chile" and out["lat"] == -33.4 and out["pistas"] == [{"pista": "a"}]
    out = merge_llm(base, {"pais_iso2": "JP", "lat": 0, "lon": 0})  # coords inválidas -> centro del país
    assert out["pais"] == "Japón" and out["lat"] == 36.2

    # modo estricto (modelo entrenado): el LLM no puede cambiar el país sin confianza alta
    top = ["AR", "CL", "UY"]
    cands = [{"country": "AR", "lat": -34.6, "lon": -58.4, "prob": .5, "region": "BA"},
             {"country": "CL", "lat": -33.4, "lon": -70.6, "prob": .2, "region": "RM"}]
    out = merge_llm(base, {"pais_iso2": "CL", "confianza": "media", "lat": 1, "lon": 1}, top, cands, strict=True)
    assert out["pais_iso2"] == "AR" and out["lat"] == -34.0 and "se mantuvo" in out["razonamiento"]
    out = merge_llm(base, {"pais_iso2": "JP", "confianza": "alta"}, top, cands, strict=True)
    assert out["pais_iso2"] == "AR"                      # JP no está en el top-3 del modelo
    out = merge_llm(base, {"pais_iso2": "CL", "confianza": "alta", "lat": 1, "lon": 1}, top, cands, strict=True)
    assert out["pais_iso2"] == "AR"                      # sin respaldo del lector de carteles no cambia
    out = merge_llm(base, {"pais_iso2": "CL", "confianza": "alta", "lat": 1, "lon": 1}, top, cands, strict=True,
                    text_boost={"CL": 1.6})
    assert out["pais_iso2"] == "CL" and out["lat"] == -33.4   # usa coords del modelo para Chile
    out = merge_llm(base, {"pais_iso2": "AR", "confianza": "alta", "lat": 5, "lon": 5,
                           "pistas": [{"pista": "x"}]}, top, cands, strict=True)
    assert out["lat"] == -34.0 and out["confianza"] == "alta" and out["pistas"] == [{"pista": "x"}]


def test_ollama_reasoner_fake():
    from geoai import reasoner as R
    calls = []

    def fake(self, method, path, body=None, timeout=300):
        calls.append((method, path, body))
        if path == "/api/tags":
            return {"models": [{"name": "qwen3-vl:4b-instruct"}]}
        return {"message": {"content": '{"pais_iso2": "CL", "lat": -33.4, "lon": -70.6}'}}

    R.OllamaReasoner._request = fake
    r = R.make_reasoner("ollama")
    out = r.reason([Image.new("RGB", (100, 80))] * 4, [("CL", .7)], [])
    assert out["pais_iso2"] == "CL"
    body = calls[-1][2]
    assert body["format"] == "json" and len(body["messages"][1]["images"]) == 4
    assert R.make_reasoner("none") is None


def test_priors():
    from geoai.countries import ALL_COUNTRIES, prior
    assert prior("US") > prior("CA") > prior("CL") > prior("AQ")
    assert all(prior(c.iso2) > 0 for c in ALL_COUNTRIES)


def test_textclues():
    from geoai.countries import get_countries
    from geoai.textclues import analyze, apply_boost

    def top(texts, base=None):
        b, _ = analyze(texts)
        base = base or {c.iso2: 1.0 for c in get_countries()}
        p = apply_boost(base, b)
        return max(p, key=p.get)

    vis = {c.iso2: 0.002 for c in get_countries()}
    vis.update(BR=.56, MG=.06)
    wall = [("SAMU 192", .9), ("SAMU ITABUNA REGIONAL", .8), ("BRASIL", .7), ("© 2026 Google", .9)]
    assert top(wall, vis) == "BR"
    assert top([("www.saude.ba.gov.br", .8)]) == "BR"
    assert top([("вулиця Шевченка", .8), ("Київ", .7)]) == "UA"
    assert top([("улица Ленина", .8), ("магазин продукты", .7)]) == "RU"
    assert top([("ถนนสุขุมวิท", .8)]) == "TH"
    assert top([("서울특별시", .8)]) == "KR"
    assert top([("ulica Łódzka", .8)]) == "PL"
    assert top([("Mannerheimintie", .8)]) == "FI"
    assert not analyze([("xq#", .2), ("Google", .9)])[0]
    assert "TH" not in analyze([("ถน", .5), ("Main Street", .9)])[0]



def test_server_jobs():
    import time as _t

    import server

    class Slow:
        def predict(self, imgs, ignore_text=None):
            _t.sleep(0.3)
            if ignore_text == "fallar":
                raise ValueError("boom")
            return {"final": {"pais": "Chile"}, "n": len(imgs)}

    server._STATE.update(ai=Slow(), factory=None)
    c = server.app.test_client()
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "blue").save(buf, "JPEG")
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    jid = c.post("/jobs", json={"images": [url] * 4}).get_json()["id"]
    assert c.get(f"/jobs/{jid}").get_json()["status"] == "pendiente"   # responde al instante
    for _ in range(50):
        st = c.get(f"/jobs/{jid}").get_json()
        if st["status"] != "pendiente":
            break
        _t.sleep(0.05)
    assert st["status"] == "listo" and st["result"]["n"] == 4
    assert c.get(f"/jobs/{jid}").status_code == 404                     # se borra al entregarse

    jid = c.post("/jobs", json={"images": [url], "ignore": "fallar"}).get_json()["id"]
    for _ in range(50):
        st = c.get(f"/jobs/{jid}").get_json()
        if st["status"] != "pendiente":
            break
        _t.sleep(0.05)
    assert st["status"] == "error" and "boom" in st["error"]
    assert c.post("/jobs", json={"images": []}).status_code == 400


def test_albania_round():
    """Ronda real: cartel 'LAÇ / LEZHË' (Albania) y Ollama decía Turquía."""
    from geoai.gazetteer import Gazetteer, build_index, norm
    from geoai.merge import merge_llm
    from geoai.reasoner import build_prompt
    from geoai.textclues import analyze

    assert norm("LEZHË") == "lezhe" and norm("Laç") == "lac"
    gaz = Gazetteer(build_index([
        {"name": "Lezhë", "ascii": "Lezhe", "alt": ["Alessio"], "cc": "AL", "pop": 15510},
        {"name": "Ağrı", "ascii": "Agri", "alt": [], "cc": "TR", "pop": 100000},
        {"name": "Victoria", "ascii": "Victoria", "alt": [], "cc": "CA", "pop": 90000},
    ]))
    boost, evid = analyze([("LAÇ", .8), ("LEZHË", .8)], gazetteer=gaz)
    assert max(boost, key=boost.get) == "AL" and boost.get("TR", 0) <= 0
    assert any("LEZHE" in e["pista"] for e in evid)
    boost2, _ = analyze([("LAC", .8), ("LEZHE", .8)], gazetteer=gaz)   # OCR sin acentos
    assert max(boost2, key=boost2.get) == "AL"
    assert not analyze([("VICTORIA", .9)], gazetteer=gaz)[0]            # palabra excluida

    # el LLM no puede contradecir una pista fuerte del texto
    base = {"pais_iso2": "AL", "pais": "Albania", "region": None, "lat": 41.8, "lon": 19.6,
            "confianza": "media", "pistas": [], "descartados": [], "razonamiento": "x"}
    out = merge_llm(base, {"pais_iso2": "TR", "confianza": "alta"}, ["AL", "TR", "GR"], [],
                    strict=True, text_boost=boost)
    assert out["pais_iso2"] == "AL" and "carteles" in out["razonamiento"]
    out = merge_llm(base, {"pais_iso2": "TR", "confianza": "alta"}, ["AL", "TR", "GR"], [], strict=False,
                    text_boost=boost)
    assert out["pais_iso2"] == "AL"                                      # también sin modelo entrenado

    p = build_prompt([("AL", .5), ("TR", .3)], [], {"leido": ["LAÇ", "LEZHË"], "evidencias": evid})
    assert "LEZHË" in p and "Albania" in p and "fiable" in p


def test_country_first_not_single_cell():
    """Ronda real: EE. UU. 60% repartido en muchas zonas vs. una sola zona de Ontario."""
    from geoai.candidates import pick_candidates
    cells = [{"country": "CA", "region": "Ontario", "lat": 45.0, "lon": -76.2}] + \
            [{"country": "US", "region": f"Estado {k}", "lat": 40.0 + k, "lon": -80.0 - k} for k in range(8)]
    cell_p = [0.30] + [0.08] * 8            # Ontario es la zona individual más alta
    country_p = {"US": 0.60, "CA": 0.35, "FR": 0.01}
    seen = {}
    out = pick_candidates(cells, cell_p, country_p,
                          refine_fn=lambda tops: seen.setdefault("t", tops) and {"lat": 43.6, "lon": -80.36})
    assert out[0]["country"] == "US" and out[0]["source"] == "geocelda+vecinos"
    assert (out[0]["lat"], out[0]["lon"]) == (43.6, -80.36)
    assert all(cells[i]["country"] == "US" for i, _ in seen["t"])     # afina solo dentro de EE. UU.
    assert out[1]["country"] == "CA" and len(out) == 5                  # Ontario queda como alternativa
    # país sin zonas (solo por texto): usa el centro del país
    out = pick_candidates(cells, cell_p, {"AL": 0.7, "US": 0.2})
    assert out[0]["country"] == "AL" and out[0]["source"] == "texto"


def test_pigeon_refinement_and_geocells_v2():
    """Refinamiento jerárquico (PIGEON 3.5) y geoceldas semánticas v2 (PIGEON 3.1)."""
    from geoai.geocells import build_geocells_v2
    from geoai.refine import ClusterRefiner, build_location_clusters

    rng = np.random.default_rng(0)
    cities = [(0, -33.45, -70.66), (0, -33.04, -71.62), (1, -36.82, -73.05), (1, -38.74, -72.6)]
    styles = rng.normal(size=(4, 32))
    lat, lon, cell, emb = [], [], [], []
    for k, (c, la, lo) in enumerate(cities):
        for _ in range(40):
            lat.append(la + rng.normal(0, .02))
            lon.append(lo + rng.normal(0, .02))
            cell.append(c)
            e = styles[k] + rng.normal(0, .6, 32)
            emb.append(e / np.linalg.norm(e))
    lat, lon, cell, emb = map(np.array, (lat, lon, cell, emb))
    cl = build_location_clusters(lat, lon, cell)
    r = ClusterRefiner(emb, lat, lon, cell, cl, np.array([-33.3, -37.8]), np.array([-71.1, -72.8]))
    q = styles[1] + rng.normal(0, .6, 32)
    out = r.refine(q / np.linalg.norm(q), [(0, .6), (1, .4)], temp=0.1)
    assert out["cell"] == 0 and haversine_np(out["lat"], out["lon"], -33.04, -71.62) < 20
    q = styles[3] + rng.normal(0, .6, 32)                         # puede cruzar a otra celda
    assert r.refine(q / np.linalg.norm(q), [(0, .55), (1, .45)], temp=0.05)["cell"] == 1

    rows = []
    for sub, la, lo, n, s in [("Santiago", -33.45, -70.66, 1200, .01), ("Maipu", -33.51, -70.76, 30, .02),
                              ("Melipilla", -33.69, -71.21, 20, .05)]:
        rows += [(la + rng.normal(0, s), lo + rng.normal(0, s), "CL", "RM", sub) for _ in range(n)]
    rows += [(-34.6 + rng.normal(0, .05), -58.4 + rng.normal(0, .05), "AR", "BA", "CABA") for _ in range(300)]
    df = pd.DataFrame(rows, columns=["lat", "lon", "country", "region", "subregion"])
    cells, ids = build_geocells_v2(df, min_size=50, max_size=400)
    assert all(c["count"] <= 400 for c in cells) and sum(c["count"] for c in cells) == len(df)
    for c in cells:
        assert set(df.loc[ids == c["id"], "country"]) == {c["country"]}


def test_italy_round_fixes():
    """Ronda real: cartel 'NOVARA / MALPENSA' (Italia), modelo Francia 48%, Ollama inventó 'Aquitaine'."""
    from geoai.candidates import pick_candidates, region_label
    from geoai.merge import merge_llm

    base = {"pais_iso2": "FR", "pais": "Francia", "region": None, "lat": 48.9, "lon": 2.6,
            "confianza": "media", "pistas": [], "descartados": [], "razonamiento": "x"}
    llm = {"pais_iso2": "FR", "confianza": "alta",
           "pistas": [{"pista": "Texto en francés ('Aquitaine', 'Nantes')", "sugiere": "Francia", "peso": "fuerte"}]}
    out = merge_llm(base, llm, ["FR", "IT"], [], True, {}, ocr_texts=["NOVARA", "Malpensa"])
    assert out["pistas"][0]["peso"] == "débil" and "NO confirmado" in out["pistas"][0]["pista"]
    out = merge_llm(base, {"pais_iso2": "IT", "confianza": "alta"}, ["FR", "IT"], [], True, {}, ocr_texts=[])
    assert out["pais_iso2"] == "FR"                      # sin texto que lo respalde, no cambia

    # la región sale de la zona donde cayó el punto refinado
    cells = [{"country": "FR", "region": "Midi-Pyrenees", "lat": 43.6, "lon": 1.4},
             {"country": "FR", "region": "Ile-de-France", "subregion": "Seine-Saint-Denis", "lat": 48.9, "lon": 2.5}]
    out = pick_candidates(cells, [0.6, 0.4], {"FR": 1.0},
                          refine_fn=lambda tops: {"lat": 48.93, "lon": 2.6, "cell": 1})
    assert out[0]["region"] == "Seine-Saint-Denis, Ile-de-France"
    assert region_label({"region": "Piedmont", "subregion": "Novara"}) == "Novara, Piedmont"
    assert region_label({"region": "Utrecht"}) == "Utrecht"


def test_unseen_clues_are_weak():
    """Ronda real (Zaragoza): 'Matrículas azules ... (no visible directamente, pero compatible con el modelo visual)'."""
    from geoai.merge import verify_pistas
    pistas = [
        {"pista": "Matrículas azules con franja azul UE (no visible directamente, pero compatible con el modelo visual)",
         "sugiere": "España", "peso": "medio"},
        {"pista": "Bolardos con reflectores amarillos-naranja", "sugiere": "España", "peso": "fuerte"},
        {"pista": "Conduce por la derecha", "sugiere": "España", "peso": "fuerte"},
    ]
    out = verify_pistas(pistas)
    assert out[0]["peso"] == "débil" and "no se ve en la foto" in out[0]["pista"]
    assert out[1]["peso"] == "fuerte" and out[2]["peso"] == "fuerte"
    assert verify_pistas([{"pista": "Patente no se ve", "peso": "débil"}])[0]["pista"] == "Patente no se ve"


def test_qatar_round():
    """Ronda real: cartel 'Doha / Al Khor / الدوحة' en Catar; terminó en Omán (1.040 km)."""
    from geoai.gazetteer import Gazetteer, build_index
    from geoai.textclues import analyze
    from geoai.merge import merge_llm
    rows = [
        {"name": "Doha", "ascii": "Doha", "cc": "QA", "pop": 344939,
         "alt": [f"Doha{i}" for i in range(40)] + ["الدوحة", "Дохá"]},
        {"name": "Doha", "ascii": "Doha", "cc": "IN", "pop": 7642, "alt": []},
        {"name": "Al Doha", "ascii": "Al Doha", "cc": "PS", "pop": 9631, "alt": ["الدوحة"]},
        {"name": "Al Khawr", "ascii": "Al Khawr", "cc": "QA", "pop": 18923, "alt": ["Al Khor"]},
        {"name": "Khor", "ascii": "Khor", "cc": "RU", "pop": 11503, "alt": []},
    ]
    gaz = Gazetteer(build_index(rows))
    assert gaz.index["الدوحة"][0][0] == "QA"              # antes solo estaba Palestina
    found = dict(gaz.find(["AL Khor"]))
    assert "al khor" in found and "khor" not in found    # no se busca 'khor' (Rusia) aparte
    boost, evid = analyze([("Doha", 0.9), ("الدوحة", 0.9), ("Al Khor", 0.9)], gazetteer=gaz)
    assert boost["QA"] > boost.get("OM", 0) + 4 and boost.get("IN", 0) <= 0
    doha = next(e for e in evid if "DOHA" in e["pista"])
    assert doha["paises"] == ["QA"] and doha["peso"] == "fuerte"

    # 'escritura árabe' apoya a Catar y a Omán por igual: no alcanza para cambiar de país
    base = {"pais_iso2": "QA", "pais": "Catar", "region": None, "lat": 25.3, "lon": 51.5,
            "confianza": "media", "pistas": [], "descartados": [], "razonamiento": "x"}
    out = merge_llm(base, {"pais_iso2": "OM", "confianza": "alta"}, ["QA", "OM"], [], True,
                    {"QA": 2.5, "OM": 2.5, "AE": 2.5})
    assert out["pais_iso2"] == "QA"


def test_ui_filter():
    from geoai.textclues import analyze, is_ui_text, title_phrases
    ign = title_phrases("An Arbitrary Rural World - GeoGuessr")
    for t in ["TOTAL", "02:51", "4,652", "GEOGUESSB", "GEQGUESSR", "An Arbitrary Rural World", "ROUND 1/5"]:
        assert is_ui_text(t, ign), t
    for t in ["BRASIL", "Rua São João", "Mannerheimintie", "www.saude.ba.gov.br"]:
        assert not is_ui_text(t, ign), t
    assert not analyze([("Rural Brasil", .9)], ignore_phrases=title_phrases("Rural Brasil - GeoGuessr"))[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("✓", name)
