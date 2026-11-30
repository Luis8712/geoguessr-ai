"""
Lector de texto (OCR) con EasyOCR para todas las escrituras de GeoGuessr que
soporta EasyOCR.

Para ser rápido: detecta las zonas con texto UNA vez y luego las reconoce con
cada lector de escritura, quedándose con la lectura de mayor confianza.
Si un lector no se puede cargar, se salta (con aviso) y el resto sigue.

Escrituras que EasyOCR no soporta (griego, hebreo, georgiano, jemer, lao,
cingalés, tibetano) igual pueden aparecer si el texto también está en inglés,
y StreetCLIP las reconoce bastante bien por el aspecto.
"""

import os

import numpy as np
from PIL import Image

LATIN = ["en", "es", "pt", "fr", "de", "it", "nl", "pl", "cs", "sk", "hu", "ro", "tr", "sv",
         "da", "no", "et", "lv", "lt", "hr", "sl", "sq", "is", "id", "ms", "mt", "ga", "tl",
         "az", "uz", "rs_latin", "af", "sw"]

READERS = {
    "latina": LATIN,
    "cirílica": ["ru", "uk", "be", "bg", "rs_cyrillic", "mn", "en"],
    "tailandesa": ["th", "en"],
    "coreana": ["ko", "en"],
    "japonesa": ["ja", "en"],
    "china": ["ch_tra", "en"],
    "árabe": ["ar", "fa", "ur", "en"],
    "devanagari": ["hi", "ne", "mr", "en"],
    "bengalí": ["bn", "en"],
    "tamil": ["ta", "en"],
}


class TextReader:
    def __init__(self, gpu: bool | None = None, scripts: list[str] | None = None, max_side: int = 2400,
                 zoom: float | None = None):
        import easyocr
        import torch
        self.gpu = torch.cuda.is_available() if gpu is None else gpu
        self.max_side = max_side
        # Segunda pasada ampliando la parte superior (carteles de carretera chicos y lejanos).
        # 0 = desactivada. En una ronda real, el cartel "NOVARA / MALPENSA" no se leyó sin esto.
        self.zoom = float(os.environ.get("GEOAI_OCR_ZOOM", "2")) if zoom is None else zoom
        wanted = [w.strip() for w in
                  (scripts or os.environ.get("GEOAI_OCR_SCRIPTS", ",".join(READERS)).split(","))
                  if w.strip() in READERS]
        if "latina" in wanted:  # el primero carga el detector; el latino es el más útil para eso
            wanted.remove("latina")
            wanted.insert(0, "latina")
        self.readers = {}
        self.detector = None
        for name in wanted:
            # Solo el primer lector carga el detector de texto (CRAFT, ~80 MB en la GPU);
            # los demás solo reconocen el texto que ese detector encontró. Antes cada
            # lector cargaba su propio detector sin usarlo, ocupando memoria que Ollama necesita.
            with_detector = self.detector is None
            reader = None
            for langs in (READERS[name], [l for l in READERS[name] if l != "en"][:1] + ["en"]):
                try:
                    reader = easyocr.Reader(langs, gpu=self.gpu, verbose=False, detector=with_detector)
                    break
                except Exception:
                    continue  # versiones de EasyOCR difieren en qué idiomas se pueden combinar
            if reader is None:
                print(f"[OCR] Lector {name} no disponible en esta versión de EasyOCR (se omite)")
                continue
            self.readers[name] = reader
            if with_detector:
                self.detector = reader
        if not self.readers:
            raise RuntimeError("No se pudo cargar ningún lector de EasyOCR")
        print(f"[OCR] Lectores: {', '.join(self.readers)} ({'GPU' if self.gpu else 'CPU'})")

    def _prep(self, img: Image.Image):
        img = img.convert("RGB")
        w, h = img.size
        img = img.crop((0, 0, w, int(h * 0.95)))  # quita la franja inferior (marca "© Google")
        img.thumbnail((self.max_side, self.max_side))  # ya no se achica una captura de 1920 px
        return img

    def _views(self, img: Image.Image):
        """La imagen completa y, si zoom > 1, la mitad superior ampliada en dos mitades solapadas."""
        yield img
        if self.zoom and self.zoom > 1:
            w, h = img.size
            top = int(h * 0.6)
            for x0, x1 in ((0, int(w * 0.55)), (int(w * 0.45), w)):
                crop = img.crop((x0, 0, x1, top))
                cw, ch = crop.size
                scale = min(self.zoom, self.max_side / max(cw, ch))
                if scale > 1.05:
                    yield crop.resize((int(cw * scale), int(ch * scale)), Image.LANCZOS)

    def _read_one(self, img: Image.Image) -> list[tuple[str, float]]:
        rgb, grey = np.array(img), np.array(img.convert("L"))
        try:
            horiz, free = self.detector.detect(rgb)
            horiz, free = horiz[0], free[0]
        except Exception:
            horiz, free = None, None
        if horiz is not None and not horiz and not free:
            return []
        best: dict = {}
        for reader in self.readers.values():
            try:
                if horiz is None:
                    if reader is not self.detector:
                        continue  # sin detección, solo el lector con detector puede leer
                    res = reader.readtext(rgb, detail=1)
                else:
                    res = reader.recognize(grey, horizontal_list=horiz, free_list=free, detail=1)
            except Exception:
                continue
            for i, (_box, text, conf) in enumerate(res):
                key = i if horiz is not None else hash((str(_box), id(reader)))
                if text and (key not in best or conf > best[key][1]):
                    best[key] = (text, float(conf))
        return list(best.values())

    def read(self, images) -> list[tuple[str, float]]:
        """Devuelve [(texto, confianza)] de todas las imágenes (sin repetir el mismo texto)."""
        found: dict[str, tuple[str, float]] = {}
        for im in images:
            for view in self._views(self._prep(im)):
                for text, conf in self._read_one(view):
                    k = " ".join(text.lower().split())
                    if k and (k not in found or conf > found[k][1]):
                        found[k] = (text, conf)
        return list(found.values())
