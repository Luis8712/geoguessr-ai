"""
Uso desde la terminal:
    python cli.py norte.jpg este.jpg sur.jpg oeste.jpg
    python cli.py --screen            # captura la pantalla principal
    python cli.py foto.jpg --no-llm --json
"""

import argparse
import sys

from PIL import Image

from geoai.pipeline import GeoAI, dumps, pretty


def grab_screen():
    import mss
    with mss.mss() as s:
        shot = s.grab(s.monitors[1])
        return [Image.frombytes("RGB", shot.size, shot.rgb)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--llm", choices=["ollama", "claude", "none"], default="none")
    ap.add_argument("--no-llm", action="store_true", help="igual que --llm none")
    ap.add_argument("--no-ocr", action="store_true", help="no leer el texto de los carteles")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--artifacts", default="artifacts")
    a = ap.parse_args()

    imgs = grab_screen() if a.screen else [Image.open(p).convert("RGB") for p in a.images]
    if not imgs:
        sys.exit("Pasa de 1 a 4 imágenes o usa --screen")
    r = GeoAI(a.artifacts, llm="none" if a.no_llm else a.llm, ocr=not a.no_ocr).predict(imgs[:4])
    print(dumps(r) if a.json else pretty(r))


if __name__ == "__main__":
    main()
