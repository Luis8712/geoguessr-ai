"""
Descarga una parte de OpenStreetView-5M (osv5m/osv5m en Hugging Face):
imágenes a nivel de calle con lat/lon, país y región.

El dataset completo pesa varios cientos de GB. Cada shard de train tiene
~50k imágenes; con 4-10 shards ya se entrena una cabeza decente.

Uso:
    python scripts/download_osv5m.py --shards 4 --out data/osv5m
"""

import argparse
import os
import zipfile

from huggingface_hub import hf_hub_download, list_repo_files

REPO = "osv5m/osv5m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/osv5m")
    ap.add_argument("--shards", type=int, default=4, help="nº de zips de train a bajar")
    ap.add_argument("--test-shards", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = list_repo_files(REPO, repo_type="dataset")
    csvs = [f for f in files if f.endswith(".csv")]
    train_zips = sorted(f for f in files if f.startswith("images/train/") and f.endswith(".zip"))
    test_zips = sorted(f for f in files if f.startswith("images/test/") and f.endswith(".zip"))
    print(f"CSV encontrados: {csvs}")
    print(f"Shards train: {len(train_zips)}, test: {len(test_zips)}")

    for f in csvs:
        if "train" in os.path.basename(f) or "test" in os.path.basename(f):
            hf_hub_download(REPO, f, repo_type="dataset", local_dir=a.out)
            print("✓", f)

    for f in train_zips[:a.shards] + test_zips[:a.test_shards]:
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=a.out)
        print("✓", f, "→ extrayendo")
        with zipfile.ZipFile(p) as z:
            z.extractall(os.path.dirname(p))
        os.remove(p)

    print(f"\nListo. Siguiente paso:\n  python scripts/embed_dataset.py --data {a.out}")


if __name__ == "__main__":
    main()
