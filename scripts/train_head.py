"""
Entrena la cabeza de geoceldas con pérdida Haversine y evalúa como PIGEON
(% de aciertos a 1 / 25 / 200 / 750 / 2500 km, país correcto, puntaje medio).

Uso:
    python scripts/train_head.py --epochs 15
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geoai.backbone import pick_device  # noqa: E402
from geoai.geo import geoguessr_score, haversine_np  # noqa: E402
from geoai.geocells import load_cells  # noqa: E402
from geoai.head import GeoHead, HaversineSmoothingLoss  # noqa: E402
from geoai.refine import RetrievalIndex  # noqa: E402

THRESH = [1, 25, 200, 750, 2500]


def evaluate(head, emb, lat, lon, country, cells, device, index=None):
    head.eval()
    clat = np.array([c["lat"] for c in cells])
    clon = np.array([c["lon"] for c in cells])
    ccountry = np.array([c["country"] for c in cells])
    preds_lat, preds_lon, preds_c = [], [], []
    with torch.no_grad():
        for s in range(0, len(emb), 4096):
            x = torch.from_numpy(emb[s:s + 4096]).float().to(device)
            p = head(x).softmax(-1).cpu().numpy()
            top = np.argsort(-p, axis=1)[:, :5]
            for j, (row, t) in enumerate(zip(p, top)):
                c0 = t[0]
                la, lo = clat[c0], clon[c0]
                if index is not None:
                    r = index.refine(x[j].cpu().numpy(),
                                     [(int(i), float(row[i])) for i in t])
                    if r:
                        la, lo = r["lat"], r["lon"]
                preds_lat.append(la)
                preds_lon.append(lo)
                preds_c.append(ccountry[c0])
    d = haversine_np(np.array(preds_lat), np.array(preds_lon), lat, lon)
    res = {f"<{t}km": float((d < t).mean()) for t in THRESH}
    res["pais"] = float((np.array(preds_c) == country).mean())
    res["mediana_km"] = float(np.median(d))
    res["puntaje_medio"] = float(np.mean([geoguessr_score(x) for x in d]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts", help="carpeta con cells.json y meta (y donde se guarda el modelo)")
    ap.add_argument("--emb-dir", default=None, help="carpeta con emb_*.npy (por defecto, la misma que --art)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=75.0, help="suavizado Haversine en km")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--refine-eval", action="store_true", help="evaluar también con vecinos (lento)")
    a = ap.parse_args()
    dev = pick_device()
    emb_dir = a.emb_dir or a.art

    cells = load_cells(os.path.join(a.art, "cells.json"))
    emb = np.load(os.path.join(emb_dir, "emb_train.npy")).astype(np.float32)
    meta = pd.read_csv(os.path.join(a.art, "meta_train.csv"))
    cid = np.load(os.path.join(a.art, "cell_ids_train.npy"))

    test_p = os.path.join(emb_dir, "emb_test.npy")
    if os.path.exists(test_p):
        emb_te = np.load(test_p).astype(np.float32)
        meta_te = pd.read_csv(os.path.join(a.art if os.path.exists(os.path.join(a.art, "meta_test.csv"))
                                           else emb_dir, "meta_test.csv"))
        tr = np.arange(len(emb))
    else:  # 5% de validación
        perm = np.random.default_rng(0).permutation(len(emb))
        n_val = max(1, len(emb) // 20)
        val, tr = perm[:n_val], perm[n_val:]
        emb_te, meta_te = emb[val], meta.iloc[val].reset_index(drop=True)

    ds = TensorDataset(torch.from_numpy(emb[tr]),
                       torch.tensor(meta["lat"].to_numpy()[tr], dtype=torch.float32),
                       torch.tensor(meta["lon"].to_numpy()[tr], dtype=torch.float32),
                       torch.from_numpy(cid[tr]))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True)

    head = GeoHead(emb.shape[1], len(cells), a.hidden).to(dev)
    loss_fn = HaversineSmoothingLoss([c["lat"] for c in cells], [c["lon"] for c in cells], a.tau).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))

    for ep in range(a.epochs):
        head.train()
        tot = 0.0
        for x, la, lo, c in dl:
            x, la, lo, c = x.to(dev), la.to(dev), lo.to(dev), c.to(dev)
            loss = loss_fn(head(x), la, lo, c)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        r = evaluate(head, emb_te, meta_te["lat"].to_numpy(), meta_te["lon"].to_numpy(),
                     meta_te["country"].astype(str).to_numpy(), cells, dev)
        print(f"época {ep + 1:2d} | pérdida {tot / len(dl):.3f} | país {r['pais']:.1%} | "
              f"<25km {r['<25km']:.1%} | <750km {r['<750km']:.1%} | "
              f"mediana {r['mediana_km']:.0f} km | puntaje {r['puntaje_medio']:.0f}")

    torch.save({"state_dict": head.cpu().state_dict(), "in_dim": emb.shape[1], "hidden": a.hidden},
               os.path.join(a.art, "head.pt"))
    index = RetrievalIndex(emb[tr], meta["lat"].to_numpy()[tr], meta["lon"].to_numpy()[tr], cid[tr])
    index.save(os.path.join(a.art, "index.npz"))
    print(f"\nGuardado {a.art}/head.pt y {a.art}/index.npz")

    if a.refine_eval:
        head.to(dev)
        r = evaluate(head, emb_te[:2000], meta_te["lat"].to_numpy()[:2000],
                     meta_te["lon"].to_numpy()[:2000],
                     meta_te["country"].astype(str).to_numpy()[:2000], cells, dev, index)
        print("Con refinamiento por vecinos:", {k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    main()
