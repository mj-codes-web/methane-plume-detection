"""Inference.  python -m src.predict --input DIR --output DIR [--threshold T] [--no-tta]

DIR is a tile folder (wv3.tif + mag1c.tif) or a folder of such tile folders.
Per tile it writes prob.tif, uncertainty.tif, mask.tif, overlay.png; plus summary.csv.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch

from .model import build_model

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(HERE, "models", "unet_resnet34_fp16.pt")
STATS = os.path.join(HERE, "configs", "norm_stats.json")


def load_model(weights=DEFAULT_WEIGHTS, device="cpu"):
    ck = torch.load(weights, map_location=device, weights_only=False)
    model = build_model(in_channels=ck["in_channels"], encoder=ck["encoder"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["tta_threshold"]


def preprocess(wv, mag, st):
    """wv (8,H,W), mag (H,W) -> x (9,H,W), valid (H,W). Must match StarcopDataset."""
    mean = np.array(st["mean"], np.float32)[:, None, None]
    std = np.array(st["std"], np.float32)[:, None, None]
    hi = np.array(st["clip_hi"], np.float32)[:, None, None]
    mc = float(st["mag1c_clip"])
    wv, mag = wv.astype(np.float32), mag.astype(np.float32)
    valid = ~(wv == 0).all(axis=0)
    wv = (np.clip(wv, 0, hi) - mean) / std
    mag = np.log1p(np.clip(mag, 0, mc)) / np.log1p(mc)
    x = np.concatenate([wv, mag[None]], axis=0) * valid[None]
    return x.astype(np.float32), valid


@torch.no_grad()
def predict(model, x, valid, device, tta=True):
    """Returns (mean probability, std across TTA views), both zeroed on no-data pixels."""
    H, W = x.shape[1:]
    xt = torch.from_numpy(x)[None].to(device)
    xt = torch.nn.functional.pad(xt, (0, (-W) % 32, 0, (-H) % 32))   # U-Net needs multiples of 32
    combos = [(k, f) for f in (False, True) for k in range(4)] if tta else [(0, False)]
    outs = []
    for k, f in combos:
        t = xt.flip(-1) if f else xt
        t = torch.rot90(t, k, dims=(-2, -1))
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            o = model(t)
        o = torch.rot90(torch.sigmoid(o.float()), -k, dims=(-2, -1))
        outs.append(o.flip(-1) if f else o)
    s = torch.stack(outs)[:, 0, 0, :H, :W]
    v = torch.from_numpy(valid).to(device)
    return (s.mean(0) * v).cpu().numpy(), (s.std(0, unbiased=False) * v).cpu().numpy()


def find_tiles(root):
    if os.path.exists(os.path.join(root, "wv3.tif")):
        return [root]
    return sorted(os.path.join(root, d) for d in os.listdir(root)
                  if os.path.exists(os.path.join(root, d, "wv3.tif")))


def run(inp, out, weights=DEFAULT_WEIGHTS, threshold=None, tta=True, min_area=50):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, thr0 = load_model(weights, device)
    thr = thr0 if threshold is None else threshold
    st = json.load(open(STATS))
    rows = []
    for tile in find_tiles(inp):
        name = os.path.basename(os.path.normpath(tile))
        with rasterio.open(os.path.join(tile, "wv3.tif")) as s:
            wv, prof = s.read(), s.profile
        with rasterio.open(os.path.join(tile, "mag1c.tif")) as s:
            mag = s.read(1)
        x, valid = preprocess(wv, mag, st)
        prob, unc = predict(model, x, valid, device, tta)
        mask = (prob > thr) & valid

        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        for fname, arr, dt in [("prob.tif", prob, "float32"), ("uncertainty.tif", unc, "float32"),
                               ("mask.tif", mask, "uint8")]:
            p = dict(driver="GTiff", height=prof["height"], width=prof["width"], count=1, dtype=dt,
                     crs=prof.get("crs"), transform=prof["transform"], compress="deflate")
            with rasterio.open(os.path.join(d, fname), "w", **p) as dst:
                dst.write(arr.astype(dt)[None])

        n = int(mask.sum())
        tr, crs = prof["transform"], prof.get("crs")
        px_area = abs(tr.determinant) if (crs is not None and crs.is_projected) else None
        rows.append(dict(
            tile=name, plume_pixels=n,
            plume_area_m2=round(n * px_area, 1) if px_area else None,
            plume_detected=n >= min_area, max_prob=round(float(prob.max()), 3),
            mean_prob_in_plume=round(float(prob[mask].mean()), 3) if n else None,
            mean_uncertainty_in_plume=round(float(unc[mask].mean()), 3) if n else None,
            valid_fraction=round(float(valid.mean()), 3)))

        view = np.where(valid, np.clip(mag, 0, 3000), np.nan)
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(view, cmap="inferno"); ax[0].set_title("mag1c (clipped at 3000)")
        ax[1].imshow(np.where(valid, prob, np.nan), cmap="viridis", vmin=0, vmax=1)
        ax[1].set_title("plume probability")
        ax[2].imshow(view, cmap="gray")
        ax[2].imshow(np.ma.masked_equal(mask.astype(np.uint8), 0), cmap="autumn", alpha=0.7)
        ax[2].set_title(f"tile {name}: {n} plume px (thr {thr:.2f})")
        for a in ax:
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(d, "overlay.png"), dpi=80)
        plt.close(fig)
        print(f"{name}: {n} plume pixels, max prob {prob.max():.2f}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "summary.csv"), index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description="Methane plume inference")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--min-area", type=int, default=50)
    a = ap.parse_args()
    run(a.input, a.output, a.weights, a.threshold, not a.no_tta, a.min_area)


if __name__ == "__main__":
    main()
