"""Build a 20-pair SIDD visual check sheet (10 val 256x256 crops + 10 train 512 crops).

Output: D:\\DevEnv\\Runs\\figures\\nafnet\\sidd_sample_pairs_20.png
Each cell shows noisy (left) / clean GT (right) with per-pair noisy PSNR.

Usage:
  python data/make_samples.py
"""

import json
import os
import sys

import cv2
import lmdb
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.metrics import psnr  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "_tmp", "mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIDD = r"D:\DevEnv\Datasets\sidd"
OUT = r"D:\DevEnv\Runs\figures\nafnet\sidd_sample_pairs_20.png"


def _read_lmdb_pair(lq_lmdb, gt_lmdb, keys):
    out = []
    e1 = lmdb.open(lq_lmdb, readonly=True, lock=False, readahead=False)
    e2 = lmdb.open(gt_lmdb, readonly=True, lock=False, readahead=False)
    try:
        with e1.begin(write=False) as t1, e2.begin(write=False) as t2:
            for k in keys:
                a = cv2.imdecode(np.frombuffer(t1.get(k), np.uint8), cv2.IMREAD_COLOR)
                b = cv2.imdecode(np.frombuffer(t2.get(k), np.uint8), cv2.IMREAD_COLOR)
                a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
                b = cv2.cvtColor(b, cv2.COLOR_BGR2RGB)
                out.append((k.decode(), a, b))
    finally:
        e1.close()
        e2.close()
    return out


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with lmdb.open(os.path.join(SIDD, "val", "input_crops.lmdb"), readonly=True,
                   lock=False, readahead=False) as e:
        with e.begin(write=False) as t:
            val_keys = [bytes(k) for k, _ in t.cursor()][:1280]
    step = len(val_keys) // 10
    sel_val = val_keys[::step][:10]
    with lmdb.open(os.path.join(SIDD, "train", "input_crops.lmdb"), readonly=True,
                   lock=False, readahead=False) as e:
        with e.begin(write=False) as t:
            tr_keys = [bytes(k) for k, _ in t.cursor()]
    step = len(tr_keys) // 10
    sel_tr = tr_keys[::step][:10]

    pairs = _read_lmdb_pair(os.path.join(SIDD, "val", "input_crops.lmdb"),
                            os.path.join(SIDD, "val", "gt_crops.lmdb"), sel_val)
    pairs += _read_lmdb_pair(os.path.join(SIDD, "train", "input_crops.lmdb"),
                             os.path.join(SIDD, "train", "gt_crops.lmdb"), sel_tr)

    n = len(pairs)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 2.35), dpi=110)
    axes = np.atleast_2d(axes)
    psnrs = []
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        key, noisy, gt = pairs[i]
        p = psnr((noisy.astype(np.float32) / 255).transpose(2, 0, 1),
                 (gt.astype(np.float32) / 255).transpose(2, 0, 1))
        psnrs.append(float(p))
        tile = np.concatenate([noisy, gt], axis=1)
        ax.imshow(tile)
        ax.set_title(f"{i + 1:02d} {key[:22]}  noisy PSNR={p:.2f} dB", fontsize=6.5)
        for x in (noisy.shape[1],):
            ax.axvline(x, color="white", lw=0.5)
    fig.suptitle("SIDD sample pairs (left: noisy input, right: clean GT) — 10 val + 10 train", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT)
    plt.close(fig)
    summary = {"n_pairs": n, "val_keys": [k.decode() for k in sel_val],
               "train_keys": [k.decode() for k in sel_tr],
               "noisy_psnr_db": [round(p, 3) for p in psnrs],
               "noisy_psnr_mean_db": round(float(np.mean(psnrs)), 3),
               "figure": OUT}
    with open(os.path.join(SIDD, "sample_sheet.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("saved", OUT, "mean noisy PSNR", summary["noisy_psnr_mean_db"])


if __name__ == "__main__":
    main()
