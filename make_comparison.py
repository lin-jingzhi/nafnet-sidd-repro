"""Qualitative comparison: noisy | ours (10k) | official width32 | GT on SIDD val crops.

Selects 4 cases from per-image CSVs:
  1) lowest PSNR gain of our model
  2) median gain
  3) largest positive PSNR diff (ours - official)
  4) largest negative PSNR diff (ours - official)
Writes D:\\DevEnv\\Runs\\figures\\nafnet\\comparison_cases.png
"""

import csv
import os
import sys

import cv2
import lmdb
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from models.nafnet import build_nafnet  # noqa: E402
from utils.metrics import psnr, ssim_3d  # noqa: E402

os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "_tmp", "mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIDD = r"D:\DevEnv\Datasets\sidd"
RES = r"D:\DevEnv\Runs\results\nafnet"
FIG = r"D:\DevEnv\Runs\figures\nafnet"
OURS = "nafnet_w32_bs8_it50k_seed10_r2_best"
OFFICIAL = "official_nafnet_w32"
CKPT_OURS = r"D:\DevEnv\Runs\checkpoints\nafnet\nafnet_w32_bs8_it10k_seed10\best.pth"
CKPT_OFF = r"D:\DevEnv\Runs\checkpoints\nafnet\official\official_nafnet_sidd_width32.pth"


def load_csv(tag):
    rows = []
    with open(os.path.join(RES, f"{tag}_per_image.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: (r[k] if k == "key" else float(r[k])) for k in r})
    return rows


def read_pair(key):
    out = []
    for name in ("input_crops.lmdb", "gt_crops.lmdb"):
        env = lmdb.open(os.path.join(SIDD, "val", name), readonly=True, lock=False, readahead=False)
        with env.begin(write=False) as t:
            b = t.get(key.encode())
        env.close()
        a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        out.append(cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    return out  # noisy, gt (HWC RGB float)


def infer(model, x):
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].cuda()
    with torch.no_grad():
        y = model(t)
    return np.clip(y[0].cpu().numpy().transpose(1, 2, 0), 0, 1)


def main():
    os.makedirs(FIG, exist_ok=True)
    ours = load_csv(OURS); off = load_csv(OFFICIAL)
    assert [r["key"] for r in ours] == [r["key"] for r in off]
    gains = np.array([r["psnr"] - r["raw_psnr"] for r in ours])
    diffs = np.array([r["psnr"] - o["psnr"] for r, o in zip(ours, off)])
    order_g = np.argsort(gains)
    picks = [
        ("lowest PSNR gain (ours)", int(order_g[0])),
        ("median PSNR gain", int(order_g[len(order_g) // 2])),
        ("ours beats official most", int(np.argmax(diffs))),
        ("ours worse than official most", int(np.argmin(diffs))),
    ]
    m_o = build_nafnet(width=32).cuda()
    m_o.load_state_dict(torch.load(CKPT_OURS, map_location="cpu", weights_only=False)["model"])
    m_o.eval()
    m_f = build_nafnet(width=32).cuda()
    m_f.load_state_dict(torch.load(CKPT_OFF, map_location="cpu", weights_only=False)["model"])
    m_f.eval()

    rows = []
    for name, idx in picks:
        key = ours[idx]["key"]
        noisy, gt = read_pair(key)
        yo = infer(m_o, noisy)
        yf = infer(m_f, noisy)
        def _m(x):
            tx = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
            tg = torch.from_numpy(np.ascontiguousarray(gt.transpose(2, 0, 1)))
            return float(psnr(tx, tg)), float(ssim_3d(tx.permute(1, 2, 0), tg.permute(1, 2, 0)))
        po, so = _m(yo); pf, sf = _m(yf); pr, sr = _m(noisy)
        rows.append((name, key, noisy, yo, yf, gt, (pr, sr), (po, so), (pf, sf)))

    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(13.2, n * 3.15), dpi=120)
    axes = np.atleast_2d(axes)
    titles = ["noisy input", "ours (50k iter, w32)", "official w32 (200k)", "ground truth"]
    for i, (name, key, noisy, yo, yf, gt, mr, mo, mf) in enumerate(rows):
        for j, (img, m) in enumerate(((noisy, mr), (yo, mo), (yf, mf), (gt, None))):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            ttl = titles[j]
            if m is not None:
                ttl += f"\nPSNR {m[0]:.2f} dB · SSIM {m[1]:.4f}"
            ax.set_title(ttl, fontsize=8.5)
        axes[i, 0].set_ylabel(f"{name}\n{key}", fontsize=8)
    fig.suptitle("SIDD val 256×256 crops: noisy | ours (50k it, w32) | official width32 | GT", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = os.path.join(FIG, "comparison_cases.png")
    fig.savefig(out)
    plt.close(fig)
    for name, key, *_rest, mo, mf in rows:
        print(f"{name}: {key} ours {mo[0]:.3f}/{mo[1]:.4f} official {mf[0]:.3f}/{mf[1]:.4f}")
    print("saved", out)


if __name__ == "__main__":
    main()
