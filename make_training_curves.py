"""Plot training curve: train patch PSNR (rolling) + SIDD val PSNR/SSIM + reference lines.

Reads:
  D:\\DevEnv\\Runs\\results\\nafnet\\<tag>_train_log.csv
  D:\\DevEnv\\Runs\\results\\nafnet\\<tag>_val_history.csv
Writes:
  D:\\DevEnv\\Runs\\figures\\nafnet\\training_curve.png
"""

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "_tmp", "mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = r"D:\DevEnv\Runs\results\nafnet"
FIG = r"D:\DevEnv\Runs\figures\nafnet"
TAG = "nafnet_w32_bs8_it10k_seed10"
REF = {"official_w32_psnr": 39.9672, "official_w32_ssim": 0.9599,
       "paper_w64_psnr": 40.30, "paper_w64_ssim": 0.962,
       "raw_psnr": 23.6624, "raw_ssim": 0.4848}


def main():
    os.makedirs(FIG, exist_ok=True)
    tr_it, tr_ps, tr_step = [], [], []
    with open(os.path.join(RES, f"{TAG}_train_log.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tr_it.append(int(r["iter"])); tr_ps.append(float(r["train_psnr"]))
            tr_step.append(float(r["step_s"]))
    va, vp, vs = [], [], []
    with open(os.path.join(RES, f"{TAG}_val_history.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            va.append(int(r["iter"])); vp.append(float(r["psnr"])); vs.append(float(r["ssim"]))
    tr_it, tr_ps = np.array(tr_it), np.array(tr_ps)
    # rolling mean of logged train psnr (log every 25 iters -> window 8 logs = 200 iters)
    k = 8
    if len(tr_ps) >= k:
        ker = np.ones(k) / k
        tr_smooth = np.convolve(tr_ps, ker, mode="valid")
        tr_x = tr_it[k - 1:]
    else:
        tr_smooth, tr_x = tr_ps, tr_it

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=130)
    ax = axes[0]
    ax.scatter(tr_it, tr_ps, s=4, alpha=0.15, color="tab:blue", label="train patch PSNR (per log)")
    ax.plot(tr_x, tr_smooth, color="tab:blue", lw=1.8, label=f"train patch PSNR ({k}-point mean)")
    ax.plot(va, vp, "o-", color="tab:red", lw=1.8, ms=5, label="SIDD val PSNR (1280 crops)")
    for it, v in zip(va, vp):
        ax.annotate(f"{v:.2f}", (it, v), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8, color="tab:red")
    ax.axhline(REF["official_w32_psnr"], ls="--", lw=1.1, color="tab:green",
               label=f"official width32 200k: {REF['official_w32_psnr']:.2f}")
    ax.axhline(REF["paper_w64_psnr"], ls=":", lw=1.1, color="tab:purple",
               label=f"paper width64: {REF['paper_w64_psnr']:.2f}")
    ax.axhline(REF["raw_psnr"], ls="-.", lw=1.0, color="gray", label=f"RAW input: {REF['raw_psnr']:.2f}")
    ax.set_xlabel("iteration"); ax.set_ylabel("PSNR (dB)")
    ax.set_title(f"{TAG}\n10,000 iter, width32, batch 8, seed 10 — 47.5 min on RTX 4070")
    ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    ax.plot(va, vs, "s-", color="tab:orange", lw=1.8, ms=5, label="SIDD val SSIM")
    for it, v in zip(va, vs):
        ax.annotate(f"{v:.4f}", (it, v), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8, color="tab:orange")
    ax.axhline(REF["official_w32_ssim"], ls="--", lw=1.1, color="tab:green",
               label=f"official width32: {REF['official_w32_ssim']:.4f}")
    ax.axhline(REF["paper_w64_ssim"], ls=":", lw=1.1, color="tab:purple",
               label=f"paper width64: {REF['paper_w64_ssim']:.4f}")
    ax.axhline(REF["raw_ssim"], ls="-.", lw=1.0, color="gray", label=f"RAW input: {REF['raw_ssim']:.4f}")
    ax.set_xlabel("iteration"); ax.set_ylabel("SSIM (official 3D-Gaussian)")
    ax.set_title("Validation SSIM (1000 / 5000 / 10000)")
    ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out = os.path.join(FIG, "training_curve.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
