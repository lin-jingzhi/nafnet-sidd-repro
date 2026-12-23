"""Plot training curve: train patch PSNR (rolling) + SIDD val PSNR/SSIM + reference lines.

Two legs stitched into one curve:
  leg 1: nafnet_w32_bs8_it10k_seed10            (iter 1 .. 10,000)
  leg 2: nafnet_w32_bs8_it50k_seed10_r2          (iter 15,000 .. 50,000, resumed after 15k ckpt)
  (the crashed intermediate leg it50k_seed10 only contributes its iter-15,000 val point)
Writes D:\\DevEnv\\Runs\\figures\\nafnet\\training_curve.png
"""

import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "_tmp", "mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = r"D:\DevEnv\Runs\results\nafnet"
FIG = r"D:\DevEnv\Runs\figures\nafnet"
LEG1 = "nafnet_w32_bs8_it10k_seed10"
LEG2 = "nafnet_w32_bs8_it50k_seed10_r2"
LEG_MID = "nafnet_w32_bs8_it50k_seed10"
REF = {"official_w32_psnr": 39.9672, "official_w32_ssim": 0.9599,
       "paper_w64_psnr": 40.30, "paper_w64_ssim": 0.962,
       "raw_psnr": 23.6624, "raw_ssim": 0.4848}


def read_train_log(tag):
    it, ps = [], []
    with open(os.path.join(RES, f"{tag}_train_log.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            it.append(int(r["iter"])); ps.append(float(r["train_psnr"]))
    return np.array(it), np.array(ps)


def read_val(tag):
    va, vp, vs = [], [], []
    p = os.path.join(RES, f"{tag}_val_history.csv")
    if not os.path.exists(p):
        return va, vp, vs
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            va.append(int(r["iter"])); vp.append(float(r["psnr"])); vs.append(float(r["ssim"]))
    return va, vp, vs


def main():
    os.makedirs(FIG, exist_ok=True)
    i1, p1 = read_train_log(LEG1)
    i2, p2 = read_train_log(LEG2)
    tr_it = np.concatenate([i1, i2])
    tr_ps = np.concatenate([p1, p2])
    k = 8
    ker = np.ones(k) / k
    tr_smooth = np.convolve(tr_ps, ker, mode="valid")
    tr_x = tr_it[k - 1:]

    va1, vp1, vs1 = read_val(LEG1)
    vam, vpm, vsm = read_val(LEG_MID)
    va2, vp2, vs2 = read_val(LEG2)
    # keep only the 15k point from the crashed leg; leg2 starts at 20k
    mid_keep = [(a, b, c) for a, b, c in zip(vam, vpm, vsm) if a == 15000]
    va = va1 + [x[0] for x in mid_keep] + va2
    vp = vp1 + [x[1] for x in mid_keep] + vp2
    vs = vs1 + [x[2] for x in mid_keep] + vs2

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=130)
    ax = axes[0]
    ax.scatter(tr_it, tr_ps, s=4, alpha=0.15, color="tab:blue", label="train patch PSNR (per log)")
    ax.plot(tr_x, tr_smooth, color="tab:blue", lw=1.8, label=f"train patch PSNR ({k}-point mean)")
    ax.plot(va, vp, "o-", color="tab:red", lw=1.8, ms=5, label="SIDD val PSNR (1280 crops)")
    for it, v in zip(va, vp):
        ax.annotate(f"{v:.2f}", (it, v), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7.5, color="tab:red")
    ax.axvline(10000, color="gray", ls=":", lw=0.9)
    ax.axvline(15000, color="gray", ls=":", lw=0.9)
    ax.text(10000, 24.4, " leg1 end 10k", fontsize=7, color="gray")
    ax.text(15000, 24.4, " crash/resume 15k", fontsize=7, color="gray")
    ax.axhline(REF["official_w32_psnr"], ls="--", lw=1.1, color="tab:green",
               label=f"official width32 200k: {REF['official_w32_psnr']:.2f}")
    ax.axhline(REF["paper_w64_psnr"], ls=":", lw=1.1, color="tab:purple",
               label=f"paper width64: {REF['paper_w64_psnr']:.2f}")
    ax.axhline(REF["raw_psnr"], ls="-.", lw=1.0, color="gray", label=f"RAW input: {REF['raw_psnr']:.2f}")
    ax.set_xlabel("iteration"); ax.set_ylabel("PSNR (dB)")
    ax.set_title("NAFNet width32, bs8, 10k -> 50k iter (resumed), RTX 4070\n"
                 "leg1 47.5 min + leg2 2h39m; val = SIDD 1280 crops")
    ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    ax.plot(va, vs, "s-", color="tab:orange", lw=1.8, ms=5, label="SIDD val SSIM")
    for it, v in zip(va, vs):
        ax.annotate(f"{v:.4f}", (it, v), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7.5, color="tab:orange")
    ax.axvline(10000, color="gray", ls=":", lw=0.9)
    ax.axvline(15000, color="gray", ls=":", lw=0.9)
    ax.axhline(REF["official_w32_ssim"], ls="--", lw=1.1, color="tab:green",
               label=f"official width32: {REF['official_w32_ssim']:.4f}")
    ax.axhline(REF["paper_w64_ssim"], ls=":", lw=1.1, color="tab:purple",
               label=f"paper width64: {REF['paper_w64_ssim']:.4f}")
    ax.axhline(REF["raw_ssim"], ls="-.", lw=1.0, color="gray", label=f"RAW input: {REF['raw_ssim']:.4f}")
    ax.set_xlabel("iteration"); ax.set_ylabel("SSIM (official 3D-Gaussian)")
    ax.set_title("Validation SSIM (1k/5k/10k/15k/20k/25k/30k/35k/40k/45k/50k)")
    ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out = os.path.join(FIG, "training_curve.png")
    fig.savefig(out)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
