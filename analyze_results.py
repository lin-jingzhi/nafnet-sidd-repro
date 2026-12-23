"""Per-image analysis for NAFNet SIDD reproduction.

Reads eval.py per-image CSVs (ours / official / raw baseline) and writes:
  D:\\DevEnv\\Runs\\results\\nafnet\\analysis_summary.json
  D:\\DevEnv\\Runs\\results\\nafnet\\<tag>_failure_stats.json
  D:\\DevEnv\\Runs\\figures\\nafnet\\per_image_analysis.png

Usage:
  python analyze_results.py
"""

import csv
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "_tmp", "mpl"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = r"D:\DevEnv\Runs\results\nafnet"
FIG = r"D:\DevEnv\Runs\figures\nafnet"
OURS = "nafnet_w32_bs8_it50k_seed10_r2_best"
OFFICIAL = "official_nafnet_w32"
RAW = "raw_baseline"
BINS = [(0, 20, "<20"), (20, 25, "20-25"), (25, 30, "25-30"),
        (30, 35, "30-35"), (35, 1e9, ">=35")]


def load(tag):
    p = os.path.join(RES, f"{tag}_per_image.csv")
    rows = []
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"key": r["key"], "psnr": float(r["psnr"]), "ssim": float(r["ssim"]),
                         "raw_psnr": float(r["raw_psnr"]), "raw_ssim": float(r["raw_ssim"])})
    return rows


def stats(tag, rows):
    psnr = np.array([r["psnr"] for r in rows])
    ssim = np.array([r["ssim"] for r in rows])
    raw_p = np.array([r["raw_psnr"] for r in rows])
    raw_s = np.array([r["raw_ssim"] for r in rows])
    gain = psnr - raw_p
    d = {
        "tag": tag, "n": len(rows),
        "psnr_mean": round(float(psnr.mean()), 4),
        "psnr_std": round(float(psnr.std(ddof=1)), 4),
        "psnr_min": round(float(psnr.min()), 4), "psnr_max": round(float(psnr.max()), 4),
        "psnr_median": round(float(np.median(psnr)), 4),
        "ssim_mean": round(float(ssim.mean()), 4),
        "ssim_std": round(float(ssim.std(ddof=1)), 4),
        "gain_psnr_mean": round(float(gain.mean()), 4),
        "gain_psnr_median": round(float(np.median(gain)), 4),
        "gain_psnr_std": round(float(gain.std(ddof=1)), 4),
        "gain_psnr_p05": round(float(np.percentile(gain, 5)), 4),
        "gain_psnr_p95": round(float(np.percentile(gain, 95)), 4),
        "gain_psnr_min": round(float(gain.min()), 4),
        "gain_psnr_max": round(float(gain.max()), 4),
        "neg_gain_count": int((gain < 0).sum()),
        "neg_gain_rate_pct": round(float(100.0 * (gain < 0).mean()), 3),
        "neg_ssim_gain_count": int((ssim - raw_s < 0).sum()),
        "psnr_lt_30_count": int((psnr < 30).sum()),
        "psnr_lt_35_count": int((psnr < 35).sum()),
        "worst10_by_gain": [
            {"key": rows[i]["key"], "psnr": round(float(psnr[i]), 3),
             "raw_psnr": round(float(raw_p[i]), 3), "gain": round(float(gain[i]), 3)}
            for i in np.argsort(gain)[:10]],
        "best10_by_gain": [
            {"key": rows[i]["key"], "psnr": round(float(psnr[i]), 3),
             "raw_psnr": round(float(raw_p[i]), 3), "gain": round(float(gain[i]), 3)}
            for i in np.argsort(gain)[-10:][::-1]],
        "by_raw_psnr_bin": [],
    }
    for lo, hi, name in BINS:
        m = (raw_p >= lo) & (raw_p < hi)
        if m.sum() == 0:
            d["by_raw_psnr_bin"].append({"bin": name, "n": 0})
            continue
        d["by_raw_psnr_bin"].append({
            "bin": name, "n": int(m.sum()),
            "pct": round(float(100.0 * m.mean()), 2),
            "psnr_mean": round(float(psnr[m].mean()), 4),
            "raw_psnr_mean": round(float(raw_p[m].mean()), 4),
            "gain_mean": round(float(gain[m].mean()), 4),
            "gain_min": round(float(gain[m].min()), 4),
            "neg_gain_count": int((gain[m] < 0).sum()),
        })
    return d


def main():
    os.makedirs(FIG, exist_ok=True)
    ours = load(OURS)
    off = load(OFFICIAL)
    keys = [r["key"] for r in ours]
    assert keys == [r["key"] for r in off], "key order mismatch"
    s_ours = stats(OURS, ours)
    s_off = stats(OFFICIAL, off)
    diff = np.array([r["psnr"] for r in ours]) - np.array([r["psnr"] for r in off])
    paired = {
        "n": len(keys),
        "psnr_ours_minus_official_mean": round(float(diff.mean()), 4),
        "psnr_diff_min": round(float(diff.min()), 4),
        "psnr_diff_max": round(float(diff.max()), 4),
        "ours_better_psnr_count": int((diff > 0).sum()),
        "ours_better_psnr_pct": round(float(100.0 * (diff > 0).mean()), 2),
        "ours_worse_psnr_count": int((diff < 0).sum()),
        "within_0.5db_count": int((np.abs(diff) <= 0.5).sum()),
    }
    summary = {"ours": s_ours, "official_width32": s_off, "paired_ours_vs_official": paired}
    with open(os.path.join(RES, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    for tag, s in ((OURS, s_ours), (OFFICIAL, s_off)):
        with open(os.path.join(RES, f"{tag}_failure_stats.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False, indent=2)

    o_p = np.array([r["psnr"] for r in ours]); o_g = o_p - np.array([r["raw_psnr"] for r in ours])
    f_p = np.array([r["psnr"] for r in off]); f_g = f_p - np.array([r["raw_psnr"] for r in off])
    raw_p = np.array([r["raw_psnr"] for r in ours])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=130)
    ax = axes[0]
    bins = np.linspace(-2, 22, 49)
    ax.hist(o_g, bins=bins, alpha=0.65, label=f"ours 50k it (mean {o_g.mean():.2f})")
    ax.hist(f_g, bins=bins, alpha=0.45, label=f"official w32 (mean {f_g.mean():.2f})")
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("PSNR gain over noisy input (dB)")
    ax.set_ylabel("images")
    ax.set_title("Per-image PSNR gain (n=1280)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(f_p, o_p, s=6, alpha=0.35)
    lo, hi = min(f_p.min(), o_p.min()) - 0.2, max(f_p.max(), o_p.max()) + 0.2
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("official width32 per-image PSNR (dB)")
    ax.set_ylabel("ours 50k per-image PSNR (dB)")
    ax.set_title(f"Paired: ours better on {paired['ours_better_psnr_count']}/1280, mean diff {diff.mean():+.3f} dB")
    ax = axes[2]
    names = [b[2] for b in BINS]
    x = np.arange(len(names))

    def _bget(s, name, field):
        for b in s["by_raw_psnr_bin"]:
            if b["bin"] == name:
                return b.get(field, 0.0)
        return 0.0

    og = [_bget(s_ours, n, "gain_mean") for n in names]
    fg = [_bget(s_off, n, "gain_mean") for n in names]
    cnt = [_bget(s_ours, n, "n") for n in names]
    w = 0.38
    ax.bar(x - w / 2, og, w, label="ours 50k")
    ax.bar(x + w / 2, fg, w, label="official w32")
    for i, c in enumerate(cnt):
        ax.text(i, max(og[i], fg[i]) + 0.2, f"n={c}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_xlabel("input quality bin (noisy PSNR, dB)")
    ax.set_ylabel("mean PSNR gain (dB)")
    ax.set_title("Gain by input-quality bin")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "per_image_analysis.png"))
    plt.close(fig)
    print(json.dumps({"ours": {k: s_ours[k] for k in ("psnr_mean", "ssim_mean", "gain_psnr_mean", "gain_psnr_median", "neg_gain_count", "neg_gain_rate_pct")},
                      "official": {k: s_off[k] for k in ("psnr_mean", "ssim_mean", "gain_psnr_mean", "neg_gain_count", "neg_gain_rate_pct")},
                      "paired": paired}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
