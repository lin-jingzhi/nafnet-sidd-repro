"""Build main_table_comparison.csv from eval summaries + paper/README reference values.

Reads:
  D:\\DevEnv\\Runs\\results\\nafnet\\raw_baseline_summary.json
  ...\\official_nafnet_w32_summary.json
  ...\\nafnet_w32_bs8_it10k_seed10_best_summary.json
  ...\\nafnet_w32_bs8_it50k_seed10_r2_best_summary.json
Writes:
  ...\\main_table_comparison.csv
"""

import csv
import json
import os

RES = r"D:\DevEnv\Runs\results\nafnet"


def J(n):
    with open(os.path.join(RES, n), encoding="utf-8") as f:
        return json.load(f)


def main():
    raw = J("raw_baseline_summary.json")
    off = J("official_nafnet_w32_summary.json")
    ours10 = J("nafnet_w32_bs8_it10k_seed10_best_summary.json")
    ours50 = J("nafnet_w32_bs8_it50k_seed10_r2_best_summary.json")
    rows = [
        ("论文 Table 6 · NAFNet width64 (400k)", "paper", 40.30, 0.962, None),
        ("官方 README · NAFNet-SIDD-width32 (200k)", "official_readme", 39.9672, 0.9599, None),
        ("官方 README · NAFNet-SIDD-width64 (400k)", "official_readme", 40.3045, 0.9614, None),
        ("官方 README · Baseline-width32", "official_readme", 39.8857, 0.9596, None),
        ("官方 README · Baseline-width64", "official_readme", 40.2970, 0.9617, None),
        ("本机 RAW 输入（noisy，1280 张）", "raw", raw["psnr"], raw["ssim"], None),
        ("本复现 · 官方 width32 权重复核", "official_reeval", off["psnr"], off["ssim"],
         (off["psnr"] - 39.9672, off["ssim"] - 0.9599)),
        ("本复现 · 自训 width32 10k iter bs8", "selftrain_10k", ours10["psnr"], ours10["ssim"],
         (ours10["psnr"] - 39.9672, ours10["ssim"] - 0.9599)),
        ("本复现 · 自训 width32 50k iter bs8（最终）", "selftrain_50k", ours50["psnr"], ours50["ssim"],
         (ours50["psnr"] - 39.9672, ours50["ssim"] - 0.9599)),
        ("本复现 · 自训 50k vs 论文 width64", "selftrain_50k_vs_paper", ours50["psnr"], ours50["ssim"],
         (ours50["psnr"] - 40.30, ours50["ssim"] - 0.962)),
    ]
    with open(os.path.join(RES, "main_table_comparison.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["row", "source", "psnr", "ssim", "diff_vs_ref_psnr", "diff_vs_ref_ssim"])
        for name, src, p, s, d in rows:
            w.writerow([name, src, p, s, "" if d is None else f"{d[0]:+.4f}",
                        "" if d is None else f"{d[1]:+.4f}"])
    print(open(os.path.join(RES, "main_table_comparison.csv"), encoding="utf-8-sig").read())


if __name__ == "__main__":
    main()
