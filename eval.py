"""Evaluate a NAFNet checkpoint (or RAW baseline) on the SIDD validation LMDB.

Metrics follow the official NAFNet SIDD configs exactly:
  - float [0, 1], RGB joint PSNR; 11x11x11 3D-Gaussian SSIM (replicate padding)
  - per-image, then averaged over 1280 images
  - crop_border=0, test_y_channel=false, use_image=false

Examples:
  python eval.py --raw
  python eval.py --ckpt D:\\DevEnv\\Runs\\checkpoints\\nafnet\\<tag>\\best.pth --width 32 --tag <tag>
"""

import argparse
import csv
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data.sidd_dataset import SIDDPairDataset  # noqa: E402
from models.nafnet import build_nafnet  # noqa: E402
from utils.evaluation import evaluate_lmdb  # noqa: E402
from utils.progress import write_progress, now_str  # noqa: E402

SIDD = r"D:\DevEnv\Datasets\sidd"
VAL_IN = os.path.join(SIDD, "val", "input_crops.lmdb")
VAL_GT = os.path.join(SIDD, "val", "gt_crops.lmdb")
RES_DIR = r"D:\DevEnv\Runs\results\nafnet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args()
    assert args.raw or args.ckpt, "need --ckpt or --raw"

    os.makedirs(RES_DIR, exist_ok=True)
    tag = args.tag or ("raw_baseline" if args.raw else os.path.basename(os.path.dirname(args.ckpt)))
    prog_tag = f"eval_{tag}"
    title = "RAW 基线（noisy 输入）" if args.raw else f"评估 {tag}（SIDD val）"

    # verify val lmdb readable (opens keys)
    ds_check = SIDDPairDataset(VAL_IN, VAL_GT)
    n_total = len(ds_check) if args.max_images is None else min(len(ds_check), args.max_images)
    del ds_check

    model = None
    ckpt_info = {}
    if not args.raw:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model = build_nafnet(width=args.width)
        model.load_state_dict(sd, strict=True)
        model = model.cuda()
        if isinstance(ck, dict):
            ckpt_info = {k: ck[k] for k in ("iter", "psnr", "ssim", "best_psnr") if k in ck}
        del ck

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model is not None and device == "cpu":
        model = model.cpu()
    t0 = time.time()
    last = {"t": 0.0}

    def cb(done, total, mp, ms):
        now = time.time()
        if now - last["t"] >= 0.8 or done == total:
            el = now - t0
            eta = el / max(done, 1) * (total - done)
            write_progress(prog_tag, {
                "status": "running", "title": title, "stage": "eval",
                "done": done, "total": total,
                "psnr": round(mp, 4), "ssim": round(ms, 4),
                "speed_text": f"{done / max(el, 1e-3):.1f} 张/s",
                "elapsed_s": round(el, 1), "eta_s": round(eta, 1),
            })
            last["t"] = now

    res = evaluate_lmdb(model=model, lq_lmdb=VAL_IN, gt_lmdb=VAL_GT, device=device,
                        batch_size=args.batch_size, compute_raw=True,
                        progress_cb=cb, max_images=args.max_images)
    elapsed = time.time() - t0

    # save per-image CSV
    csv_path = os.path.join(RES_DIR, f"{tag}_per_image.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "psnr", "ssim", "raw_psnr", "raw_ssim"])
        for r in res["per_image"]:
            w.writerow([r["key"], f"{r['psnr']:.6f}", f"{r['ssim']:.6f}",
                        f"{r['raw_psnr']:.6f}", f"{r['raw_ssim']:.6f}"])

    summary = {
        "tag": tag, "ckpt": args.ckpt, "width": args.width if not args.raw else None,
        "iter": ckpt_info.get("iter"), "n": res["n"],
        "psnr": round(res["psnr"], 4), "ssim": round(res["ssim"], 4),
        "raw_psnr": round(res["raw_psnr"], 4), "raw_ssim": round(res["raw_ssim"], 4),
        "gain_psnr": round(res["psnr"] - res["raw_psnr"], 4),
        "elapsed_s": round(elapsed, 1),
        "per_image_csv": csv_path,
        "metric_note": "float [0,1] RGB joint PSNR; 3D 11x11x11 Gaussian SSIM (official NAFNet SIDD口径)",
        "timestamp": now_str(),
    }
    with open(os.path.join(RES_DIR, f"{tag}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    write_progress(prog_tag, {
        "status": "done", "title": title, "stage": "done",
        "done": res["n"], "total": res["n"], "pct": 100.0,
        "psnr": round(res["psnr"], 4), "ssim": round(res["ssim"], 4),
        "raw_psnr": round(res["raw_psnr"], 4), "raw_ssim": round(res["raw_ssim"], 4),
        "elapsed_s": round(elapsed, 1),
        "message": f"PSNR {res['psnr']:.4f} / SSIM {res['ssim']:.4f} (RAW {res['raw_psnr']:.4f} / {res['raw_ssim']:.4f})",
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
