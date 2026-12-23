"""NAFNet SIDD training (single GPU), faithful to the official SIDD configs.

Official defaults (options/train/SIDD/NAFNet-width{32,64}.yml):
  AdamW(lr=1e-3, betas=(0.9, 0.9), weight_decay=0)
  CosineAnnealingLR(T_max=total_iter, eta_min=1e-7), stepped per iteration
  grad clip norm 0.01, PSNRLoss, patch 256x256, NO flip/rot
  width32: total_iter=200000, effective batch 32 (4 x 8 GPUs)
  width64: total_iter=400000, effective batch 64 (8 x 8 GPUs)
  seed 10, validate every 20000 iters (+ iter 1000) on SIDD val 1280 crops
  save checkpoint every 5000 iters

Examples:
  # timing run: measure s/iter + VRAM, extrapolate, no validation/ckpt
  python train.py --timing 120 --width 32 --batch-size 8 --tag timing_w32_bs8
  # real training
  python train.py --width 32 --batch-size 8 --total-iter 200000 --tag nafnet_w32_bs8_seed10
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data.sidd_dataset import SIDDPairDataset  # noqa: E402
from losses.psnr_loss import PSNRLoss  # noqa: E402
from models.nafnet import build_nafnet  # noqa: E402
from utils.evaluation import evaluate_lmdb  # noqa: E402
from utils.progress import write_progress, Logger, now_str  # noqa: E402

SIDD = r"D:\DevEnv\Datasets\sidd"
TRAIN_IN = os.path.join(SIDD, "train", "input_crops.lmdb")
TRAIN_GT = os.path.join(SIDD, "train", "gt_crops.lmdb")
VAL_IN = os.path.join(SIDD, "val", "input_crops.lmdb")
VAL_GT = os.path.join(SIDD, "val", "gt_crops.lmdb")
CKPT_ROOT = r"D:\DevEnv\Runs\checkpoints\nafnet"
RES_DIR = r"D:\DevEnv\Runs\results\nafnet"
LOG_DIR = r"D:\DevEnv\Runs\logs"

OFFICIAL = {
    32: {"total_iter": 200000, "eff_batch": 32},
    64: {"total_iter": 400000, "eff_batch": 64},
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=32, choices=[32, 64])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--total-iter", type=int, default=None,
                    help="default: official (200k w32 / 400k w64)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--betas", type=float, nargs=2, default=[0.9, 0.9])
    ap.add_argument("--eta-min", type=float, default=1e-7)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--val-freq", type=int, default=20000)
    ap.add_argument("--val-at-1000", type=int, default=1)
    ap.add_argument("--val-batch-size", type=int, default=8)
    ap.add_argument("--save-freq", type=int, default=5000)
    ap.add_argument("--log-freq", type=int, default=20)
    ap.add_argument("--timing", type=int, default=0, help="if >0: timing mode, run this many iters")
    ap.add_argument("--warmup-iters", type=int, default=10)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--restart-schedule", action="store_true",
                    help="with --resume: ignore checkpoint scheduler, rebuild cosine over the new "
                         "--total-iter positioned at the resumed iteration (for continuing training)")
    ap.add_argument("--data-seed", type=int, default=None,
                    help="seed for dataset crop RNG + DataLoader shuffle (default: same as --seed; "
                         "use a new value when resuming so the second leg sees fresh crop draws)")
    ap.add_argument("--deterministic", type=int, default=1)
    ap.add_argument("--milestone-freq", type=int, default=0)
    return ap.parse_args()


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def gpu_mem_mb():
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)


def build_model(width, device="cuda"):
    net = build_nafnet(width=width)
    return net.to(device)


def run_validation(model, tag, width, bs, iter_no, logger, prog_base, prog_tag, title,
                   epoch, total_iter, lr, started, best_psnr, best_ssim, best_iter,
                   val_hist_path, device, val_batch=8):
    """Validate on SIDD val 1280 crops; write progress JSON during eval.
    Returns (psnr, ssim, elapsed)."""
    t_val = time.time()
    last = {"t": 0.0}

    def cb(done, total, mp, ms):
        now = time.time()
        if now - last["t"] >= 0.8 or done == total:
            el = now - t_val
            payload = dict(prog_base)
            payload.update({
                "status": "running", "title": title, "stage": "val",
                "stage_label": f"验证集 {iter_no}（{done}/{total}）",
                "done": done, "total": total, "psnr": round(mp, 4), "ssim": round(ms, 4),
                "elapsed_s": round(now - started, 1),
                "val_eta_s": round(el / max(done, 1) * (total - done), 1),
            })
            write_progress(prog_tag, payload)
            last["t"] = now

    res = evaluate_lmdb(model=model, lq_lmdb=VAL_IN, gt_lmdb=VAL_GT, device=device,
                        batch_size=val_batch, compute_raw=False, progress_cb=cb)
    val_s = time.time() - t_val
    psnr, ssim = res["psnr"], res["ssim"]
    logger.log(f"VAL iter={iter_no} PSNR={psnr:.4f} SSIM={ssim:.4f} n={res['n']} val_sec={val_s:.1f}")
    # history csv
    new_file = not os.path.isfile(val_hist_path)
    with open(val_hist_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["iter", "psnr", "ssim", "lr", "elapsed_s", "time"])
        w.writerow([iter_no, f"{psnr:.6f}", f"{ssim:.6f}", f"{lr:.3e}",
                    f"{time.time() - started:.1f}", now_str()])
    return psnr, ssim, val_s


def main():
    args = parse_args()
    width = args.width
    timing = args.timing > 0
    off = OFFICIAL[width]
    total_iter = args.total_iter or off["total_iter"]
    if timing:
        total_iter = args.timing
    tag = args.tag or (f"timing_w{width}_bs{args.batch_size}" if timing
                       else f"nafnet_w{width}_seed{args.seed}")
    prog_tag = tag if timing else tag
    log_path = os.path.join(LOG_DIR, f"nafnet_{tag}_train.log")
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    logger = Logger(log_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seed_everything(args.seed, bool(args.deterministic))
    logger.log(f"START tag={tag} width={width} batch={args.batch_size} patch={args.patch_size} "
               f"total_iter={total_iter} lr={args.lr} betas={args.betas} eta_min={args.eta_min} "
               f"wd={args.weight_decay} clip={args.grad_clip} seed={args.seed} "
               f"timing={timing} deterministic={args.deterministic} device={device} "
               f"torch={torch.__version__}")

    model = build_model(width, device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.log(f"model NAFNet width{width}: params={n_params:,}")

    ds_seed = args.data_seed if args.data_seed is not None else args.seed
    ds = SIDDPairDataset(TRAIN_IN, TRAIN_GT, gt_size=args.patch_size, rng_seed=ds_seed)
    n_samples = len(ds)
    logger.log(f"train dataset: {n_samples} crops (512x512 LMDB), random crop {args.patch_size} "
               f"data_seed={ds_seed}")
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                    pin_memory=(device == "cuda"), drop_last=True,
                    persistent_workers=args.num_workers > 0,
                    prefetch_factor=args.prefetch if args.num_workers > 0 else None,
                    worker_init_fn=worker_init_fn,
                    generator=torch.Generator().manual_seed(ds_seed))

    loss_fn = PSNRLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=tuple(args.betas), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_iter, eta_min=args.eta_min)

    start_iter = 0
    best_psnr, best_ssim, best_iter = -1e9, 0.0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_iter = int(ck.get("iter", 0))
        best_psnr = float(ck.get("best_psnr", -1e9))
        best_ssim = float(ck.get("best_ssim", 0.0))
        best_iter = int(ck.get("best_iter", 0))
        if args.restart_schedule:
            # Treat the resumed run as one uninterrupted cosine over the new total_iter.
            # Use an explicit closed-form LambdaLR (CosineAnnealingLR's per-step form is
            # recursive, so it cannot be jumped to a mid-curve position). Iteration k>1
            # uses lr at step index k-1, so placing last_epoch at start_iter-1 makes the
            # first loop step land on index start_iter.
            # NB: optimizer state loaded above carries the old near-zero lr; LambdaLR takes
            # base_lrs from param_groups at construction, so restore the peak lr first.
            for g in optimizer.param_groups:
                g["lr"] = args.lr
            ratio = args.eta_min / args.lr

            def lr_lambda(ep, _ratio=ratio, _t=total_iter):
                return _ratio + (1.0 - _ratio) * 0.5 * (
                    1.0 + math.cos(math.pi * min(ep, _t) / _t))

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=[lr_lambda] * len(optimizer.param_groups))
            scheduler.last_epoch = max(start_iter - 1, 0)
            logger.log(f"scheduler: fresh cosine T_max={total_iter} base_lr={args.lr} "
                       f"eta_min={args.eta_min} positioned at iter {start_iter} "
                       f"(checkpoint scheduler ignored)")
        elif "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        logger.log(f"resumed from {args.resume} at iter={start_iter} best_psnr={best_psnr:.4f}")

    ckpt_dir = os.path.join(CKPT_ROOT, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    val_hist_path = os.path.join(RES_DIR, f"{tag}_val_history.csv")
    train_log_csv = os.path.join(RES_DIR, f"{tag}_train_log.csv")
    if not os.path.isfile(train_log_csv):
        with open(train_log_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["iter", "loss", "train_psnr", "lr", "step_s", "data_s",
                                    "elapsed_s", "gpu_mem_mb"])

    title = (f"计时 w{width} bs{args.batch_size}（{args.timing} iter）" if timing
             else f"训练 {tag} · w{width} bs{args.batch_size} patch{args.patch_size}"
                  + (f" · 从 {start_iter} 续训" if args.resume and not timing else ""))
    started = time.time()
    seg_t0 = started          # start of current speed-measure segment (reset after val)
    epoch = 0
    it_since_val = 0
    last_val_iter, last_val_psnr, last_val_ssim = -1, None, None

    def make_prog(stage="train", **extra):
        now = time.time()
        el = now - started
        seg_el = max(now - seg_t0, 1e-6)
        spd = it_since_val / seg_el if it_since_val > 0 else 0.0
        eta = (total_iter - cur_iter) / spd if spd > 0 else None
        p = {
            "status": "running", "title": title, "stage": stage,
            "stage_label": ("计时" if timing else "训练") if stage == "train" else "验证",
            "iter": cur_iter, "total_iter": total_iter,
            "epoch": epoch, "epochs": 0,
            "loss": round(avg_loss, 4) if avg_loss is not None else None,
            "train_psnr": round(-avg_loss, 3) if avg_loss is not None else None,
            "lr": lr,
            "best_psnr": round(best_psnr, 4) if best_psnr > -1e8 else None,
            "best_ssim": round(best_ssim, 4) if best_iter > 0 else None,
            "best_iter": best_iter if best_iter > 0 else None,
            "iters_per_epoch": n_samples // args.batch_size,
            "speed_text": f"{1.0 / last_step if last_step and last_step > 0 else 0:.2f} it/s",
            "it_per_s": round(1.0 / last_step, 3) if last_step and last_step > 0 else None,
            "eta_s": round(eta, 1) if eta else None,
            "elapsed_s": round(el, 1),
            "gpu_mem_mb": gpu_mem_mb(),
            "progress": cur_iter / max(total_iter, 1),
        }
        p.update(extra)
        return p

    # training state
    cur_iter = start_iter
    avg_loss = None
    lr = optimizer.param_groups[0]["lr"]
    last_step = None
    loss_window = []
    iter_times, data_times = [], []

    # iterate dataloader repeatedly
    def batch_stream():
        nonlocal epoch
        while True:
            for b in dl:
                yield b
            epoch += 1

    stream = batch_stream()
    t_loop = time.time()
    t_data0 = time.time()
    batch = None
    try:
        batch = next(stream)
    except StopIteration:
        pass
    data_t = time.time() - t_data0

    while cur_iter < total_iter:
        # mirror official update_learning_rate: iter 1 keeps initial lr; step before forward for iter>1
        if cur_iter + 1 > 1:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        cur_iter += 1
        t_step0 = time.time()
        lq = batch["lq"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        pred = model(lq)
        loss = loss_fn(pred, gt)
        loss.backward()
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        step_t = time.time() - t_step0
        loss_val = float(loss.detach().item())
        loss_window.append(loss_val)
        it_since_val += 1
        last_step = step_t

        # prefetch next batch measurement (data wait counted separately)
        td0 = time.time()
        batch = next(stream)
        data_t = time.time() - td0

        if timing and cur_iter > args.warmup_iters:
            iter_times.append(step_t)
            data_times.append(data_t)

        if cur_iter % args.log_freq == 0 or cur_iter == 1:
            avg10 = float(np.mean(loss_window[-args.log_freq:]))
            el = time.time() - started
            spd = it_since_val / max(el, 1e-6)
            logger.log(f"iter {cur_iter}/{total_iter} lr={lr:.3e} loss={loss_val:.4f} "
                       f"avg={avg10:.4f} (psnr~{-avg10:.2f}) step={step_t * 1000:.0f}ms "
                       f"data={data_t * 1000:.0f}ms spd={spd:.2f}it/s mem={gpu_mem_mb():.0f}MB")
            with open(train_log_csv, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([cur_iter, f"{loss_val:.6f}", f"{-loss_val:.4f}",
                                        f"{lr:.3e}", f"{step_t:.4f}", f"{data_t:.4f}",
                                        f"{el:.1f}", f"{gpu_mem_mb():.1f}"])

        avg_loss = float(np.mean(loss_window[-args.log_freq:])) if loss_window else None

        # progress json (every iter is cheap enough: atomic write ~1ms; do every 2 iters or 0.8s)
        if cur_iter % 2 == 0 or cur_iter == total_iter or (not timing and cur_iter <= 3):
            write_progress(prog_tag, make_prog("train"))

        if timing:
            continue

        # validation
        do_val = ((args.val_freq and cur_iter % args.val_freq == 0)
                  or (args.val_at_1000 and cur_iter == 1000))
        if do_val:
            prog_base = make_prog("val")
            psnr, ssim, _ = run_validation(
                model, tag, width, args.batch_size, cur_iter, logger, prog_base, prog_tag,
                title, epoch, total_iter, lr, started, best_psnr, best_ssim, best_iter,
                val_hist_path, device, args.val_batch_size)
            model.train()
            if psnr > best_psnr:
                best_psnr, best_ssim, best_iter = psnr, ssim, cur_iter
                torch.save({"model": model.state_dict(), "iter": cur_iter, "psnr": psnr,
                            "ssim": ssim, "best_psnr": best_psnr, "best_ssim": best_ssim,
                            "best_iter": best_iter, "config": vars(args)}, 
                           os.path.join(ckpt_dir, "best.pth"))
                logger.log(f"NEW BEST iter={cur_iter} PSNR={psnr:.4f} SSIM={ssim:.4f} -> best.pth")
            last_val_iter, last_val_psnr, last_val_ssim = cur_iter, psnr, ssim
            # reset speed measurement segment after validation (started stays fixed)
            seg_t0 = time.time()
            it_since_val = 0

        # checkpoint
        if args.save_freq and cur_iter % args.save_freq == 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "iter": cur_iter,
                        "best_psnr": best_psnr, "best_ssim": best_ssim,
                        "best_iter": best_iter, "config": vars(args)},
                       os.path.join(ckpt_dir, "latest.pth"))
            ms = os.path.join(ckpt_dir, f"ckpt_{cur_iter:07d}.pth")
            if args.milestone_freq and cur_iter % args.milestone_freq == 0:
                torch.save({"model": model.state_dict(), "iter": cur_iter,
                            "psnr": None, "config": vars(args)}, ms)
            logger.log(f"saved latest.pth @ iter {cur_iter}")

    elapsed = time.time() - started
    if timing:
        it = np.array(iter_times, dtype=np.float64)
        if len(it) == 0:
            it = np.array([last_step])
        s_mean, s_med = float(it.mean()), float(np.median(it))
        p10, p90 = float(np.percentile(it, 10)), float(np.percentile(it, 90))
        peak_alloc = gpu_mem_mb()
        peak_reserved = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1) if device == "cuda" else 0
        ext = {}
        for w, o in OFFICIAL.items():
            ext[f"w{w}"] = {
                "official_total_iter": o["total_iter"], "official_eff_batch": o["eff_batch"],
                "hours_at_official_iters_same_bs": round(o["total_iter"] * s_mean / 3600, 2),
                "hours_same_samples_as_official_same_bs": round(
                    o["total_iter"] * (o["eff_batch"] / args.batch_size) * s_mean / 3600, 2),
            }
        summary = {
            "tag": tag, "width": width, "batch_size": args.batch_size, "patch_size": args.patch_size,
            "timing_iters": int(len(it)), "warmup_iters": args.warmup_iters,
            "s_per_iter_mean": round(s_mean, 4), "s_per_iter_median": round(s_med, 4),
            "s_per_iter_p10": round(p10, 4), "s_per_iter_p90": round(p90, 4),
            "samples_per_s": round(args.batch_size / s_mean, 2),
            "data_wait_mean_s": round(float(np.mean(data_times)) if data_times else 0.0, 4),
            "step_s_min": round(float(it.min()), 4), "step_s_max": round(float(it.max()), 4),
            "peak_alloc_mb": peak_alloc, "peak_reserved_mb": peak_reserved,
            "deterministic": bool(args.deterministic), "num_workers": args.num_workers,
            "elapsed_s": round(elapsed, 1), "timestamp": now_str(),
            "extrapolation": ext,
            "note": ("hours_at_official_iters_same_bs: 按相同 batch 连续跑完官方迭代数所需小时；"
                     "hours_same_samples_as_official_same_bs: 按与官方等效 batch 缩放迭代数（同见样本数）"),
        }
        with open(os.path.join(RES_DIR, f"{tag}_timing.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        logger.log("TIMING " + json.dumps(summary, ensure_ascii=False))
        write_progress(prog_tag, {"status": "done", "title": title, "stage": "done",
                                  "done": total_iter, "total": total_iter, "pct": 100.0,
                                  "elapsed_s": round(elapsed, 1),
                                  "speed_text": f"{s_mean:.3f} s/iter",
                                  "gpu_mem_mb": peak_alloc,
                                  "message": f"{s_mean:.3f} s/iter, peak {peak_alloc:.0f} MB",
                                  "summary_json": f"{tag}_timing.json"})
        logger.close()
        return

    # final validation + latest ckpt (skip a duplicate if the last iter was just validated)
    if last_val_iter == cur_iter and last_val_psnr is not None:
        psnr, ssim = last_val_psnr, last_val_ssim
    else:
        prog_base = make_prog("val")
        psnr, ssim, _ = run_validation(model, tag, width, args.batch_size, cur_iter, logger,
                                       prog_base, prog_tag, title, epoch, total_iter, lr, started,
                                       best_psnr, best_ssim, best_iter, val_hist_path, device,
                                       args.val_batch_size)
    if psnr > best_psnr:
        best_psnr, best_ssim, best_iter = psnr, ssim, cur_iter
        torch.save({"model": model.state_dict(), "iter": cur_iter, "psnr": psnr,
                    "best_psnr": best_psnr, "best_ssim": best_ssim, "best_iter": best_iter,
                    "config": vars(args)}, os.path.join(ckpt_dir, "best.pth"))
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "iter": cur_iter,
                "best_psnr": best_psnr, "best_ssim": best_ssim, "best_iter": best_iter,
                "config": vars(args)}, os.path.join(ckpt_dir, "latest.pth"))
    summary = {"tag": tag, "width": width, "batch_size": args.batch_size,
               "total_iter": total_iter, "final_psnr": round(psnr, 4), "final_ssim": round(ssim, 4),
               "best_psnr": round(best_psnr, 4), "best_ssim": round(best_ssim, 4),
               "best_iter": best_iter, "elapsed_s": round(time.time() - started, 1),
               "peak_alloc_mb": gpu_mem_mb(), "timestamp": now_str()}
    with open(os.path.join(RES_DIR, f"{tag}_train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.log("FINISH " + json.dumps(summary, ensure_ascii=False))
    write_progress(prog_tag, {"status": "done", "title": title, "stage": "done",
                              "done": total_iter, "total": total_iter, "pct": 100.0,
                              "elapsed_s": round(time.time() - started, 1),
                              "best_psnr": round(best_psnr, 4), "best_ssim": round(best_ssim, 4),
                              "message": f"final PSNR {psnr:.4f} SSIM {ssim:.4f}; best {best_psnr:.4f}@{best_iter}"})
    logger.close()


if __name__ == "__main__":
    main()
