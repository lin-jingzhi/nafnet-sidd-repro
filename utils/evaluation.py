"""Shared evaluation routine on SIDD LMDB pairs (official口径)."""

import torch
from torch.utils.data import DataLoader

from data.sidd_dataset import SIDDPairDataset
from utils import metrics as M


@torch.no_grad()
def evaluate_lmdb(model=None, lq_lmdb=None, gt_lmdb=None, device="cuda", batch_size=8,
                  compute_raw=False, progress_cb=None, max_images=None):
    """Evaluate model (or RAW input if model is None) on an LMDB pair set.

    Returns dict: n, psnr, ssim, [raw_psnr, raw_ssim], per_image list.
    Metrics on float [0,1] RGB tensors, exactly like official use_image=False.
    """
    ds = SIDDPairDataset(lq_lmdb, gt_lmdb, gt_size=None)
    n_total = len(ds) if max_images is None else min(len(ds), max_images)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                    drop_last=False)
    per_image = []
    sum_p = sum_s = sum_rp = sum_rs = 0.0
    done = 0
    if model is not None:
        model.eval()
    for batch in dl:
        lq = batch["lq"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)
        keys = batch["key"]
        if model is not None:
            out = model(lq)
        else:
            out = lq
        b = out.shape[0]
        for i in range(b):
            if done >= n_total:
                break
            o = out[i]
            g = gt[i]
            ps = M.psnr(o, g)
            ss = M.ssim_3d(o.permute(1, 2, 0), g.permute(1, 2, 0))
            row = {"key": keys[i], "psnr": ps, "ssim": ss}
            sum_p += ps
            sum_s += ss
            if compute_raw:
                l = lq[i]
                rp = M.psnr(l, g)
                rs = M.ssim_3d(l.permute(1, 2, 0), g.permute(1, 2, 0))
                row.update({"raw_psnr": rp, "raw_ssim": rs})
                sum_rp += rp
                sum_rs += rs
            per_image.append(row)
            done += 1
        if progress_cb is not None:
            progress_cb(done, n_total, sum_p / max(done, 1), sum_s / max(done, 1))
    res = {"n": done, "psnr": sum_p / max(done, 1), "ssim": sum_s / max(done, 1),
           "per_image": per_image}
    if compute_raw:
        res["raw_psnr"] = sum_rp / max(done, 1)
        res["raw_ssim"] = sum_rs / max(done, 1)
    return res
