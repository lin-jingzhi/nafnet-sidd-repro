"""Evaluation metrics with the exact口径 of the official NAFNet SIDD configs.

Official test config (options/test/SIDD/*.yml):
    metrics: psnr {crop_border: 0, test_y_channel: false}
             ssim {crop_border: 0, test_y_channel: false}
    val.use_image: false  -> metrics are computed on float tensors in [0, 1]

PSNR: RGB joint MSE, 10*log10(1/MSE), per image then averaged over images.
SSIM: official `_ssim_3d`: 11x11x11 Gaussian (sigma=1.5, separable),
      replicate padding, computed jointly over RGB (H, W, C treated as a 3D
      volume), C1=(0.01*data_range)^2, C2=(0.03*data_range)^2, data_range=1.
      (This differs from per-channel 2D SSIM: e.g. MMagic reports 0.9253 vs
      official 0.9614 for the same NAFNet-SIDD-width64 checkpoint.)

Self-check: SSIM(x, x) == 1, PSNR(x, x) == inf; metrics are symmetric.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_GAUSS_CACHE = {}


def _gauss_1d(size=11, sigma=1.5, dtype=torch.float32):
    key = (size, sigma, str(dtype))
    if key not in _GAUSS_CACHE:
        k = cv2.getGaussianKernel(size, sigma).astype(np.float64).reshape(-1)
        _GAUSS_CACHE[key] = torch.from_numpy(k).to(dtype=dtype)
    return _GAUSS_CACHE[key]


def _filter_axis(hwc, axis, k):
    """1D gaussian along axis 0/1/2 of (H,W,C) tensor with replicate padding."""
    # conv3d input layout: (N=1, C=1, D=H, H=W, W=C)
    x = hwc.permute(2, 0, 1).unsqueeze(0).unsqueeze(0).contiguous()
    wshape = [1, 1, 1, 1, 1]
    wshape[2 + axis] = 11
    weight = k.view(wshape)
    if axis == 2:      # channel dim = last dim of conv input
        pads = (5, 5, 0, 0, 0, 0)
    elif axis == 1:    # width dim = second last
        pads = (0, 0, 5, 5, 0, 0)
    else:              # height dim = third last (D)
        pads = (0, 0, 0, 0, 5, 5)
    x = F.pad(x, pads, mode="replicate")
    out = F.conv3d(x, weight)
    return out.squeeze(0).squeeze(0).permute(1, 2, 0).contiguous()


def _gauss3d(hwc, dtype=torch.float32):
    k = _gauss_1d(11, 1.5, dtype).to(hwc.device)
    x = hwc.to(dtype)
    for axis in (0, 1, 2):
        x = _filter_axis(x, axis, k)
    return x


def ssim_3d(pred, gt, data_range=1.0):
    """Official 3D SSIM on (H,W,C) float tensor/array in [0, data_range]."""
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred)
    if isinstance(gt, np.ndarray):
        gt = torch.from_numpy(gt)
    pred = pred.to(torch.float32)
    gt = gt.to(torch.float32).to(pred.device)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    with torch.no_grad():
        mu1 = _gauss3d(pred)
        mu2 = _gauss3d(gt)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sigma1_sq = _gauss3d(pred * pred) - mu1_sq
        sigma2_sq = _gauss3d(gt * gt) - mu2_sq
        sigma12 = _gauss3d(pred * gt) - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean().item())


def psnr(pred, gt, data_range=1.0):
    """PSNR over all RGB elements for one image (HWC or CHW torch/numpy, float)."""
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().float().cpu().numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.detach().float().cpu().numpy()
    pred = np.asarray(pred).astype(np.float64)
    gt = np.asarray(gt).astype(np.float64)
    mse = np.mean((pred - gt) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))
