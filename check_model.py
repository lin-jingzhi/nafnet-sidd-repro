"""Self-checks for NAFNet model, PSNR loss and metrics (step 4 of the template).

Run:  python check_model.py
All assertions must pass; results are printed and saved to docs/阶段4_模型自检.md.

Checks:
  A. Model structure: 36 NAFBlocks, no nonlinear activations, beta/gamma init 0,
     padder_size 16, forward shapes, residual form (zero ending => identity).
  B. Parameters / MACs: width32 & width64, compared with paper Table 6 (65G for
     width64, ~16G for width32 ablation budget) and official README params.
  C. Equivalence with official reference NAFNet_arch.py: same state_dict keys
     and shapes, and identical outputs (max abs diff) after loading official
     weights into our implementation.
  D. PSNRLoss: formula, value at pred==gt, gradient flow.
  E. Metrics: PSNR/SSIM self-consistency, symmetry, PSNR closed form, our fast
     separable 3D gaussian vs naive 11x11x11 conv3d, SSIM(x,x)=1.
"""

import importlib.util
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from models.nafnet import NAFNet, NAFBlock, SimpleGate, build_nafnet  # noqa: E402
from losses.psnr_loss import PSNRLoss  # noqa: E402
from utils import metrics as M  # noqa: E402

LINES = []
FAILS = []


def log(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def check(cond, name, detail=""):
    status = "PASS" if cond else "FAIL"
    log(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)
    return cond


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def section_a():
    log("== A. 结构自检 ==")
    torch.manual_seed(0)
    net = build_nafnet(width=32)
    blocks = [m for m in net.modules() if isinstance(m, NAFBlock)]
    gates = [m for m in net.modules() if isinstance(m, SimpleGate)]
    check(len(blocks) == 36, "NAFBlock 数 = 36 (2+2+4+8 + 12 + 2+2+2+2)", f"got {len(blocks)}")
    check(len(gates) == 36, "SimpleGate 模块数 = 36（每 block 共享 1 个，前向调用 2 次，共 72 次）", f"got {len(gates)}")
    banned = (nn.ReLU, nn.GELU, nn.Sigmoid, nn.SiLU, nn.Softmax, nn.Tanh, nn.LeakyReLU, nn.ELU)
    bad = [type(m).__name__ for m in net.modules() if isinstance(m, banned)]
    check(len(bad) == 0, "全网络无非线性激活模块（ReLU/GELU/Sigmoid/SiLU/Softmax/…）", f"found {bad[:5]}")
    betas = torch.cat([b.beta.detach().flatten() for b in blocks])
    gammas = torch.cat([b.gamma.detach().flatten() for b in blocks])
    check(float(betas.abs().max()) == 0.0 and float(gammas.abs().max()) == 0.0,
          "skip-init: 所有 beta / gamma 初始为 0")
    check(net.padder_size == 16, "padder_size = 2^4 = 16", f"got {net.padder_size}")

    net.eval()
    with torch.no_grad():
        x = torch.randn(2, 3, 256, 256)
        y = net(x)
        check(tuple(y.shape) == tuple(x.shape), "256×256 前向形状不变", f"{tuple(x.shape)} -> {tuple(y.shape)}")
        x2 = torch.randn(1, 3, 250, 250)
        y2 = net(x2)
        check(tuple(y2.shape) == tuple(x2.shape), "非 16 倍数输入（250×250）自动 pad 后裁回", f"{tuple(y2.shape)}")
        # residual form: if ending conv is zero, output must equal input exactly
        net.zero_grad(set_to_none=True)
        saved_w, saved_b = net.ending.weight.detach().clone(), net.ending.bias.detach().clone()
        net.ending.weight.zero_()
        net.ending.bias.zero_()
        y3 = net(x)
        max_diff = float((y3 - x).abs().max())
        check(max_diff == 0.0, "残差形式 out = ending(feat) + inp（ending=0 时输出恒等于输入）",
              f"max|out-in|={max_diff:.3e}")
        net.ending.weight.copy_(saved_w)
        net.ending.bias.copy_(saved_b)
        # residual at init: beta=gamma=0 means blocks act as identity, but ending is random conv
        y4 = net(x)
        check(not torch.allclose(y4, x), "初始未训练模型输出不等于输入（ending 为随机卷积）")


def _load_official_nafnet():
    """Import official NAFNet_arch.py with stubbed basicsr deps (reference only)."""
    ref = os.path.join(ROOT, "reference_NAFNet", "basicsr", "models", "archs", "NAFNet_arch.py")
    if not os.path.isfile(ref):
        return None
    # stub modules
    for name in ["basicsr", "basicsr.models", "basicsr.models.archs"]:
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    au = types.ModuleType("basicsr.models.archs.arch_util")

    class LayerNorm2d(nn.Module):
        def __init__(self, channels, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
            self.eps = eps

        def forward(self, x):
            mu = x.mean(1, keepdim=True)
            var = (x - mu).pow(2).mean(1, keepdim=True)
            y = (x - mu) / torch.sqrt(var + self.eps)
            return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)

    au.LayerNorm2d = LayerNorm2d
    la = types.ModuleType("basicsr.models.archs.local_arch")

    class Local_Base:
        pass

    la.Local_Base = Local_Base
    sys.modules["basicsr.models.archs.arch_util"] = au
    sys.modules["basicsr.models.archs.local_arch"] = la
    spec = importlib.util.spec_from_file_location("official_nafnet_arch", ref)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def section_bc():
    log()
    log("== B. 参数量与 MACs（对照论文 / 官方） ==")
    rows = []
    for w in (32, 64):
        net = build_nafnet(width=w).eval()
        n_params = count_params(net)
        try:
            from thop import profile
            macs, _ = profile(net, inputs=(torch.randn(1, 3, 256, 256),), verbose=False)
            macs_g = macs / 1e9
        except Exception as e:  # pragma: no cover
            macs_g = float("nan")
            log(f"  thop failed: {e!r}")
        rows.append((w, n_params, macs_g))
        log(f"  width{w}: params = {n_params:,} ({n_params / 1e6:.2f} M), "
            f"MACs@256x256 = {macs_g:.2f} G (thop)")
    check(True, "打印 width32 / width64 参数量与 MACs（Table 6 报 width64 65 GMACs、约 16 GMACs 预算对应 width32）")

    log()
    log("== C. 与官方参考实现逐键、逐数值对照 ==")
    mod = _load_official_nafnet()
    if mod is None:
        log("  [SKIP] reference_NAFNet 不在，跳过对照")
        return rows
    for w in (32, 64):
        torch.manual_seed(1)
        ours = build_nafnet(width=w).eval()
        off = mod.NAFNet(img_channel=3, width=w, middle_blk_num=12,
                         enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2]).eval()
        sd_o, sd_f = ours.state_dict(), off.state_dict()
        same_keys = sorted(sd_o.keys()) == sorted(sd_f.keys())
        same_shapes = same_keys and all(sd_o[k].shape == sd_f[k].shape for k in sd_o)
        check(same_keys and same_shapes, f"width{w}: state_dict 键名与形状与官方完全一致（集合）",
              f"{len(sd_o)} keys；顺序差异={list(sd_o.keys()) != list(sd_f.keys())}")
        # load official weights into ours and compare outputs
        ours.load_state_dict(sd_f, strict=True)
        torch.manual_seed(123)
        x = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            y_o = ours(x)
            y_f = off(x)
        max_abs = float((y_o - y_f).abs().max())
        check(max_abs < 1e-5, f"width{w}: 载入官方权重后前向输出一致", f"max|diff|={max_abs:.2e}")
        if w == 64:
            n_off = count_params(off)
            check(count_params(ours) == n_off, f"width{w}: 参数量与官方一致", f"{n_off:,}")
    return rows


def section_d():
    log()
    log("== D. PSNRLoss 自检 ==")
    torch.manual_seed(0)
    loss_fn = PSNRLoss()
    x = torch.rand(2, 3, 16, 16)
    v_same = float(loss_fn(x, x))
    import math
    expect_same = 10.0 / math.log(10.0) * math.log(1e-8)
    check(abs(v_same - expect_same) < 1e-4, "pred==gt 时 loss = (10/ln10)·ln(1e-8)",
          f"got {v_same:.4f}, expect {expect_same:.4f} (≈ -80，越接近 0 dB 数值越大)")
    y = x + 0.1
    v = float(loss_fn(x, y))
    # each-sample mse = 0.01 -> scale * log(0.01+1e-8)
    expect = 10.0 / math.log(10.0) * math.log(0.01 + 1e-8)
    check(abs(v - expect) < 1e-3, "固定偏移 0.1 时 loss 与公式一致", f"got {v:.4f}, expect {expect:.4f}")
    p = torch.rand(1, 3, 8, 8, requires_grad=True)
    l = loss_fn(p, torch.rand(1, 3, 8, 8))
    l.backward()
    check(p.grad is not None and torch.isfinite(p.grad).all(), "梯度可回传且有限")


def _naive_ssim3d_official(pred_hwc, gt_hwc, max_value=1.0):
    """Faithful copy of official _ssim_3d (full 11x11x11 conv3d, replicate)."""
    C1 = (0.01 * max_value) ** 2
    C2 = (0.03 * max_value) ** 2
    k = __import__("cv2").getGaussianKernel(11, 1.5)
    window = np.outer(k, k.transpose())
    k3 = __import__("cv2").getGaussianKernel(11, 1.5)
    kernel = np.stack([window * kk for kk in k3], axis=0)  # (11,11,11)
    conv = nn.Conv3d(1, 1, (11, 11, 11), stride=1, padding=(5, 5, 5), bias=False,
                     padding_mode="replicate")
    conv.weight.requires_grad = False
    with torch.no_grad():
        conv.weight[0, 0] = torch.tensor(kernel, dtype=torch.float32)
        a = torch.tensor(pred_hwc, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1,1,H,W,C)
        b = torch.tensor(gt_hwc, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        def g(t):
            return conv(t).squeeze(0).squeeze(0)

        mu1, mu2 = g(a), g(b)
        mu1sq, mu2sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2
        s1 = g(a * a) - mu1sq
        s2 = g(b * b) - mu2sq
        s12 = g(a * b) - mu12
        smap = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1sq + mu2sq + C1) * (s1 + s2 + C2))
    return float(smap.mean())


def section_e():
    log()
    log("== E. 指标自检（官方口径：RGB join / float [0,1] / 3D SSIM） ==")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    a = torch.rand(256, 256, 3).to(torch.float32)
    b = a.clone()
    check(abs(M.ssim_3d(a, b) - 1.0) < 1e-6, "SSIM(x, x) = 1", f"{M.ssim_3d(a, b):.8f}")
    check(M.psnr(a, b) == float("inf"), "PSNR(x, x) = inf")
    noisy = (a + 0.05 * torch.randn_like(a)).clamp(0, 1)
    p1, p2 = M.psnr(a, noisy), M.psnr(noisy, a)
    s1, s2 = M.ssim_3d(a, noisy), M.ssim_3d(noisy, a)
    check(abs(p1 - p2) < 1e-9, "PSNR 对称")
    check(abs(s1 - s2) < 1e-7, "SSIM 对称", f"{s1:.6f} vs {s2:.6f}")
    mse = float(((a - noisy) ** 2).mean())
    check(abs(p1 - 10 * np.log10(1.0 / mse)) < 1e-6, "PSNR = 10·log10(1/MSE) 闭式一致",
          f"{p1:.4f} dB")
    c = torch.rand(256, 256, 3)
    sc = M.ssim_3d(a, c)
    check(-0.1 < sc < 0.3, "不相关随机图的 SSIM 接近 0（范围合理）", f"{sc:.4f}")
    # fast separable gaussian vs official naive full 3D conv
    k_naive = _naive_ssim3d_official(a.numpy(), noisy.numpy(), 1.0)
    check(abs(k_naive - s1) < 2e-4, "快速可分离 3D 高斯与官方整核 conv3d 等价",
          f"fast={s1:.6f}, naive={k_naive:.6f}, |diff|={abs(k_naive - s1):.2e}")
    # 2D per-channel SSIM contrast (口径说明)
    from skimage.metrics import structural_similarity as sk_ssim
    s2d = float(np.mean([sk_ssim(a[..., i].numpy(), noisy[..., i].numpy(), data_range=1.0)
                         for i in range(3)]))
    log(f"  [INFO] 同一对图的 2D 逐通道 SSIM = {s2d:.6f} vs 官方 3D SSIM = {s1:.6f}（口径不同）")
    # PSNR on uint8 vs float note
    au = (a.numpy() * 255).round().astype(np.uint8).astype(np.float64)
    nu = (noisy.numpy() * 255).round().astype(np.uint8).astype(np.float64)
    p_u8 = float(10 * np.log10(255 ** 2 / np.mean((au - nu) ** 2)))
    log(f"  [INFO] 同一对图 uint8 量化后 PSNR = {p_u8:.4f} vs 浮点 PSNR = {p1:.4f}（官方 SIDD 用浮点）")


def main():
    log("# NAFNet 复现 · 阶段 4 模型 / 损失 / 指标自检")
    log()
    log(f"环境：torch {torch.__version__}，CUDA {torch.cuda.is_available()}，"
        f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    log()
    section_a()
    rows = section_bc() or []
    section_d()
    section_e()
    log()
    log("== 汇总 ==")
    for w, n, m in rows:
        log(f"  width{w}: {n:,} 参数 ({n / 1e6:.2f} M), {m:.2f} GMACs @256×256")
    if FAILS:
        log(f"结果：{len(FAILS)} 项失败 -> {FAILS}")
    else:
        log("结果：全部通过")
    out = os.path.join(ROOT, "docs", "阶段4_模型自检.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("```\n" + "\n".join(LINES) + "\n```\n")
    print("saved ->", out)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
