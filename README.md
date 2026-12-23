# NAFNet 复现（SIDD sRGB 去噪）

复现 Chen, Chu, Zhang, Sun, *Simple Baselines for Image Restoration*, ECCV 2022（arXiv:2204.04676v4）的 **SIDD 去噪** 主结果与消融。按 2026-12-23 的《水下图像增强论文复现 · 通用提示词》九步流程执行，文档在 `docs/`。

## 结果速览（2026-12-23，SIDD val 1280 张 256×256，官方口径）

| 对照 | PSNR | SSIM | 说明 |
|---|---|---|---|
| 论文 Table 6 · NAFNet width64（400k iter） | 40.30 | 0.962 | 未自训到该预算 |
| 官方 README · NAFNet-SIDD-width32（200k iter） | 39.9672 | 0.9599 | 参照值 |
| **本复现 · 官方 width32 权重复核** | **39.9663** | **0.9599** | 口径校验，差 −0.0009 / 0.0000；不是自训 |
| 本复现 · 自训 width32 10k iter / batch 8 / seed 10（第一段） | 39.2927 | 0.9554 | 47.5 min，欠训练（官方样本量 1/80），比官方 width32 低 0.6745 dB |
| **本复现 · 自训 width32 50k iter / batch 8（续训后最终）** | **39.6119** | **0.9578** | 续训 2h39m（15k 崩过一次损失 22 min），样本量 1/16，比官方 width32 低 0.3553 dB；45k→50k 仅 +0.017 dB 已进平台 |
| 本机 RAW 输入（noisy） | 23.6624 | 0.4848 | 自训 50k 增益 +15.9495 dB，负增益 0/1280 |

详细对照、偏差追因、逐图统计与未做清单见 `docs/复现报告.md`；训练与事故记录见 `docs/复现日志.md`；过程数据见 `docs/数据准备记录.md`；参数卡见 `docs/复现方案.md`。

## 目录

| 路径 | 内容 |
|---|---|
| `models/nafnet.py` | NAFNet（LayerNorm2d / SimpleGate / SCA / NAFBlock / U 形结构），与官方 `NAFNet_arch.py` 逐键一致 |
| `losses/psnr_loss.py` | 官方 PSNRLoss（`(10/ln10)·log(mse+1e-8)`） |
| `utils/metrics.py` | 官方口径 PSNR（RGB 联合 MSE，float [0,1]）与 3D-Gaussian SSIM（11³，replicate） |
| `utils/evaluation.py` | SIDD val LMDB 评估循环 |
| `utils/progress.py` | 进度 JSON 原子写（Windows 文件占用退避重试）+ UTF-8 日志 |
| `data/download_sidd.py` | ModelScope SIDD 多线程 Range 下载器（可断点续传） |
| `data/prepare_sidd.py` | val LMDB、train 裁剪 512（step 384）+ LMDB、manifest/哈希核对 |
| `data/sidd_dataset.py` | 成对 LMDB 数据集（训练随机裁 256×256，无翻转/旋转） |
| `check_model.py` | 结构 / 参数量 / MACs / 与官方前向等价 / 损失 / 指标自检 |
| `train.py` | 训练循环（AdamW + cosine + grad clip 0.01 + PSNRLoss，支持计时模式与断点续训、`--restart-schedule` 重排余弦、`--data-seed` 换裁剪顺序） |
| `eval.py` | 权重的 SIDD val 评估 / `--raw` RAW 基线，输出逐图 CSV 与 summary JSON |
| `analyze_results.py` / `make_training_curves.py` / `make_comparison.py` / `make_main_table.py` | 逐图分析、训练曲线、对比案例图、主表 CSV |
| `docs/` | 复现方案（参数卡）、决策记录、数据准备记录、模型自检、复现报告 |
| `results/` | 全部结果原始文件：逐图 PSNR/SSIM CSV、汇总 JSON、验证历史、训练日志、计时 |
| `figures/` | 训练曲线、逐图分析、对比案例、SIDD 样张 |
| `reference_NAFNet/` | 官方仓库只读参考（不进 git）；论文原文不随仓库分发，见 arXiv:2204.04676 |

## 权重下载

- **官方 width32 权重**（评测口径校验用，非自训）：ModelScope [`damo/cv_nafnet_image-denoise_sidd`](https://www.modelscope.cn/models/damo/cv_nafnet_image-denoise_sidd)，文件 `pytorch_model.pt`；在本仓库格式下 SIDD val = 39.9663 / 0.9599。
- **本复现自训 50k 权重 `best.pth`**（39.6119 / 0.9578）：见 [Releases · v1.0](https://github.com/lin-jingzhi/nafnet-sidd-repro/releases/tag/v1.0)
  - `best.pth`，116,828,981 字节，SHA256 `04d86e60a151864b1a626c188229462eda3610574259574780fb366b027b0d32`
  - 评测：`python eval.py --ckpt best.pth --width 32 --tag self50k_best`
- 数据集不随仓库分发：按上面「数据」一节的下载脚本从 ModelScope 获取。

> 说明：`docs/` 中的 `D://DevEnv//...` 是本机实验环境路径；仓库内 `results/` 对应 `Runs/results/nafnet/`，`figures/` 对应 `Runs/figures/nafnet/`。

## 数据

原始数据来自 ModelScope 数据集 [`huizheng/SIDD`](https://www.modelscope.cn/datasets/huizheng/SIDD)（MIT License，镜像自 SIDD 官方）：

- `test.zip`（293,490,775 B，SHA256 `46df2d88…`）：SIDD validation 1280 对 256×256 sRGB 裁剪 → `D:\DevEnv\Datasets\sidd\raw_test\test\{input_crops,target_crops}`
- `train.zip`（13,237,757,596 B）：SIDD-Medium sRGB 320 对整图 → 解压到 `raw_train/`，按官方 `sidd.py` 逻辑裁 512×512（step 384）→ `train/*.lmdb`
- 处理后的 LMDB：`D:\DevEnv\Datasets\sidd\val\{input,gt}_crops.lmdb`（1280 对）、`train\{input,gt}_crops.lmdb`（约 2.8 万对 512² 裁剪）
- 哈希、数量、重叠核对见 `D:\DevEnv\Datasets\sidd\manifest.json` 与 `docs/数据准备记录.md`

## 环境

已有 conda 环境 `uw-light`（`D:\DevEnv\conda-envs\uw-light\python.exe`，torch 2.14.1+cu126，RTX 4070 12GB），不重装 torch。2026-12-23 新增 `lmdb==3.0.0`、`pymupdf==2.3`（见 `requirements.txt` / `environment.yml`）。

## 命令

```bash
PY="D:/DevEnv/conda-envs/uw-light/python.exe"
cd D:/DevEnv/Projects/nafnet

# 0) 看板（先起这两个常驻进程，再跑 >2 分钟的任务）
$PY -u D:/DevEnv/Runs/logs/nafnet_status_gen.py
$PY -u -m http.server 8777 --bind 127.0.0.1 --directory D:/DevEnv/Runs/logs
# 浏览器打开 http://127.0.0.1:8777/nafnet_overview.html

# 1) 下载（可重入，Range 分块）
$PY -u data/download_sidd.py test.zip
$PY -u data/download_sidd.py train.zip --workers 12

# 2) 数据准备
$PY -u data/prepare_sidd.py val
$PY -u data/prepare_sidd.py train
$PY -u data/prepare_sidd.py manifest

# 3) 模型 / 损失 / 指标自检
$PY -u check_model.py

# 4) RAW 基线
$PY -u eval.py --raw

# 5) 先计时（示例：width32, batch 8, 120 iters）
$PY -u train.py --timing 120 --width 32 --batch-size 8 --tag timing_w32_bs8

# 6) 正式训练：第一段 10k（A 档，约 47 分钟）
$PY -u train.py --width 32 --batch-size 8 --total-iter 10000 \
  --val-freq 5000 --val-at-1000 1 --save-freq 5000 --log-freq 25 \
  --tag nafnet_w32_bs8_it10k_seed10

# 6b) 续训到 50k：从中间段 15,000 存档接续，重排 50k 余弦并换裁剪顺序（约 2h39m）
$PY -u train.py --width 32 --batch-size 8 --total-iter 50000 \
  --resume D:/DevEnv/Runs/checkpoints/nafnet/nafnet_w32_bs8_it50k_seed10/latest.pth \
  --restart-schedule --data-seed 12 --val-freq 5000 --save-freq 5000 --log-freq 25 \
  --tag nafnet_w32_bs8_it50k_seed10_r2

# 7) 评估（官方权重复核 / 自训 50k best / 逐图分析 + 图）
$PY -u eval.py --ckpt D:/DevEnv/Runs/checkpoints/nafnet/official/official_nafnet_sidd_width32.pth --width 32 --tag official_nafnet_w32
$PY -u eval.py --ckpt D:/DevEnv/Runs/checkpoints/nafnet/nafnet_w32_bs8_it50k_seed10_r2/best.pth --width 32 --tag nafnet_w32_bs8_it50k_seed10_r2_best
$PY -u analyze_results.py && $PY -u make_training_curves.py && $PY -u make_comparison.py && $PY -u make_main_table.py
```

## 产物位置

- 权重：`D:\DevEnv\Runs\checkpoints\nafnet\<tag>\best.pth`、`latest.pth`
- 结果：`D:\DevEnv\Runs\results\nafnet\`（逐图 CSV、summary JSON、计时 JSON、val history CSV、train log CSV）
- 图：`D:\DevEnv\Runs\figures\nafnet\`
- 日志与进度：`D:\DevEnv\Runs\logs\nafnet_*`
- 报告：`docs/复现报告.md`（见该文件）
