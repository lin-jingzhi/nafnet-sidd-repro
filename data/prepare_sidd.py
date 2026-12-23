"""Build SIDD LMDB datasets for NAFNet reproduction.

Stages (mirroring official NAFNet scripts/data_preparation/sidd.py):
  val   : raw_test/test/{input_crops,target_crops}/*.png (1280 pairs, 256x256)
          -> val/input_crops.lmdb, val/gt_crops.lmdb  (keys = file stem)
  train : train.zip (SIDD-Medium sRGB, 320 noisy/GT full-res pairs)
          -> extract to raw_train/
          -> crop crop_size=512, step=384, thresh_size=0 (official logic)
          -> train/input_crops.lmdb, train/gt_crops.lmdb
             keys = {base}_s{index:03d}, e.g. 0052_SRGB_010_s001
Images are stored as PNG bytes in LMDB (same as official make_lmdb_from_imgs,
compression_level 3).

Usage:
  python data/prepare_sidd.py val
  python data/prepare_sidd.py train
  python data/prepare_sidd.py manifest
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from multiprocessing import Pool

import cv2
import lmdb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.progress import write_progress  # noqa: E402

ROOT = r"D:\DevEnv\Datasets\sidd"
RAW_TEST = os.path.join(ROOT, "raw_test", "test")
RAW_TRAIN = os.path.join(ROOT, "raw_train")
TRAIN_ZIP = os.path.join(ROOT, "train.zip")
CROP_SIZE = 512
STEP = 384
THRESH = 0
PNG_COMPRESSION = 3


def _md5_file(path, block=8 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha256_file(path, block=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- val
def build_val():
    tag = "sidd_val_lmdb"
    t0 = time.time()
    in_dir = os.path.join(RAW_TEST, "input_crops")
    gt_dir = os.path.join(RAW_TEST, "target_crops")
    lq_files = sorted(f for f in os.listdir(in_dir) if f.lower().endswith(".png"))
    gt_files = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(".png"))
    keys = [os.path.splitext(f)[0] for f in lq_files]
    assert keys == [os.path.splitext(f)[0] for f in gt_files], "val input/gt key mismatch"
    total = len(keys)
    out_dir = os.path.join(ROOT, "val")
    os.makedirs(out_dir, exist_ok=True)
    lq_lmdb = os.path.join(out_dir, "input_crops.lmdb")
    gt_lmdb = os.path.join(out_dir, "gt_crops.lmdb")

    env_lq = lmdb.open(lq_lmdb, map_size=2 * 1024 ** 3, readahead=False)
    env_gt = lmdb.open(gt_lmdb, map_size=2 * 1024 ** 3, readahead=False)
    try:
        with env_lq.begin(write=True) as t_lq, env_gt.begin(write=True) as t_gt:
            for i, key in enumerate(keys):
                with open(os.path.join(in_dir, lq_files[i]), "rb") as f:
                    t_lq.put(key.encode(), f.read())
                with open(os.path.join(gt_dir, gt_files[i]), "rb") as f:
                    t_gt.put(key.encode(), f.read())
                if (i + 1) % 100 == 0 or i + 1 == total:
                    el = time.time() - t0
                    write_progress(tag, {
                        "status": "running", "title": "SIDD val → LMDB（1280 对）",
                        "stage": "val_lmdb", "done": i + 1, "total": total,
                        "current": key, "elapsed_s": round(el, 1),
                        "speed_text": f"{(i + 1) / max(el, 1e-3):.0f} 张/s",
                        "eta_s": round(el / (i + 1) * (total - i - 1), 1),
                    })
    finally:
        env_lq.close()
        env_gt.close()
    write_progress(tag, {"status": "done", "title": "SIDD val → LMDB（1280 对）",
                         "stage": "done", "done": total, "total": total,
                         "pct": 100.0, "elapsed_s": round(time.time() - t0, 1),
                         "message": f"keys={total}"})
    print(f"val lmdb done: {total} keys -> {out_dir}")


# ------------------------------------------------------------------------- train
def _crop_positions(h, w, crop=CROP_SIZE, step=STEP, thresh=THRESH):
    hs = np.arange(0, h - crop + 1, step)
    if h - (hs[-1] + crop) > thresh:
        hs = np.append(hs, h - crop)
    ws = np.arange(0, w - crop + 1, step)
    if w - (ws[-1] + crop) > thresh:
        ws = np.append(ws, w - crop)
    return [int(v) for v in hs], [int(v) for v in ws]


def _process_pair(args):
    noisy_path, gt_path = args
    noisy = cv2.imread(noisy_path, cv2.IMREAD_UNCHANGED)
    gt = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
    if noisy is None or gt is None:
        raise RuntimeError(f"failed to read {noisy_path} / {gt_path}")
    assert noisy.ndim == 3 and noisy.dtype == np.uint8 and noisy.shape[2] == 3, \
        f"unexpected noisy format {noisy_path}: {noisy.shape} {noisy.dtype}"
    assert gt.shape == noisy.shape, f"shape mismatch {noisy_path}: {noisy.shape} vs {gt.shape}"
    h, w = noisy.shape[:2]
    hs, ws = _crop_positions(h, w)
    base = os.path.splitext(os.path.basename(noisy_path))[0].replace("_NOISY", "")
    items_in, items_gt = [], []
    idx = 0
    for x in hs:
        for y in ws:
            idx += 1
            key = f"{base}_s{idx:03d}".encode()
            for img, out in ((noisy, items_in), (gt, items_gt)):
                crop = np.ascontiguousarray(img[x:x + CROP_SIZE, y:y + CROP_SIZE])
                ok, enc = cv2.imencode(".png", crop,
                                       [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
                if not ok:
                    raise RuntimeError(f"png encode failed {key!r}")
                out.append((key, enc.tobytes()))
    return base, items_in, items_gt, (h, w, len(hs), len(ws))


def extract_train_zip(tag, t0):
    if not os.path.isfile(TRAIN_ZIP):
        raise FileNotFoundError(TRAIN_ZIP)
    os.makedirs(RAW_TRAIN, exist_ok=True)
    with zipfile.ZipFile(TRAIN_ZIP) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        total = len(members)
        done = 0
        for m in members:
            # keep path relative to archive root
            rel = m.filename.replace("\\", "/")
            if rel.startswith("/") or ".." in rel.split("/"):
                raise RuntimeError(f"unsafe zip member {rel}")
            dst = os.path.join(RAW_TRAIN, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isfile(dst) and os.path.getsize(dst) == m.file_size:
                done += 1
                continue
            with zf.open(m) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
            done += 1
            if done % 10 == 0 or done == total:
                el = time.time() - t0
                write_progress(tag, {
                    "status": "running", "title": "SIDD-Medium 训练集 → 512 裁剪 → LMDB",
                    "stage": "extract", "stage_label": "解压 train.zip",
                    "done": done, "total": total, "current": rel,
                    "elapsed_s": round(el, 1),
                })
    return total


def collect_pairs():
    noisy_list, gt_list = [], []
    for dirpath, _dn, fns in os.walk(RAW_TRAIN):
        for fn in fns:
            if fn.lower().endswith(".png") and "_NOISY" in fn:
                noisy_list.append(os.path.join(dirpath, fn))
    noisy_list.sort()
    pairs = []
    for np_ in noisy_list:
        gp = os.path.join(os.path.dirname(np_),
                          os.path.basename(np_).replace("_NOISY", "_GT"))
        if not os.path.isfile(gp):
            raise FileNotFoundError(f"no GT for {np_}")
        pairs.append((np_, gp))
    return pairs


def build_train():
    tag = "sidd_train_prepare"
    t0 = time.time()
    write_progress(tag, {"status": "running", "title": "SIDD-Medium 训练集 → 512 裁剪 → LMDB",
                         "stage": "extract", "stage_label": "解压 train.zip",
                         "done": 0, "total": 1, "elapsed_s": 0})
    extract_train_zip(tag, t0)
    pairs = collect_pairs()
    total = len(pairs)
    out_dir = os.path.join(ROOT, "train")
    os.makedirs(out_dir, exist_ok=True)
    lq_lmdb = os.path.join(out_dir, "input_crops.lmdb")
    gt_lmdb = os.path.join(out_dir, "gt_crops.lmdb")

    env_lq = lmdb.open(lq_lmdb, map_size=40 * 1024 ** 3, readahead=False)
    env_gt = lmdb.open(gt_lmdb, map_size=40 * 1024 ** 3, readahead=False)
    crops = 0
    shapes = []
    done = 0
    try:
        with env_lq.begin(write=True) as t_lq, env_gt.begin(write=True) as t_gt:
            with Pool(processes=8) as pool:
                for base, items_in, items_gt, shape in pool.imap(_process_pair, pairs, chunksize=1):
                    for k, v in items_in:
                        t_lq.put(k, v)
                    for k, v in items_gt:
                        t_gt.put(k, v)
                    crops += len(items_in)
                    shapes.append(shape)
                    done += 1
                    el = time.time() - t0
                    # commit periodically to bound transaction size (lmdb auto splits maps too)
                    write_progress(tag, {
                        "status": "running", "title": "SIDD-Medium 训练集 → 512 裁剪 → LMDB",
                        "stage": "crop", "stage_label": "裁剪 512×512 并写 LMDB",
                        "done": done, "total": total, "current": base,
                        "crops": crops, "elapsed_s": round(el, 1),
                        "speed_text": f"{done / max(el, 1e-3):.2f} 对/s",
                        "eta_s": round(el / max(done, 1) * (total - done), 1),
                    })
    finally:
        env_lq.close()
        env_gt.close()
    write_progress(tag, {"status": "done", "title": "SIDD-Medium 训练集 → 512 裁剪 → LMDB",
                         "stage": "done", "done": total, "total": total,
                         "crops": crops, "elapsed_s": round(time.time() - t0, 1),
                         "message": f"pairs={total} crops={crops}"})
    # save crop shape info
    with open(os.path.join(out_dir, "crop_info.json"), "w", encoding="utf-8") as f:
        json.dump({"pairs": total, "crops_per_pair": crops // max(total, 1), "crops": crops,
                   "crop_size": CROP_SIZE, "step": STEP, "thresh": THRESH,
                   "shapes_hw": shapes[:5]}, f, ensure_ascii=False, indent=1)
    print(f"train lmdb done: pairs={total} crops={crops}")


# ----------------------------------------------------------------------- manifest
def pixel_md5_of_val():
    out = set()
    in_dir = os.path.join(RAW_TEST, "input_crops")
    for f in sorted(os.listdir(in_dir)):
        if f.lower().endswith(".png"):
            a = cv2.imread(os.path.join(in_dir, f), cv2.IMREAD_COLOR)
            out.add(hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest())
    return out


def build_manifest():
    pairs = collect_pairs()
    val_hashes = pixel_md5_of_val()
    overlap = 0
    checked = 0
    train_sizes = []
    for np_, gp in pairs:
        for p in (np_, gp):
            a = cv2.imread(p, cv2.IMREAD_COLOR)
            if a is None:
                continue
            if len(train_sizes) < 3:
                train_sizes.append(list(a.shape))
            h = hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()
            if h in val_hashes:
                overlap += 1
            checked += 1
    manifest = {
        "dataset": "SIDD (Smartphone Image Denoising Dataset)",
        "source": "ModelScope huizheng/SIDD (MIT License), mirror of SIDD official",
        "download": {
            "test.zip": {"bytes": os.path.getsize(os.path.join(ROOT, "test.zip")),
                         "sha256": _sha256_file(os.path.join(ROOT, "test.zip")),
                         "content": "SIDD validation 1280 pairs 256x256 sRGB PNG"},
            "train.zip": {"bytes": os.path.getsize(TRAIN_ZIP),
                          "sha256": _sha256_file(TRAIN_ZIP),
                          "content": "SIDD-Medium sRGB 320 noisy/GT full-res pairs"},
        },
        "val": {"pairs": 1280, "shape": [256, 256, 3], "dtype": "uint8",
                "lmdb": ["val/input_crops.lmdb", "val/gt_crops.lmdb"]},
        "train": {"pairs": len(pairs), "full_shape_sample": train_sizes,
                  "crop_size": CROP_SIZE, "step": STEP, "thresh": THRESH,
                  "lmdb": ["train/input_crops.lmdb", "train/gt_crops.lmdb"]},
        "overlap_check": {"train_images_checked": checked,
                          "exact_pixel_md5_overlap_with_val": overlap},
    }
    if os.path.isfile(os.path.join(ROOT, "train", "crop_info.json")):
        manifest["train"].update(json.load(open(os.path.join(ROOT, "train", "crop_info.json"), encoding="utf-8")))
    with open(os.path.join(ROOT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["val", "train", "manifest"])
    a = ap.parse_args()
    if a.stage == "val":
        build_val()
    elif a.stage == "train":
        build_train()
    else:
        build_manifest()
