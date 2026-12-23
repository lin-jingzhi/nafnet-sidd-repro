"""End-to-end verification of the prepared SIDD data (read-only).

Checks:
  1. zip sizes + SHA256 match manifest.json
  2. full CRC test of test.zip and train.zip (every member decompresses)
  3. val LMDB: 1280 pairs, input/gt key lists identical
  4. train LMDB: 30,608 pairs, input/gt key lists identical
  5. sample sheet + manifest overlap check recorded

Usage: python data/verify_sidd.py
"""

import hashlib
import json
import os
import sys
import time
import zipfile

import lmdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.progress import write_progress  # noqa: E402

SIDD = r"D:\DevEnv\Datasets\sidd"
TAG = "sidd_verify"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def zip_crc_ok(path):
    z = zipfile.ZipFile(path)
    infos = [m for m in z.infolist() if not m.is_dir()]
    bad = 0
    for m in infos:
        try:
            with z.open(m) as f:
                while f.read(8 * 1024 * 1024):
                    pass
        except Exception:
            bad += 1
    return len(infos), bad


def lmdb_keys(path):
    env = lmdb.open(path, readonly=True, lock=False, readahead=False)
    try:
        with env.begin(write=False) as t:
            return [bytes(k) for k, _ in t.cursor()]
    finally:
        env.close()


def main():
    t0 = time.time()
    errors = []
    manifest = json.load(open(os.path.join(SIDD, "manifest.json"), encoding="utf-8"))
    res = {"zips": {}, "lmdb": {}}
    for name in ("test.zip", "train.zip"):
        p = os.path.join(SIDD, name)
        size = os.path.getsize(p)
        exp_size = manifest["download"][name]["bytes"]
        exp_sha = manifest["download"][name]["sha256"]
        sha = sha256(p)
        n, bad = zip_crc_ok(p)
        res["zips"][name] = {"bytes": size, "size_ok": size == exp_size,
                             "sha256": sha, "sha_ok": sha == exp_sha,
                             "entries": n, "crc_bad": bad}
        if size != exp_size or sha != exp_sha or bad:
            errors.append(f"{name}: size_ok={size == exp_size} sha_ok={sha == exp_sha} crc_bad={bad}")
        write_progress(TAG, {"status": "running", "title": "SIDD 数据全量校验（大小/SHA256/CRC/LMDB）",
                             "stage": "zip", "done": list(("test.zip", "train.zip")).index(name) + 1,
                             "total": 2, "current": name, "elapsed_s": round(time.time() - t0, 1)})
    for split, expect in (("val", 1280), ("train", 30608)):
        ki = lmdb_keys(os.path.join(SIDD, split, "input_crops.lmdb"))
        kg = lmdb_keys(os.path.join(SIDD, split, "gt_crops.lmdb"))
        ok = len(ki) == expect and ki == kg
        res["lmdb"][split] = {"pairs": len(ki), "expect": expect, "keys_identical": ki == kg, "ok": ok}
        if not ok:
            errors.append(f"lmdb {split}: pairs={len(ki)} keys_identical={ki == kg}")
        write_progress(TAG, {"status": "running", "title": "SIDD 数据全量校验（大小/SHA256/CRC/LMDB）",
                             "stage": "lmdb", "done": 3 + (split == "train"), "total": 4,
                             "current": split, "elapsed_s": round(time.time() - t0, 1)})
    res["overlap_exact_pixel_md5"] = manifest["overlap_check"]["exact_pixel_md5_overlap_with_val"]
    if res["overlap_exact_pixel_md5"] != 0:
        errors.append("overlap != 0")
    res["sample_sheet_exists"] = os.path.isfile(r"D:\DevEnv\Runs\figures\nafnet\sidd_sample_pairs_20.png")
    res["ok"] = not errors
    res["errors"] = errors
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(SIDD, "verify_report.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    msg = ("全部通过：test.zip 1280 对/CRC 0 坏，train.zip 640 张/CRC 0 坏，"
           f"val {res['lmdb']['val']['pairs']} 对，train {res['lmdb']['train']['pairs']} 对，重叠 0，"
           f"train.zip sha256 {res['zips']['train.zip']['sha256'][:8]}…") if not errors else "失败: " + "; ".join(errors)
    write_progress(TAG, {"status": "done" if not errors else "failed",
                         "title": "SIDD 数据全量校验（大小/SHA256/CRC/LMDB）", "stage": "done",
                         "done": 4, "total": 4, "pct": 100.0, "elapsed_s": res["elapsed_s"],
                         "message": msg})
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
