"""Resumable multi-connection Range downloader for the SIDD zip files on ModelScope.

Why: a single long connection to the ModelScope CDN stalled at ~1.1 GB and one
connection alone only gets ~4-5 MB/s; we split the remaining bytes into 8 MB
Range chunks fetched by a thread pool (default 12 workers), each worker writes
at its own offset. Progress -> D:\\DevEnv\\Runs\\logs\\nafnet_sidd_download_<name>_progress.json

Usage:
    python data/download_sidd.py train.zip [--out D:\\DevEnv\\Datasets\\sidd] [--workers 12]
    python data/download_sidd.py test.zip
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.progress import write_progress, now_str  # noqa: E402

API = ("https://www.modelscope.cn/api/v1/datasets/huizheng/SIDD/repo"
       "?Revision=master&FilePath={name}")
SIZES = {"test.zip": 293490775, "train.zip": 13237757596}
KNOWN_SHA256 = {
    "test.zip": "46df2d88701b9671c582bfb0c86ac5fade5c8b7322d292a7a29ae257f9b6bcba",
}
CHUNK = 8 * 1024 * 1024
READ_BLOCK = 256 * 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["test.zip", "train.zip"])
    ap.add_argument("--out", default=r"D:\DevEnv\Datasets\sidd")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    name, out_dir = args.name, args.out
    tag = f"sidd_download_{name.replace('.zip', '')}"
    total = SIZES[name]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    url = API.format(name=name)

    # bytes already on disk are a verified contiguous prefix from earlier runs.
    # The file is preallocated to `total` before chunks are filled, so an
    # interrupted run leaves zero-filled holes: scan from offset 0 to find the
    # first hole / partial chunk instead of trusting st_size.
    if not os.path.exists(path):
        prefix = 0
        open(path, "wb").close()
    else:
        size = os.path.getsize(path)
        if size > total:
            os.truncate(path, total)
            size = total
        if size < total:
            prefix = size
        else:
            prefix = 0
            with open(path, "rb") as f:
                while prefix < total:
                    f.seek(prefix)
                    block = f.read(min(CHUNK, total - prefix))
                    if block.count(0) == len(block):
                        break  # never written
                    # an interrupted write leaves a large zero tail; natural trailing zeros are only bytes
                    tail_zeros = len(block) - len(block.rstrip(b"\x00"))
                    if tail_zeros > 65536:
                        prefix += len(block) - tail_zeros
                        break
                    prefix += len(block)
            if prefix < total:
                os.truncate(path, prefix)
    with open(path, "r+b") as f:
        f.truncate(total)  # preallocate; chunks fill it below

    chunks = [(s, min(s + CHUNK, total) - 1) for s in range(prefix, total, CHUNK)]
    n_chunks = len(chunks)
    lock = threading.Lock()
    written = [0] * n_chunks  # bytes written per chunk
    completed = [0]
    failed = [None]
    t0 = time.time()

    def worker(idx, start, end):
        if failed[0]:
            return
        expect = end - start + 1
        for attempt in range(12):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    # a Range request must be answered with 206; a 200 here is the
                    # full file and would be written at the wrong offset
                    if r.status != 206:
                        raise RuntimeError(f"HTTP {r.status} (expected 206)")
                    with open(path, "r+b") as f:
                        f.seek(start)
                        got = 0
                        while True:
                            block = r.read(READ_BLOCK)
                            if not block:
                                break
                            f.write(block)
                            got += len(block)
                            with lock:
                                written[idx] = got
                if got != expect:
                    raise RuntimeError(f"short read {got}/{expect}")
                with lock:
                    completed[0] += 1
                return
            except Exception as e:
                with lock:
                    written[idx] = 0
                if attempt == 11:
                    with lock:
                        failed[0] = f"chunk {idx} {start}-{end}: {e!r}"
                    return
                time.sleep(1 + attempt)

    def report():
        last_t, last_bytes, speed = time.time(), prefix, 0.0
        while True:
            time.sleep(0.8)
            with lock:
                done = prefix + sum(written)
                cdone = completed[0]
                f = failed[0]
            now = time.time()
            dt = max(1e-6, now - last_t)
            inst = (done - last_bytes) / dt
            speed = inst if speed == 0 else 0.7 * speed + 0.3 * inst
            last_t, last_bytes = now, done
            eta = (total - done) / speed if speed > 0 else None
            payload = {
                "status": "failed" if f else "running",
                "title": f"下载 {name}（ModelScope，{args.workers} 线程 Range）",
                "stage": "download", "done": done, "total": total,
                "pct": round(100.0 * done / total, 2),
                "speed_text": f"{speed / 1024 ** 2:.2f} MB/s",
                "eta_s": round(eta, 1) if eta else None,
                "elapsed_s": round(now - t0, 1),
                "chunks_done": cdone, "chunks_total": n_chunks,
            }
            if f:
                payload["message"] = f
            write_progress(tag, payload)
            if f or cdone >= n_chunks:
                break
            if done >= total:
                break

    write_progress(tag, {"status": "running", "title": f"下载 {name}（ModelScope）",
                         "stage": "download", "done": prefix, "total": total,
                         "pct": round(100.0 * prefix / total, 2),
                         "speed_text": "启动中", "elapsed_s": 0,
                         "chunks_done": 0, "chunks_total": n_chunks})
    rp = threading.Thread(target=report, daemon=True)
    rp.start()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, i, s, e) for i, (s, e) in enumerate(chunks)]
        for fu in futs:
            fu.result()
    rp.join(timeout=5)

    if failed[0]:
        write_progress(tag, {"status": "failed", "title": f"下载 {name}",
                             "stage": "download", "done": prefix + sum(written),
                             "total": total, "message": failed[0]})
        raise SystemExit(1)

    size = os.path.getsize(path)
    if size != total:
        write_progress(tag, {"status": "failed", "title": f"下载 {name}",
                             "stage": "verify", "done": size, "total": total,
                             "message": f"size mismatch {size} != {total}"})
        raise SystemExit(1)
    sha = sha256_file(path)
    expected = KNOWN_SHA256.get(name)
    if expected and sha != expected:
        write_progress(tag, {"status": "failed", "title": f"下载 {name}",
                             "stage": "verify", "done": total, "total": total,
                             "message": f"sha256 mismatch {sha}"})
        raise SystemExit(1)
    write_progress(tag, {"status": "done", "title": f"下载 {name}（ModelScope）",
                         "stage": "done", "done": total, "total": total, "pct": 100.0,
                         "speed_text": "完成", "elapsed_s": round(time.time() - t0, 1),
                         "message": f"sha256 {sha}"})
    with open(os.path.join(out_dir, f"{name}.sha256"), "w", encoding="utf-8") as f:
        f.write(f"{sha}  {name}\n")
    print(f"DONE {name} size={size} sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
