"""Atomic progress-JSON writer shared by data prep / train / eval.

Files are written to D:\\DevEnv\\Runs\\logs\\nafnet_<tag>_progress.json
(temp file + os.replace) and picked up by nafnet_status_gen.py every 2 s.
"""

import datetime
import json
import os
import tempfile
import time

LOGS_DIR = r"D:\DevEnv\Runs\logs"


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def progress_path(tag):
    return os.path.join(LOGS_DIR, f"nafnet_{tag}_progress.json")


def write_progress(tag, payload):
    os.makedirs(LOGS_DIR, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("tag", tag)
    payload["updated_at"] = now_str()
    payload["ts"] = time.time()
    path = progress_path(tag)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_prog_", dir=LOGS_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


class Logger:
    """UTF-8 line-buffered logger to file and stdout."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.f = open(path, "a", encoding="utf-8", buffering=1)

    def log(self, msg):
        line = f"[{now_str()}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass
