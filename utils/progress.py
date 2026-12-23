"""Atomic progress-JSON writer shared by data prep / train / eval.

Files are written to D:\\DevEnv\\Runs\\logs\\nafnet_<tag>_progress.json
(temp file + os.replace) and picked up by nafnet_status_gen.py every 2 s.

NOTE (Windows): os.replace fails with PermissionError (WinError 5) if another
process (the dashboard collector) has the target open at that instant. The
replace is therefore retried with a short backoff; if every retry fails we
fall back to an in-place write (the collector already tolerates a transient
partial JSON).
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


def _replace_with_retry(tmp, path, payload, attempts=80):
    delay = 0.002
    last_err = None
    for _ in range(attempts):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError as e:
            last_err = e
            time.sleep(delay)
            delay = min(delay * 1.3, 0.05)
        except OSError as e:
            last_err = e
            time.sleep(delay)
            delay = min(delay * 1.3, 0.05)
    # last resort: overwrite in place (collector catches JSONDecodeError on partial reads)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        return True
    except OSError:
        raise last_err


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
        _replace_with_retry(tmp, path, payload)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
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
