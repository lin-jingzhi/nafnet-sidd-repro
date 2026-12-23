"""Paired SIDD LMDB dataset (RGB float32 [0,1], CHW tensors), matching the
official PairedImageDataset for the NAFNet SIDD configs:
  - LMDB PNG bytes, cv2.imdecode -> BGR -> RGB
  - train: random crop 256x256 (paired), NO flip / NO rotation for SIDD
  - val: full 256x256 crop, return key
"""

import os

import cv2
import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset


def _decode_rgb(png_bytes):
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("cv2.imdecode failed")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0  # HWC RGB [0,1]


class SIDDPairDataset(Dataset):
    def __init__(self, lq_lmdb, gt_lmdb, gt_size=None, rng_seed=10):
        self.lq_lmdb, self.gt_lmdb = lq_lmdb, gt_lmdb
        self.gt_size = gt_size
        self.rng_seed = rng_seed
        self._env_in = self._env_gt = self._txn_in = self._txn_gt = None
        self._pid = None
        env = lmdb.open(lq_lmdb, readonly=True, lock=False, readahead=False)
        try:
            with env.begin(write=False) as txn:
                self.keys = [bytes(k) for k, _ in txn.cursor()]
        finally:
            env.close()
        env = lmdb.open(gt_lmdb, readonly=True, lock=False, readahead=False)
        try:
            with env.begin(write=False) as txn:
                gt_keys = [bytes(k) for k, _ in txn.cursor()]
        finally:
            env.close()
        if self.keys != gt_keys:
            raise RuntimeError("lq/gt lmdb keys mismatch (order or content)")
        self.rng_seed = rng_seed
        self._rng = np.random.RandomState((rng_seed + os.getpid()) % (2 ** 31 - 1))

    def _ensure_open(self):
        pid = os.getpid()
        if self._pid == pid and self._txn_in is not None:
            return
        self.close()
        self._env_in = lmdb.open(self.lq_lmdb, readonly=True, lock=False, readahead=False)
        self._env_gt = lmdb.open(self.gt_lmdb, readonly=True, lock=False, readahead=False)
        self._txn_in = self._env_in.begin(write=False)
        self._txn_gt = self._env_gt.begin(write=False)
        self._pid = pid
        # deterministic per-worker crop RNG (torch.initial_seed = base_seed + worker_id)
        try:
            seed = int(torch.initial_seed()) % (2 ** 31 - 1)
        except Exception:
            seed = self.rng_seed
        self._rng = np.random.RandomState(seed)

    def close(self):
        for obj in (self._txn_in, self._txn_gt, self._env_in, self._env_gt):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self._txn_in = self._txn_gt = self._env_in = self._env_gt = None
        self._pid = None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        self._ensure_open()
        key = self.keys[index]
        img_in = _decode_rgb(self._txn_in.get(key))
        img_gt = _decode_rgb(self._txn_gt.get(key))
        if img_in.shape != img_gt.shape:
            raise RuntimeError(f"shape mismatch for {key!r}: {img_in.shape} vs {img_gt.shape}")

        if self.gt_size is not None:
            h, w = img_gt.shape[:2]
            if h < self.gt_size or w < self.gt_size:
                raise RuntimeError(f"patch {img_gt.shape} smaller than gt_size {self.gt_size}")
            top = self._rng.randint(0, h - self.gt_size + 1)
            left = self._rng.randint(0, w - self.gt_size + 1)
            img_gt = img_gt[top:top + self.gt_size, left:left + self.gt_size]
            img_in = img_in[top:top + self.gt_size, left:left + self.gt_size]

        lq = torch.from_numpy(np.ascontiguousarray(img_in.transpose(2, 0, 1)))
        gt = torch.from_numpy(np.ascontiguousarray(img_gt.transpose(2, 0, 1)))
        return {"lq": lq, "gt": gt, "key": key.decode()}

    def __del__(self):
        self.close()
