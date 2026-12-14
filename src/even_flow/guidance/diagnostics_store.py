"""
Disk-backed storage for GaussNewtonSampler diagnostics.

Each diagnostic record (the dict built by `diagnose`) is split into
  * arrays (torch tensors / numpy arrays) -> one `.npy` file each (memory-mappable on load)
  * everything else (iteration, step, s, obs_pos, residual norms, ...) -> a JSON line in `manifest.jsonl`

Layout
------
    root/
        manifest.jsonl          one line per record, appended only after that record's arrays are on disk
        rec_00000/dx_decoded.npy
        rec_00000/obs_footprint.npy
        ...

Writing happens on a background thread behind a small bounded queue, so the solve is not blocked by
disk I/O, and memory can't grow without bound if the disk is slower than the solve (append() blocks
once `max_queue` records are pending).

Example
-------
    with DiagnosticsStore("runs/diag01", mode="w", float_dtype="float16") as store:
        out = sampler.inference(..., diagnostic_steps=[0, -1], diagnostics_sink=store)

    store = DiagnosticsStore("runs/diag01")          # mode="r"
    len(store); store.meta(0)                        # metadata only, no array I/O
    rec = store[3]                                   # arrays are np.memmap, loaded lazily
    rec["dx_decoded"][0, 0, 2]                       # reads just that slice from disk
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np
import torch

_SENTINEL = object()
_TUPLE_KEYS = ("iteration",)   # restored from JSON lists to tuples on load


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (np.generic, torch.Tensor)):
        return v.item()
    raise TypeError(f"Cannot store diagnostic value of type {type(v)} as metadata")


def _to_numpy(v) -> np.ndarray:
    if isinstance(v, torch.Tensor):
        v = v.detach()
        if v.dtype == torch.bfloat16:
            v = v.float()
        return v.cpu().numpy()
    return np.asarray(v)


class DiagnosticsStore:
    """
    directory:    where records live.
    mode:         "r" read an existing store; "w" create (error if a manifest already exists, unless
                  overwrite=True, which deletes the old store); "a" append to an existing store.
    async_write:  write on a background thread (recommended for large fields).
    max_queue:    max records waiting to be written; append() blocks beyond this (backpressure).
    float_dtype:  optionally downcast floating arrays on disk, e.g. "float16" (halves the size).
                  Lossy; metadata and small norms are unaffected.
    """

    def __init__(self, directory: Union[str, os.PathLike], mode: str = "r", *,
                 async_write: bool = True, max_queue: int = 2,
                 float_dtype: Optional[Union[str, np.dtype]] = None, overwrite: bool = False):
        if mode not in ("r", "w", "a"):
            raise ValueError("mode must be 'r', 'w' or 'a'")
        self.root = Path(directory)
        self.mode = mode
        self.float_dtype = None if float_dtype is None else np.dtype(float_dtype)
        self._manifest_path = self.root / "manifest.jsonl"
        self._entries: List[dict] = []
        self._error: Optional[BaseException] = None
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self._q: Optional[queue.Queue] = None

        if mode == "w" and overwrite and self.root.exists():
            shutil.rmtree(self.root)
        if mode in ("r", "a"):
            if mode == "r" and not self._manifest_path.exists():
                raise FileNotFoundError(f"No diagnostics manifest at {self._manifest_path}")
            self._load_manifest()
        if mode == "w" and self._manifest_path.exists():
            raise FileExistsError(f"{self._manifest_path} exists; use mode='a' or overwrite=True")
        if mode in ("w", "a"):
            self.root.mkdir(parents=True, exist_ok=True)
            if async_write:
                self._q = queue.Queue(maxsize=max(1, max_queue))
                self._thread = threading.Thread(target=self._worker, name="diag-writer", daemon=True)
                self._thread.start()

    # ------------------------------------------------------------------ writing
    def append(self, record: Dict[str, Any]) -> int:
        """Queue one diagnostics record for writing. Returns its index."""
        if self.mode == "r":
            raise RuntimeError("Store is opened read-only")
        if self._closed:
            raise RuntimeError("Store is closed")
        self._raise_if_failed()
        arrays, meta = {}, {}
        for k, v in record.items():
            if isinstance(v, (torch.Tensor, np.ndarray)):
                arrays[k] = _to_numpy(v)       # device->host copy happens here, in the caller's thread
            else:
                meta[k] = _jsonable(v)
        idx = len(self._entries) + (self._pending if self._q is not None else 0)
        job = (idx, arrays, meta)
        if self._q is None:
            self._write_one(*job)
        else:
            self._pending += 1
            self._q.put(job)                   # blocks if the writer is behind
        return idx

    _pending = 0

    def _write_one(self, idx: int, arrays: Dict[str, np.ndarray], meta: dict) -> None:
        rec_dir = self.root / f"rec_{idx:05d}"
        tmp = self.root / f".tmp_rec_{idx:05d}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        info = {}
        for k, a in arrays.items():
            if self.float_dtype is not None and np.issubdtype(a.dtype, np.floating):
                a = a.astype(self.float_dtype, copy=False)
            np.save(tmp / f"{k}.npy", np.ascontiguousarray(a), allow_pickle=False)
            info[k] = {"shape": list(a.shape), "dtype": str(a.dtype)}
        if rec_dir.exists():
            shutil.rmtree(rec_dir)
        os.replace(tmp, rec_dir)               # record dir appears atomically
        entry = {"index": idx, "dir": rec_dir.name, "arrays": info, "meta": meta}
        with open(self._manifest_path, "a") as f:   # manifest line last: partial records are never listed
            f.write(json.dumps(entry) + "\n")
            f.flush()
        self._entries.append(entry)

    def _worker(self) -> None:
        while True:
            job = self._q.get()
            try:
                if job is _SENTINEL:
                    return
                if self._error is None:        # after a failure, drain the queue without writing
                    self._write_one(*job)
            except BaseException as e:         # surfaced on next append()/close()
                self._error = e
            finally:
                self._q.task_done()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("Background diagnostics write failed") from self._error

    def flush(self) -> None:
        """Block until all queued records are on disk."""
        if self._q is not None:
            self._q.join()
        self._raise_if_failed()

    def close(self) -> None:
        if self._closed:
            return
        if self._q is not None:
            self._q.put(_SENTINEL)
            self._thread.join()
        self._closed = True
        self._raise_if_failed()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ reading
    def _load_manifest(self) -> None:
        self._entries = []
        if not self._manifest_path.exists():
            return
        with open(self._manifest_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    self._entries.append(json.loads(line))
                except json.JSONDecodeError:
                    break                      # truncated final line from a crashed run

    def __len__(self) -> int:
        return len(self._entries)

    def _entry(self, i: int) -> dict:
        n = len(self._entries)
        if not -n <= i < n:
            raise IndexError(f"record {i} out of range for {n} records")
        return self._entries[i % n]

    def meta(self, i: int) -> dict:
        """Scalar/JSON metadata of record i; no array I/O."""
        m = dict(self._entry(i)["meta"])
        for k in _TUPLE_KEYS:
            if k in m:
                m[k] = tuple(m[k])
        return m

    def array(self, i: int, key: str, mmap: bool = True) -> np.ndarray:
        e = self._entry(i)
        if key not in e["arrays"]:
            raise KeyError(f"record {i} has no array {key!r}; available: {list(e['arrays'])}")
        return np.load(self.root / e["dir"] / f"{key}.npy", mmap_mode="r" if mmap else None)

    def __getitem__(self, i: int) -> dict:
        """Full record: metadata plus lazily-loaded (memory-mapped) arrays."""
        rec = self.meta(i)
        for k in self._entry(i)["arrays"]:
            rec[k] = self.array(i, k)
        return rec

    def __iter__(self) -> Iterator[dict]:
        for i in range(len(self)):
            yield self[i]

    def find(self, **match) -> List[int]:
        """Indices whose metadata equals all of `match`, e.g. store.find(step=0) or find(iteration=(3, 0))."""
        out = []
        for i in range(len(self)):
            m = self.meta(i)
            if all(m.get(k) == (tuple(v) if k in _TUPLE_KEYS else v) for k, v in match.items()):
                out.append(i)
        return out

    def disk_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*.npy"))

    def __repr__(self) -> str:
        return f"DiagnosticsStore({str(self.root)!r}, mode={self.mode!r}, records={len(self)})"