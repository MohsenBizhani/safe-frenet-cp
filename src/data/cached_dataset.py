"""Read the memory-mapped scenario cache (task M0.6).

``CachedSceneDataset`` stores only paths, so it pickles cheaply into Windows
spawn workers. Each process opens the ``.npy`` files with ``mmap_mode="r"`` on
first use. ``__getitems__`` fetches a whole batch with one gather per field, and
the DataLoader must then use :func:`identity_collate`::

    dataset = CachedSceneDataset("cache", "train_fit", fields=HIVT_LITE_FIELDS)
    sampler = ResumableBatchSampler(len(dataset), batch_size=32, seed=42)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=identity_collate,
                        num_workers=6, pin_memory=True, persistent_workers=True)
    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(epoch, start_batch=next_batch if epoch == start_epoch else 0)
        for batch in loader:
            ...

Float16 map fields are returned as float16; convert them on the GPU after the
transfer to halve host-to-device traffic. Every batch also has ``index`` (int64
row numbers), so predictions can be written back by row.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.data.cache_schema import SCHEMA_VERSION, field_specs


def identity_collate(batch):
    """``collate_fn`` for datasets whose ``__getitems__`` already returns a batch."""
    return batch


def read_manifest(cache_root: str | Path, split: str) -> dict:
    path = Path(cache_root) / split / "manifest.json"
    if not path.is_file():
        partial = Path(cache_root) / f"{split}.partial"
        hint = f" ({partial} exists: the build is unfinished)" if partial.exists() else ""
        raise FileNotFoundError(f"no finished cache at {path}{hint}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: schema {manifest.get('schema_version')}, this code reads {SCHEMA_VERSION}"
        )
    return manifest


class CachedSceneDataset(Dataset):
    """One split of the cache.

    Args:
        cache_root: Directory holding one sub-directory per split.
        split: Split name, for example ``train_fit``.
        fields: Field names to return; default all. Use
            :data:`src.data.cache_schema.HIVT_LITE_FIELDS` for HiVT-Lite.
    """

    def __init__(self, cache_root: str | Path, split: str, fields: Sequence[str] | None = None):
        self.root = Path(cache_root) / split
        self.manifest = read_manifest(cache_root, split)
        known = [spec.name for spec in field_specs(self.manifest["max_elements"])]
        self.fields = tuple(known if fields is None else fields)
        unknown = set(self.fields) - set(known)
        if unknown:
            raise KeyError(f"unknown cache fields: {sorted(unknown)}")
        self.num_rows = int(self.manifest["num_rows"])
        self.manifest_sha256 = _sha256(self.root / "manifest.json")
        self._arrays: dict[str, np.ndarray] | None = None
        self._pid: int | None = None

    def __len__(self) -> int:
        return self.num_rows

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_arrays"] = None  # never pickle memmaps into workers
        state["_pid"] = None
        return state

    def _open(self) -> dict[str, np.ndarray]:
        if self._arrays is None or self._pid != os.getpid():
            self._arrays = {
                name: np.load(self.root / f"{name}.npy", mmap_mode="r") for name in self.fields
            }
            self._pid = os.getpid()
        return self._arrays

    def close(self) -> None:
        """Drop the memmaps of this process (needed before moving or deleting files on Windows)."""
        self._arrays = None
        self._pid = None

    def scenario_ids(self, rows: Sequence[int] | None = None) -> list[str]:
        ids = np.load(self.root / "scenario_id.npy", mmap_mode="r")
        selected = ids if rows is None else ids[np.asarray(rows)]
        return [value.decode() for value in selected]

    def __getitems__(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        rows = np.asarray(indices, dtype=np.int64)
        if rows.ndim != 1 or rows.size == 0:
            raise IndexError("expected a non-empty list of row indices")
        if rows.min() < 0 or rows.max() >= self.num_rows:
            raise IndexError(f"row index out of range [0, {self.num_rows})")
        order = np.argsort(rows, kind="stable")  # sorted reads are more sequential
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.size)
        arrays = self._open()
        batch = {}
        for name in self.fields:
            gathered = np.ascontiguousarray(arrays[name][rows[order]][inverse])
            if gathered.dtype.kind == "S":
                continue  # scenario ids are not tensors; use scenario_ids()
            batch[name] = torch.from_numpy(gathered)
        batch["index"] = torch.from_numpy(rows.copy())
        return batch

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        batch = self.__getitems__([index])
        return {name: value[0] for name, value in batch.items()}


class ResumableBatchSampler(Sampler[list[int]]):
    """Deterministic per-epoch batches that can start in the middle of an epoch.

    The permutation of epoch ``e`` is ``np.random.default_rng([seed, e]).permutation``
    of ``rows``, so it depends only on (seed, epoch, rows). ``set_epoch(e, start_batch=b)``
    makes the next iteration yield batches ``b, b+1, ...`` of that epoch.

    Args:
        rows: Number of rows, or the explicit row indices to draw from (a subset).
        batch_size: Rows per batch; the last batch may be smaller unless ``drop_last``.
        seed: Base seed.
        shuffle: False keeps the row order (validation).
    """

    def __init__(
        self,
        rows: int | Sequence[int],
        batch_size: int,
        seed: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.rows = np.arange(rows) if isinstance(rows, int) else np.asarray(rows, dtype=np.int64)
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0
        self.start_batch = 0

    def batches_per_epoch(self) -> int:
        if self.drop_last:
            return len(self.rows) // self.batch_size
        return -(-len(self.rows) // self.batch_size)

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        if not 0 <= start_batch <= self.batches_per_epoch():
            raise ValueError(f"start_batch {start_batch} outside [0, {self.batches_per_epoch()}]")
        self.epoch = epoch
        self.start_batch = start_batch

    def epoch_order(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return self.rows
        return self.rows[np.random.default_rng([self.seed, epoch]).permutation(len(self.rows))]

    def __iter__(self) -> Iterator[list[int]]:
        order = self.epoch_order(self.epoch)
        for batch in range(self.start_batch, self.batches_per_epoch()):
            yield order[batch * self.batch_size : (batch + 1) * self.batch_size].tolist()

    def __len__(self) -> int:
        return self.batches_per_epoch() - self.start_batch


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
