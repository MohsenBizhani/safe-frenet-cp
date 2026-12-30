"""Export a model's predictions for a cache split to memory-mapped files (task M1.4).

Output: ``<out-root>/<checkpoint sha256[:16]>/<split>/`` with ``loc``, ``scale``,
``pi_logits`` (and ``scale_axes`` if the model has them) as ``.npy`` in cache row
order, a ``done.npy`` row bitmap and ``manifest.json``. Rows are written block by
block (flush, fsync, then ``done`` is rewritten atomically), so an interrupted
export continues where it stopped. Exit codes: 0 finished, 3 stopped by
``--max-hours``.

Run from the repository root::

    python scripts/export_predictions.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt ^
        --cache-dir cache --split train_calibration
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cache_schema import HIVT_LITE_FIELDS
from src.data.cached_dataset import CachedSceneDataset, ResumableBatchSampler, identity_collate
from src.predictor.hivt_lite import HiVTLite
from src.predictor.hivt_lite_map import HiVTLiteMap
from src.predictor.train import forward_batch
from src.runtime.checkpoint import atomic_write_bytes, atomic_write_json, file_sha256
from src.runtime.prereg import require_val_final_access
from src.runtime.timing import TimingLog, utc_timestamp

EXIT_STOPPED = 3
OUTPUTS = {"loc": (6, 60, 2), "scale": (6, 60, 2), "pi_logits": (6,)}
OPTIONAL_OUTPUTS = {"scale_axes": (6, 60, 2)}


def load_model(checkpoint_path: Path) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    name = checkpoint.get("model_name", "hivt_lite")
    classes = {"hivt_lite": HiVTLite, "hivt_lite_map": HiVTLiteMap}
    if name not in classes:
        raise ValueError(f"unknown model_name {name!r} in {checkpoint_path}")
    model = classes[name](**checkpoint.get("model_config", {}))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def prediction_dir(out_root: Path, checkpoint_sha: str, split: str) -> Path:
    return out_root / checkpoint_sha[:16] / split


def _save_done(path: Path, done: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, done)
    atomic_write_bytes(path, buffer.getvalue())


def _fsync(path: Path) -> None:
    with open(path, "r+b") as handle:
        os.fsync(handle.fileno())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export model predictions for a cache split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--split", required=True)
    parser.add_argument("--out-root", type=Path, default=Path("runs/predictions"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--block-batches", type=int, default=20, help="batches per durable block")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--max-blocks", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--prereg", type=Path, help="required for --split val_final")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.block_batches < 1 or args.num_workers < 0:
        parser.error("--batch-size and --block-batches must be >= 1, --num-workers >= 0")
    return args


@torch.no_grad()
def export(args: argparse.Namespace) -> int:
    start_time = time.perf_counter()
    checkpoint_sha = file_sha256(args.checkpoint)
    require_val_final_access(
        args.split, args.prereg, [checkpoint_sha], None, purpose="export_predictions"
    )
    model, checkpoint = load_model(args.checkpoint)
    fields = HiVTLiteMap.input_keys if isinstance(model, HiVTLiteMap) else HIVT_LITE_FIELDS
    dataset = CachedSceneDataset(args.cache_dir, args.split, fields=fields)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    out_dir = prediction_dir(args.out_root, checkpoint_sha, args.split)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(dataset)
    info = {
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "model_name": checkpoint.get("model_name", "hivt_lite"),
        "split": args.split,
        "cache_manifest_sha256": dataset.manifest_sha256,
        "num_rows": n,
        "precision": "float32",
    }
    info_path = out_dir / "export_info.json"
    if info_path.is_file():
        existing = json.loads(info_path.read_text(encoding="utf-8"))
        if existing != info:
            raise ValueError(f"{out_dir} holds an export with different settings; delete it")
    if (out_dir / "manifest.json").is_file():
        print(f"{out_dir}: already exported")
        return 0

    sampler = ResumableBatchSampler(n, args.batch_size, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=identity_collate,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    probe = forward_batch(model, _to_device(dataset.__getitems__([0]), device))
    shapes = {**OUTPUTS, **{k: v for k, v in OPTIONAL_OUTPUTS.items() if k in probe}}
    if not info_path.is_file():
        for name, shape in shapes.items():
            open_memmap(out_dir / f"{name}.npy", mode="w+", dtype=np.float32, shape=(n, *shape))
            _fsync(out_dir / f"{name}.npy")
        _save_done(out_dir / "done.npy", np.zeros(n, dtype=bool))
        atomic_write_json(info_path, info)
    arrays = {name: np.load(out_dir / f"{name}.npy", mmap_mode="r+") for name in shapes}
    done = np.load(out_dir / "done.npy")

    log = TimingLog(out_dir / "timing.jsonl", run_id=f"export:{args.split}")
    blocks = sampler.batches_per_epoch()
    first_batch = int(np.argmin(done)) // args.batch_size if not done.all() else blocks
    sampler.set_epoch(0, start_batch=first_batch - first_batch % args.block_batches)
    stopped, written_blocks = False, 0
    pending = 0
    try:
        tick = time.perf_counter()
        for batch in loader:
            log.add("export", "data_wait", time.perf_counter() - tick)
            rows = batch["index"].numpy()
            with log.cuda_span("export", "forward"):
                pred = forward_batch(model, _to_device(batch, device))
            for name in shapes:
                arrays[name][rows] = pred[name].float().cpu().numpy()
            done[rows] = True
            pending += 1
            if pending == args.block_batches:
                with log.span("export", "fsync"):
                    for name, array in arrays.items():
                        array.flush()
                        _fsync(out_dir / f"{name}.npy")
                    _save_done(out_dir / "done.npy", done)
                pending = 0
                written_blocks += 1
                too_long = args.max_hours is not None and (
                    time.perf_counter() - start_time >= args.max_hours * 3600.0
                )
                if too_long or (args.max_blocks is not None and written_blocks >= args.max_blocks):
                    stopped = True
                    break
            tick = time.perf_counter()
    finally:
        for name, array in arrays.items():
            array.flush()
            _fsync(out_dir / f"{name}.npy")
        _save_done(out_dir / "done.npy", done)
        log.close()
    del arrays
    if stopped and not done.all():
        print(f"stopped with {int(done.sum())}/{n} rows; rerun to continue")
        return EXIT_STOPPED
    manifest = {
        **info,
        "created": utc_timestamp(),
        "outputs": {
            name: {"shape": [n, *shape], "sha256": file_sha256(out_dir / f"{name}.npy")}
            for name, shape in shapes.items()
        },
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    print(f"{out_dir}: exported {n} rows")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return export(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
