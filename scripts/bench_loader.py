"""Gate G0 loader benchmark: end-to-end cache throughput and host memory.

Measures scenarios per second through the same DataLoader setup as training
(memory-mapped cache, ``ResumableBatchSampler``, ``identity_collate``, pinned
memory, persistent workers), including the host-to-device copy and the float16
to float32 conversion on the GPU. Host memory is the private (non-shared) memory
of the main process and its workers; memory-mapped cache pages are shared, so
they do not count.

Gate (requirements.md, G0): warm >= 400 scenarios/s, cold >= 150 scenarios/s,
private memory growth < 5% between minute 2 and the end.

Run from the repository root::

    python scripts/bench_loader.py --cache-dir cache --label warm --minutes 20

``--label cold`` should be the first read of the cache after a reboot.
Requires ``psutil`` for the memory check (``pip install psutil``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cache_schema import HIVT_LITE_FIELDS
from src.data.cached_dataset import CachedSceneDataset, ResumableBatchSampler, identity_collate
from src.runtime.checkpoint import atomic_write_json
from src.runtime.timing import TimingLog

GATES = {"warm": 400.0, "cold": 150.0}
MAX_MEMORY_GROWTH = 0.05
MEMORY_BASELINE_SECONDS = 120.0
WINDOW_SECONDS = 30.0

try:
    import psutil
except ImportError:  # the memory check is skipped and reported as such
    psutil = None


def private_memory_bytes() -> int | None:
    """Private memory of this process and its children (DataLoader workers)."""
    if psutil is None:
        return None
    processes = [psutil.Process()]
    processes += processes[0].children(recursive=True)
    total = 0
    for process in processes:
        try:
            info = process.memory_info()
            private = getattr(info, "private", None)  # Windows
            if private is None:
                private = process.memory_full_info().uss  # Linux / macOS
            total += private
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark the cache DataLoader (gate G0).")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--split", default="train_fit")
    parser.add_argument("--label", choices=sorted(GATES), required=True)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--fields", choices=("all", "hivt_lite"), default="all", help="fields to load"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/g0"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--preread",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="read every field file once before timing (default: on for warm, off for cold)",
    )
    args = parser.parse_args(argv)
    if args.preread is None:
        args.preread = args.label == "warm"
    if args.minutes <= 0 or args.batch_size < 1 or args.workers < 0:
        parser.error("--minutes must be positive, --batch-size >= 1, --workers >= 0")
    return args


def preread(split_dir: Path, chunk_bytes: int = 1 << 26) -> float:
    """Read every ``.npy`` once so that the OS page cache holds the split; returns seconds."""
    start = time.perf_counter()
    for path in sorted(split_dir.glob("*.npy")):
        with open(path, "rb") as handle:
            while handle.read(chunk_bytes):
                pass
    return time.perf_counter() - start


def run(args: argparse.Namespace) -> dict:
    preread_seconds = preread(args.cache_dir / args.split) if args.preread else None
    if preread_seconds is not None:
        print(f"preread {args.split} in {preread_seconds:.1f}s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fields = None if args.fields == "all" else HIVT_LITE_FIELDS
    dataset = CachedSceneDataset(args.cache_dir, args.split, fields=fields)
    sampler = ResumableBatchSampler(len(dataset), args.batch_size, seed=args.seed)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=identity_collate,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = TimingLog(args.out_dir / "timing.jsonl", run_id=f"bench_loader:{args.label}")

    duration = args.minutes * 60.0
    start = time.perf_counter()
    window_start, window_count = start, 0
    windows, total, epoch = [], 0, 0
    memory_baseline = memory_end = None
    first_pass_seconds = None
    tick = time.perf_counter()
    while time.perf_counter() - start < duration:
        sampler.set_epoch(epoch)
        for batch in loader:
            log.add("loader", "data_wait", time.perf_counter() - tick)
            copy_start = time.perf_counter()
            moved = {}
            for name, value in batch.items():
                value = value.to(device, non_blocking=True)
                moved[name] = value.float() if value.dtype == torch.float16 else value
            if device.type == "cuda":
                torch.cuda.synchronize()
            log.add("loader", "h2d", time.perf_counter() - copy_start)
            count = len(batch["index"])
            total += count
            window_count += count
            now = time.perf_counter()
            if now - window_start >= WINDOW_SECONDS:
                windows.append(window_count / (now - window_start))
                print(f"{now - start:7.0f}s  {windows[-1]:8.1f} scenarios/s", flush=True)
                window_start, window_count = now, 0
                log.flush_summaries(label=args.label, seconds=round(now - start, 1))
            if memory_baseline is None and now - start >= MEMORY_BASELINE_SECONDS:
                memory_baseline = private_memory_bytes()
            if now - start >= duration:
                break
            tick = time.perf_counter()
        if first_pass_seconds is None and total >= len(dataset):
            first_pass_seconds = time.perf_counter() - start
        epoch += 1
    elapsed = time.perf_counter() - start
    memory_end = private_memory_bytes()
    log.flush_summaries(label=args.label, seconds=round(elapsed, 1))
    log.close()

    throughput = total / elapsed
    growth = None
    if memory_baseline and memory_end:
        growth = (memory_end - memory_baseline) / memory_baseline
    report = {
        "label": args.label,
        "split": args.split,
        "rows": len(dataset),
        "fields": args.fields,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "device": device.type,
        "preread_seconds": preread_seconds,
        "seconds": elapsed,
        "scenarios": total,
        "scenarios_per_second": throughput,
        "min_window_scenarios_per_second": min(windows) if windows else None,
        "windows_scenarios_per_second": windows,
        "first_full_pass_seconds": first_pass_seconds,
        "private_memory_mb_at_2min": memory_baseline / 2**20 if memory_baseline else None,
        "private_memory_mb_end": memory_end / 2**20 if memory_end else None,
        "private_memory_growth": growth,
        "available_system_memory_mb": (
            psutil.virtual_memory().available / 2**20 if psutil is not None else None
        ),
        "gate_throughput": GATES[args.label],
        "pass_throughput": throughput >= GATES[args.label],
        "pass_memory": None if growth is None else growth < MAX_MEMORY_GROWTH,
    }
    atomic_write_json(args.out_dir / f"loader_{args.label}.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run(args)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "windows_scenarios_per_second"}, indent=2
        )
    )
    if report["pass_memory"] is None:
        print("memory check skipped: run within at least 2 minutes and pip install psutil")
    passed = report["pass_throughput"] and report["pass_memory"] is not False
    print("G0 loader check:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
