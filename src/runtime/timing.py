"""Per-stage and per-substage wall-clock logs in ``timing.jsonl``.

Every line is one JSON object. Timing summaries look like::

    {"ts": "2025-01-01T12:00:00.000Z", "run_id": "...", "stage": "train",
     "substage": "forward", "epoch": 3, "step": 12400, "count": 200,
     "mean_s": 0.041, "p50_s": 0.040, "p95_s": 0.047, "max_s": 0.061}

Memory samples use ``"stage": "memory"`` and carry ``max_allocated_gb``,
``max_reserved_gb``, ``free_gb`` and ``total_gb`` instead of timing fields.

Usage::

    log = TimingLog(run_dir / "timing.jsonl", run_id="m2a-oriented")
    with log.span("train", "data_wait"):
        batch = next(iterator)
    with log.cuda_span("train", "forward", enabled=step % 50 == 0):
        pred = model(...)
    if step % 200 == 0:
        log.flush_summaries(epoch=epoch, step=step)
        log.write_memory(epoch=epoch, step=step)
    log.fsync()  # at every checkpoint

CPU spans use ``time.perf_counter``. CUDA spans record CUDA events and resolve
them at the next ``flush_summaries`` call, so timing a step does not force a
device synchronization in the middle of the step.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_GIB = 1024**3


def utc_timestamp() -> str:
    """Current UTC time as ISO 8601 with milliseconds and a ``Z`` suffix."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def summarize(seconds: list[float]) -> dict[str, float | int]:
    """count, mean, p50, p95 (linear interpolation) and max of durations in seconds."""
    if not seconds:
        raise ValueError("cannot summarize an empty list of durations")
    values = np.asarray(seconds, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("durations must be finite and non-negative")
    return {
        "count": int(values.size),
        "mean_s": float(values.mean()),
        "p50_s": float(np.percentile(values, 50)),
        "p95_s": float(np.percentile(values, 95)),
        "max_s": float(values.max()),
    }


class TimingLog:
    """Append-only JSONL log of timing summaries and memory samples.

    Args:
        path: The ``timing.jsonl`` file. Parent directories are created. Existing
            content is kept, so a resumed run continues the same file.
        run_id: Identifies the run in every line.
    """

    def __init__(self, path: str | Path, run_id: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._handle = open(self.path, "a", encoding="utf-8")
        self._samples: dict[tuple[str, str], list[float]] = defaultdict(list)
        self._pending_cuda: list[tuple[str, str, Any, Any]] = []

    # -- recording ---------------------------------------------------------

    def add(self, stage: str, substage: str, seconds: float) -> None:
        """Add one duration, to be summarized at the next ``flush_summaries``."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"invalid duration {seconds!r} for {stage}/{substage}")
        self._samples[(stage, substage)].append(float(seconds))

    @contextmanager
    def span(self, stage: str, substage: str) -> Iterator[None]:
        """Time the enclosed block with ``time.perf_counter``."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, substage, time.perf_counter() - start)

    @contextmanager
    def cuda_span(self, stage: str, substage: str, enabled: bool = True) -> Iterator[None]:
        """Time GPU work with CUDA events; a CPU span when CUDA is unavailable.

        With ``enabled=False`` nothing is recorded, which keeps the cost of the
        steps between sampled ones at zero.
        """
        if not enabled:
            yield
            return
        torch = _cuda_torch()
        if torch is None:
            with self.span(stage, substage):
                yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._pending_cuda.append((stage, substage, start, end))

    # -- writing -----------------------------------------------------------

    def write(self, record: dict[str, Any]) -> None:
        """Write one line with ``ts`` and ``run_id`` added, and flush it."""
        line = {"ts": utc_timestamp(), "run_id": self.run_id, **record}
        self._handle.write(json.dumps(line, separators=(",", ":")) + "\n")
        self._handle.flush()

    def flush_summaries(self, **context: Any) -> int:
        """Write one summary line per (stage, substage) seen since the last flush.

        ``context`` (for example ``epoch`` and ``step``) is copied into each line.
        Returns the number of lines written.
        """
        if self._pending_cuda:
            torch = _cuda_torch()
            torch.cuda.synchronize()
            for stage, substage, start, end in self._pending_cuda:
                self.add(stage, substage, start.elapsed_time(end) / 1000.0)
            self._pending_cuda.clear()
        written = 0
        for (stage, substage), seconds in sorted(self._samples.items()):
            if seconds:
                self.write({"stage": stage, "substage": substage, **context, **summarize(seconds)})
                written += 1
        self._samples.clear()
        return written

    def write_memory(self, device=None, **context: Any) -> dict[str, float] | None:
        """Write a ``memory`` line for a CUDA device; returns it, or None without CUDA."""
        record = memory_snapshot(device)
        if record is not None:
            self.write({"stage": "memory", **context, **record})
        return record

    def fsync(self) -> None:
        """Force written lines to disk (call at every checkpoint)."""
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if not self._handle.closed:
            self.flush_summaries()
            self.fsync()
            self._handle.close()

    def __enter__(self) -> TimingLog:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def memory_snapshot(device=None) -> dict[str, float] | None:
    """Peak allocated and reserved memory and current free/total memory, in GiB.

    ``free_gb`` comes from ``torch.cuda.mem_get_info``, which sees memory used by
    other processes and the display; the allocator peaks do not.
    """
    torch = _cuda_torch()
    if torch is None:
        return None
    free, total = torch.cuda.mem_get_info(device)
    return {
        "max_allocated_gb": torch.cuda.max_memory_allocated(device) / _GIB,
        "max_reserved_gb": torch.cuda.max_memory_reserved(device) / _GIB,
        "free_gb": free / _GIB,
        "total_gb": total / _GIB,
    }


def _cuda_torch():
    """The torch module if CUDA is usable, else None (torch is optional here)."""
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None
