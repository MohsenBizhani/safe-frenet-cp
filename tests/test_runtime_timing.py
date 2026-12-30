import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import timing
from src.runtime.timing import TimingLog, memory_snapshot, summarize, utc_timestamp

SUMMARY_KEYS = {"ts", "run_id", "stage", "substage", "epoch", "step"} | {
    "count",
    "mean_s",
    "p50_s",
    "p95_s",
    "max_s",
}


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_summarize_statistics():
    stats = summarize([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    assert stats == {"count": 11, "mean_s": 5.0, "p50_s": 5.0, "p95_s": 9.5, "max_s": 10.0}
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([float("nan")])


def test_timestamp_format():
    stamp = utc_timestamp()
    assert stamp.endswith("Z") and len(stamp) == 24
    datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%fZ")


def test_summary_lines_follow_the_schema(tmp_path):
    path = tmp_path / "run" / "timing.jsonl"
    with TimingLog(path, run_id="r1") as log:
        for seconds in (0.1, 0.2, 0.3):
            log.add("train", "forward", seconds)
        with log.span("train", "data_wait"):
            time.sleep(0.01)
        assert log.flush_summaries(epoch=2, step=400) == 2
        assert log.flush_summaries(epoch=2, step=401) == 0  # nothing new

    lines = _lines(path)
    assert [line["substage"] for line in lines] == ["data_wait", "forward"]  # sorted
    for line in lines:
        assert set(line) == SUMMARY_KEYS
        assert line["run_id"] == "r1" and line["stage"] == "train"
        assert (line["epoch"], line["step"]) == (2, 400)
    forward = lines[1]
    assert forward["count"] == 3
    assert forward["mean_s"] == pytest.approx(0.2)
    assert forward["max_s"] == pytest.approx(0.3)
    assert lines[0]["mean_s"] >= 0.009


def test_lines_are_flushed_immediately_and_appended_on_resume(tmp_path):
    path = tmp_path / "timing.jsonl"
    first = TimingLog(path, run_id="a")
    first.add("checkpoint", "fsync", 0.5)
    first.flush_summaries(step=1)
    # Readable before close, as after a crash.
    assert _lines(path)[0]["substage"] == "fsync"
    first.fsync()
    first.close()

    with TimingLog(path, run_id="a") as second:
        second.add("checkpoint", "replace", 0.01)
    assert [line["substage"] for line in _lines(path)] == ["fsync", "replace"]


def test_invalid_durations_are_rejected(tmp_path):
    with TimingLog(tmp_path / "t.jsonl", run_id="x") as log:
        with pytest.raises(ValueError):
            log.add("train", "forward", -1.0)
        with pytest.raises(ValueError):
            log.add("train", "forward", float("inf"))


def test_cuda_span_falls_back_to_cpu_and_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "t.jsonl"
    with TimingLog(path, run_id="x") as log:
        with log.cuda_span("train", "forward"):
            pass
        with log.cuda_span("train", "backward", enabled=False):
            pass
        log.flush_summaries(step=0)
    assert [line["substage"] for line in _lines(path)] == ["forward"]


def test_memory_snapshot_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert memory_snapshot() is None
    with TimingLog(tmp_path / "t.jsonl", run_id="x") as log:
        assert log.write_memory(step=0) is None
    assert (tmp_path / "t.jsonl").read_text(encoding="utf-8") == ""


def test_memory_line_schema(tmp_path, monkeypatch):
    fake = {"max_allocated_gb": 1.5, "max_reserved_gb": 2.0, "free_gb": 3.0, "total_gb": 8.0}
    monkeypatch.setattr(timing, "memory_snapshot", lambda device=None: dict(fake))
    path = tmp_path / "t.jsonl"
    with TimingLog(path, run_id="x") as log:
        log.write_memory(epoch=1, step=200)
    (line,) = _lines(path)
    assert line["stage"] == "memory" and (line["epoch"], line["step"]) == (1, 200)
    assert {key: line[key] for key in fake} == fake


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_events_are_resolved_at_flush(tmp_path):
    path = tmp_path / "t.jsonl"
    with TimingLog(path, run_id="x") as log:
        x = torch.randn(512, 512, device="cuda")
        with log.cuda_span("train", "forward"):
            x @ x
        log.flush_summaries(step=0)
        log.write_memory(step=0)
    forward, memory = _lines(path)
    assert forward["count"] == 1 and forward["mean_s"] > 0
    assert 0 < memory["free_gb"] <= memory["total_gb"]
