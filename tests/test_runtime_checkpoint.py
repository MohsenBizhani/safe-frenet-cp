import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import checkpoint as ckpt
from src.runtime.checkpoint import (
    CheckpointError,
    atomic_write_json,
    capture_rng_state,
    check_resume_compatible,
    config_hash,
    load_checkpoint,
    prev_path,
    restore_rng_state,
    save_checkpoint,
    sidecar_path,
)
from src.runtime.timing import TimingLog


def _training_state(step: int) -> dict:
    """A realistic state: model, AdamW, step scheduler and scaler after one step."""
    torch.manual_seed(step)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0 / (1 + s))
    model(torch.randn(3, 4)).sum().backward()
    optimizer.step()
    scheduler.step()
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": torch.amp.GradScaler("cpu", enabled=False).state_dict(),
        "epoch": 2,
        "next_batch": 17,
        "global_step": step,
        "rng": capture_rng_state(),
        "sugeno_consequents": [1.0, 1.3, 1.2, 1.5, 1.4, 1.7, 1.7, 2.0],
        "config_hash": "abc",
        "cache_manifest_sha256": None,
        "history": [{"epoch": 1, "minFDE6": 1.5}],
    }


def test_round_trip_and_rotation(tmp_path):
    path = tmp_path / "run" / "last.pt"
    first = save_checkpoint(_training_state(1), path)
    assert path.is_file() and not prev_path(path).exists()
    assert json.loads(sidecar_path(path).read_text())["sha256"] == first["sha256"]
    assert first["bytes"] == path.stat().st_size

    second = save_checkpoint(_training_state(2), path)
    assert prev_path(path).name == "last.prev.pt"
    assert json.loads(sidecar_path(prev_path(path)).read_text())["sha256"] == first["sha256"]
    assert json.loads(sidecar_path(path).read_text())["sha256"] == second["sha256"]
    assert not list(path.parent.glob("*.tmp"))

    state, used = load_checkpoint(path)
    assert used == path
    assert state["global_step"] == 2 and state["format_version"] == ckpt.FORMAT_VERSION
    torch.testing.assert_close(
        state["model_state_dict"]["weight"], _training_state(2)["model_state_dict"]["weight"]
    )
    # The optimizer state is restorable into a fresh optimizer.
    model = torch.nn.Linear(4, 2)
    torch.optim.AdamW(model.parameters()).load_state_dict(state["optimizer_state_dict"])


def test_truncated_last_falls_back_to_prev(tmp_path):
    path = tmp_path / "last.pt"
    save_checkpoint(_training_state(1), path)
    save_checkpoint(_training_state(2), path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])  # a torn write

    state, used = load_checkpoint(path)
    assert used == prev_path(path) and state["global_step"] == 1


def test_missing_last_falls_back_to_prev(tmp_path):
    path = tmp_path / "last.pt"
    save_checkpoint(_training_state(1), path)
    save_checkpoint(_training_state(2), path)
    path.unlink()  # crash between rotating last -> prev and installing the new file
    state, used = load_checkpoint(path)
    assert used == prev_path(path) and state["global_step"] == 1


def test_loadable_file_without_matching_sidecar_is_used(tmp_path, capsys):
    path = tmp_path / "last.pt"
    save_checkpoint(_training_state(1), path)
    save_checkpoint(_training_state(2), path)
    sidecar_path(path).unlink()  # crash after installing last.pt, before its sidecar
    state, used = load_checkpoint(path)
    assert used == path and state["global_step"] == 2
    assert "matches no sidecar" in capsys.readouterr().out


def test_no_usable_checkpoint_lists_reasons(tmp_path):
    path = tmp_path / "last.pt"
    with pytest.raises(CheckpointError, match="missing"):
        load_checkpoint(path)
    path.write_bytes(b"garbage")
    with pytest.raises(CheckpointError, match="unreadable"):
        load_checkpoint(path)


def test_non_checkpoint_file_is_rejected(tmp_path):
    path = tmp_path / "last.pt"
    torch.save({"model_state_dict": {}}, path)  # no format_version
    with pytest.raises(CheckpointError, match="not a format"):
        load_checkpoint(path)


def test_serialization_error_leaves_existing_files_intact(tmp_path):
    path = tmp_path / "last.pt"
    save_checkpoint(_training_state(1), path)
    before = path.read_bytes()
    with pytest.raises((AttributeError, TypeError, pickle.PicklingError)):
        save_checkpoint({"bad": lambda: None}, path)  # lambdas cannot be pickled
    assert path.read_bytes() == before
    assert not prev_path(path).exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_failure_while_writing_temp_file_leaves_last_intact(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    save_checkpoint(_training_state(1), path)
    before = path.read_bytes()

    def failing_fsync(fd):
        raise OSError("disk full")

    monkeypatch.setattr(ckpt.os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(_training_state(2), path)
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))
    assert load_checkpoint(path)[0]["global_step"] == 1


def test_failed_rename_keeps_a_loadable_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    save_checkpoint(_training_state(1), path)
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append((Path(src).name, Path(dst).name))
        if Path(src).name == "last.pt.tmp":
            raise OSError("power cut")
        real_replace(src, dst)

    monkeypatch.setattr(ckpt.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="power cut"):
        save_checkpoint(_training_state(2), path)
    monkeypatch.undo()
    # last.pt was already rotated to last.prev.pt; the new file is still a .tmp.
    assert ("last.pt", "last.prev.pt") in calls and not path.exists()
    state, used = load_checkpoint(path)
    assert used == prev_path(path) and state["global_step"] == 1


def test_save_records_checkpoint_timings(tmp_path):
    with TimingLog(tmp_path / "timing.jsonl", run_id="x") as log:
        save_checkpoint(_training_state(1), tmp_path / "last.pt", timing_log=log)
        log.flush_summaries(step=0)
    lines = [json.loads(line) for line in (tmp_path / "timing.jsonl").read_text().splitlines()]
    assert {(line["stage"], line["substage"]) for line in lines} == {
        ("checkpoint", "serialize"),
        ("checkpoint", "fsync"),
        ("checkpoint", "replace"),
    }


def test_rng_round_trip_reproduces_all_generators(tmp_path):
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    state = capture_rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(1).item())

    save_checkpoint({"rng": state}, tmp_path / "last.pt")
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    restore_rng_state(load_checkpoint(tmp_path / "last.pt")[0]["rng"])
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected


def test_config_hash_is_canonical():
    a = {"lr": 1e-3, "dirs": {"train": Path("dataset/train")}, "epochs": [1, 2]}
    b = {"epochs": (1, 2), "dirs": {"train": "dataset/train"}, "lr": 0.001}
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash({**a, "lr": 2e-3})


def test_resume_compatibility(capsys):
    state = {"config_hash": "c1", "cache_manifest_sha256": "m1"}
    check_resume_compatible(state, "c1", "m1")
    with pytest.raises(CheckpointError, match="config hash"):
        check_resume_compatible(state, "c2", "m1")
    with pytest.raises(CheckpointError, match="cache manifest"):
        check_resume_compatible(state, "c1", "m2")
    check_resume_compatible(state, "c2", "m2", allow_config_change=True)
    assert "WARNING" in capsys.readouterr().out


def test_atomic_write_json(tmp_path):
    target = tmp_path / "done.json"
    atomic_write_json(target, {"b": 1, "a": [1, 2]})
    assert json.loads(target.read_text()) == {"a": [1, 2], "b": 1}
    assert not list(tmp_path.glob("*.tmp"))
