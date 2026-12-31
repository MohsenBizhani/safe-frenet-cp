import itertools
import json
import math
import sys
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scenario_factory import write_ids_csv, write_split

from src.data.build_cache import build_split
from src.predictor.hivt_lite import HiVTLite
from src.predictor.hivt_lite_map import HiVTLiteMap
from src.predictor.train import EXIT_STOPPED, compute_deadline, lr_factor, main, subset_rows
from src.runtime.checkpoint import CheckpointError, load_checkpoint, prev_path

TRAIN_IDS = [f"t{i}" for i in range(5)]
VAL_IDS = ["v0", "v1"]


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    write_split(tmp / "train", TRAIN_IDS)
    write_split(tmp / "val", VAL_IDS)
    train_csv = write_ids_csv(tmp / "train_fit.csv", TRAIN_IDS)
    val_csv = write_ids_csv(tmp / "val_dev.csv", VAL_IDS)
    cache = tmp / "cache"
    assert build_split("train_fit", tmp / "train", train_csv, cache, workers=1, verify=0) == 0
    assert build_split("val_dev", tmp / "val", val_csv, cache, workers=1, verify=0) == 0
    return {"root": tmp, "cache": cache, "train_csv": train_csv, "val_csv": val_csv}


def _args(data, save_dir, *extra, cache=False):
    base = [
        f"--save-dir={save_dir}",
        "--epochs=2",
        "--batch-size=2",  # 3 batches per epoch
        "--num-workers=0",
        f"--val-final-csv={data['root'] / 'no_val_final.csv'}",
    ]
    if cache:
        base.append(f"--cache-dir={data['cache']}")
    else:
        base += [
            f"--train-dir={data['root'] / 'train'}",
            f"--val-dir={data['root'] / 'val'}",
            f"--train-csv={data['train_csv']}",
            f"--val-csv={data['val_csv']}",
        ]
    return base + list(extra)


def _final_state(save_dir):
    state, _ = load_checkpoint(save_dir / "last.pt")
    return state


def _losses(history):
    keys = ("epoch", "lr", "train_loss", "train_reg_loss", "train_cls_loss", "minADE6", "minFDE6")
    return [{k: entry[k] for k in keys} for entry in history]


def test_lr_schedules():
    args = Namespace(lr_schedule="epoch", epochs=5, warmup_epochs=0.0, min_lr_ratio=0.0)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    for epoch in range(1, 6):
        for batch in (0, 7):
            assert lr_factor(args, epoch, batch, 10) == pytest.approx(
                optimizer.param_groups[0]["lr"]
            )
        optimizer.step()
        scheduler.step()

    step = Namespace(lr_schedule="step", epochs=4, warmup_epochs=1.0, min_lr_ratio=0.01)
    assert lr_factor(step, 1, 0, 10) == pytest.approx(0.1)
    assert lr_factor(step, 1, 9, 10) == pytest.approx(1.0)
    assert lr_factor(step, 2, 0, 10) == pytest.approx(1.0)
    assert lr_factor(step, 4, 9, 10) == pytest.approx(0.01)
    values = [lr_factor(step, e, b, 10) for e in range(2, 5) for b in range(10)]
    assert all(a >= b for a, b in itertools.pairwise(values))


def test_deadline():
    assert compute_deadline(None, None, 100.0) is None
    assert compute_deadline(2.0, None, 100.0) == pytest.approx(100.0 + 7200.0)
    now = datetime(2025, 1, 1, 12, 0, 0)
    assert compute_deadline(None, "13:40", 0.0, now) == pytest.approx(100 * 60)
    assert compute_deadline(None, "11:00", 0.0, now) == pytest.approx(23 * 3600)  # tomorrow
    assert compute_deadline(1.0, "13:40", 0.0, now) == pytest.approx(3600)  # earliest wins


@pytest.mark.parametrize("cache", [False, True])
def test_interrupted_run_is_bit_identical_to_uninterrupted(data, tmp_path, cache, capsys):
    full_dir, split_dir = tmp_path / "full", tmp_path / "split"
    assert main(_args(data, full_dir, cache=cache)) == 0

    # Stop after 2 steps (mid-epoch), then after 3 more (crossing the epoch end), then finish.
    assert main(_args(data, split_dir, "--max-steps-this-run=2", cache=cache)) == EXIT_STOPPED
    state = _final_state(split_dir)
    assert (state["epoch"], state["next_batch"], state["global_step"]) == (1, 2, 2)
    args = _args(data, split_dir, "--resume=auto", "--max-steps-this-run=3", cache=cache)
    assert main(args) == EXIT_STOPPED
    state = _final_state(split_dir)
    assert (state["epoch"], state["next_batch"], state["global_step"]) == (2, 2, 5)
    assert main(_args(data, split_dir, "--resume=auto", cache=cache)) == 0
    out = capsys.readouterr().out
    assert "resumed from" in out and "stopped before epoch 2 batch 2" in out

    full, split = _final_state(full_dir), _final_state(split_dir)
    for name, tensor in full["model_state_dict"].items():
        assert torch.equal(tensor, split["model_state_dict"][name]), name
    assert full["global_step"] == split["global_step"] == 6
    full_log = json.loads((full_dir / "metrics.json").read_text())
    split_log = json.loads((split_dir / "metrics.json").read_text())
    assert _losses(full_log["history"]) == _losses(split_log["history"])
    assert len(split_log["sessions"]) == 3
    assert split_log["args"]["train_csv"].endswith("train_fit.csv")

    # Rerunning a finished run is a no-op that exits 0 (for a scheduled retry loop).
    assert main(_args(data, split_dir, "--resume=auto", cache=cache)) == 0
    assert "already finished" in capsys.readouterr().out


def test_resume_auto_without_checkpoint_starts_fresh(data, tmp_path, capsys):
    assert main(_args(data, tmp_path / "run", "--resume=auto", "--epochs=1")) == 0
    assert "starting a new run" in capsys.readouterr().out


def test_resume_refuses_a_changed_config(data, tmp_path):
    save_dir = tmp_path / "run"
    assert main(_args(data, save_dir, "--max-steps-this-run=1")) == EXIT_STOPPED
    with pytest.raises(CheckpointError, match="config hash"):
        main(_args(data, save_dir, "--resume=auto", "--lr=1e-3"))
    # Execution-only flags may change.
    args = _args(data, save_dir, "--resume=auto", "--checkpoint-minutes=5", "--max-hours=10")
    assert main(args) == 0


def test_resume_falls_back_to_prev_when_last_is_corrupt(data, tmp_path, capsys):
    save_dir = tmp_path / "run"
    assert main(_args(data, save_dir, "--max-steps-this-run=4")) == EXIT_STOPPED
    # Epoch end (step 3) and the stop (step 4) each saved; last.prev.pt is the epoch end.
    last = save_dir / "last.pt"
    last.write_bytes(last.read_bytes()[:100])
    assert main(_args(data, save_dir, "--resume=auto", "--max-steps-this-run=1")) == EXIT_STOPPED
    assert f"resumed from {prev_path(last)}" in capsys.readouterr().out


def test_select_last_writes_final_checkpoint(data, tmp_path):
    save_dir = tmp_path / "run"
    assert main(_args(data, save_dir, "--select=last", "--epochs=1", cache=True)) == 0
    assert not (save_dir / "best_hivt_lite.pt").exists()
    checkpoint = torch.load(save_dir / "final.pt", weights_only=True)
    assert set(checkpoint) == {"model_state_dict", "optimizer_state_dict", "epoch", "val_metrics"}
    HiVTLite().load_state_dict(checkpoint["model_state_dict"])


def test_time_limit_stops_with_exit_code_3(data, tmp_path, capsys):
    save_dir = tmp_path / "run"
    # A deadline already inside the safety margin stops before the first step.
    assert main(_args(data, save_dir, "--max-hours=0.001")) == EXIT_STOPPED
    state = _final_state(save_dir)
    assert (state["epoch"], state["next_batch"], state["global_step"]) == (1, 0, 0)
    assert "rerun with --resume auto" in capsys.readouterr().out


def test_timing_and_memory_logs(data, tmp_path):
    save_dir = tmp_path / "run"
    assert main(_args(data, save_dir, "--epochs=1", "--timing-every=1")) == 0
    lines = [json.loads(x) for x in (save_dir / "timing.jsonl").read_text().splitlines()]
    pairs = {(line["stage"], line["substage"]) for line in lines}
    for substage in ("data_wait", "h2d", "forward", "loss", "backward", "optimizer", "step_total"):
        assert ("train", substage) in pairs
    assert ("eval", "inference") in pairs
    assert {("checkpoint", s) for s in ("serialize", "fsync", "replace")} <= pairs
    assert all(math.isfinite(line.get("mean_s", 0.0)) for line in lines)


@pytest.mark.parametrize("accum", [1, 2])
def test_map_model_resume_is_bit_identical(data, tmp_path, accum):
    extra = [
        "--model=hivt_lite_map",
        f"--grad-accum={accum}",
        "--lr-schedule=step",
        "--warmup-epochs=0.5",
    ]
    full_dir, split_dir = tmp_path / "full", tmp_path / "split"
    assert main(_args(data, full_dir, *extra, cache=True)) == 0
    # 3 micro-batches per epoch: with accum=2 the optimizer steps after batches 2 and 3.
    assert main(_args(data, split_dir, *extra, "--max-steps-this-run=1", cache=True)) == 3
    state = _final_state(split_dir)
    assert state["next_batch"] == accum and state["global_step"] == 1
    assert state["model_name"] == "hivt_lite_map" and state["model_config"]["head"] == "oriented"
    assert main(_args(data, split_dir, *extra, "--resume=auto", cache=True)) == 0
    full, split = _final_state(full_dir), _final_state(split_dir)
    assert full["global_step"] == split["global_step"] == (6 if accum == 1 else 4)
    for name, tensor in full["model_state_dict"].items():
        assert torch.equal(tensor, split["model_state_dict"][name]), name
    best = torch.load(full_dir / "best_hivt_lite_map.pt", weights_only=True)
    assert best["model_name"] == "hivt_lite_map"
    HiVTLiteMap(**best["model_config"]).load_state_dict(best["model_state_dict"])


def test_map_model_needs_the_cache(data, tmp_path):
    with pytest.raises(SystemExit):
        main(_args(data, tmp_path / "run", "--model=hivt_lite_map"))


def test_subset_rows_are_a_stable_hash_subset():
    ids = [f"id{i}" for i in range(4000)]
    rows = subset_rows(ids, 0.25, seed=7)
    assert abs(len(rows) - 1000) < 100
    assert rows == sorted(rows)
    shuffled = list(reversed(ids))
    picked = {shuffled[r] for r in subset_rows(shuffled, 0.25, seed=7)}
    assert picked == {ids[r] for r in rows}
    assert subset_rows(ids, 0.25, seed=8) != rows


def test_train_subset_fraction(data, tmp_path, capsys):
    args = _args(data, tmp_path / "run", "--epochs=1", "--train-subset-fraction=0.5", cache=True)
    assert main(args) == 0
    expected = len(subset_rows(TRAIN_IDS, 0.5, seed=7))
    assert f"train={expected} " in capsys.readouterr().out


def test_m2a_fix_flags_reach_the_model_and_resume_exactly(data, tmp_path):
    fixes = [
        "--model=hivt_lite_map",
        "--mode-query=concat",
        "--agent-neighbors=all_agents",
        "--agent-map-knn=8",
        "--decoder-knn=192",
        "--grad-accum=2",
    ]
    full_dir, split_dir = tmp_path / "full", tmp_path / "split"
    assert main(_args(data, full_dir, *fixes, cache=True)) == 0
    assert main(_args(data, split_dir, *fixes, "--max-steps-this-run=1", cache=True)) == 3
    assert main(_args(data, split_dir, *fixes, "--resume=auto", cache=True)) == 0
    full, split = _final_state(full_dir), _final_state(split_dir)
    config = full["model_config"]
    assert (config["mode_query"], config["agent_neighbors"]) == ("concat", "all_agents")
    assert (config["agent_map_knn"], config["decoder_knn"]) == (8, 192)
    for name, tensor in full["model_state_dict"].items():
        assert torch.equal(tensor, split["model_state_dict"][name]), name
    # A different fix set is a different configuration: resuming it is refused.
    with pytest.raises(CheckpointError, match="config hash"):
        main(_args(data, split_dir, "--model=hivt_lite_map", "--resume=auto", cache=True))
