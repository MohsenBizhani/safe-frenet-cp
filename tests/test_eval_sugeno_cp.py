import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_sugeno_cp as evaluation

from src.predictor.hivt_lite import HiVTLite


def _write_csv(path: Path, ids) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("scenario_id\n" + "".join(f"{i}\n" for i in ids), encoding="utf-8")
    return path


def _write_scenario(
    split_dir: Path, scenario_id: str, with_av: bool = True, steps: int = 110
) -> Path:
    """Focal drives along +y from (100, 200); the AV is 20 m behind it."""
    tracks = [("focal", 0.0)] + ([("AV", -20.0)] if with_av else [])
    rows = [
        {
            "track_id": track_id,
            "timestep": t,
            "position_x": 100.0,
            "position_y": 200.0 + offset + (t - 49) * 0.5,
            "heading": float(np.pi / 2),
            "velocity_x": 0.0,
            "velocity_y": 5.0,
            "focal_track_id": "focal",
        }
        for track_id, offset in tracks
        for t in range(steps)
    ]
    path = split_dir / scenario_id / f"scenario_{scenario_id}.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_disjoint_splits_pass(tmp_path):
    calib = _write_csv(tmp_path / "splits" / "train_calibration.csv", ["a", "b"])
    _write_csv(tmp_path / "splits" / "train_fit.csv", ["c"])
    evaluation.check_splits(["a", "b"], ["v"], calib)


@pytest.mark.parametrize(
    ("calib_ids", "val_ids", "message"),
    [
        (["a", "a"], ["v"], "more than once"),
        (["a", "v"], ["v"], "validation set"),
        (["a", "c"], ["v"], "train_fit"),
    ],
)
def test_leaky_splits_are_rejected(tmp_path, calib_ids, val_ids, message):
    _write_csv(tmp_path / "train_fit.csv", ["c"])
    with pytest.raises(ValueError, match=message):
        evaluation.check_splits(calib_ids, val_ids, tmp_path / "train_calibration.csv")


def test_training_split_is_verified_from_the_run_log(tmp_path):
    checkpoint = tmp_path / "best.pt"
    with pytest.warns(UserWarning, match="cannot verify"):
        assert not evaluation.check_training_split(checkpoint, ["a"])

    def log(train_csv):
        text = json.dumps({"args": {"train_csv": train_csv}})
        (tmp_path / "metrics.json").write_text(text, encoding="utf-8")

    log(str(_write_csv(tmp_path / "fit.csv", ["b"])))
    assert evaluation.check_training_split(checkpoint, ["a"])
    with pytest.raises(ValueError, match="data leak"):
        evaluation.check_training_split(checkpoint, ["b"])
    log(None)  # trained on the whole train directory
    with pytest.raises(ValueError, match="data leak"):
        evaluation.check_training_split(checkpoint, ["a"])


def test_ego_state_is_in_the_focal_frame(tmp_path):
    ego = evaluation.load_ego_state(_write_scenario(tmp_path, "a"))
    assert ego == pytest.approx((-20.0, 0.0, 0.0, 5.0), abs=1e-9)
    assert evaluation.load_ego_state(_write_scenario(tmp_path, "b", with_av=False)) is None


def test_overlap_with_recorded_future():
    wrapper = SimpleNamespace(to_frenet=lambda state: SimpleNamespace(s=state[0], d=state[1]))
    plan = np.stack([np.arange(4.0), np.zeros(4)], axis=1)  # s = 0, 1, 2, 3
    future = np.array([[50.0, 0.0], [2.0, 1.0], [50.0, 0.0]])
    assert evaluation.overlaps_truth(wrapper, plan, future, np.array([True, True, True]))
    assert not evaluation.overlaps_truth(wrapper, plan, future, np.array([True, False, True]))


def test_plan_statistics():
    stats = evaluation.plan_statistics([(True, 0.0, 1.0, False), (False, 2.0, 3.0, True)])
    assert stats == pytest.approx(
        {
            "feasible_rate": 0.5,
            "mean_slack": 1.0,
            "p50_ms": 2.0,
            "p95_ms": 2.9,
            "true_overlap_rate": 0.5,
        }
    )
    assert set(evaluation.plan_statistics([]).values()) == {None}


def _fake_planner():
    """Reports infeasible whenever any box is inflated, on a +x reference."""

    def plan(start, obstacles, config):
        inflated = any(box.radius > 0 for box in obstacles)
        points = [SimpleNamespace(s=start.s + 0.5 * k, d=start.d) for k in range(61)]
        return SimpleNamespace(
            best_trajectory=points,
            feasible=not inflated,
            slack_violation=float(inflated),
            cost=0.0,
        )

    return SimpleNamespace(
        State2D=lambda x, y, yaw, v: SimpleNamespace(x=x, y=y, yaw=yaw, v=v),
        ObstacleBox=lambda s, d, half_s, half_d, radius, t_start, t_end: SimpleNamespace(
            radius=radius
        ),
        PlannerConfig=lambda: None,
        cartesian_to_frenet=lambda state, ref: SimpleNamespace(s=state.x, d=state.y, kappa=0.0),
        frenet_to_cartesian=lambda p, ref: SimpleNamespace(x=p.s, y=p.d, yaw=0.0, v=5.0),
        plan_slack_aware_sa=plan,
    )


def _setup_run(tmp_path, monkeypatch) -> list[str]:
    """Write tiny splits and a checkpoint; return the CLI arguments."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(evaluation, "load_planner", _fake_planner)
    calib_ids = [f"c{i}" for i in range(4)]
    for scenario_id in calib_ids:
        _write_scenario(tmp_path / "train", scenario_id)
    _write_scenario(tmp_path / "val", "v0")
    _write_scenario(tmp_path / "val", "v1")
    _write_scenario(tmp_path / "val", "v2", with_av=False)
    calib_csv = _write_csv(tmp_path / "splits" / "train_calibration.csv", calib_ids)
    fit_csv = _write_csv(tmp_path / "splits" / "train_fit.csv", ["other"])

    torch.manual_seed(0)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    torch.save({"model_state_dict": HiVTLite().state_dict(), "epoch": 3}, run_dir / "best.pt")
    log = json.dumps({"args": {"train_csv": str(fit_csv)}})
    (run_dir / "metrics.json").write_text(log, encoding="utf-8")
    return [
        f"--checkpoint={run_dir / 'best.pt'}",
        f"--calib-csv={calib_csv}",
        f"--train-dir={tmp_path / 'train'}",
        f"--val-dir={tmp_path / 'val'}",
        "--alpha=0.5",
        "--planner-samples=10",
        f"--out-json={tmp_path / 'out' / 'report.json'}",
        "--batch-size=2",
        "--num-workers=0",
    ]


def test_end_to_end_report(tmp_path, monkeypatch):
    evaluation.main(_setup_run(tmp_path, monkeypatch))

    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["training_split_verified"] and report["checkpoint_epoch"] == 3
    assert (report["n_calibration"], report["n_validation"]) == (4, 3)
    assert report["conformal_quantile_q"] > 0
    assert 0.0 <= report["empirical_coverage"] <= 1.0
    assert {"minADE6", "minFDE6", "MR6", "brier-minFDE6"} <= set(report)
    # The Brier penalty lies in [0, 1].
    assert report["minFDE6"] <= report["brier-minFDE6"] <= report["minFDE6"] + 1.0
    assert report["n_partial_future"] == {"calibration": 0, "validation": 0}
    planner = report["planner"]
    assert (planner["n_scenarios"], planner["n_skipped_no_av"]) == (2, 1)
    assert planner["no_cp"]["feasible_rate"] == 1.0
    assert planner["sugeno_cp"]["feasible_rate"] == 0.0
    assert planner["sugeno_cp"]["mean_slack"] == 1.0


# "v0" is probed before inference; "v1" and "c3" are only reached inside the loops.
@pytest.mark.parametrize(
    ("split", "scenario_id", "name"),
    [("val", "v0", "validation"), ("val", "v1", "validation"), ("train", "c3", "calibration")],
)
def test_history_only_scenarios_are_rejected(tmp_path, monkeypatch, split, scenario_id, name):
    argv = _setup_run(tmp_path, monkeypatch)
    path = tmp_path / split / scenario_id / f"scenario_{scenario_id}.parquet"
    table = pq.read_table(path)
    pq.write_table(table.filter(pa.compute.less(table["timestep"], 50)), path)

    with pytest.raises(ValueError, match=f"{name} split lacks future ground truth"):
        evaluation.main(argv)
    assert not (tmp_path / "out" / "report.json").exists()


def test_require_future_counts_partial_futures():
    mask = torch.ones(3, 60, dtype=torch.bool)
    mask[1, 30:] = False
    assert evaluation.require_future(mask, ["a", "b", "c"], "validation") == 1
    mask[2] = False
    with pytest.raises(ValueError, match="1 of 3 .* for example c"):
        evaluation.require_future(mask, ["a", "b", "c"], "validation")


def test_brier_min_fde_uses_the_probability_of_the_best_fde_mode():
    loc = torch.zeros(2, 6, 60, 2)
    loc[..., 0] = 10.0
    loc[0, 2, -1] = torch.tensor([3.0, 4.0])  # best final error: 5 m
    loc[1, 4, 29] = torch.tensor([0.0, 1.0])  # best at the last valid step: 1 m
    loc[1, 0, -1] = 0.0  # perfect only at a step without ground truth
    fut = torch.zeros(2, 60, 2)
    fut[1, 30:] = float("nan")
    mask = torch.ones(2, 60, dtype=torch.bool)
    mask[1, 30:] = False
    logits = torch.zeros(2, 6)
    logits[0, 2] = math.log(5.0)  # p = 5 / 10
    logits[1, 0] = 100.0  # the confident mode is not k*, so p_k* is about 0

    result = evaluation.brier_min_fde(loc, logits, fut, mask)

    torch.testing.assert_close(result, torch.tensor([5.0 + 0.25, 1.0 + 1.0]))
    with pytest.raises(ValueError, match="valid future step"):
        evaluation.brier_min_fde(loc, logits, fut, torch.zeros_like(mask))
