import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predictor.hivt_lite import HiVTLite
from src.predictor.train import compute_forecasting_metrics, evaluate, main


def _synthetic_case():
    """Four scenarios with hand-computable errors against an all-zero target."""
    loc = torch.zeros(4, 6, 60, 2)
    loc[..., 0] = 100.0  # every mode is far off unless overridden below
    target = torch.zeros(4, 60, 2)
    mask = torch.ones(4, 60, dtype=torch.bool)

    # Scenario 0: the best ADE and the best FDE come from different modes.
    loc[0, 0, :, 0] = 1.0
    loc[0, 0, -1, 0] = 3.0  # ADE 62/60, FDE 3
    loc[0, 1, :, 0] = 2.5
    loc[0, 1, -1, 0] = 0.5  # ADE 148/60, FDE 0.5

    # Scenario 1: only 30 valid steps; FDE is taken at step 29. A miss.
    mask[1, 30:] = False
    target[1, 30:] = float("nan")
    loc[1, 2] = torch.tensor([3.0, 4.0])  # ADE 5, FDE 5

    # Scenario 2: no ground truth, so it must not be counted.
    mask[2] = False

    # Scenario 3: FDE exactly at the threshold is not a miss.
    loc[3, 5] = torch.tensor([2.0, 0.0])  # ADE 2, FDE 2
    return loc, target, mask


def test_metrics_per_scenario():
    metrics = compute_forecasting_metrics(*_synthetic_case())
    torch.testing.assert_close(metrics["min_ade"], torch.tensor([62 / 60, 5.0, 2.0]))
    torch.testing.assert_close(metrics["min_fde"], torch.tensor([0.5, 5.0, 2.0]))
    assert metrics["miss"].tolist() == [False, True, False]


class _FixedModel(torch.nn.Module):
    def __init__(self, loc):
        super().__init__()
        self.loc = loc

    def forward(self, agent_hist, agent_hist_mask):
        return {"loc": self.loc[agent_hist]}


def test_evaluate_averages_over_scenarios_not_batches():
    loc, target, mask = _synthetic_case()
    # The stub receives scenario indices in place of histories.
    batches = [
        {
            "agent_hist": torch.tensor(indices),
            "agent_hist_mask": torch.tensor(indices),
            "focal_fut": target[indices],
            "focal_fut_mask": mask[indices],
        }
        for indices in ([0, 1, 2], [3])
    ]
    metrics = evaluate(_FixedModel(loc), batches, torch.device("cpu"), "off")
    assert metrics["minADE6"] == pytest.approx((62 / 60 + 5.0 + 2.0) / 3)
    assert metrics["minFDE6"] == pytest.approx((0.5 + 5.0 + 2.0) / 3)
    assert metrics["MR6"] == pytest.approx(1 / 3)


def _write_scenario(split_dir: Path, scenario_id: str) -> None:
    rows = [
        {
            "observed": t < 50,
            "track_id": track_id,
            "object_type": "vehicle",
            "object_category": 3 if track_id == "focal" else 2,
            "timestep": t,
            "position_x": float(t),
            "position_y": lane,
            "heading": 0.0,
            "velocity_x": 10.0,
            "velocity_y": 0.0,
            "scenario_id": scenario_id,
            "start_timestamp": 0.0,
            "end_timestamp": 10.9,
            "num_timestamps": 110,
            "focal_track_id": "focal",
            "city": "austin",
        }
        for track_id, lane in (("focal", 0.0), ("other", 3.5))
        for t in range(110)
    ]
    path = split_dir / scenario_id / f"scenario_{scenario_id}.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_single_epoch_smoke_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for scenario_id in ("t0", "t1", "t2"):
        _write_scenario(tmp_path / "train", scenario_id)
    for scenario_id in ("v0", "v1"):
        _write_scenario(tmp_path / "val", scenario_id)
    val_csv = tmp_path / "val.csv"
    val_csv.write_text("scenario_id,city\nv1,austin\n", encoding="utf-8")
    save_dir = tmp_path / "checkpoints"

    main(
        [
            f"--train-dir={tmp_path / 'train'}",
            f"--val-dir={tmp_path / 'val'}",
            f"--val-csv={val_csv}",
            f"--save-dir={save_dir}",
            "--epochs=1",
            "--batch-size=2",
            "--num-workers=0",
            "--amp",
        ]
    )

    checkpoint = torch.load(save_dir / "best_hivt_lite.pt", weights_only=True)
    assert set(checkpoint) == {
        "model_state_dict",
        "optimizer_state_dict",
        "epoch",
        "val_metrics",
    }
    assert checkpoint["epoch"] == 1
    assert set(checkpoint["val_metrics"]) == {"minADE6", "minFDE6", "MR6"}
    HiVTLite().load_state_dict(checkpoint["model_state_dict"])

    log = json.loads((save_dir / "metrics.json").read_text(encoding="utf-8"))
    assert log["amp"] == "off"  # --amp is ignored on CPU
    assert len(log["history"]) == 1
    for key, value in checkpoint["val_metrics"].items():
        assert log["history"][0][key] == pytest.approx(value)

    timing = log["history"][0]
    assert 0 < timing["epoch_seconds"] <= timing["elapsed_seconds"]
    assert timing["eta_seconds"] == 0.0  # the only epoch is done
    assert "eta=0:00:00" in capsys.readouterr().out
