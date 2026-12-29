import math
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predictor.dataset import AV2MotionDataset
from src.predictor.hivt_lite import HiVTLite, HiVTLiteLoss

FOCAL_HEADING = 2.0
FOCAL_ANCHOR = np.array([5000.0, -3000.0])
SPEED = 10.0
FORWARD = np.array([math.cos(FOCAL_HEADING), math.sin(FOCAL_HEADING)])
LEFT = np.array([-FORWARD[1], FORWARD[0]])


def _track(track_id, steps, forward_offset=0.0, left_offset=0.0, heading_offset=0.0):
    """Rows for an agent driving parallel to the focal agent."""
    rows = []
    for t in steps:
        along = forward_offset + SPEED * 0.1 * (t - 49)
        pos = FOCAL_ANCHOR + along * FORWARD + left_offset * LEFT
        rows.append(
            {
                "observed": t < 50,
                "track_id": track_id,
                "object_type": "vehicle",
                "object_category": 3 if track_id == "focal" else 2,
                "timestep": t,
                "position_x": float(pos[0]),
                "position_y": float(pos[1]),
                "heading": FOCAL_HEADING + heading_offset,
                "velocity_x": float(SPEED * FORWARD[0]),
                "velocity_y": float(SPEED * FORWARD[1]),
                "scenario_id": "",
                "start_timestamp": 0.0,
                "end_timestamp": 10.9,
                "num_timestamps": 110,
                "focal_track_id": "focal",
                "city": "austin",
            }
        )
    return rows


def _write_scenario(split_dir: Path, scenario_id: str, rows: list[dict]) -> None:
    rows = [{**row, "scenario_id": scenario_id} for row in rows]
    path = split_dir / scenario_id / f"scenario_{scenario_id}.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def split_dir(tmp_path: Path) -> Path:
    rows = [
        # Listed first so that focal-at-index-0 is not an accident of row order.
        *_track("far", range(110), left_offset=40.0),
        *_track("near", range(20, 110), left_offset=3.0, heading_offset=math.pi / 2),
        *_track("left_early", range(30), left_offset=1.0),
        *_track("future_only", range(50, 110), left_offset=0.5),
        *_track("focal", range(100)),
    ]
    _write_scenario(tmp_path, "aaa", rows)
    _write_scenario(tmp_path, "bbb", _track("focal", range(50)))
    return tmp_path


def test_dataset_shapes_and_dtypes(split_dir):
    dataset = AV2MotionDataset(split_dir, max_agents=8)
    assert len(dataset) == 2
    sample = dataset[0]
    expected = {
        "agent_hist": ((8, 50, 6), torch.float32),
        "agent_hist_mask": ((8, 50), torch.bool),
        "focal_fut": ((60, 2), torch.float32),
        "focal_fut_mask": ((60,), torch.bool),
    }
    assert set(sample) == set(expected)
    for key, (shape, dtype) in expected.items():
        assert sample[key].shape == shape, key
        assert sample[key].dtype == dtype, key


def test_dataset_local_frame(split_dir):
    sample = AV2MotionDataset(split_dir)[0]
    hist, fut = sample["agent_hist"], sample["focal_fut"]

    # Focal at t=49: origin, heading along +x, velocity along +x.
    expected = torch.tensor([0.0, 0.0, SPEED, 0.0, 1.0, 0.0])
    torch.testing.assert_close(hist[0, 49], expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(hist[0, 0, :2], torch.tensor([-49.0, 0.0]), atol=1e-4, rtol=0)
    torch.testing.assert_close(fut[0], torch.tensor([1.0, 0.0]), atol=1e-4, rtol=0)

    # "near" is 3 m to the left (+y) and turned 90 degrees.
    torch.testing.assert_close(hist[1, 49, :2], torch.tensor([0.0, 3.0]), atol=1e-4, rtol=0)
    torch.testing.assert_close(hist[1, 49, 4:], torch.tensor([0.0, 1.0]), atol=1e-4, rtol=0)

    assert sample["focal_fut_mask"][:50].all()
    assert not sample["focal_fut_mask"][50:].any()
    assert torch.all(fut[50:] == 0)


def test_dataset_agent_selection(split_dir):
    sample = AV2MotionDataset(split_dir)[0]
    hist, mask = sample["agent_hist"], sample["agent_hist_mask"]
    # focal, near, far (present at t=49), then left_early; future_only is excluded.
    assert hist[1, 49, 1].item() == pytest.approx(3.0, abs=1e-4)
    assert hist[2, 49, 1].item() == pytest.approx(40.0, abs=1e-4)
    assert mask[3].sum() == 30
    assert not mask[4:].any()
    assert not mask[1, :20].any() and mask[1, 20:].all()
    assert torch.all(hist[~mask] == 0)

    truncated = AV2MotionDataset(split_dir, max_agents=2)[0]
    torch.testing.assert_close(truncated["agent_hist"], hist[:2])


def test_dataset_scenario_selection(split_dir):
    assert len(AV2MotionDataset(split_dir, max_scenarios=1)) == 1
    dataset = AV2MotionDataset(split_dir, scenario_ids=["bbb"])
    assert len(dataset) == 1
    assert not dataset[0]["focal_fut_mask"].any()
    with pytest.raises(FileNotFoundError):
        AV2MotionDataset(split_dir, scenario_ids=["missing"])


def _random_batch(batch=2, agents=5):
    generator = torch.Generator().manual_seed(0)
    hist = torch.randn(batch, agents, 50, 6, generator=generator)
    hist[..., :4] *= 10.0
    heading = torch.rand(batch, agents, 50, generator=generator) * 2 * math.pi
    hist[..., 4], hist[..., 5] = heading.cos(), heading.sin()
    hist[:, 0, 49] = torch.tensor([0.0, 0.0, 5.0, 0.0, 1.0, 0.0])
    mask = torch.ones(batch, agents, 50, dtype=torch.bool)
    mask[:, 1, :20] = False  # late arrival
    mask[:, 2, 30:] = False  # early departure
    mask[:, -1] = False  # padding slot
    hist[~mask] = 0.0
    return hist, mask


def _assert_valid_output(out, batch):
    assert out["loc"].shape == (batch, 6, 60, 2)
    assert out["scale"].shape == (batch, 6, 60, 2)
    assert out["pi_logits"].shape == (batch, 6)
    for value in out.values():
        assert torch.isfinite(value).all()
    assert (out["scale"] > 0).all()


def test_model_forward_shapes():
    torch.manual_seed(0)
    _assert_valid_output(HiVTLite()(*_random_batch()), batch=2)


def test_model_ignores_masked_values():
    torch.manual_seed(0)
    model = HiVTLite().eval()
    hist, mask = _random_batch()
    noisy = torch.where(mask.unsqueeze(-1), hist, 1e4)
    with torch.no_grad():
        first, second = model(hist, mask), model(noisy, mask)
    for key in first:
        torch.testing.assert_close(first[key], second[key])


def test_model_is_invariant_to_scene_rotation_and_translation():
    torch.manual_seed(0)
    model = HiVTLite().eval()
    hist, mask = _random_batch()
    c, s = math.cos(1.2), math.sin(1.2)
    rot = torch.tensor([[c, s], [-s, c]])  # row vectors, +1.2 rad
    moved = hist.clone()
    moved[..., :2] = hist[..., :2] @ rot + torch.tensor([30.0, -20.0])
    moved[..., 2:4] = hist[..., 2:4] @ rot
    moved[..., 4:6] = hist[..., 4:6] @ rot
    with torch.no_grad():
        first, second = model(hist, mask), model(moved, mask)
    for key in first:
        torch.testing.assert_close(first[key], second[key], atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_amp_forward_and_backward(dtype):
    torch.manual_seed(0)
    model, criterion = HiVTLite(), HiVTLiteLoss()
    hist, mask = _random_batch()
    with torch.amp.autocast("cpu", dtype=dtype):
        out = model(hist, mask)
        loss = criterion(out, torch.zeros(2, 60, 2), torch.ones(2, 60, dtype=torch.bool))["loss"]
    _assert_valid_output(out, batch=2)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("winner", ["ade", "fde"])
def test_loss_backward_is_finite(winner):
    torch.manual_seed(0)
    model, criterion = HiVTLite(), HiVTLiteLoss(winner=winner)
    hist, mask = _random_batch(batch=3)
    fut = torch.randn(3, 60, 2) * 10.0
    fut_mask = torch.ones(3, 60, dtype=torch.bool)
    fut_mask[1, 30:] = False
    fut_mask[2] = False  # no ground truth at all
    fut[~fut_mask] = float("nan")

    losses = criterion(model(hist, mask), fut, fut_mask)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_loss_picks_winner_and_matches_laplace_nll():
    fut = torch.zeros(1, 60, 2)
    mask = torch.ones(1, 60, dtype=torch.bool)
    loc = torch.full((1, 6, 60, 2), 5.0)
    loc[0, 3] = 1.0  # best on average
    loc[0, 4] = 2.0
    loc[0, 4, -1] = 0.0  # best at the final step
    pred = {"loc": loc, "scale": torch.ones_like(loc), "pi_logits": torch.zeros(1, 6)}

    ade = HiVTLiteLoss(winner="ade")(pred, fut, mask)
    assert ade["best_mode"].item() == 3
    assert ade["reg_loss"].item() == pytest.approx(2 * (math.log(2) + 1.0))
    assert ade["cls_loss"].item() == pytest.approx(math.log(6))
    assert HiVTLiteLoss(winner="fde")(pred, fut, mask)["best_mode"].item() == 4
