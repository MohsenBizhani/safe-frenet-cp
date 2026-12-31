import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_sugeno_cp
from scenario_factory import write_ids_csv, write_split

from src.data.build_cache import build_split, extract_scenario
from src.data.cached_dataset import CachedSceneDataset
from src.predictor.hivt_lite_map import (
    HiVTLiteMap,
    HiVTLiteMapLoss,
    batch_inputs,
    knn_indices,
    motion_axes,
)

IDS = [f"m{i}" for i in range(6)]
FIXED = {"mode_query": "concat", "agent_neighbors": "all_agents", "decoder_knn": 192}
CONFIGS = [
    {},
    {"mode_query": "concat"},
    {"agent_neighbors": "all_agents", "agent_map_knn": 8},
    {"decoder_knn": 192},
    FIXED,
]


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("map")
    write_split(tmp / "raw", IDS)
    csv = write_ids_csv(tmp / "ids.csv", IDS)
    assert build_split("s", tmp / "raw", csv, tmp / "cache", workers=1, verify=0) == 0
    return CachedSceneDataset(tmp / "cache", "s").__getitems__(list(range(len(IDS))))


def _model(**kwargs):
    torch.manual_seed(0)
    return HiVTLiteMap(dropout=0.0, **kwargs).eval()


def _run(model, batch):
    args, kwargs = batch_inputs(batch)
    with torch.no_grad():
        return model(*args, **kwargs)


def _transform(batch, angle, shift):
    """The same scene, rotated by ``angle`` and shifted by ``shift`` (inputs only)."""
    cos, sin = math.cos(angle), math.sin(angle)
    rot = torch.tensor([[cos, sin], [-sin, cos]])  # row vectors: v @ rot rotates by +angle
    out = dict(batch)
    hist = batch["agent_hist"].clone()
    hist[..., :2] = hist[..., :2] @ rot + torch.tensor(shift)
    hist[..., 2:4] = hist[..., 2:4] @ rot
    hist[..., 4:6] = hist[..., 4:6] @ rot
    out["agent_hist"] = torch.where(batch["agent_hist_mask"][..., None], hist, 0.0)
    anchor = batch["lane_anchor"].clone()
    anchor[..., :2] = anchor[..., :2] @ rot + torch.tensor(shift)
    anchor[..., 2:] = anchor[..., 2:] @ rot
    out["lane_anchor"] = torch.where(batch["lane_valid"][..., None], anchor, 0.0)
    return out


def test_output_contract(batch):
    model = _model()
    out = _run(model, batch)
    B = len(IDS)
    for name in ("loc", "scale", "scale_axes"):
        assert out[name].shape == (B, 6, 60, 2) and out[name].dtype == torch.float32
        assert torch.isfinite(out[name]).all()
    assert out["pi_logits"].shape == (B, 6)
    assert (out["scale"] > 0).all()
    torch.testing.assert_close(out["scale_axes"].norm(dim=-1), torch.ones(B, 6, 60))
    agents = out["agents"]
    assert agents["loc"].shape == (B, 8, 6, 60, 2)
    assert agents["valid"][:, 0].all() and agents["valid"][:, 1].all()  # focal and "scored"
    assert not agents["valid"][:, 2:].any()
    assert sum(p.numel() for p in model.parameters()) <= 5_000_000
    assert model.last_knn_candidates == (B, 32 + 160, 2)  # anchors only, never lane points


def test_input_keys_exclude_targets():
    assert not [k for k in HiVTLiteMap.input_keys if any(s in k for s in ("fut", "label", "ego"))]


@pytest.mark.parametrize("head", ["oriented", "isotropic"])
@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: "-".join(map(str, c.values())) or "m2a")
def test_rigid_transform_invariance(batch, head, config):
    model = _model(head=head, **config)
    reference = _run(model, batch)
    moved = _run(model, _transform(batch, angle=1.1, shift=(250.0, -80.0)))
    for name in ("loc", "scale", "scale_axes", "pi_logits"):
        torch.testing.assert_close(moved[name], reference[name], atol=1e-4, rtol=0)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: "-".join(map(str, c.values())) or "m2a")
def test_masked_inputs_are_ignored(batch, config):
    model = _model(**config)
    reference = _run(model, batch)
    noisy = dict(batch)
    garbage = torch.randn_like(batch["agent_hist"]) * 1000
    noisy["agent_hist"] = torch.where(
        batch["agent_hist_mask"][..., None], batch["agent_hist"], garbage
    )
    invalid = ~batch["lane_valid"]
    noisy["lane_local"] = torch.where(
        invalid[..., None, None],
        torch.randn_like(batch["lane_local"].float()).half() * 100,
        batch["lane_local"],
    )
    noisy["lane_anchor"] = torch.where(
        invalid[..., None], torch.randn_like(batch["lane_anchor"]) * 1000, batch["lane_anchor"]
    )
    out = _run(model, noisy)
    for name in ("loc", "scale", "pi_logits"):
        torch.testing.assert_close(out[name], reference[name], atol=1e-5, rtol=0)


def test_future_rows_do_not_change_model_inputs(tmp_path):
    write_split(tmp_path / "full", ["f0"])
    write_split(tmp_path / "past", ["f0"])
    path = tmp_path / "past" / "f0" / "scenario_f0.parquet"
    table = pq.read_table(path)
    pq.write_table(table.filter(pc.less(table["timestep"], 50)), path)
    full = extract_scenario(tmp_path / "full" / "f0" / "scenario_f0.parquet")
    past = extract_scenario(path)
    for key in HiVTLiteMap.input_keys:
        assert np.array_equal(full[key], past[key]), key
    assert full["focal_fut_mask"].any() and not past["focal_fut_mask"].any()


def test_knn_indices():
    anchors = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [2.0, 0.0]]])
    valid = torch.tensor([[True, True, True, False]])
    index, mask = knn_indices(anchors, valid, k=3)
    assert index[0, 0].tolist() == [0, 1, 2] and mask[0, 0].all()
    assert index[0, 3, 0].item() == 3 and mask[0, 3].tolist() == [True, True, True]
    index, mask = knn_indices(anchors, valid, k=4, queries=torch.tensor([[2]]))
    assert index[0, 0, 0].item() == 2 and mask[0, 0].tolist() == [True, True, True, False]
    with pytest.raises(ValueError):
        knn_indices(torch.zeros(1, 4, 20, 2), valid, 3)


def test_motion_axes():
    loc = torch.zeros(1, 6, 2)
    loc[0, :3, 0] = torch.tensor([1.0, 2.0, 3.0])  # moves along +x, then turns to +y
    loc[0, 3:, 0] = 3.0
    loc[0, 3:, 1] = torch.tensor([1.0, 2.0, 3.0])
    axes = motion_axes(loc)
    torch.testing.assert_close(axes[0, 0], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(axes[0, -1], torch.tensor([0.0, 1.0]))
    parked = motion_axes(torch.zeros(1, 4, 2))
    torch.testing.assert_close(parked, torch.tensor([[1.0, 0.0]]).expand(1, 4, 2))
    stop = torch.zeros(1, 5, 2)
    stop[0, :, 0] = torch.tensor([1.0, 2.0, 2.0, 2.0, 2.0])  # stops: last axis is carried
    torch.testing.assert_close(motion_axes(stop)[0, -1], torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("config", [{}, FIXED], ids=["m2a", "fixed"])
def test_autocast_backward_is_finite(batch, dtype, config):
    torch.manual_seed(0)
    model = HiVTLiteMap(**config).train()
    args, kwargs = batch_inputs(batch)
    with torch.autocast("cpu", dtype=dtype, enabled=dtype != torch.float32):
        out = model(*args, **kwargs)
        losses = HiVTLiteMapLoss()(out, batch["agent_fut"], batch["agent_fut_mask"])
    assert out["loc"].dtype == torch.float32 and losses["loss"].dtype == torch.float32
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def _toy_pred(B=2, P=2, K=3, T=4):
    zeros = torch.zeros(B, P, K, T, 2)
    axes = zeros.clone()
    axes[..., 0] = 1.0
    return {
        "agents": {
            "loc": zeros.clone(),
            "scale": torch.ones(B, P, K, T, 2),
            "scale_axes": axes,
            "pi_logits": torch.zeros(B, P, K),
            "proposal_loc": zeros.clone(),
            "proposal_scale": torch.ones(B, P, K, T, 2),
            "proposal_axes": axes.clone(),
            "valid": torch.tensor([[True, True], [True, False]]),
        }
    }


def test_loss_closed_form_and_winners():
    pred = _toy_pred()
    agents = pred["agents"]
    agents["loc"][0, 0, 2] = torch.tensor([3.0, 0.0])  # refined mode 2 is right at the end
    agents["proposal_loc"][0, 0, 1] = torch.tensor([3.0, 0.0])
    target = torch.zeros(2, 2, 4, 2)
    target[..., 0] = 3.0
    mask = torch.ones(2, 2, 4, dtype=torch.bool)
    mask[1, 0] = False  # no future for scenario 1 agent 0; agent 1 is invalid
    losses = HiVTLiteMapLoss(other_weight=0.5)(pred, target, mask)
    # Only (0, 0) and (0, 1) count, with weights 1 and 0.5. Agent (0, 0): proposal and
    # refined winner k_p = 1 (proposal endpoint); the refined mode 1 is at 0 -> error 3.
    log2 = math.log(2.0)
    prop_00 = 2 * log2  # proposal mode 1 sits on the target
    ref_00 = 2 * log2 + 3.0
    prop_01 = ref_01 = 2 * log2 + 3.0  # everything at 0, error 3 along x
    expected_reg = (1.0 * (prop_00 + ref_00) + 0.5 * (prop_01 + ref_01)) / 1.5
    assert losses["reg_loss"].item() == pytest.approx(expected_reg)
    assert losses["best_mode"][0].item() == 2
    ce = math.log(3.0)
    expected_cls = ce + (1 - 1 / 3) ** 2
    assert losses["cls_loss"].item() == pytest.approx(expected_cls)


def test_classification_target_is_the_brier_mode(batch):
    model = _model()
    out = _run(model, batch)
    losses = HiVTLiteMapLoss()(out, batch["agent_fut"], batch["agent_fut_mask"])
    loc, fut, mask = out["loc"], batch["focal_fut"], batch["focal_fut_mask"]
    index = torch.arange(len(IDS))
    last = torch.where(mask, torch.arange(60), -1).amax(1)
    fde = (loc[index, :, last] - fut[index, last][:, None]).norm(dim=-1)
    assert losses["best_mode"].tolist() == fde.argmin(1).tolist()
    brier = eval_sugeno_cp.brier_min_fde(loc, out["pi_logits"], fut, mask)
    assert torch.isfinite(brier).all()


def test_default_options_reproduce_the_m2a_model(batch):
    torch.manual_seed(0)
    explicit = HiVTLiteMap(dropout=0.0, mode_query="add", agent_neighbors="knn").eval()
    reference = _model()
    explicit.load_state_dict(reference.state_dict())  # strict: no new parameters
    for name in ("loc", "scale", "pi_logits"):
        assert torch.equal(_run(explicit, batch)[name], _run(reference, batch)[name])
    with pytest.raises(ValueError):
        HiVTLiteMap(mode_query="other")
    with pytest.raises(ValueError):
        HiVTLiteMap(agent_neighbors="other")


def test_all_agents_fusion_sees_every_agent(batch, monkeypatch):
    from src.predictor import hivt_lite_map

    calls = []
    original = hivt_lite_map.RelativeCrossAttention.forward

    def recording(self, x, context, rel, mask):
        calls.append((x.shape, mask.clone()))
        return original(self, x, context, rel, mask)

    monkeypatch.setattr(hivt_lite_map.RelativeCrossAttention, "forward", recording)
    model = _model(agent_neighbors="all_agents", agent_map_knn=8)
    _run(model, batch)
    present = batch["agent_hist_mask"].any(-1)
    agent_calls = [mask for shape, mask in calls if shape[1] == 32 and mask.dim() == 3]
    assert len(agent_calls) == 3  # one per fusion layer
    for mask in agent_calls:
        assert mask.shape[-1] == 32 + 8
        # Each agent query sees exactly the present agents, plus up to 8 map elements.
        assert torch.equal(mask[..., :32], present[:, None, :].expand(-1, 32, -1))


def test_concat_mode_queries_have_their_own_input(batch):
    model = _model(mode_query="concat")
    assert model.query_init[0].in_features == 2 * 128
    out = _run(model, batch)
    assert out["loc"].shape == (len(IDS), 6, 60, 2)


def test_full_decoder_view_covers_every_valid_token(batch, monkeypatch):
    from src.predictor import hivt_lite_map

    calls = []
    original = hivt_lite_map.knn_indices

    def recording(anchors, valid, k, queries=None):
        index, mask = original(anchors, valid, k, queries)
        calls.append((queries, valid, mask))
        return index, mask

    monkeypatch.setattr(hivt_lite_map, "knn_indices", recording)
    _run(_model(decoder_knn=192), batch)
    slots = batch["pred_agent_index"].long()
    (decoder,) = [c for c in calls if c[0] is not None and c[0].shape == slots.shape]
    _, valid, mask = decoder
    # Every predicted agent's decoder context holds every valid token.
    assert torch.equal(mask.sum(-1), valid.sum(-1, keepdim=True).expand_as(mask[..., 0]))
