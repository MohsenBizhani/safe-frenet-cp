import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_m2a as diag
import eval_sugeno_cp
from scenario_factory import write_ids_csv, write_split

from src.data.build_cache import build_split
from src.data.cached_dataset import CachedSceneDataset
from src.predictor import hivt_lite_map
from src.predictor.hivt_lite import HiVTLite
from src.predictor.hivt_lite_map import HiVTLiteMap, batch_inputs
from src.predictor.train import compute_forecasting_metrics, subset_rows

TRAIN_IDS = [f"t{i:02d}" for i in range(12)]
VAL_IDS = [f"v{i:02d}" for i in range(6)]


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("diag")
    write_split(tmp / "raw", TRAIN_IDS + VAL_IDS)
    for name, ids in (("train_fit", TRAIN_IDS), ("val_dev", VAL_IDS)):
        csv = write_ids_csv(tmp / f"{name}.csv", ids)
        assert build_split(name, tmp / "raw", csv, tmp / "cache", workers=1, verify=0) == 0
    return tmp


@pytest.fixture(scope="module")
def batch(cache):
    dataset = CachedSceneDataset(cache / "cache", "val_dev", fields=diag.FIELDS)
    return dataset.__getitems__(list(range(len(VAL_IDS))))


def test_token_anchors_and_view_match_the_model_decoder(batch, monkeypatch):
    calls = []
    original = hivt_lite_map.knn_indices

    def recording(anchors, valid, k, queries=None):
        result = original(anchors, valid, k, queries)
        calls.append((anchors.clone(), valid.clone(), k, queries, result[0].clone()))
        return result

    monkeypatch.setattr(hivt_lite_map, "knn_indices", recording)
    torch.manual_seed(0)
    model = HiVTLiteMap().eval()
    args, kwargs = batch_inputs(batch)
    with torch.no_grad():
        model(*args, **kwargs)
    (decoder_call,) = [c for c in calls if c[3] is not None]
    anchors, valid, k, _, index = decoder_call
    assert k == model.decoder_knn
    pos, ours_valid, num_agents = diag.token_anchors(batch)
    assert num_agents == 32
    torch.testing.assert_close(pos, anchors)
    assert torch.equal(ours_valid, valid)

    monkeypatch.setattr(hivt_lite_map, "knn_indices", original)
    geometry = diag.view_geometry(batch, model.decoder_knn)
    for b in range(len(VAL_IDS)):
        in_view = set(index[b, 0][: int(valid[b].sum().clamp(max=k))].tolist())
        count = min(int(valid[b].sum()), k)
        assert int(geometry["view_map_tokens"][b] + geometry["view_agent_tokens"][b]) == count
        assert len(in_view) == count


def test_view_geometry_frame_checks_on_a_synthetic_map(batch):
    geometry = diag.view_geometry(batch, 48)
    # The focal drives along the middle of three parallel lanes.
    assert (geometry["cur_lane_dist"] < 0.05).all()
    assert (geometry["cur_heading_cos"] > 0.999).all()
    assert (geometry["cur_lane_rank"] < 48).all()
    assert torch.isfinite(geometry["end_lane_rank"]).all()


def test_apply_variant(batch):
    rng = np.random.default_rng(0)
    no_map = diag.apply_variant(batch, "no_map", rng)
    assert not no_map["lane_valid"].any() and batch["lane_valid"].any()
    permuted = diag.apply_variant(batch, "permuted_map", rng)
    anchors, original = permuted["lane_anchor"], batch["lane_anchor"]
    matches = [
        [torch.equal(anchors[i], original[j]) for j in range(len(VAL_IDS))]
        for i in range(len(VAL_IDS))
    ]
    for i, row in enumerate(matches):
        assert not row[i] and any(row)  # every scenario gets another scenario's map
    assert torch.equal(permuted["agent_hist"], batch["agent_hist"])
    single = {name: value[:1] for name, value in batch.items()}
    assert torch.equal(
        diag.apply_variant(single, "permuted_map", rng)["lane_anchor"], single["lane_anchor"]
    )
    with pytest.raises(ValueError):
        diag.apply_variant(batch, "other", rng)


def test_trajectory_metrics_match_training_and_eval_definitions():
    torch.manual_seed(0)
    loc = torch.randn(7, 6, 60, 2) * 5
    fut = torch.randn(7, 60, 2) * 5
    mask = torch.ones(7, 60, dtype=torch.bool)
    mask[1, 30:] = False
    mask[2, :10] = False
    mask[3] = False
    metrics = diag.trajectory_metrics(loc, fut, mask)
    reference = compute_forecasting_metrics(loc, fut, mask)
    keep = metrics["has"]
    torch.testing.assert_close(metrics["min_ade"][keep], reference["min_ade"])
    torch.testing.assert_close(metrics["min_fde"][keep], reference["min_fde"])
    pi = torch.randn(7, 6)
    brier = metrics["min_fde"] + (1 - pi.softmax(-1)[torch.arange(7), metrics["k_fde"]]) ** 2
    expected = eval_sugeno_cp.brier_min_fde(loc[keep], pi[keep], fut[keep], mask[keep])
    torch.testing.assert_close(brier[keep], expected)


def test_kinematic_constant_velocity_is_exact_for_straight_motion(batch):
    pred = diag.kinematic_predictions(batch)
    assert pred.shape == (len(VAL_IDS), 6, 60, 2)
    metrics = diag.trajectory_metrics(pred, batch["focal_fut"], batch["focal_fut_mask"])
    cv_fde = metrics["dist"][:, 0, -1]
    assert (cv_fde < 1e-3).all()  # the synthetic focal agent drives straight at constant speed


def _run_dir(cache, tmp_path, model, name, extra_config=None):
    run_dir = tmp_path / name
    run_dir.mkdir()
    state = {"model_state_dict": model.state_dict(), "epoch": 3}
    if isinstance(model, HiVTLiteMap):
        state.update(model_name="hivt_lite_map", model_config=model.config)
    torch.save(state, run_dir / "final.pt")
    args = {
        "cache_dir": str(cache / "cache"),
        "train_split": "train_fit",
        "train_subset_fraction": 0.5,
        "train_subset_seed": 7,
        "other_agent_weight": 0.5,
        **(extra_config or {}),
    }
    log = {"args": args, "history": [{"minFDE6": 9.0, "train_loss": 1.0}]}
    (run_dir / "metrics.json").write_text(json.dumps(log), encoding="utf-8")
    return run_dir


def test_end_to_end_map_model(cache, tmp_path, capsys):
    torch.manual_seed(0)
    run_dir = _run_dir(cache, tmp_path, HiVTLiteMap(), "map")
    assert (
        diag.main(
            [
                f"--checkpoint={run_dir / 'final.pt'}",
                "--num-workers=0",
                "--batch-size=4",
                "--grad-batches=2",
            ]
        )
        == 0
    )
    report = json.loads((run_dir / "diagnosis.json").read_text(encoding="utf-8"))
    seen = subset_rows(TRAIN_IDS, 0.5, 7)
    d1 = report["D1_train_vs_val"]
    assert d1["train_definition"]["seen_rows"] == len(seen)
    assert d1["train_seen"]["n"] == len(seen)
    assert d1["train_unseen"]["n"] == len(TRAIN_IDS) - len(seen)
    assert d1["val"]["n"] == len(VAL_IDS)
    for section in (
        "D0_precision",
        "D2_map_ablation",
        "D4_decoder_view",
        "D5_proposal_vs_refined",
        "D6_scales_modes",
        "D7_breakdown",
        "D8_kinematic",
    ):
        assert section in report, section
    assert set(report["D2_map_ablation"]["relative_minFDE6_change"]) == {"no_map", "permuted_map"}
    shares = report["D6_scales_modes"]["val"]["inverse_scale_share_steps_1_20_21_40_41_60"]
    assert sum(shares) == pytest.approx(1.0)
    usage = report["D6_scales_modes"]["val"]["min_fde_mode_usage"]
    assert sum(usage) == pytest.approx(1.0) and len(usage) == 6
    assert report["D0_precision"]["minFDE6_logged"] == 9.0
    assert report["D7_breakdown"]["non_focal_predicted_agents"]["n"] == len(VAL_IDS)
    tokens = report["D2_token_composition"]
    assert tokens["map_geometry_norm"]["p50"] > 0 and tokens["agent_type_norm"]["p50"] > 0
    d10 = report["D10_motion_prior"]
    assert sum(e["n"] for e in d10["focal_by_motion"].values()) == len(VAL_IDS)
    assert d10["training_signal"]["run_other_agent_weight"] == 0.5
    assert "train_fit" in d10["training_signal"]["source"]
    d9 = report["D9_gradient_health"]
    assert sum(d9["regression_gradient_norm_share_stationary_moving"]) == pytest.approx(1.0)
    assert sum(d9["loss_weight_share_stationary_moving"]) == pytest.approx(1.0)
    assert len(d9["mean_step_nll_stationary_moving"]) == 2
    assert "min_fde_mode_is_dead_fraction" in report["D6_scales_modes"]["val"]
    assert isinstance(report["flags"], list)
    out = capsys.readouterr().out
    assert "D5 refinement" in out and "Flags (heuristic)" in out
    assert "D10 focal" in out and "D9 by motion" in out


def test_end_to_end_hivt_lite(cache, tmp_path):
    torch.manual_seed(0)
    run_dir = _run_dir(cache, tmp_path, HiVTLite(), "lite")
    out = tmp_path / "lite.json"
    assert (
        diag.main(
            [f"--checkpoint={run_dir / 'final.pt'}", "--num-workers=0", "--no-bf16", f"--out={out}"]
        )
        == 0
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["model_name"] == "hivt_lite"
    assert "D2_map_ablation" not in report and "D5_proposal_vs_refined" not in report
    assert report["D1_train_vs_val"]["train_seen"]["n"] > 0
    assert "val" in report["D6_scales_modes"]


def test_model_free_and_val_final_refusal(cache, tmp_path):
    out = tmp_path / "free.json"
    assert (
        diag.main(
            ["--model-free", f"--cache-dir={cache / 'cache'}", "--num-workers=0", f"--out={out}"]
        )
        == 0
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["checkpoint"] is None
    assert set(report) >= {"D4_decoder_view", "D8_kinematic", "D10_motion_prior", "flags"}
    assert report["D10_motion_prior"]["training_signal"]["run_other_agent_weight"] is None
    assert "D1_train_vs_val" not in report
    with pytest.raises(SystemExit):
        diag.parse_args(["--val-split=val_final"])
    with pytest.raises(SystemExit):
        diag.parse_args(["--train-split=val_final"])


@pytest.mark.parametrize("map_model", [True, False])
def test_regression_terms_reproduce_the_training_loss(batch, map_model):
    from src.predictor.hivt_lite import HiVTLiteLoss
    from src.predictor.hivt_lite_map import HiVTLiteMapLoss
    from src.predictor.train import forward_batch

    torch.manual_seed(1)
    model = (HiVTLiteMap() if map_model else HiVTLite()).eval()
    with torch.no_grad():
        pred = forward_batch(model, batch)
    if map_model:
        expected = HiVTLiteMapLoss(other_weight=0.5)(
            pred, batch["agent_fut"], batch["agent_fut_mask"]
        )["reg_loss"]
    else:
        expected = HiVTLiteLoss()(pred, batch["focal_fut"], batch["focal_fut_mask"])["reg_loss"]
    terms, norm, weight = diag.regression_terms(pred, batch, map_model, 0.5)
    assert float(weight.sum()) == pytest.approx(float(norm))
    torch.testing.assert_close(terms.sum() / norm, expected, rtol=1e-5, atol=1e-5)
    groups = [terms[..., a:b].sum() / norm for a, b in diag.HORIZON_GROUPS]
    torch.testing.assert_close(sum(groups), expected, rtol=1e-5, atol=1e-5)


def test_gradient_health_reports_norms(cache):
    from src.predictor.hivt_lite_map import HiVTLiteMapLoss

    torch.manual_seed(0)
    model = HiVTLiteMap().eval()
    # cuDNN refuses RNN backward in eval mode, and the forward pass picks the kernel:
    # the GRU must run with cuDNN disabled, and the global flag must be restored after.
    cudnn_during_gru = []
    model.refine_gru.register_forward_pre_hook(
        lambda module, inputs: cudnn_during_gru.append(torch.backends.cudnn.enabled)
    )
    enabled_before = torch.backends.cudnn.enabled
    dataset = CachedSceneDataset(cache / "cache", "train_fit", fields=diag.FIELDS)
    health = diag.gradient_health(
        model,
        dataset,
        np.arange(8),
        HiVTLiteMapLoss(),
        True,
        torch.device("cpu"),
        batch_size=2,
        batches=4,
    )
    assert health["batches"] == 4
    assert health["grad_norm_micro_batch"]["min"] > 0
    assert health["grad_norm_effective_batch_of_2"] is not None
    assert sum(health["regression_gradient_norm_share_0_2s_2_4s_4_6s"]) == pytest.approx(1.0)
    assert all(p.grad is None for p in model.parameters())
    assert cudnn_during_gru == [False] * 4
    assert torch.backends.cudnn.enabled == enabled_before
    assert not model.training


def test_motion_category_rules():
    speed = torch.tensor([0.1, 0.1, 1.0, 10.0, 10.0])
    displacement = torch.tensor([1.0, 3.0, 5.0, 20.0, 50.0])
    horizon = torch.full((5,), 6.0)
    category = diag.motion_category(speed, displacement, horizon)
    names = [diag.MOTION_CATEGORIES[i] for i in category.tolist()]
    # 10 m/s over 6 s is 60 m at constant speed: 20 m is slowing (< 30 m), 50 m is moving.
    assert names == ["still_stays", "still_starts", "creeping", "slowing", "moving"]


def test_predicted_agent_motion_and_composition(batch):
    category, valid = diag.predicted_agent_motion(batch)
    assert category.shape == valid.shape == batch["pred_agent_index"].shape
    # Synthetic scenes: the focal vehicle and the scored bus both move for the whole horizon.
    assert valid[:, :2].all() and not valid[:, 2:].any()
    assert (category[valid] == diag.MOTION_CATEGORIES.index("moving")).all()
    sums = {f"focal_motion_{i}": float(i == 1) * 4 + float(i == 0) for i in range(5)}
    sums.update({f"other_motion_{i}": float(i == 0) * 18 + float(i == 1) * 2 for i in range(5)})
    composition = diag.motion_composition({"_sums": sums}, run_weight=0.5)
    assert composition["focal_start_rate_when_stationary"] == pytest.approx(0.8)
    assert composition["non_focal_start_rate_when_stationary"] == pytest.approx(0.1)
    weighted = composition["by_other_agent_weight"]
    assert weighted["0.5"]["start_rate_when_stationary"] == pytest.approx((4 + 1) / (5 + 10))
    assert weighted["0"]["start_rate_when_stationary"] == pytest.approx(0.8)
    assert sum(weighted["0.5"]["loss_weight_share"].values()) == pytest.approx(1.0)
    # Motion counts must not leak into the loss summary.
    assert diag.loss_summary({"_sums": {**sums, "loss": 2.0, "weight": 1.0}}) == {"loss": 2.0}
