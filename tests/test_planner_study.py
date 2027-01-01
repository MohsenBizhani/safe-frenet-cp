import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_sugeno_cp
import export_predictions
import planner_cp_study
from scenario_factory import write_ids_csv, write_split
from test_cp_variants import _case, _references

from src.data.build_cache import build_split
from src.predictor.dataset import AV2MotionDataset
from src.predictor.hivt_lite import HiVTLite
from src.runtime.prereg import ValFinalLocked, require_val_final_access
from src.uncertainty import planner_study as study
from src.uncertainty.cp_variants import (
    IsoTimewiseCalibrator,
    PlannerFrameCalibrator,
    ScaleRectCalibrator,
)
from src.uncertainty.sugeno_cp import SugenoConformalCalibrator

try:
    from src.planner.frenet_wrapper import load_planner

    MODULE = load_planner()
except ModuleNotFoundError:
    MODULE = None
needs_planner = pytest.mark.skipif(MODULE is None, reason="_frenet_planner is not built")


# -- statistics ---------------------------------------------------------------------------


def test_clopper_pearson_known_values():
    lo, hi = study.clopper_pearson(5, 10)
    assert lo == pytest.approx(0.187086, abs=1e-5) and hi == pytest.approx(0.812914, abs=1e-5)
    assert study.clopper_pearson(0, 20)[0] == 0.0
    assert study.clopper_pearson(0, 20)[1] == pytest.approx(0.168433, abs=1e-5)
    assert study.clopper_pearson(20, 20)[1] == 1.0
    lo, hi = study.clopper_pearson(11250, 12500)
    assert lo < 0.9 < hi and hi - lo < 0.011


def test_clopper_pearson_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for k, n in ((3, 40), (17902, 19891), (1, 2)):
        lo, hi = study.clopper_pearson(k, n)
        assert lo == pytest.approx(stats.beta.ppf(0.025, k, n - k + 1), abs=1e-7)
        assert hi == pytest.approx(stats.beta.ppf(0.975, k + 1, n - k), abs=1e-7)


def test_mcnemar_exact():
    new = np.array([1] * 10 + [0] * 2 + [1] * 50, dtype=bool)
    old = np.array([0] * 10 + [1] * 2 + [1] * 50, dtype=bool)
    result = study.mcnemar_exact(new, old)
    assert (result["b_new_only"], result["c_old_only"]) == (10, 2)
    assert result["p_value"] == pytest.approx(0.038574, abs=1e-6)  # 2 * P(X <= 2), n=12
    assert study.mcnemar_exact(new, new)["p_value"] == 1.0
    huge = study.mcnemar_exact(np.ones(1362, bool), np.zeros(1362, bool))
    assert huge["p_value"] == 0.0  # underflows, as in the G1 report
    assert huge["log10_p_value"] == pytest.approx(1362 * -math.log10(2) + math.log10(2))


def test_bootstrap_and_holm():
    rng = np.random.default_rng(0)
    old = rng.random(5000) < 0.03
    new = old & (rng.random(5000) < 0.8)  # strictly fewer overlaps
    assert study.paired_bootstrap_upper(new, old, 2000) < 0
    assert study.paired_bootstrap_upper(old, old, 500) == 0.0
    adjusted = study.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_g1_decision():
    assert study.g1_decision(0.06, 1e-5, 0.001, 0.91) == "PASS"
    assert study.g1_decision(0.03, 1e-5, 0.001, 0.91) == "BORDERLINE"
    assert study.g1_decision(0.01, 1e-5, 0.001, 0.91) == "FAIL"
    assert study.g1_decision(0.08, 1e-5, 0.006, 0.91) == "FAIL"  # non-inferiority fails
    assert study.g1_decision(0.08, 1e-5, 0.001, 0.89) == "FAIL"  # coverage too low


# -- scores -------------------------------------------------------------------------------


def test_arm_scores_match_the_calibrator_classes():
    pred, hist, hist_mask, truth, mask = _case(batch=40)
    refs = _references(40)
    keep = np.array([ref is not None for ref in refs]) & mask.any(1)
    weights = study.sugeno_weights(hist, hist_mask)
    ratios = study.unit_ratios(pred, truth, mask, refs)
    scores = study.arm_scores(ratios, {"sugeno": weights, "none": np.ones(40)}, mask, keep)
    expected = {
        "ISO-P-sugeno": SugenoConformalCalibrator().scores(pred, hist, hist_mask, truth, mask),
        "ISO-T-sugeno": IsoTimewiseCalibrator().scores(pred, hist, hist_mask, truth, mask),
        "SR-T-none": ScaleRectCalibrator(weighting="none", operator="timewise").scores(
            pred, hist, hist_mask, truth, mask
        ),
        "PN-P-sugeno": PlannerFrameCalibrator(operator="persistent").scores(
            pred, hist, hist_mask, truth, mask, refs
        ),
        "PN-T-none": PlannerFrameCalibrator(weighting="none").scores(
            pred, hist, hist_mask, truth, mask, refs
        ),
    }
    for arm, values in expected.items():
        np.testing.assert_allclose(scores[arm][keep], values[keep], rtol=1e-12, err_msg=arm)
        assert np.isnan(scores[arm][~keep]).all()


@needs_planner
def test_overlaps_truth_matches_eval_script():
    from src.planner.frenet_wrapper import FrenetPlannerWrapper

    rng = np.random.default_rng(0)
    wrapper = FrenetPlannerWrapper([[-50.0, 0.0], [400.0, 0.0]], module=MODULE)
    for _ in range(30):
        frenet = np.cumsum(rng.normal(size=(61, 2)) + [1.0, 0.0], axis=0)
        future = frenet[1:] + rng.normal(size=(60, 2)) * 3.0 - [50.0, 0.0]
        mask = rng.random(60) < 0.9
        assert study.overlaps_truth(wrapper, frenet, future, mask) == (
            eval_sugeno_cp.overlaps_truth(wrapper, frenet, future, mask)
        )


@needs_planner
def test_arm_boxes_no_cp_and_iso_match_the_existing_planner_arms():
    from src.planner.frenet_wrapper import FrenetPlannerWrapper

    pred, _, _, truth, mask = _case(batch=3, axes=False)
    item = study.ScenarioInput(
        pred["loc"][0],
        pred["scale"][0],
        np.tile([1.0, 0.0], (6, 60, 1)),
        1.3,
        np.array([-5.0, 3.0, 0.1, 10.0]),
        truth[0],
        mask[0],
    )
    wrapper = FrenetPlannerWrapper(study.straight_reference(item.ego), module=MODULE)
    calibrator = SugenoConformalCalibrator()
    calibrator.quantile = 1.7
    radii = 1.7 * 1.3 * np.maximum(np.hypot(*np.moveaxis(item.scale, -1, 0)), 0.1)
    expected = wrapper.obstacles_from_prediction(item.loc, radii)
    got = study.arm_boxes(wrapper, item, "ISO-P-sugeno", 1.7)
    assert [b.radius for b in got] == pytest.approx([b.radius for b in expected])
    no_cp = study.arm_boxes(wrapper, item, study.NO_CP, 0.0)
    assert all(b.radius == 0.0 for b in no_cp)
    rows = study.plan_scenario(MODULE, item, [(study.NO_CP, 0.0), ("PN-T-sugeno", 1.0)])
    assert rows.shape == (2, len(study.PLAN_FIELDS)) and np.isfinite(rows[:, :4]).all()


# -- val_final lock -----------------------------------------------------------------------


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _git_head(repo):
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def test_val_final_lock(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "docs").mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "src/code.py")
    _git(repo, "commit", "-q", "-m", "code")
    code_commit = _git_head(repo)
    prereg = repo / "docs" / "preregistration.md"
    log = tmp_path / "access.jsonl"

    def write_prereg(**body):
        prereg.write_text(f"# Prereg\n\n```json\n{json.dumps(body)}\n```\n", encoding="utf-8")

    def commit_prereg(message, **body):
        write_prereg(**body)
        _git(repo, "add", "docs/preregistration.md")
        _git(repo, "commit", "-q", "-m", message)

    def access(prereg_path=prereg, ckpt=("a" * 64,), cfg="c" * 64):
        require_val_final_access("val_final", prereg_path, ckpt, cfg, "test", repo, log)

    body = {
        "code_commit": code_commit,
        "checkpoint_sha256": ["a" * 64],
        "analysis_config_sha256": ["c" * 64, "e" * 64],
    }
    require_val_final_access("val_dev", None, [], None, "test", repo, log)  # other splits: free
    with pytest.raises(ValFinalLocked, match="--prereg"):
        access(prereg_path=None)
    write_prereg(**body)
    with pytest.raises(ValFinalLocked, match="not committed"):
        access()
    commit_prereg("prereg", **body)
    with pytest.raises(ValFinalLocked, match="checkpoints not in"):
        access(ckpt=("b" * 64,))
    with pytest.raises(ValFinalLocked, match="not one of the preregistered"):
        access(cfg="d" * 64)
    access()
    access(cfg="e" * 64)  # a second preregistered analysis
    access(cfg=None)  # export: no config check
    commit_prereg("single hash", **{**body, "analysis_config_sha256": "c" * 64})
    access()
    commit_prereg("no code commit", checkpoint_sha256=["a" * 64], analysis_config_sha256="c" * 64)
    with pytest.raises(ValFinalLocked, match="code_commit"):
        access()
    commit_prereg("restore", **body)
    (repo / "src" / "code.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValFinalLocked, match="uncommitted"):
        access()
    _git(repo, "commit", "-q", "-a", "-m", "change code")  # committed, but not preregistered
    with pytest.raises(ValFinalLocked, match="code changed since"):
        access()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 4 and records[0]["purpose"] == "test"


def test_paired_and_executed_safety():
    feasible_a = np.array([1, 1, 1, 0, 1, 1], dtype=bool)
    overlap_a = np.array([0, 1, 0, 1, 0, 0], dtype=bool)
    feasible_b = np.array([1, 1, 0, 1, 1, 1], dtype=bool)
    overlap_b = np.array([1, 0, 1, 1, 0, 0], dtype=bool)
    pair = study.paired_safety(feasible_a, overlap_a, feasible_b, overlap_b)
    # Common feasible scenarios: 0, 1, 4, 5. Scenarios 2 and 3 are excluded for both.
    assert pair["n_common_feasible"] == 4
    assert (pair["overlaps_a"], pair["overlaps_b"]) == (1, 1)
    assert (pair["only_a"], pair["only_b"]) == (1, 1)
    assert pair["p_value"] == pytest.approx(1.0)
    executed = study.executed_safety(feasible_a, overlap_a)
    assert (executed["n_feasible"], executed["overlaps_among_feasible"]) == (5, 1)
    assert executed["feasible_only_rate"] == pytest.approx(0.2)
    assert executed["feasible_and_overlap_rate"] == pytest.approx(1 / 6)
    empty = study.paired_safety(~feasible_a & False, overlap_a, feasible_b, overlap_b)
    assert empty["n_common_feasible"] == 0 and empty["rate_a"] is None and empty["p_value"] == 1.0


def test_p_values_never_print_as_zero():
    assert planner_cp_study._p_text(0.0) == "< 1e-300"
    assert planner_cp_study._p_text(0.25) == "= 0.25"
    assert planner_cp_study._p_text(1.03e-25) == "= 1.03e-25"


def test_planner_hypotheses():
    h = study.planner_hypotheses(0.09, 1e-9, -0.01, -0.008, 4.9, 5.5)
    assert h["H4"]["must"] and not h["H4"]["goal"]
    assert h["H5"]["must"] and h["H5"]["goal"]
    assert h["H6"]["must"] and h["H6"]["goal"]  # 4.9 / 5.5 = 0.891
    h = study.planner_hypotheses(0.11, 0.5, 0.001, 0.007, 5.6, 5.5)
    assert not h["H4"]["must"] and not h["H4"]["goal"]  # p too large
    assert not h["H5"]["must"] and not h["H6"]["must"]
    assert study.planner_hypotheses(0.1, 0.0, 0.0, 0.0, None, 5.0)["H6"]["must"] is None


# -- export and study end to end ---------------------------------------------------------


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("study")
    cal_ids, dev_ids = [f"a{i:02d}" for i in range(24)], [f"d{i:02d}" for i in range(12)]
    write_split(tmp / "raw", cal_ids + dev_ids)
    for name, ids in (("train_calibration", cal_ids), ("val_dev", dev_ids)):
        csv = write_ids_csv(tmp / f"{name}.csv", ids)
        assert build_split(name, tmp / "raw", csv, tmp / "cache", workers=1, verify=0) == 0
    torch.manual_seed(0)
    checkpoint = tmp / "ckpt.pt"
    torch.save({"model_state_dict": HiVTLite().state_dict(), "epoch": 1}, checkpoint)
    return tmp, checkpoint


def _export(tmp, checkpoint, split, *extra):
    return export_predictions.main(
        [
            f"--checkpoint={checkpoint}",
            f"--cache-dir={tmp / 'cache'}",
            f"--split={split}",
            f"--out-root={tmp / 'preds'}",
            "--num-workers=0",
            "--batch-size=4",
            *extra,
        ]
    )


def test_export_resumes_and_matches_parquet_inference(setup):
    tmp, checkpoint = setup
    split = "val_dev"
    assert _export(tmp, checkpoint, split, "--block-batches=1", "--max-blocks=1") == 3
    assert _export(tmp, checkpoint, split, "--block-batches=1", "--max-blocks=1") == 3
    assert _export(tmp, checkpoint, split, "--block-batches=1") == 0
    assert _export(tmp, checkpoint, split) == 0  # already exported
    sha = export_predictions.file_sha256(checkpoint)
    out = export_predictions.prediction_dir(tmp / "preds", sha, split)
    assert np.load(out / "done.npy").all()
    loc = np.load(out / "loc.npy")

    model = HiVTLite()
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model_state_dict"])
    model.eval()
    ids = [f"d{i:02d}" for i in range(12)]
    reference = AV2MotionDataset(tmp / "raw", scenario_ids=ids, max_agents=32)
    with torch.no_grad():
        batch = [reference[i] for i in range(len(ids))]
        pred = model(
            torch.stack([b["agent_hist"] for b in batch]),
            torch.stack([b["agent_hist_mask"] for b in batch]),
        )
    np.testing.assert_allclose(loc, pred["loc"].numpy(), atol=1e-6)


def test_export_refuses_val_final_without_prereg(setup):
    tmp, checkpoint = setup
    with pytest.raises(ValFinalLocked):
        _export(tmp, checkpoint, "val_final")


@needs_planner
def test_study_end_to_end_with_resume(setup, capsys):
    tmp, checkpoint = setup
    assert _export(tmp, checkpoint, "train_calibration") == 0
    assert _export(tmp, checkpoint, "val_dev") == 0
    args = [
        f"--checkpoint={checkpoint}",
        f"--cache-dir={tmp / 'cache'}",
        f"--pred-root={tmp / 'preds'}",
        "--workers=0",
        "--chunk-size=4",
        "--bootstrap=200",
        f"--out-dir={tmp / 'study'}",
    ]
    assert planner_cp_study.main([*args, "--max-chunks=1"]) == 3
    assert len(list((tmp / "study" / "planner_chunks").glob("chunk_*.npz"))) == 1
    assert planner_cp_study.main(args) == 0
    report = json.loads((tmp / "study" / "report.json").read_text(encoding="utf-8"))
    primary = report["primary"]
    assert primary["n"] == 12 and primary["g1"] in ("PASS", "BORDERLINE", "FAIL")
    assert len(report["arms"]) == 1 + len(study.ARMS) * 3
    for label, arm in report["arms"].items():
        if label != study.NO_CP:
            assert arm["coverage"]["n"] == 12
            assert 0.0 <= arm["planner"]["feasible_rate"] <= 1.0
    # Timewise q is never above persistent q for the same geometry and weighting.
    for geometry in study.GEOMETRIES:
        for weighting in study.WEIGHTINGS:
            for alpha in (0.05, 0.1, 0.2):
                p = report["arms"][f"{geometry}-P-{weighting}@{alpha}"]["q"]
                t = report["arms"][f"{geometry}-T-{weighting}@{alpha}"]["q"]
                assert t <= p + 1e-12
    text = (tmp / "study" / "report.md").read_text(encoding="utf-8")
    for section in (
        "Primary comparison (G1 thresholds)",
        "Hypotheses H4",
        "Safety decomposition",
        "Sugeno weighting",
        "one change per step",
    ):
        assert section in text
    weighting = report["exploratory_sugeno_weighting"]
    assert weighting["delta_feasible_rate"] == pytest.approx(
        primary["feasible_rate_new"] - report["arms"]["PN-T-none@0.1"]["planner"]["feasible_rate"]
    )
    assert report["calib_cache_manifest_sha256"] != report["eval_cache_manifest_sha256"]
    # The steps lead from the baseline to the primary arm, so their gains add up.
    steps = report["steps"]
    assert [x["comparison"].split("@")[0] for x in steps] == [
        "ISO-T-sugeno",
        "SR-T-sugeno",
        "PN-T-sugeno",
    ]
    assert sum(x["delta_feasible_rate"] for x in steps) == pytest.approx(
        primary["delta_feasible_rate"]
    )
    assert set(report["hypotheses"]) == {"H4", "H5", "H6"}
    assert report["hypotheses"]["H4"]["delta_feasible_rate"] == primary["delta_feasible_rate"]
    safety = report["safety"]
    assert len(safety["paired_common_feasible"]) == 3 and len(safety["arms"]) == 4
    for pair in safety["paired_common_feasible"].values():
        assert pair["n_common_feasible"] <= primary["n"]
        assert pair["overlaps_a"] - pair["overlaps_b"] == pair["only_a"] - pair["only_b"]
    # A rerun with another chunk size must not reuse chunks that hold other rows.
    assert planner_cp_study.main([*args, "--chunk-size=8"]) == 0
    rerun = json.loads((tmp / "study" / "report.json").read_text(encoding="utf-8"))
    for label, arm in report["arms"].items():
        for name in ("feasible_rate", "true_overlap_rate"):
            assert rerun["arms"][label]["planner"][name] == arm["planner"][name], label
    with pytest.raises(ValFinalLocked):
        planner_cp_study.main([*args, "--eval-split=val_final"])
    with pytest.raises(SystemExit):
        planner_cp_study.main([*args, "--calib-split=val_final"])


@needs_planner
def test_map_model_export_and_study(setup, tmp_path):
    from src.predictor.hivt_lite_map import HiVTLiteMap

    tmp, _ = setup
    torch.manual_seed(0)
    model = HiVTLiteMap()
    checkpoint = tmp_path / "map.pt"
    state = {
        "model_state_dict": model.state_dict(),
        "epoch": 1,
        "model_name": "hivt_lite_map",
        "model_config": model.config,
    }
    torch.save(state, checkpoint)
    out_root = tmp_path / "preds"
    for split in ("train_calibration", "val_dev"):
        assert (
            export_predictions.main(
                [
                    f"--checkpoint={checkpoint}",
                    f"--cache-dir={tmp / 'cache'}",
                    f"--split={split}",
                    f"--out-root={out_root}",
                    "--num-workers=0",
                ]
            )
            == 0
        )
    sha = export_predictions.file_sha256(checkpoint)
    axes = np.load(export_predictions.prediction_dir(out_root, sha, "val_dev") / "scale_axes.npy")
    np.testing.assert_allclose(np.linalg.norm(axes, axis=-1), 1.0, atol=1e-5)
    args = [
        f"--checkpoint={checkpoint}",
        f"--cache-dir={tmp / 'cache'}",
        f"--pred-root={out_root}",
        "--workers=0",
        "--bootstrap=100",
        f"--out-dir={tmp_path / 'study'}",
    ]
    assert planner_cp_study.main(args) == 0
