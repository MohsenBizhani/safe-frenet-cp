import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_accuracy
import eval_sugeno_cp
import export_predictions
import latency_report
import planner_cp_study
import prereg_values
from scenario_factory import write_ids_csv, write_split

from src.data.build_cache import build_split
from src.predictor.hivt_lite import HiVTLite
from src.predictor.hivt_lite_map import HiVTLiteMap
from src.predictor.train import compute_forecasting_metrics
from src.runtime import prereg
from src.runtime.prereg import ValFinalLocked, read_preregistration

try:
    from src.planner.frenet_wrapper import load_planner

    MODULE = load_planner()
except ModuleNotFoundError:
    MODULE = None
needs_planner = pytest.mark.skipif(MODULE is None, reason="_frenet_planner is not built")


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _save(path: Path, model) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model_state_dict": model.state_dict(), "epoch": 1}
    if isinstance(model, HiVTLiteMap):
        state.update(model_name="hivt_lite_map", model_config=model.config)
    torch.save(state, path)
    return path


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """A git repository with calibration and "val_final" caches and two checkpoints."""
    repo = tmp_path_factory.mktemp("m4")
    (repo / "src").mkdir()
    (repo / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / ".gitignore").write_text("cache/\nruns/\nraw/\n*.csv\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "src", ".gitignore")
    _git(repo, "commit", "-q", "-m", "code")

    calib = [f"a{i:02d}" for i in range(24)]
    final = [f"f{i:02d}" for i in range(12)]
    write_split(repo / "raw", calib + final)
    for name, ids in (("train_calibration", calib), ("val_final", final)):
        csv = write_ids_csv(repo / f"{name}.csv", ids)
        assert build_split(name, repo / "raw", csv, repo / "cache", workers=1, verify=0) == 0
    torch.manual_seed(0)
    _save(repo / "runs" / "map" / "final.pt", HiVTLiteMap())
    _save(repo / "runs" / "lite" / "best.pt", HiVTLite())
    return repo


MAP, LITE = "runs/map/final.pt", "runs/lite/best.pt"


@pytest.fixture
def locked(repo, monkeypatch):
    """Run the scripts inside ``repo`` with the real lock pointed at it."""

    def lock(split, prereg_path, shas, config_sha, purpose, repo=repo):
        prereg.require_val_final_access(split, prereg_path, shas, config_sha, purpose, repo)

    for module in (eval_accuracy, export_predictions, planner_cp_study):
        monkeypatch.setattr(module, "require_val_final_access", lock)
    monkeypatch.setattr(prereg_values, "ROOT", repo)
    monkeypatch.chdir(repo)
    return repo


def test_print_config_matches_the_preregistered_hashes(locked, capsys):
    values = prereg_values.preregistered_values(MAP, LITE, "cache")
    assert [len(sha) for sha in values["checkpoint_sha256"]] == [64, 64]
    assert len(values["analysis_config_sha256"]) == 3
    assert len(set(values["analysis_config_sha256"])) == 3
    assert set(values["cache_manifest_sha256"]) == {"train_calibration", "val_final"}

    printed = []
    accuracy = prereg_values.accuracy_command(MAP, LITE, "cache")
    studies = [
        prereg_values.study_command(MAP, "cache", prereg_values.MAP_LITE_OUT[0]),
        prereg_values.study_command(LITE, "cache", prereg_values.MAP_LITE_OUT[1]),
    ]
    for module, argv in [(planner_cp_study, s) for s in studies] + [(eval_accuracy, accuracy)]:
        capsys.readouterr()
        # Printing the config reads no split, so a wrong cache directory does not matter.
        assert module.main([*argv, "--cache-dir=nowhere", "--print-config"]) == 0
        printed.append(json.loads(capsys.readouterr().out)["analysis_config_sha256"])
    assert printed == values["analysis_config_sha256"]


@needs_planner
def test_preregistered_commands_run_end_to_end_once_committed(locked, capsys):
    repo = locked
    for checkpoint in (MAP, LITE):
        assert (
            export_predictions.main(
                [
                    f"--checkpoint={checkpoint}",
                    "--cache-dir=cache",
                    "--split=train_calibration",
                    "--num-workers=0",
                ]
            )
            == 0
        )

    modules = {
        "export_predictions": (export_predictions, ["--num-workers=0"]),
        "planner_cp_study": (planner_cp_study, ["--workers=0"]),
        "eval_accuracy": (eval_accuracy, []),
    }
    lines = prereg_values.commands(MAP, LITE, "cache")
    commands = [shlex.split(line) for line in lines]
    assert [Path(c[1]).stem for c in commands] == [
        "export_predictions",
        "export_predictions",
        "planner_cp_study",
        "planner_cp_study",
        "eval_accuracy",
    ]

    # Nothing is allowed before the preregistration is committed.
    values = prereg_values.preregistered_values(MAP, LITE, "cache")
    body = f"# Prereg\n\n```json\n{json.dumps(values)}\n```\n"
    (repo / "docs" / "preregistration.md").write_text(body, encoding="utf-8")
    with pytest.raises(ValFinalLocked, match="not committed"):
        export_predictions.main(commands[0][2:])
    _git(repo, "add", "docs/preregistration.md")
    _git(repo, "commit", "-q", "-m", "preregistration")
    assert read_preregistration(repo / "docs" / "preregistration.md")["code_commit"]

    for command in commands:
        module, extra = modules[Path(command[1]).stem]
        assert module.main([*command[2:], *extra]) == 0, command

    accuracy = json.loads(
        (repo / "runs" / "m4_accuracy" / "accuracy_val_final.json").read_text(encoding="utf-8")
    )
    assert accuracy["n_scenarios"] == 12 and set(accuracy["hypotheses"]) == {"H1", "H2", "H3"}
    for out_dir in prereg_values.MAP_LITE_OUT:
        report = json.loads((repo / out_dir / "report.json").read_text(encoding="utf-8"))
        assert report["eval_split"] == "val_final" and set(report["hypotheses"]) == {
            "H4",
            "H5",
            "H6",
        }
    log = (repo / "runs" / "val_final_access.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["purpose"] for line in log] == [
        "export_predictions",
        "export_predictions",
        "planner_cp_study",
        "planner_cp_study",
        "eval_accuracy",
    ]

    # A run that was not preregistered is refused.
    with pytest.raises(ValFinalLocked, match="not one of the preregistered"):
        eval_accuracy.main([*commands[-1][2:], "--bootstrap=123"])


def test_accuracy_matches_the_training_and_eval_definitions(locked, tmp_path):
    out = tmp_path / "pred"
    for checkpoint in (MAP, LITE):
        assert (
            export_predictions.main(
                [
                    f"--checkpoint={checkpoint}",
                    "--cache-dir=cache",
                    "--split=train_calibration",
                    "--num-workers=0",
                    f"--out-root={out}",
                ]
            )
            == 0
        )
    argv = [
        f"--checkpoint={MAP}",
        f"--baseline-checkpoint={LITE}",
        "--cache-dir=cache",
        f"--pred-root={out}",
        "--split=train_calibration",
        "--bootstrap=300",
        f"--out-dir={tmp_path / 'acc'}",
    ]
    assert eval_accuracy.main(argv) == 0
    report = json.loads(
        (tmp_path / "acc" / "accuracy_train_calibration.json").read_text(encoding="utf-8")
    )
    fut, mask, manifest = eval_accuracy.load_targets(locked / "cache", "train_calibration")
    assert report["cache_manifest_sha256"] == manifest
    sha = export_predictions.file_sha256(MAP)
    pred = planner_cp_study.load_predictions(out, sha, "train_calibration", manifest)
    loc = torch.from_numpy(np.array(pred["loc"]))
    expected = compute_forecasting_metrics(loc, fut, mask)
    brier = eval_sugeno_cp.brier_min_fde(
        loc, torch.from_numpy(np.array(pred["pi_logits"])), fut, mask
    )
    model = report["models"]["model"]
    for metric, value in (
        ("minADE6", expected["min_ade"]),
        ("minFDE6", expected["min_fde"]),
        ("MR6", expected["miss"].float()),
        ("brier-minFDE6", brier),
    ):
        assert model[metric]["mean"] == pytest.approx(float(value.double().mean()), abs=1e-6)
        low, high = model[metric]["ci95"]
        assert low <= model[metric]["mean"] <= high
    # Argoverse convention: the ADE of the mode with the lowest FDE (all steps valid here).
    assert mask.all()
    dist = (loc - fut[:, None]).norm(dim=-1)
    best = dist[..., -1].argmin(dim=1)
    av2 = dist.mean(dim=-1)[torch.arange(len(best)), best]
    assert model["minADE6-AV2"]["mean"] == pytest.approx(float(av2.double().mean()), abs=1e-6)
    assert model["minADE6-AV2"]["mean"] >= model["minADE6"]["mean"]
    difference = report["model_minus_baseline"]["minFDE6"]
    assert difference["mean"] == pytest.approx(
        model["minFDE6"]["mean"] - report["models"]["baseline"]["minFDE6"]["mean"]
    )


def test_paired_bootstrap_and_hypothesis_thresholds():
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 3, size=(200, 5))
    same = eval_accuracy.summarize({"model": base, "baseline": base.copy()}, 200, seed=1)
    for entry in same["model_minus_baseline"].values():
        assert entry["mean"] == 0.0 and entry["ci95"] == [0.0, 0.0]  # paired resamples
    columns = np.tile([0.7, 0.75, 1.45, 0.19, 1.97], (10, 1))
    h = eval_accuracy.summarize({"model": columns}, 50, seed=0)["hypotheses"]
    assert h["H1"]["must"] and h["H1"]["goal"]  # 1.97 <= 1.98
    assert h["H2"]["must"] and not h["H2"]["goal"]
    assert h["H3"]["must"] and not h["H3"]["goal"]


@needs_planner
def test_latency_report(locked, tmp_path, capsys):
    sha = export_predictions.file_sha256(MAP)
    study = tmp_path / "study.json"
    # The synthetic AV drives 15 m beside the focal agent, so the boxes need a large
    # quantile to reach the ego's lane and not be dropped.
    report = {"checkpoint_sha256": sha, "arms": {"PN-T-sugeno@0.1": {"q": 30.0}}}
    study.write_text(json.dumps(report), encoding="utf-8")
    argv = [
        f"--checkpoint={MAP}",
        f"--study-report={study}",
        "--cache-dir=cache",
        "--split=train_calibration",
        "--calls=6",
        "--warmup=2",
        f"--out-dir={tmp_path / 'lat'}",
    ]
    assert latency_report.main(argv) == 0
    (path,) = (tmp_path / "lat").glob("latency_*.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    assert set(result["stages"]) == {*latency_report.STAGES, "total"}
    for stage in result["stages"].values():
        assert 0 < stage["p50_ms"] <= stage["p95_ms"] <= stage["p99_ms"] <= stage["max_ms"]
    assert result["quantile"] == 30.0 and result["calls"] == 6
    assert result["mean_obstacle_boxes"] > 0
    lines = (tmp_path / "lat" / "timing.jsonl").read_text(encoding="utf-8").splitlines()
    assert {json.loads(x)["substage"] for x in lines} == set(latency_report.STAGES)
    assert "| total |" in capsys.readouterr().out

    study.write_text(json.dumps({**report, "checkpoint_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="different checkpoint"):
        latency_report.main(argv)
    for bad in ("--split=val_final", "--arm=ISO-P-sugeno"):
        with pytest.raises(SystemExit):
            latency_report.parse_args([*argv, bad])
