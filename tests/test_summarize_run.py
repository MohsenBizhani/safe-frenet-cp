import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_run


def _run_dir(tmp_path, min_fde6, free_gb=1.0):
    run = tmp_path / "run"
    run.mkdir()
    timing = [
        {"stage": "train", "substage": "step_total", "count": 100, "mean_s": 0.2},
        {"stage": "train", "substage": "data_wait", "count": 100, "mean_s": 0.01},
        {"stage": "eval", "substage": "inference", "count": 1, "mean_s": 30.0},
        {
            "stage": "memory",
            "max_allocated_gb": 3.7,
            "max_reserved_gb": 4.3,
            "free_gb": free_gb,
            "total_gb": 8.0,
        },
    ]
    (run / "timing.jsonl").write_text("\n".join(json.dumps(x) for x in timing), encoding="utf-8")
    history = [{"minADE6": 1.1, "minFDE6": min_fde6, "MR6": 0.37}]
    metrics = {"args": {"batch_size": 32, "model": "hivt_lite_map"}, "history": history}
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run


@pytest.mark.parametrize(
    ("min_fde6", "verdict"), [(2.702, "PASS"), (2.709, "PASS"), (2.75, "FAIL")]
)
def test_g2a_uses_the_revised_threshold(tmp_path, min_fde6, verdict):
    report = summarize_run.summarize(_run_dir(tmp_path, min_fde6))
    assert report["g2a_min_fde6_threshold"] == 2.709
    assert report["g2a"] == verdict
    expected = (180_018 / 32 * 0.21 + 30.0) / 60.0
    assert report["projected_full_epoch_minutes"] == pytest.approx(expected)


def test_resource_checks_and_override(tmp_path, capsys):
    run = _run_dir(tmp_path, 2.0, free_gb=0.5)
    report = summarize_run.summarize(run)
    assert report["g2a_checks"] == {
        "reserved": True,
        "free": False,
        "epoch_time": True,
        "minFDE6": True,
    }
    assert summarize_run.main([str(run), "--gate-min-fde6=1.75"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["g2a_checks"]["minFDE6"] is False and printed["g2a_min_fde6_threshold"] == 1.75
