import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import export_predictions
import planner_cp_study
import render_demo
from PIL import Image
from scenario_factory import write_ids_csv, write_split

from src.data.build_cache import build_split
from src.predictor.hivt_lite_map import HiVTLiteMap
from src.uncertainty import planner_study as study

try:
    from src.planner.frenet_wrapper import load_planner

    MODULE = load_planner()
except ModuleNotFoundError:
    MODULE = None
needs_planner = pytest.mark.skipif(MODULE is None, reason="_frenet_planner is not built")

LABELS = ["no_cp", "ISO-P-sugeno@0.1", "PN-T-sugeno@0.1", "PN-T-none@0.1"]


def _results(flags):
    """One row per scenario of (iso feasible, iso slack, sugeno clear, none clear)."""
    out = np.zeros((len(flags), len(LABELS), len(study.PLAN_FIELDS)))
    field = study.PLAN_FIELDS.index
    for i, (iso, slack, sugeno_ok, none_ok) in enumerate(flags):
        out[i, 1, [field("feasible"), field("slack")]] = iso, slack
        out[i, 2, [field("feasible"), field("overlap")]] = 1, 0 if sugeno_ok else 1
        out[i, 3, field("feasible")] = none_ok
    return out


def test_selection_takes_the_median_case_of_the_strictest_set():
    rows = np.array([10, 11, 12, 13, 14, 15])
    results = _results(
        [
            (0, 3.0, 1, 1),
            (0, 1.0, 1, 1),
            (0, 2.0, 1, 1),
            (0, 9.0, 0, 1),  # PN-T-sugeno hits the track: not in the strict set
            (1, 0.0, 1, 1),  # ISO-P feasible
            (0, 5.0, 1, 0),  # PN-T-none infeasible
        ]
    )
    speeds = {10: 5.0, 11: 5.0, 12: 0.0, 13: 5.0, 14: 5.0, 15: 5.0}

    def lookup(picked):
        return np.array([speeds[int(r)] for r in picked])

    row, reason = render_demo.select_row(rows, results, LABELS, lookup, 0.0)
    assert row == 12 and "3 val_dev scenarios" in reason  # median slack of 1, 2, 3
    row, reason = render_demo.select_row(rows, results, LABELS, lookup, 2.0)
    assert row == 10 and "2 m/s or more" in reason  # row 12 stands still
    row, reason = render_demo.select_row(rows, results, LABELS, lookup, 50.0)
    assert row == 12 and "none has" in reason  # the filter is dropped, and said so
    # Without a strict case, PN-T-sugeno may hit the track.
    row, reason = render_demo.select_row(rows[3:4], results[3:4], LABELS, lookup, 2.0)
    assert row == 13 and reason.startswith("the only") and "PN-T-none feasible" in reason
    with pytest.raises(ValueError, match="--scenario-index"):
        render_demo.select_row(rows[4:], results[4:], LABELS, lookup, 2.0)

    summary = render_demo.summarize_split(results, LABELS)
    assert (summary["n"], summary["only_none_feasible"], summary["only_iso_feasible"]) == (6, 4, 0)
    assert summary["feasible_hits"] == {"ISO-P-sugeno": 0, "PN-T-sugeno": 1, "PN-T-none": 0}


@pytest.fixture(scope="module")
def finished_study(tmp_path_factory):
    """A val_dev planner study of an untrained map model on synthetic scenarios."""
    tmp = tmp_path_factory.mktemp("demo")
    cal_ids, dev_ids = [f"a{i:02d}" for i in range(24)], [f"d{i:02d}" for i in range(6)]
    write_split(tmp / "raw", cal_ids + dev_ids)
    for name, ids in (("train_calibration", cal_ids), ("val_dev", dev_ids)):
        csv = write_ids_csv(tmp / f"{name}.csv", ids)
        assert build_split(name, tmp / "raw", csv, tmp / "cache", workers=1, verify=0) == 0
    torch.manual_seed(0)
    model = HiVTLiteMap()
    checkpoint = tmp / "map.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "model_name": "hivt_lite_map",
            "model_config": model.config,
        },
        checkpoint,
    )
    for split in ("train_calibration", "val_dev"):
        assert (
            export_predictions.main(
                [
                    f"--checkpoint={checkpoint}",
                    f"--cache-dir={tmp / 'cache'}",
                    f"--split={split}",
                    f"--out-root={tmp / 'preds'}",
                    "--num-workers=0",
                ]
            )
            == 0
        )
    assert (
        planner_cp_study.main(
            [
                f"--checkpoint={checkpoint}",
                f"--cache-dir={tmp / 'cache'}",
                f"--pred-root={tmp / 'preds'}",
                "--workers=0",
                "--bootstrap=50",
                f"--out-dir={tmp / 'study'}",
            ]
        )
        == 0
    )
    return tmp


def _args(tmp, study_dir, *extra):
    return [
        f"--study-dir={study_dir}",
        f"--cache-dir={tmp / 'cache'}",
        f"--pred-root={tmp / 'preds'}",
        f"--out-dir={tmp / 'out'}",
        "--scenario-index=0",
        "--fps=1",
        "--dpi=30",
        *extra,
    ]


@needs_planner
def test_demo_renders_the_study_scenario(finished_study, capsys):
    tmp = finished_study
    assert render_demo.main(_args(tmp, tmp / "study")) == 0
    assert capsys.readouterr().out.count("matches the study") == 3
    (gif,) = (tmp / "out").glob("val_dev_0_*.gif")
    # Pillow merges the held first and last frames: one frame per time step remains.
    assert Image.open(gif).n_frames == render_demo.STEPS + 1
    with pytest.raises(SystemExit, match="not among"):
        render_demo.main(_args(tmp, tmp / "study", "--scenario-index=99"))


@needs_planner
def test_demo_refuses_other_splits_and_mismatches(finished_study):
    tmp = finished_study
    # A val_final study is refused before its planner results are opened.
    locked = tmp / "locked"
    shutil.copytree(tmp / "study", locked)
    report = json.loads((locked / "report.json").read_text(encoding="utf-8"))
    (locked / "report.json").write_text(json.dumps({**report, "eval_split": "val_final"}))
    for path in (locked / "planner_chunks").glob("chunk_*.npz"):
        path.write_bytes(b"opening this would fail differently")
    with pytest.raises(ValueError, match="the demo reads val_dev"):
        render_demo.main(_args(tmp, locked))

    # A stored result that replanning does not reproduce stops the render.
    changed = tmp / "changed"
    shutil.copytree(tmp / "study", changed)
    (chunk,) = (changed / "planner_chunks").glob("chunk_*.npz")
    with np.load(chunk) as saved:
        rows, results = saved["rows"], saved["results"].copy()
    labels = json.loads((changed / "planner_chunks" / "config.json").read_text())["labels"]
    column = results[:, labels.index("PN-T-none@0.1"), study.PLAN_FIELDS.index("feasible")]
    column[:] = 1 - column
    np.savez(chunk, rows=rows, results=results)
    with pytest.raises(RuntimeError, match="PN-T-none: replanning gave"):
        render_demo.main(_args(tmp, changed))
