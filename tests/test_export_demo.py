import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import export_demo_json
import export_predictions
import planner_cp_study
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
INDEX_HTML = ROOT / "docs" / "demo" / "index.html"


def _track(speed, turn_deg=0.0, shift=0.0):
    """61 positions at 10 Hz: heading turns evenly by ``turn_deg``; ``shift`` adds a lane change."""
    t = np.arange(61) * 0.1
    heading = np.radians(turn_deg) * t / 6.0
    steps = speed * 0.1 * np.stack([np.cos(heading), np.sin(heading)], axis=1)
    track = np.concatenate([[[0.0, 0.0]], np.cumsum(steps[:-1], axis=0)])
    ramp = np.clip((t - 1.5) / 3.0, 0.0, 1.0)
    track[:, 1] += shift * ramp * ramp * (3 - 2 * ramp)
    return track


def test_maneuver_measures_turns_and_lane_changes():
    valid = np.ones(61, dtype=bool)
    turn, lateral = export_demo_json.maneuver(_track(10), valid)
    assert turn == pytest.approx(0.0, abs=1e-6) and lateral == pytest.approx(0.0, abs=1e-6)
    turn, lateral = export_demo_json.maneuver(_track(8, turn_deg=90), valid)
    assert 60 < turn < 90 and lateral > 5  # first and last second averages; positive is left
    turn, lateral = export_demo_json.maneuver(_track(10, shift=-3.5), valid)
    assert abs(turn) < 1 and lateral == pytest.approx(-3.5, abs=0.01)
    assert np.isnan(export_demo_json.maneuver(_track(1.0), valid)[0])  # too slow
    gap = valid.copy()
    gap[30] = False
    assert np.isnan(export_demo_json.maneuver(_track(10), gap)[0])


def _study_results(flags):
    """One row per scenario of (iso feasible, PN-T-sugeno clear, PN-T-none clear)."""
    out = np.zeros((len(flags), len(LABELS), len(study.PLAN_FIELDS)))
    field = study.PLAN_FIELDS.index
    for i, (iso, sugeno_clear, none_clear) in enumerate(flags):
        out[i, 1, field("feasible")] = iso
        out[i, 2, [field("feasible"), field("overlap")]] = 1, not sugeno_clear
        out[i, 3, [field("feasible"), field("overlap")]] = 1, not none_clear
    return out


def test_curation_follows_the_stated_rules():
    flags = [(0, 1, 1)] * 5 + [(1, 1, 0), (1, 1, 0), (1, 1, 0), (1, 1, 1), (1, 1, 1), (1, 1, 1)]
    rows = np.arange(100, 100 + len(flags))
    features = {
        "turn": np.array([50.0, -90.0, 2.0, 0.0, 170.0, 1.0, 5.0, 9.0, 0.5, 1.0, 2.0]),
        "lateral": np.array([6.0, -12.0, 3.4, 0.2, 20.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3]),
        "ego_speed": np.full(len(flags), 8.0),
        "focal_speed": np.array([8.0] * 8 + [5.0, 7.0, 6.0]),
        "vehicle": np.ones(len(flags), dtype=bool),
    }
    curated = export_demo_json.curate(rows, _study_results(flags), LABELS, features)
    picks = {(rows[p["index"]], p["category"]) for p in curated["picks"]}
    # Sharpest turns within 45-135 degrees, the lane change, the median failure (by turn) and
    # the median focal speed among straight, all-clear scenarios.
    assert picks == {
        (101, "turn"),
        (100, "turn"),
        (102, "lane_change"),
        (106, "failure"),
        (110, "straight"),
    }
    assert [p["category"] for p in curated["picks"]][:3] == ["turn", "lane_change", "turn"]
    assert "sharpest focal turn of 2 turning" in curated["picks"][0]["rule"]
    assert export_demo_json.scenario_tag("turn", -90.0, -12.0) == "Right turn · 90°"
    assert export_demo_json.scenario_tag("lane_change", 2.0, 3.4) == "Lane change left"
    assert export_demo_json.scenario_tag("maneuver", 0.0, 0.2) == "ISO-P blocked"

    summary_report = {
        "arms": {f"{a}@0.1": {"coverage": {"coverage": 0.9}} for a in export_demo_json.ARMS}
    }
    summary = export_demo_json.summarize_split(summary_report, _study_results(flags), LABELS)
    assert (summary["only_none_feasible"], summary["only_iso_feasible"]) == (5, 0)
    assert summary["arms"]["PN-T-none"]["feasible_hits"] == 3


def test_embedding_replaces_the_data_block_once(tmp_path):
    html = tmp_path / "index.html"
    shutil.copy(INDEX_HTML, html)
    for payload in ('{"a": "</script><b>"}', '{"a": 2}'):
        export_demo_json.embed(html, payload)
        text = html.read_text(encoding="utf-8")
        start = text.index(export_demo_json.DATA_TAG) + len(export_demo_json.DATA_TAG)
        block = text[start : text.index("</script>", start)]
        assert json.loads(block) == json.loads(payload)
        assert text.count(export_demo_json.DATA_TAG) == 1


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
    common = [f"--checkpoint={checkpoint}", f"--cache-dir={tmp / 'cache'}"]
    for split in ("train_calibration", "val_dev"):
        extra = [f"--split={split}", f"--out-root={tmp / 'preds'}", "--num-workers=0"]
        assert export_predictions.main([*common, *extra]) == 0
    extra = [f"--pred-root={tmp / 'preds'}", "--workers=0", "--bootstrap=50"]
    assert planner_cp_study.main([*common, *extra, f"--out-dir={tmp / 'study'}"]) == 0
    return tmp


def _args(tmp, study_dir, out_dir):
    return [
        f"--study-dir={study_dir}",
        f"--cache-dir={tmp / 'cache'}",
        f"--pred-root={tmp / 'preds'}",
        f"--out-dir={out_dir}",
        "--rows",
        "0",
        "3",
    ]


@needs_planner
def test_export_writes_checked_scenarios(finished_study):
    tmp = finished_study
    out = tmp / "site"
    out.mkdir()
    shutil.copy(INDEX_HTML, out / "index.html")
    assert export_demo_json.main(_args(tmp, tmp / "study", out)) == 0
    data = json.loads((out / "demo_data.json").read_text(encoding="utf-8"))
    assert data["meta"]["split"] == "val_dev" and data["summary"]["n"] == 6
    assert [s["row"] for s in data["scenarios"]] == [0, 3]
    for scenario in data["scenarios"]:
        assert scenario["rule"] == "picked by hand" and len(scenario["future"]) == 61
        assert len(scenario["modes"]) == 6 and set(scenario["arms"]) == set(export_demo_json.ARMS)
        for arm in scenario["arms"].values():
            assert len(arm["path"]) == len(arm["penetration"]) == 61
            assert all(len(box) == 7 and box[4] > 0 and box[5] > 0 for box in arm["boxes"])
    html = (out / "index.html").read_text(encoding="utf-8")
    assert json.dumps(data, separators=(",", ":"), ensure_ascii=False) in html
    with pytest.raises(SystemExit, match="not among"):
        export_demo_json.main([*_args(tmp, tmp / "study", out), "99"])


@needs_planner
def test_export_refuses_other_splits_and_mismatches(finished_study):
    tmp = finished_study
    # A val_final study is refused before its planner results are opened.
    locked = tmp / "locked"
    shutil.copytree(tmp / "study", locked)
    report = json.loads((locked / "report.json").read_text(encoding="utf-8"))
    (locked / "report.json").write_text(json.dumps({**report, "eval_split": "val_final"}))
    for path in (locked / "planner_chunks").glob("chunk_*.npz"):
        path.write_bytes(b"opening this would fail differently")
    with pytest.raises(ValueError, match="the demo reads val_dev"):
        export_demo_json.main(_args(tmp, locked, tmp / "refused"))

    # A stored result that replanning does not reproduce stops the export.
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
        export_demo_json.main(_args(tmp, changed, tmp / "mismatch"))
    assert not (tmp / "mismatch" / "demo_data.json").exists()
