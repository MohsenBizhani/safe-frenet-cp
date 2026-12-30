import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_sugeno_cp
from scenario_factory import write_ids_csv, write_scenario, write_split

from src.data import build_cache
from src.data.av2_map import KIND_CROSSWALK, KIND_LANE, distance_to_origin, from_local
from src.data.build_cache import EXIT_STOPPED, build_split, extract_scenario, main
from src.data.cache_schema import (
    CATEGORY_PADDING,
    OBJECT_TYPE_INDEX,
    OBJECT_TYPE_PADDING,
    bytes_per_row,
    field_specs,
)
from src.predictor.dataset import AV2MotionDataset

IDS = [f"s{i:02d}" for i in range(7)]


@pytest.fixture
def split(tmp_path):
    split_dir = write_split(tmp_path / "train", IDS)
    write_scenario(split_dir, "nomap", seed=99, with_map=False)
    write_scenario(split_dir, "noav", seed=98, with_av=False)
    ids = IDS + ["nomap", "noav"]
    return split_dir, write_ids_csv(tmp_path / "ids.csv", ids), ids


def _field_hashes(root: Path, name: str) -> dict[str, str]:
    manifest = json.loads((root / name / "manifest.json").read_text(encoding="utf-8"))
    return {field: spec["sha256"] for field, spec in manifest["fields"].items()}


def test_extract_matches_av2_motion_dataset_and_ego_state(split):
    split_dir, _, ids = split
    reference = AV2MotionDataset(split_dir, scenario_ids=ids, max_agents=32)
    for i, scenario_id in enumerate(ids):
        path = split_dir / scenario_id / f"scenario_{scenario_id}.parquet"
        row = extract_scenario(path)
        sample = reference[i]
        for name in ("agent_hist", "agent_hist_mask", "focal_fut", "focal_fut_mask"):
            assert np.array_equal(row[name], sample[name].numpy()), (scenario_id, name)
        ego = eval_sugeno_cp.load_ego_state(path)
        assert bool(row["ego_valid"]) == (ego is not None)
        if ego is not None:
            assert np.array_equal(row["ego_state"], np.float32(ego))


def test_extract_agents_types_and_predicted_agents(split):
    split_dir, _, _ = split
    row = extract_scenario(split_dir / "s00" / "scenario_s00.parquet")
    # Slots: focal, then neighbours by visibility at t=49 and distance: scored (3.5 m),
    # AV (15 m), then the pedestrian that left at t=39.
    assert row["agent_type"][:4].tolist() == [
        OBJECT_TYPE_INDEX["vehicle"],
        OBJECT_TYPE_INDEX["bus"],
        OBJECT_TYPE_INDEX["vehicle"],
        OBJECT_TYPE_INDEX["pedestrian"],
    ]
    assert (row["agent_type"][4:] == OBJECT_TYPE_PADDING).all()
    assert row["agent_category"][:4].tolist() == [3, 2, 1, 1]
    assert (row["agent_category"][4:] == CATEGORY_PADDING).all()
    assert row["pred_agent_valid"].tolist() == [True, True] + [False] * 6
    assert row["pred_agent_index"][:2].tolist() == [0, 1]
    assert np.array_equal(row["agent_fut"][0], row["focal_fut"])
    assert row["agent_fut_mask"][1].all() and not row["agent_fut_mask"][2:].any()


def test_extract_map_fields(split):
    split_dir, _, _ = split
    row = extract_scenario(split_dir / "s01" / "scenario_s01.parquet")
    assert bool(row["map_present"])
    valid = row["lane_valid"]
    assert valid.sum() == 5  # three lanes, two crosswalk edges
    assert sorted(row["lane_kind"][valid].tolist()) == [KIND_LANE] * 3 + [KIND_CROSSWALK] * 2
    points = from_local(row["lane_local"].astype(np.float64), row["lane_anchor"].astype(np.float64))
    # The focal lane passes through the focal origin; widths are 3.5 m.
    assert distance_to_origin(points[valid]).min() < 0.05
    lanes = valid & (row["lane_kind"] == KIND_LANE)
    np.testing.assert_allclose(row["lane_width"][lanes].astype(np.float64), 3.5, atol=2e-3)
    assert (row["lane_local"][~valid] == 0).all() and (row["lane_anchor"][~valid] == 0).all()

    nomap = extract_scenario(split_dir / "nomap" / "scenario_nomap.parquet")
    assert not bool(nomap["map_present"]) and not nomap["lane_valid"].any()


def test_history_only_split(tmp_path):
    split_dir = tmp_path / "test"
    write_scenario(split_dir, "h1", future=False)
    row = extract_scenario(split_dir / "h1" / "scenario_h1.parquet")
    assert not row["focal_fut_mask"].any() and not row["agent_fut_mask"].any()


def test_build_manifest_and_verify(split, tmp_path, capsys):
    split_dir, ids_csv, ids = split
    root = tmp_path / "cache"
    code = main(
        [
            "--split-name=train_fit",
            f"--split-dir={split_dir}",
            f"--ids={ids_csv}",
            f"--cache-root={root}",
            "--workers=2",
            "--block-size=4",
            "--verify=9",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "9 random rows match AV2MotionDataset exactly" in out
    final = root / "train_fit"
    assert not (root / "train_fit.partial").exists()
    manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_rows"] == 9 and manifest["max_elements"] == 160
    assert manifest["missing_map"] == ["nomap"]
    assert set(manifest["fields"]) == {spec.name for spec in field_specs()}
    ids_field = np.load(final / "scenario_id.npy")
    assert [s.decode() for s in ids_field] == ids
    total = sum((final / f"{spec.name}.npy").stat().st_size for spec in field_specs())
    assert total == pytest.approx(9 * bytes_per_row(), abs=128 * len(field_specs()))

    lines = [json.loads(x) for x in (root / "timing.jsonl").read_text().splitlines()]
    assert {line["substage"] for line in lines} == set(build_cache.SUBSTAGES) | {"fsync"}

    # A second run does nothing.
    assert (
        main(
            [
                "--split-name=train_fit",
                f"--split-dir={split_dir}",
                f"--ids={ids_csv}",
                f"--cache-root={root}",
            ]
        )
        == 0
    )
    assert "already built" in capsys.readouterr().out


@pytest.mark.parametrize("workers", [1, 2])
def test_interrupted_build_resumes_to_identical_files(split, tmp_path, workers):
    split_dir, ids_csv, _ = split
    reference_root, resumed_root = tmp_path / "ref", tmp_path / "resumed"
    assert (
        build_split(
            "t", split_dir, ids_csv, reference_root, workers=workers, block_size=2, verify=0
        )
        == 0
    )

    calls = 0
    while True:
        code = build_split(
            "t",
            split_dir,
            ids_csv,
            resumed_root,
            workers=workers,
            block_size=2,
            max_blocks=1,
            verify=0,
        )
        calls += 1
        if code == 0:
            break
        assert code == EXIT_STOPPED
        done = np.load(resumed_root / "t.partial" / "done.npy")
        assert done.sum() == min(2 * calls, 9)
    assert calls == 5  # ceil(9 / 2) blocks, one per call
    assert _field_hashes(resumed_root, "t") == _field_hashes(reference_root, "t")


def test_resume_refuses_changed_settings(split, tmp_path):
    split_dir, ids_csv, _ = split
    root = tmp_path / "cache"
    assert (
        build_split("t", split_dir, ids_csv, root, workers=1, block_size=2, max_blocks=1, verify=0)
        == EXIT_STOPPED
    )
    with pytest.raises(ValueError, match="block_size"):
        build_split("t", split_dir, ids_csv, root, workers=1, block_size=3, verify=0)


def test_rows_never_marked_done_are_rewritten(split, tmp_path, monkeypatch):
    split_dir, ids_csv, _ = split
    root = tmp_path / "cache"
    assert (
        build_split("t", split_dir, ids_csv, root, workers=1, block_size=4, max_blocks=1, verify=0)
        == EXIT_STOPPED
    )
    # Simulate a crash that left garbage in rows that were never marked done.
    hist = np.load(root / "t.partial" / "agent_hist.npy", mmap_mode="r+")
    hist[4:] = 123.0
    hist.flush()
    del hist
    assert build_split("t", split_dir, ids_csv, root, workers=1, block_size=4, verify=9) == 0


def test_duplicate_ids_are_rejected(split, tmp_path):
    split_dir, _, _ = split
    ids_csv = write_ids_csv(tmp_path / "dup.csv", ["s00", "s00"])
    with pytest.raises(ValueError, match="more than once"):
        build_split("t", split_dir, ids_csv, tmp_path / "cache", workers=1, verify=0)
