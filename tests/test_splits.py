import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import (
    check_disjoint,
    main,
    read_ids,
    split_val_scenarios,
    val_final_overlap,
    write_ids,
)
from src.predictor.train import check_validation_split


def _ids(count: int, seed: int = 0) -> list[str]:
    return [str(uuid.UUID(int=(seed << 64) + i)) for i in range(count)]


def _val_dir(root: Path, ids) -> Path:
    for scenario_id in ids:
        path = root / scenario_id / f"scenario_{scenario_id}.parquet"
        path.parent.mkdir(parents=True)
        path.touch()  # the split only reads file names
    return root


def test_split_is_disjoint_complete_balanced_and_stable():
    ids = _ids(4000)
    dev, final = split_val_scenarios(ids)
    assert set(dev).isdisjoint(final)
    assert sorted(dev + final) == sorted(ids)
    assert dev == sorted(dev) and final == sorted(final)
    assert abs(len(final) - 2000) < 150  # hash split, so only about 50/50
    # Independent of input order, duplicates and the presence of other ids.
    assert split_val_scenarios(list(reversed(ids)) + ids[:10]) == (dev, final)
    dev_half, final_half = split_val_scenarios(ids[:2000])
    assert set(dev_half) <= set(dev) and set(final_half) <= set(final)


def test_seed_changes_the_split():
    ids = _ids(1000)
    assert split_val_scenarios(ids, seed=1001) != split_val_scenarios(ids, seed=1002)


def test_cli_writes_reruns_and_refuses_changes(tmp_path, capsys):
    ids = _ids(300)
    val_dir = _val_dir(tmp_path / "val", ids)
    out_dir = tmp_path / "splits"
    main([f"--val-dir={val_dir}", f"--out-dir={out_dir}"])
    dev = read_ids(out_dir / "val_dev.csv")
    final = read_ids(out_dir / "val_final.csv")
    assert (dev, final) == split_val_scenarios(ids)
    assert "total 300" in capsys.readouterr().out
    assert not list(out_dir.glob("*.tmp"))

    main([f"--val-dir={val_dir}", f"--out-dir={out_dir}"])  # same content: no-op
    assert "unchanged" in capsys.readouterr().out

    with pytest.raises(FileExistsError, match="different content"):
        main([f"--val-dir={val_dir}", f"--out-dir={out_dir}", "--seed=7"])
    assert read_ids(out_dir / "val_final.csv") == final


def test_cli_refuses_overlap_with_training_splits(tmp_path):
    ids = _ids(50)
    val_dir = _val_dir(tmp_path / "val", ids)
    out_dir = tmp_path / "splits"
    write_ids(out_dir / "train_fit.csv", ids[:1] + _ids(5, seed=1))
    with pytest.raises(ValueError, match="train_fit.csv"):
        main([f"--val-dir={val_dir}", f"--out-dir={out_dir}"])
    assert not (out_dir / "val_final.csv").exists()


def test_check_disjoint_names_the_pair():
    check_disjoint({"a": ["1", "2"], "b": ["3"]})
    with pytest.raises(ValueError, match="a and b"):
        check_disjoint({"a": ["1", "2"], "b": ["2"]})


def test_val_final_overlap_without_file_is_empty(tmp_path):
    assert val_final_overlap(["x"], tmp_path / "missing.csv") == set()


def _fake_val_set(ids):
    return SimpleNamespace(files=[Path(f"{i}/scenario_{i}.parquet") for i in ids])


def test_training_refuses_validation_on_val_final(tmp_path, capsys):
    val_final = tmp_path / "val_final.csv"
    write_ids(val_final, ["f1", "f2"])

    check_validation_split(_fake_val_set(["d1", "d2"]), val_final)  # no overlap
    check_validation_split(_fake_val_set(["f1"]), tmp_path / "missing.csv")  # no lock file

    with pytest.raises(ValueError, match="locked split"):
        check_validation_split(_fake_val_set(["d1", "f2"]), val_final)

    check_validation_split(_fake_val_set(["f2"]), val_final, allow_val_final=True)
    assert "WARNING" in capsys.readouterr().out
