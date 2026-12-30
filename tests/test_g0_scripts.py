import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_loader
import compare_cache
from scenario_factory import write_ids_csv, write_split

from src.data.build_cache import build_split


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("g0")
    ids = [f"g{i}" for i in range(6)]
    split_dir = write_split(tmp / "raw", ids)
    ids_csv = write_ids_csv(tmp / "ids.csv", ids)
    assert build_split("train_fit", split_dir, ids_csv, tmp / "cache", workers=1, verify=0) == 0
    return tmp / "cache"


def test_bench_loader_writes_a_report(cache, tmp_path):
    out_dir = tmp_path / "g0"
    bench_loader.main(
        [
            f"--cache-dir={cache}",
            "--label=warm",
            "--minutes=0.02",
            "--workers=0",
            "--batch-size=4",
            f"--out-dir={out_dir}",
        ]
    )
    report = json.loads((out_dir / "loader_warm.json").read_text(encoding="utf-8"))
    assert report["scenarios"] > 0 and report["scenarios_per_second"] > 0
    assert report["gate_throughput"] == 400.0
    assert report["pass_memory"] is None  # shorter than the 2-minute memory baseline
    lines = (out_dir / "timing.jsonl").read_text(encoding="utf-8").splitlines()
    assert {json.loads(line)["substage"] for line in lines} == {"data_wait", "h2d"}


def test_compare_cache(cache, tmp_path, capsys):
    copy = tmp_path / "copy"
    shutil.copytree(cache / "train_fit", copy)
    assert compare_cache.main([str(cache / "train_fit"), str(copy)]) == 0
    manifest = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    manifest["fields"]["agent_hist"]["sha256"] = "0" * 64
    (copy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert compare_cache.main([str(cache / "train_fit"), str(copy)]) == 1
    assert "DIFFERENT agent_hist" in capsys.readouterr().out
    assert compare_cache.main([]) == 2
