"""Audit AV2 maps on a sample of scenarios and choose the map-element budget M (task M0.2).

Rule (design.md §6.1): M = 160 unless more than 5% of scenarios have more than 160
elements within 100 m of the focal agent (so truncation would drop an element that
close); then M = 192. If 192 also fails the rule, the report says so and no M is
chosen.

Run from the repository root::

    python scripts/audit_map.py --train-dir dataset/train --ids splits/train_fit.csv ^
        --num 2000 --workers 8 --out-dir runs/map_audit

Writes ``audit.json`` (atomically) and ``timing.jsonl`` with per-substage timings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.av2_map import (
    KIND_CROSSWALK,
    KIND_LANE,
    map_path_for,
    parse_map,
    select_elements,
)
from src.data.scenario import read_focal_pose
from src.data.splits import read_ids
from src.runtime.checkpoint import atomic_write_json
from src.runtime.timing import TimingLog, summarize

CANDIDATE_M = (160, 192)
LOSS_RADIUS_M = 100.0
MAX_LOSS_FRACTION = 0.05
SUBSTAGES = ("parquet_read", "map_read", "json_parse", "lane_geometry", "select")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit AV2 maps and choose M.")
    parser.add_argument("--train-dir", type=Path, default=Path("dataset/train"))
    parser.add_argument("--ids", type=Path, default=Path("splits/train_fit.csv"))
    parser.add_argument("--num", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/map_audit"))
    args = parser.parse_args(argv)
    if args.num < 1 or args.workers < 0:
        parser.error("--num must be at least 1 and --workers non-negative")
    return args


def sample_ids(ids: Sequence[str], num: int, seed: int) -> list[str]:
    """A seeded sample of ``num`` ids, independent of input order."""
    ordered = sorted(set(ids))
    if num >= len(ordered):
        return ordered
    picked = np.random.default_rng(seed).choice(len(ordered), size=num, replace=False)
    return [ordered[i] for i in sorted(picked)]


def resolve_parquet(split_dir: Path, scenario_id: str) -> Path:
    name = f"scenario_{scenario_id}.parquet"
    for path in (split_dir / scenario_id / name, split_dir / name):
        if path.is_file():
            return path
    raise FileNotFoundError(f"scenario {scenario_id!r} not found in {split_dir}")


def audit_scenario(task: tuple[str, str]) -> dict:
    """Counts and substage timings for one scenario (runs in a worker process)."""
    split_dir, scenario_id = Path(task[0]), task[1]
    times = {}
    start = time.perf_counter()
    parquet_path = resolve_parquet(split_dir, scenario_id)
    pose = read_focal_pose(parquet_path)
    times["parquet_read"] = time.perf_counter() - start

    map_path = map_path_for(parquet_path)
    if not map_path.is_file():
        return {"scenario_id": scenario_id, "missing_map": True, "times": times}

    start = time.perf_counter()
    raw = map_path.read_bytes()
    times["map_read"] = time.perf_counter() - start
    start = time.perf_counter()
    data = json.loads(raw)
    times["json_parse"] = time.perf_counter() - start
    start = time.perf_counter()
    elements = parse_map(data)
    times["lane_geometry"] = time.perf_counter() - start
    start = time.perf_counter()
    selected = select_elements(elements, pose, max_elements=max(CANDIDATE_M))
    times["select"] = time.perf_counter() - start

    return {
        "scenario_id": scenario_id,
        "missing_map": False,
        "num_lanes": int((elements.kind == KIND_LANE).sum()),
        "num_crosswalk_edges": int((elements.kind == KIND_CROSSWALK).sum()),
        "within_100": selected.within[100.0],
        "within_150": selected.within[150.0],
        "times": times,
    }


def _percentiles(values) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    keys = {"p50": 50, "p90": 90, "p95": 95, "p99": 99}
    stats = {name: float(np.percentile(values, q)) for name, q in keys.items()}
    return {"min": float(values.min()), **stats, "max": float(values.max())}


def choose_m(within_100: Sequence[int]) -> tuple[int | None, dict[str, float]]:
    """Apply the M rule; returns (M or None, loss fraction per candidate)."""
    counts = np.asarray(within_100)
    fractions = {str(m): float((counts > m).mean()) if counts.size else 0.0 for m in CANDIDATE_M}
    for m in CANDIDATE_M:
        if fractions[str(m)] <= MAX_LOSS_FRACTION:
            return m, fractions
    return None, fractions


def summarize_audit(results: list[dict], wall_seconds: float, workers: int) -> dict:
    present = [r for r in results if not r["missing_map"]]
    missing = sorted(r["scenario_id"] for r in results if r["missing_map"])
    within_100 = [r["within_100"] for r in present]
    within_150 = [r["within_150"] for r in present]
    chosen, loss_fraction = choose_m(within_100)
    per_scenario = [sum(r["times"].values()) for r in results]
    mean_seconds = float(np.mean(per_scenario)) if per_scenario else 0.0
    return {
        "num_scenarios": len(results),
        "num_missing_map": len(missing),
        "missing_map_ids": missing,
        "elements_within_100m": _percentiles(within_100),
        "elements_within_150m": _percentiles(within_150),
        "num_lanes": _percentiles([r["num_lanes"] for r in present]),
        "num_crosswalk_edges": _percentiles([r["num_crosswalk_edges"] for r in present]),
        "fraction_truncated_within_150m": {
            str(m): float((np.asarray(within_150) > m).mean()) if within_150 else 0.0
            for m in CANDIDATE_M
        },
        "fraction_losing_element_within_100m": loss_fraction,
        "rule": f"smallest M in {list(CANDIDATE_M)} with loss fraction <= {MAX_LOSS_FRACTION}",
        "chosen_M": chosen,
        "mean_seconds_per_scenario_one_process": mean_seconds,
        "wall_seconds": wall_seconds,
        "workers": workers,
        "substage_seconds": {
            name: summarize([r["times"][name] for r in results if name in r["times"]])
            for name in SUBSTAGES
            if any(name in r["times"] for r in results)
        },
    }


def run(args: argparse.Namespace) -> dict:
    ids = sample_ids(read_ids(args.ids), args.num, args.seed)
    tasks = [(str(args.train_dir), scenario_id) for scenario_id in ids]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if args.workers == 0:
        results = [audit_scenario(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(audit_scenario, tasks, chunksize=16))
    wall = time.perf_counter() - start

    with TimingLog(args.out_dir / "timing.jsonl", run_id="map_audit") as log:
        for result in results:
            for name, seconds in result["times"].items():
                log.add("map_audit", name, seconds)
        log.add("map_audit", "wall", wall)
        log.flush_summaries(num_scenarios=len(results), workers=args.workers)

    report = summarize_audit(results, wall, args.workers)
    report["ids_csv"] = str(args.ids)
    report["seed"] = args.seed
    atomic_write_json(args.out_dir / "audit.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    report = run(args)
    print(f"scenarios={report['num_scenarios']} missing_map={report['num_missing_map']}")
    print(f"elements within 100 m: {report['elements_within_100m']}")
    print(f"elements within 150 m: {report['elements_within_150m']}")
    print(
        f"fraction losing an element within 100 m: {report['fraction_losing_element_within_100m']}"
    )
    if report["chosen_M"] is None:
        print("No candidate M satisfies the rule; report this before building the cache.")
    else:
        print(f"chosen M = {report['chosen_M']}")
    print(f"report: {args.out_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
