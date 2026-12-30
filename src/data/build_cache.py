"""Build the memory-mapped scenario cache for one split (task M0.5).

Every field is one preallocated ``.npy`` (``numpy.lib.format.open_memmap``), one
row per scenario in split-CSV order. Worker processes fill disjoint blocks of
rows, then flush and ``fsync`` them before the parent marks the block done in
``done.npy`` (rewritten atomically). After a crash or ``--max-hours`` stop, the
same command redoes only blocks that are not marked done. When every row is done
the parent writes ``manifest.json`` (with per-field SHA-256) and renames
``<split>.partial`` to ``<split>``.

Run from the repository root (Windows: use ``^`` for line continuation)::

    python -m src.data.build_cache --split-name train_fit --split-dir dataset/train \\
        --ids splits/train_fit.csv --cache-root cache --workers 12

Exit codes: 0 finished (or already finished), 3 stopped by ``--max-hours`` (rerun
the same command to continue), anything else is an error.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.format import open_memmap

from src.data.av2_map import element_anchors, map_path_for, parse_map, select_elements, to_local
from src.data.cache_schema import (
    CATEGORY_PADDING,
    DEFAULT_MAX_ELEMENTS,
    FUT_STEPS,
    HIST_STEPS,
    NUM_AGENTS,
    NUM_PRED_AGENTS,
    OBJECT_TYPE_INDEX,
    OBJECT_TYPE_PADDING,
    SCHEMA_VERSION,
    SCORED_TRACK,
    field_specs,
)
from src.data.scenario import FocalPose
from src.data.splits import read_ids
from src.runtime.checkpoint import atomic_write_bytes, atomic_write_json, file_sha256
from src.runtime.timing import TimingLog, utc_timestamp

ANCHOR_STEP = HIST_STEPS - 1
TOTAL_STEPS = HIST_STEPS + FUT_STEPS
EGO_TRACK_ID = "AV"
EXIT_STOPPED = 3
DONE_SAVE_EVERY_BLOCKS = 8
SUBSTAGES = (
    "parquet_read",
    "transform",
    "agent_select",
    "map_read",
    "json_parse",
    "lane_geometry",
    "ego_state",
    "write",
)
_COLUMNS = [
    "track_id",
    "timestep",
    "position_x",
    "position_y",
    "heading",
    "velocity_x",
    "velocity_y",
    "focal_track_id",
    "object_type",
    "object_category",
]


# -- one scenario ---------------------------------------------------------------


def select_agents(track_ids, step, local_pos, focal_id: str, max_agents: int) -> list[str]:
    """Same rule and tie-breaking as ``AV2MotionDataset._select_agents``."""
    rows = np.flatnonzero((step >= 0) & (step < HIST_STEPS))
    rows = rows[np.argsort(step[rows], kind="stable")]
    last_row = {track_ids[row]: row for row in rows}
    last_row.pop(focal_id, None)

    def rank(track_id: str) -> tuple[bool, float, str]:
        row = last_row[track_id]
        return (bool(step[row] != ANCHOR_STEP), float(np.hypot(*local_pos[row])), str(track_id))

    neighbors = sorted(last_row, key=rank)[: max_agents - 1]
    return [focal_id, *neighbors]


def extract_scenario(
    parquet_path: str | Path, max_elements: int = DEFAULT_MAX_ELEMENTS, times: dict | None = None
) -> dict[str, np.ndarray]:
    """All cache fields for one scenario (row values, without the leading N axis).

    The agent and focal-future fields repeat ``AV2MotionDataset.__getitem__``
    operation by operation, so they are bit-identical to it (tested).
    """
    times = {} if times is None else times
    clock = time.perf_counter

    start = clock()
    table = pq.ParquetFile(parquet_path).read(columns=_COLUMNS)
    col = {name: table[name].to_numpy() for name in _COLUMNS}
    times["parquet_read"] = clock() - start

    start = clock()
    track_ids = col["track_id"].astype(str)
    focal_id = str(col["focal_track_id"][0])
    step = col["timestep"].astype(np.int64)
    pos = np.stack([col["position_x"], col["position_y"]], axis=1).astype(np.float64)
    vel = np.stack([col["velocity_x"], col["velocity_y"]], axis=1).astype(np.float64)
    heading = col["heading"].astype(np.float64)
    is_focal = track_ids == focal_id
    anchor_rows = np.flatnonzero(is_focal & (step == ANCHOR_STEP))
    if anchor_rows.size == 0:
        raise ValueError(
            f"focal track {focal_id!r} has no state at t={ANCHOR_STEP}: {parquet_path}"
        )
    origin = pos[anchor_rows[0]]
    theta = heading[anchor_rows[0]]
    city_heading = heading
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    pos = (pos - origin) @ rot
    vel = vel @ rot
    heading = heading - theta
    times["transform"] = clock() - start

    start = clock()
    selected = select_agents(track_ids, step, pos, focal_id, NUM_AGENTS)
    out: dict[str, np.ndarray] = {}
    agent_hist = np.zeros((NUM_AGENTS, HIST_STEPS, 6), dtype=np.float32)
    agent_hist_mask = np.zeros((NUM_AGENTS, HIST_STEPS), dtype=bool)
    features = np.column_stack([pos, vel, np.cos(heading), np.sin(heading)])
    agent_type = np.full(NUM_AGENTS, OBJECT_TYPE_PADDING, dtype=np.int8)
    agent_category = np.full(NUM_AGENTS, CATEGORY_PADDING, dtype=np.int8)
    for slot, track_id in enumerate(selected):
        track_rows = track_ids == track_id
        rows = np.flatnonzero(track_rows & (step >= 0) & (step < HIST_STEPS))
        agent_hist[slot, step[rows]] = features[rows]
        agent_hist_mask[slot, step[rows]] = True
        first = np.flatnonzero(track_rows)[0]
        agent_type[slot] = OBJECT_TYPE_INDEX.get(
            str(col["object_type"][first]), OBJECT_TYPE_INDEX["unknown"]
        )
        agent_category[slot] = int(col["object_category"][first])

    focal_fut = np.zeros((FUT_STEPS, 2), dtype=np.float32)
    focal_fut_mask = np.zeros(FUT_STEPS, dtype=bool)
    rows = np.flatnonzero(is_focal & (step >= HIST_STEPS) & (step < TOTAL_STEPS))
    focal_fut[step[rows] - HIST_STEPS] = pos[rows]
    focal_fut_mask[step[rows] - HIST_STEPS] = True

    # Predicted agents: the focal agent, then scored tracks in slot order.
    pred_slots = [0] + [
        slot for slot in range(1, len(selected)) if agent_category[slot] == SCORED_TRACK
    ][: NUM_PRED_AGENTS - 1]
    pred_agent_index = np.zeros(NUM_PRED_AGENTS, dtype=np.int8)
    pred_agent_valid = np.zeros(NUM_PRED_AGENTS, dtype=bool)
    agent_fut = np.zeros((NUM_PRED_AGENTS, FUT_STEPS, 2), dtype=np.float32)
    agent_fut_mask = np.zeros((NUM_PRED_AGENTS, FUT_STEPS), dtype=bool)
    for i, slot in enumerate(pred_slots):
        pred_agent_index[i] = slot
        pred_agent_valid[i] = True
        rows = np.flatnonzero(
            (track_ids == selected[slot]) & (step >= HIST_STEPS) & (step < TOTAL_STEPS)
        )
        agent_fut[i, step[rows] - HIST_STEPS] = pos[rows]
        agent_fut_mask[i, step[rows] - HIST_STEPS] = True
    out.update(
        agent_hist=agent_hist,
        agent_hist_mask=agent_hist_mask,
        agent_type=agent_type,
        agent_category=agent_category,
        focal_fut=focal_fut,
        focal_fut_mask=focal_fut_mask,
        pred_agent_index=pred_agent_index,
        pred_agent_valid=pred_agent_valid,
        agent_fut=agent_fut,
        agent_fut_mask=agent_fut_mask,
    )
    times["agent_select"] = clock() - start

    # Ego (AV) state at t = 49, with the same arithmetic as eval_sugeno_cp.load_ego_state.
    start = clock()
    ego_state = np.zeros(4, dtype=np.float32)
    ego = np.flatnonzero((track_ids == EGO_TRACK_ID) & (step == ANCHOR_STEP))
    ego_valid = focal_id != EGO_TRACK_ID and ego.size > 0
    if ego_valid:
        i, j = ego[0], anchor_rows[0]
        dx = col["position_x"][i] - col["position_x"][j]
        dy = col["position_y"][i] - col["position_y"][j]
        ego_state[:] = (
            float(np.cos(theta) * dx + np.sin(theta) * dy),
            float(np.cos(theta) * dy - np.sin(theta) * dx),
            float(city_heading[i] - theta),
            float(np.hypot(col["velocity_x"][i], col["velocity_y"][i])),
        )
    out["ego_state"] = ego_state
    out["ego_valid"] = np.array(ego_valid)
    times["ego_state"] = clock() - start

    out.update(_map_fields(parquet_path, FocalPose("", origin, float(theta)), max_elements, times))
    return out


def _map_fields(parquet_path, pose: FocalPose, max_elements: int, times: dict) -> dict:
    clock = time.perf_counter
    map_path = map_path_for(parquet_path)
    present = map_path.is_file()
    start = clock()
    raw = map_path.read_bytes() if present else None
    times["map_read"] = clock() - start
    start = clock()
    data = json.loads(raw) if present else {}
    times["json_parse"] = clock() - start

    start = clock()
    selected = select_elements(parse_map(data), pose, max_elements)
    anchors = element_anchors(selected.points)
    local = to_local(selected.points, anchors)
    valid = selected.valid
    local[~valid] = 0.0
    anchors[~valid] = 0.0
    times["lane_geometry"] = clock() - start
    return {
        "lane_local": local.astype(np.float16),
        "lane_width": selected.width.astype(np.float16),
        "lane_anchor": anchors.astype(np.float32),
        "lane_valid": valid,
        "lane_kind": selected.kind,
        "lane_type": selected.lane_type,
        "lane_flags": selected.flags,
        "map_present": np.array(present),
    }


# -- worker -----------------------------------------------------------------------

_WORKER_ARRAYS: dict[str, dict[str, np.memmap]] = {}


def _open_fields(partial_dir: Path, mode: str) -> dict[str, np.memmap]:
    info = json.loads((partial_dir / "build_info.json").read_text(encoding="utf-8"))
    return {
        spec.name: np.load(partial_dir / f"{spec.name}.npy", mmap_mode=mode)
        for spec in field_specs(info["max_elements"])
    }


def _fsync_path(path: Path) -> None:
    with open(path, "r+b") as handle:
        os.fsync(handle.fileno())


def process_block(task: tuple[str, str, int, int, list[str], int]) -> dict:
    """Fill rows ``[start, end)``, flush and fsync them (runs in a worker process)."""
    partial_dir, split_dir, start, end, ids, max_elements = task
    partial_dir, split_dir = Path(partial_dir), Path(split_dir)
    key = str(partial_dir)
    if key not in _WORKER_ARRAYS:
        _WORKER_ARRAYS.clear()
        _WORKER_ARRAYS[key] = _open_fields(partial_dir, "r+")
    arrays = _WORKER_ARRAYS[key]
    durations: dict[str, list[float]] = {name: [] for name in SUBSTAGES}
    for row, scenario_id in zip(range(start, end), ids, strict=True):
        times: dict[str, float] = {}
        values = extract_scenario(resolve_parquet(split_dir, scenario_id), max_elements, times)
        tick = time.perf_counter()
        for name, value in values.items():
            arrays[name][row] = value
        times["write"] = time.perf_counter() - tick
        for name in SUBSTAGES:
            durations[name].append(times[name])

    tick = time.perf_counter()
    for name, array in arrays.items():
        if name != "scenario_id":
            array.flush()
            _fsync_path(partial_dir / f"{name}.npy")
    return {"start": start, "end": end, "durations": durations, "fsync": time.perf_counter() - tick}


def resolve_parquet(split_dir: Path, scenario_id: str) -> Path:
    name = f"scenario_{scenario_id}.parquet"
    for path in (split_dir / scenario_id / name, split_dir / name):
        if path.is_file():
            return path
    raise FileNotFoundError(f"scenario {scenario_id!r} not found in {split_dir}")


# -- parent -----------------------------------------------------------------------


def _sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _save_done(path: Path, done: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, done)
    atomic_write_bytes(path, buffer.getvalue())


def _create_partial(partial_dir: Path, ids: list[str], info: dict) -> None:
    partial_dir.mkdir(parents=True, exist_ok=True)
    count = len(ids)
    for spec in field_specs(info["max_elements"]):
        array = open_memmap(
            partial_dir / f"{spec.name}.npy",
            mode="w+",
            dtype=spec.dtype,
            shape=(count, *spec.shape),
        )
        if spec.name == "scenario_id":
            array[:] = np.array(ids, dtype=spec.dtype)
        array.flush()
        del array
        _fsync_path(partial_dir / f"{spec.name}.npy")
    _save_done(partial_dir / "done.npy", np.zeros(count, dtype=bool))
    # Written last: its presence means the preallocation finished.
    atomic_write_json(partial_dir / "build_info.json", info)


def build_split(
    split_name: str,
    split_dir: Path,
    ids_csv: Path,
    cache_root: Path,
    workers: int = 12,
    block_size: int = 512,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    max_hours: float | None = None,
    max_blocks: int | None = None,
    verify: int = 200,
) -> int:
    """Build or resume one split. Returns 0 when finished, ``EXIT_STOPPED`` when stopped early.

    ``max_blocks`` stops after that many blocks in this call (used by tests and the
    G0 interruption check, like a time limit).
    """
    process_start = time.perf_counter()
    final_dir = cache_root / split_name
    partial_dir = cache_root / f"{split_name}.partial"
    if (final_dir / "manifest.json").is_file():
        print(f"{final_dir}: already built")
        return 0

    ids = read_ids(ids_csv)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{ids_csv} lists some scenarios more than once")
    info = {
        "schema_version": SCHEMA_VERSION,
        "split_name": split_name,
        "num_rows": len(ids),
        "max_elements": max_elements,
        "block_size": block_size,
        "ids_csv": ids_csv.as_posix(),
        "ids_csv_sha256": _sha256_text(ids_csv),
        "split_dir": split_dir.as_posix(),
    }
    if (partial_dir / "build_info.json").is_file():
        existing = json.loads((partial_dir / "build_info.json").read_text(encoding="utf-8"))
        changed = {k for k in info if k != "split_dir" and existing.get(k) != info[k]}
        if changed:
            raise ValueError(
                f"{partial_dir} was started with different settings ({sorted(changed)}); "
                "delete it to start over"
            )
        print(f"{partial_dir}: resuming")
    else:
        print(f"{partial_dir}: preallocating {len(ids)} rows")
        _create_partial(partial_dir, ids, info)

    done = np.load(partial_dir / "done.npy")
    blocks = [
        (start, min(start + block_size, len(ids)))
        for start in range(0, len(ids), block_size)
        if not done[start : start + block_size].all()
    ]
    print(f"pid={os.getpid()} {int(done.sum())}/{len(ids)} rows done, {len(blocks)} blocks to go")
    deadline = None if max_hours is None else process_start + max_hours * 3600.0

    log = TimingLog(cache_root / "timing.jsonl", run_id=f"build_cache:{split_name}")
    stopped = False
    finished_blocks = 0
    try:
        tasks = (
            (str(partial_dir), str(split_dir), start, end, ids[start:end], max_elements)
            for start, end in blocks
        )
        submitted = 0
        with ProcessPoolExecutor(max_workers=max(workers, 1)) as pool:
            pending = set()
            while True:
                limit_reached = (deadline is not None and time.perf_counter() >= deadline) or (
                    max_blocks is not None and submitted >= max_blocks
                )
                while not limit_reached and len(pending) < 2 * max(workers, 1):
                    task = next(tasks, None)
                    if task is None:
                        break
                    pending.add(pool.submit(process_block, task))
                    submitted += 1
                    limit_reached = max_blocks is not None and submitted >= max_blocks
                if not pending:
                    stopped = submitted < len(blocks)
                    break
                complete, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in complete:
                    result = future.result()
                    done[result["start"] : result["end"]] = True
                    for name, values in result["durations"].items():
                        for seconds in values:
                            log.add("preprocess", name, seconds)
                    log.add("preprocess", "fsync", result["fsync"])
                    finished_blocks += 1
                    if finished_blocks % DONE_SAVE_EVERY_BLOCKS == 0:
                        _save_done(partial_dir / "done.npy", done)
                        log.flush_summaries(split=split_name, rows_done=int(done.sum()))
                        print(f"{int(done.sum())}/{len(ids)} rows done", flush=True)
    finally:
        _save_done(partial_dir / "done.npy", done)
        log.flush_summaries(split=split_name, rows_done=int(done.sum()))
        log.fsync()
        log.close()

    if stopped or not done.all():
        print(f"stopped with {int(done.sum())}/{len(ids)} rows done; rerun to continue")
        return EXIT_STOPPED
    finalize(partial_dir, final_dir, info)
    if verify:
        verify_rows(cache_root, split_name, split_dir, verify)
    return 0


def finalize(partial_dir: Path, final_dir: Path, info: dict) -> dict:
    """Hash every field, write ``manifest.json`` and rename the directory."""
    gc.collect()  # no open memmaps may remain, or Windows refuses the rename
    done = np.load(partial_dir / "done.npy")
    if not done.all():
        raise RuntimeError(f"{partial_dir}: {int((~done).sum())} rows are not done")
    present = np.load(partial_dir / "map_present.npy")
    scenario_ids = np.load(partial_dir / "scenario_id.npy")
    fields = {}
    for spec in field_specs(info["max_elements"]):
        path = partial_dir / f"{spec.name}.npy"
        fields[spec.name] = {
            "dtype": spec.dtype.str,
            "shape": [info["num_rows"], *spec.shape],
            "sha256": file_sha256(path),
        }
    manifest = {
        **{k: v for k, v in info.items() if k != "block_size"},
        "created": utc_timestamp(),
        "git_commit": _git_commit(),
        "missing_map": sorted(s.decode() for s in scenario_ids[~present]),
        "fields": fields,
    }
    del present, scenario_ids
    atomic_write_json(partial_dir / "manifest.json", manifest)
    _replace_with_retry(partial_dir, final_dir)
    print(
        f"{final_dir}: finalized, {info['num_rows']} rows, {len(manifest['missing_map'])} missing maps"
    )
    return manifest


def _replace_with_retry(source: Path, target: Path, attempts: int = 10) -> None:
    """``os.replace`` that retries briefly: on Windows a virus scanner or indexer can
    hold a handle to a just-written file for a moment."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(1.0)


def verify_rows(
    cache_root: Path, split_name: str, split_dir: Path, count: int, seed: int = 0
) -> int:
    """Compare ``count`` random rows with ``AV2MotionDataset`` (bit-exact). Returns rows checked."""
    from src.predictor.dataset import AV2MotionDataset

    split = cache_root / split_name
    ids = [s.decode() for s in np.load(split / "scenario_id.npy")]
    rows = np.random.default_rng(seed).choice(len(ids), size=min(count, len(ids)), replace=False)
    arrays = {name: np.load(split / f"{name}.npy", mmap_mode="r") for name in _REFERENCE_FIELDS}
    reference = AV2MotionDataset(
        split_dir, scenario_ids=[ids[r] for r in rows], max_agents=NUM_AGENTS
    )
    for i, row in enumerate(rows):
        sample = reference[i]
        for name in _REFERENCE_FIELDS:
            if not np.array_equal(arrays[name][row], sample[name].numpy()):
                raise AssertionError(f"{split}: row {row} ({ids[row]}) differs in {name}")
    del arrays
    print(f"{split}: {len(rows)} random rows match AV2MotionDataset exactly")
    return len(rows)


_REFERENCE_FIELDS = ("agent_hist", "agent_hist_mask", "focal_fut", "focal_fut_mask")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the memory-mapped scenario cache.")
    parser.add_argument("--split-name", required=True, help="cache directory name, e.g. train_fit")
    parser.add_argument(
        "--split-dir", type=Path, required=True, help="AV2 directory, e.g. dataset/train"
    )
    parser.add_argument("--ids", type=Path, required=True, help="CSV with a scenario_id column")
    parser.add_argument("--cache-root", type=Path, default=Path("cache"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--max-elements", type=int, default=DEFAULT_MAX_ELEMENTS)
    parser.add_argument("--max-hours", type=float, help="stop cleanly at a block boundary")
    parser.add_argument("--max-blocks", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--verify",
        type=int,
        default=200,
        help="rows compared with AV2MotionDataset after finishing",
    )
    args = parser.parse_args(argv)
    if args.workers < 1 or args.block_size < 1 or args.max_elements < 1:
        parser.error("--workers, --block-size and --max-elements must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return build_split(
        args.split_name,
        args.split_dir,
        args.ids,
        args.cache_root,
        workers=args.workers,
        block_size=args.block_size,
        max_elements=args.max_elements,
        max_hours=args.max_hours,
        max_blocks=args.max_blocks,
        verify=args.verify,
    )


if __name__ == "__main__":
    sys.exit(main())
