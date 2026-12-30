"""Synthetic AV2 scenarios (Parquet + map JSON) that differ by seed."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _rows(scenario_id, track_id, object_type, category, steps, start, heading, speed, focal_id):
    direction = np.array([math.cos(heading), math.sin(heading)])
    rows = []
    for t in steps:
        pos = start + speed * 0.1 * (t - 49) * direction
        rows.append(
            {
                "observed": t < 50,
                "track_id": track_id,
                "object_type": object_type,
                "object_category": category,
                "timestep": t,
                "position_x": float(pos[0]),
                "position_y": float(pos[1]),
                "heading": heading,
                "velocity_x": float(speed * direction[0]),
                "velocity_y": float(speed * direction[1]),
                "scenario_id": scenario_id,
                "start_timestamp": 0.0,
                "end_timestamp": 10.9,
                "num_timestamps": 110,
                "focal_track_id": focal_id,
                "city": "austin",
            }
        )
    return rows


def _poly(points):
    return [{"x": float(x), "y": float(y), "z": 0.0} for x, y in points]


def write_scenario(
    split_dir: Path,
    scenario_id: str,
    seed: int = 0,
    with_av: bool = True,
    with_map: bool = True,
    future: bool = True,
) -> Path:
    """Focal vehicle, AV, a scored vehicle, an unscored pedestrian and a few lanes."""
    rng = np.random.default_rng(seed)
    heading = float(rng.uniform(-math.pi, math.pi))
    origin = np.array([3000.0, -2000.0]) + rng.normal(size=2) * 50.0
    last = 110 if future else 50
    rows = _rows(
        scenario_id,
        "focal",
        "vehicle",
        3,
        range(last),
        origin,
        heading,
        float(rng.uniform(3, 15)),
        "focal",
    )
    side = np.array([-math.sin(heading), math.cos(heading)])
    if with_av:
        rows += _rows(
            scenario_id,
            "AV",
            "vehicle",
            1,
            range(last),
            origin - 15.0 * side,
            heading,
            10.0,
            "focal",
        )
    rows += _rows(
        scenario_id,
        "scored",
        "bus",
        2,
        range(10, last),
        origin + 3.5 * side,
        heading,
        float(rng.uniform(2, 12)),
        "focal",
    )
    rows += _rows(
        scenario_id,
        "walker",
        "pedestrian",
        1,
        range(40),
        origin + 8.0 * side,
        heading + 1.0,
        1.4,
        "focal",
    )
    path = split_dir / scenario_id / f"scenario_{scenario_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)

    if with_map:
        direction = np.array([math.cos(heading), math.sin(heading)])
        lanes = {}
        for i, offset in enumerate((-3.5, 0.0, 3.5)):
            center = origin + offset * side
            ends = [center - 60 * direction, center + 60 * direction]
            lanes[str(100 + i)] = {
                "id": 100 + i,
                "is_intersection": False,
                "lane_type": "VEHICLE",
                "left_lane_boundary": _poly([p + 1.75 * side for p in ends]),
                "right_lane_boundary": _poly([p - 1.75 * side for p in ends]),
                "left_lane_mark_type": "DASHED_WHITE",
                "right_lane_mark_type": "SOLID_WHITE",
                "left_neighbor_id": None,
                "right_neighbor_id": None,
                "predecessors": [],
                "successors": [],
            }
        crossing = origin + 30 * direction
        data = {
            "drivable_areas": {},
            "lane_segments": lanes,
            "pedestrian_crossings": {
                "7": {
                    "id": 7,
                    "edge1": _poly([crossing - 6 * side, crossing + 6 * side]),
                    "edge2": _poly(
                        [crossing + 4 * direction - 6 * side, crossing + 4 * direction + 6 * side]
                    ),
                }
            },
        }
        map_path = path.with_name(f"log_map_archive_{scenario_id}.json")
        map_path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_split(split_dir: Path, ids, **kwargs) -> Path:
    for seed, scenario_id in enumerate(ids):
        write_scenario(split_dir, scenario_id, seed=seed, **kwargs)
    return split_dir


def write_ids_csv(path: Path, ids) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("scenario_id\n" + "".join(f"{i}\n" for i in ids), encoding="utf-8")
    return path
