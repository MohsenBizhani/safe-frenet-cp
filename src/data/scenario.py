"""Focal pose of an AV2 scenario and the focal-frame transform.

The transform repeats the one in ``AV2MotionDataset.__getitem__`` exactly
(float64, row vectors, ``(p - origin) @ rot``), so map elements and agents end up
in the same frame. ``tests/test_av2_map.py`` checks the two against each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ANCHOR_STEP = 49


@dataclass(frozen=True)
class FocalPose:
    scenario_id: str
    origin: np.ndarray  # (2,) float64, city frame
    theta: float  # focal heading at t = 49, radians


def scenario_id_from_path(path: str | Path) -> str:
    return Path(path).stem.removeprefix("scenario_")


def read_focal_pose(parquet_path: str | Path) -> FocalPose:
    """The focal agent's position and heading at ``t = 49``."""
    columns = ["track_id", "timestep", "position_x", "position_y", "heading", "focal_track_id"]
    table = pq.ParquetFile(parquet_path).read(columns=columns)
    col = {name: table[name].to_numpy() for name in columns}
    focal_id = str(col["focal_track_id"][0])
    rows = np.flatnonzero(
        (col["track_id"].astype(str) == focal_id) & (col["timestep"] == ANCHOR_STEP)
    )
    if rows.size == 0:
        raise ValueError(
            f"focal track {focal_id!r} has no state at t={ANCHOR_STEP}: {parquet_path}"
        )
    row = rows[0]
    origin = np.array([col["position_x"][row], col["position_y"][row]], dtype=np.float64)
    return FocalPose(scenario_id_from_path(parquet_path), origin, float(col["heading"][row]))


def to_focal_frame(points, pose: FocalPose) -> np.ndarray:
    """Map ``[..., 2]`` city coordinates to the focal frame (float64)."""
    cos_t, sin_t = np.cos(pose.theta), np.sin(pose.theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    return (np.asarray(points, dtype=np.float64) - pose.origin) @ rot
