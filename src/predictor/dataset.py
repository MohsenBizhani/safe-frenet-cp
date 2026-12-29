"""Argoverse 2 motion-forecasting dataset in the focal agent's local frame."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

HIST_STEPS = 50
FUT_STEPS = 60
ANCHOR_STEP = HIST_STEPS - 1
TOTAL_STEPS = HIST_STEPS + FUT_STEPS

_COLUMNS = [
    "track_id",
    "timestep",
    "position_x",
    "position_y",
    "heading",
    "velocity_x",
    "velocity_y",
    "focal_track_id",
]


class AV2MotionDataset(Dataset):
    """One sample per AV2 scenario Parquet file.

    All quantities are expressed in the focal agent's frame at ``t = 49``:
    the origin is the focal position and ``+x`` is the focal heading.

    Args:
        split_dir: Directory holding ``<scenario_id>/scenario_<scenario_id>.parquet``
            (the AV2 layout) or ``scenario_<scenario_id>.parquet`` files directly.
        scenario_ids: Optional subset of scenarios, kept in the given order.
        max_agents: Number of agent slots. Slot 0 is always the focal agent.
        max_scenarios: Optional cap, applied after ``scenario_ids``.
    """

    def __init__(
        self,
        split_dir: str | Path,
        scenario_ids: Sequence[str] | None = None,
        max_agents: int = 32,
        max_scenarios: int | None = None,
    ) -> None:
        if max_agents < 1:
            raise ValueError("max_agents must be at least 1")
        self.split_dir = Path(split_dir)
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"split_dir is not a directory: {self.split_dir}")
        self.max_agents = max_agents

        if scenario_ids is None:
            files = sorted(
                [
                    *self.split_dir.glob("scenario_*.parquet"),
                    *self.split_dir.glob("*/scenario_*.parquet"),
                ]
            )
            if max_scenarios is not None:
                files = files[:max_scenarios]
        else:
            ids = list(scenario_ids)
            if max_scenarios is not None:
                ids = ids[:max_scenarios]
            files = [self._resolve(scenario_id) for scenario_id in ids]

        if not files:
            raise FileNotFoundError(f"no scenario Parquet files selected in {self.split_dir}")
        self.files = files

    def _resolve(self, scenario_id: str) -> Path:
        name = f"scenario_{scenario_id}.parquet"
        for path in (self.split_dir / scenario_id / name, self.split_dir / name):
            if path.is_file():
                return path
        raise FileNotFoundError(f"scenario {scenario_id!r} not found in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.files[index]
        # ParquetFile reads the file as is, without inferring partitions from the path.
        table = pq.ParquetFile(path).read(columns=_COLUMNS)
        col = {name: table[name].to_numpy() for name in _COLUMNS}

        track_ids = col["track_id"].astype(str)
        focal_id = str(col["focal_track_id"][0])
        step = col["timestep"].astype(np.int64)
        # Keep float64 until after the frame transform: AV2 city coordinates are large.
        pos = np.stack([col["position_x"], col["position_y"]], axis=1).astype(np.float64)
        vel = np.stack([col["velocity_x"], col["velocity_y"]], axis=1).astype(np.float64)
        heading = col["heading"].astype(np.float64)

        is_focal = track_ids == focal_id
        anchor_rows = np.flatnonzero(is_focal & (step == ANCHOR_STEP))
        if anchor_rows.size == 0:
            raise ValueError(f"focal track {focal_id!r} has no state at t={ANCHOR_STEP}: {path}")
        origin = pos[anchor_rows[0]]
        theta = heading[anchor_rows[0]]

        cos_t, sin_t = np.cos(theta), np.sin(theta)
        # Row vectors: v @ rot applies a rotation by -theta.
        rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        pos = (pos - origin) @ rot
        vel = vel @ rot
        heading = heading - theta

        selected = self._select_agents(track_ids, step, pos, focal_id)

        agent_hist = np.zeros((self.max_agents, HIST_STEPS, 6), dtype=np.float32)
        agent_hist_mask = np.zeros((self.max_agents, HIST_STEPS), dtype=bool)
        features = np.column_stack([pos, vel, np.cos(heading), np.sin(heading)])
        for slot, track_id in enumerate(selected):
            rows = np.flatnonzero((track_ids == track_id) & (step >= 0) & (step < HIST_STEPS))
            agent_hist[slot, step[rows]] = features[rows]
            agent_hist_mask[slot, step[rows]] = True

        focal_fut = np.zeros((FUT_STEPS, 2), dtype=np.float32)
        focal_fut_mask = np.zeros(FUT_STEPS, dtype=bool)
        rows = np.flatnonzero(is_focal & (step >= HIST_STEPS) & (step < TOTAL_STEPS))
        focal_fut[step[rows] - HIST_STEPS] = pos[rows]
        focal_fut_mask[step[rows] - HIST_STEPS] = True

        return {
            "agent_hist": torch.from_numpy(agent_hist),
            "agent_hist_mask": torch.from_numpy(agent_hist_mask),
            "focal_fut": torch.from_numpy(focal_fut),
            "focal_fut_mask": torch.from_numpy(focal_fut_mask),
        }

    def _select_agents(
        self,
        track_ids: np.ndarray,
        step: np.ndarray,
        local_pos: np.ndarray,
        focal_id: str,
    ) -> list[str]:
        """Focal agent first, then neighbors ordered by distance to the anchor.

        Agents visible at ``t = 49`` come before agents that left earlier, which
        are ranked by their last observed position. Agents that appear only in
        the future are excluded to avoid leaking it.
        """
        rows = np.flatnonzero((step >= 0) & (step < HIST_STEPS))
        rows = rows[np.argsort(step[rows], kind="stable")]
        last_row = {track_ids[row]: row for row in rows}
        last_row.pop(focal_id, None)

        def rank(track_id: str) -> tuple[bool, float, str]:
            row = last_row[track_id]
            return (
                bool(step[row] != ANCHOR_STEP),
                float(np.hypot(*local_pos[row])),
                str(track_id),
            )

        neighbors = sorted(last_row, key=rank)[: self.max_agents - 1]
        return [focal_id, *neighbors]
