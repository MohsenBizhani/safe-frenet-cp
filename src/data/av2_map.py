"""Parse AV2 ``log_map_archive_<scenario_id>.json`` files without the ``av2`` package.

Each lane segment becomes one map element: the midpoint of its left and right
boundaries, both resampled to ``NUM_POINTS`` points by arc fraction (the approach
of ``av2.geometry.interpolate.compute_midpoint_line``), plus the boundary
distance as the width. Each pedestrian crossing becomes two elements of kind
``crosswalk``, one per edge, with the distance to the other edge as the width.

Only the standard library ``json`` module reads the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.scenario import FocalPose, scenario_id_from_path, to_focal_frame

NUM_POINTS = 20
SELECTION_RADIUS_M = 150.0

KIND_LANE = 0
KIND_CROSSWALK = 1

LANE_TYPES = {"VEHICLE": 0, "BIKE": 1, "BUS": 2}
LANE_TYPE_NONE = 3  # crosswalks and unknown types

# Lane mark classes stored in lane_flags[:, 1:].
MARK_NONE, MARK_DASHED, MARK_SOLID, MARK_OTHER = 0, 1, 2, 3
_MARK_CLASSES = {
    "NONE": MARK_NONE,
    "DASHED_WHITE": MARK_DASHED,
    "DASHED_YELLOW": MARK_DASHED,
    "DOUBLE_DASH_WHITE": MARK_DASHED,
    "DOUBLE_DASH_YELLOW": MARK_DASHED,
    "SOLID_WHITE": MARK_SOLID,
    "SOLID_YELLOW": MARK_SOLID,
    "SOLID_BLUE": MARK_SOLID,
    # DOUBLE_SOLID_*, DASH_SOLID_*, SOLID_DASH_*, UNKNOWN and anything new.
}


def mark_class(mark_type: str | None) -> int:
    return _MARK_CLASSES.get(str(mark_type), MARK_OTHER)


def map_path_for(parquet_path: str | Path) -> Path:
    """``<dir>/scenario_<id>.parquet`` → ``<dir>/log_map_archive_<id>.json``."""
    parquet_path = Path(parquet_path)
    return parquet_path.with_name(f"log_map_archive_{scenario_id_from_path(parquet_path)}.json")


@dataclass
class MapElements:
    """All elements of one map, in city coordinates."""

    points: np.ndarray  # [E, NUM_POINTS, 2] float64
    width: np.ndarray  # [E, NUM_POINTS] float64
    kind: np.ndarray  # [E] int8
    lane_type: np.ndarray  # [E] int8
    flags: np.ndarray  # [E, 3] int8: is_intersection, left mark class, right mark class
    source_id: np.ndarray  # [E] int64, AV2 element id (ties are broken by it)

    def __len__(self) -> int:
        return len(self.kind)


def resample_polyline(points, num_points: int = NUM_POINTS) -> np.ndarray:
    """``num_points`` points evenly spaced by arc length, endpoints included.

    A polyline of zero length (or a single point) gives ``num_points`` copies.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError(f"expected a non-empty [N, 2] polyline, got shape {points.shape}")
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = seg.sum()
    if len(points) == 1 or total <= 1e-9:
        return np.repeat(points[:1], num_points, axis=0)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, num_points)
    x = np.interp(targets, cumulative, points[:, 0])
    y = np.interp(targets, cumulative, points[:, 1])
    return np.stack([x, y], axis=1)


def _xy(polyline_json) -> np.ndarray:
    return np.array([[float(p["x"]), float(p["y"])] for p in polyline_json], dtype=np.float64)


def read_map_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def parse_map(data: dict) -> MapElements:
    """Convert a parsed map JSON into :class:`MapElements` (lanes first, by id)."""
    points, width, kind, lane_type, flags, source_id = [], [], [], [], [], []

    lanes = data.get("lane_segments", {}) or {}
    for lane in sorted(lanes.values(), key=lambda item: int(item["id"])):
        left = resample_polyline(_xy(lane["left_lane_boundary"]))
        right = resample_polyline(_xy(lane["right_lane_boundary"]))
        points.append(0.5 * (left + right))
        width.append(np.linalg.norm(left - right, axis=1))
        kind.append(KIND_LANE)
        lane_type.append(LANE_TYPES.get(str(lane.get("lane_type")), LANE_TYPE_NONE))
        flags.append(
            (
                int(bool(lane.get("is_intersection", False))),
                mark_class(lane.get("left_lane_mark_type")),
                mark_class(lane.get("right_lane_mark_type")),
            )
        )
        source_id.append(int(lane["id"]))

    crossings = data.get("pedestrian_crossings", {}) or {}
    for crossing in sorted(crossings.values(), key=lambda item: int(item["id"])):
        edges = [resample_polyline(_xy(crossing[name])) for name in ("edge1", "edge2")]
        crossing_width = np.linalg.norm(edges[0] - edges[1], axis=1)
        for edge in edges:
            points.append(edge)
            width.append(crossing_width)
            kind.append(KIND_CROSSWALK)
            lane_type.append(LANE_TYPE_NONE)
            flags.append((0, MARK_NONE, MARK_NONE))
            source_id.append(int(crossing["id"]))

    count = len(kind)
    return MapElements(
        points=np.array(points, dtype=np.float64).reshape(count, NUM_POINTS, 2),
        width=np.array(width, dtype=np.float64).reshape(count, NUM_POINTS),
        kind=np.array(kind, dtype=np.int8),
        lane_type=np.array(lane_type, dtype=np.int8),
        flags=np.array(flags, dtype=np.int8).reshape(count, 3),
        source_id=np.array(source_id, dtype=np.int64),
    )


def distance_to_origin(points: np.ndarray) -> np.ndarray:
    """[E] distance from (0, 0) to each [NUM_POINTS, 2] polyline (segments, not vertices)."""
    if len(points) == 0:
        return np.zeros(0)
    start, segment = points[:, :-1], np.diff(points, axis=1)
    length_sq = (segment**2).sum(axis=-1)
    fraction = np.where(
        length_sq > 1e-12, -(start * segment).sum(axis=-1) / np.maximum(length_sq, 1e-12), 0.0
    )
    closest = start + np.clip(fraction, 0.0, 1.0)[..., None] * segment
    return np.linalg.norm(closest, axis=-1).min(axis=1)


@dataclass
class SelectedMap:
    """The nearest elements in the focal frame, padded to ``max_elements``."""

    points: np.ndarray  # [M, NUM_POINTS, 2] float64, focal frame
    width: np.ndarray  # [M, NUM_POINTS] float64
    valid: np.ndarray  # [M] bool
    kind: np.ndarray  # [M] int8
    lane_type: np.ndarray  # [M] int8
    flags: np.ndarray  # [M, 3] int8
    distance: np.ndarray  # [M] float64, inf for padding
    within: dict[float, int]  # element counts within each audit radius, before truncation


def select_elements(
    elements: MapElements,
    pose: FocalPose,
    max_elements: int,
    radius_m: float = SELECTION_RADIUS_M,
    audit_radii: tuple[float, ...] = (100.0, 150.0),
) -> SelectedMap:
    """Keep the ``max_elements`` elements nearest to the focal position, within ``radius_m``.

    Ties in distance are broken by kind and AV2 id, so the result is deterministic.
    """
    focal_points = to_focal_frame(elements.points, pose)
    distance = distance_to_origin(focal_points)
    within = {float(r): int((distance <= r).sum()) for r in audit_radii}
    candidates = np.flatnonzero(distance <= radius_m)
    # lexsort sorts by the last key first: distance, then kind, then AV2 id.
    order = np.lexsort(
        (elements.source_id[candidates], elements.kind[candidates], distance[candidates])
    )
    keep = candidates[order][:max_elements]

    def padded(values, fill, dtype):
        out = np.full((max_elements, *values.shape[1:]), fill, dtype=dtype)
        out[: len(keep)] = values[keep]
        return out

    valid = np.zeros(max_elements, dtype=bool)
    valid[: len(keep)] = True
    return SelectedMap(
        points=padded(focal_points, 0.0, np.float64),
        width=padded(elements.width, 0.0, np.float64),
        valid=valid,
        kind=padded(elements.kind, 0, np.int8),
        lane_type=padded(elements.lane_type, 0, np.int8),
        flags=padded(elements.flags, 0, np.int8),
        distance=padded(distance, np.inf, np.float64),
        within=within,
    )


def element_anchors(points: np.ndarray) -> np.ndarray:
    """[M, 4] anchor (x, y, cos, sin): midpoint of the middle segment and its direction.

    Falls back to the end-to-end direction, then to +x, for degenerate elements.
    """
    mid = NUM_POINTS // 2
    a, b = points[:, mid - 1], points[:, mid]
    direction = b - a
    fallback = points[:, -1] - points[:, 0]
    small = np.linalg.norm(direction, axis=-1) < 1e-6
    direction = np.where(small[:, None], fallback, direction)
    norm = np.linalg.norm(direction, axis=-1)
    unit = direction / np.maximum(norm, 1e-12)[:, None]
    direction = np.where((norm < 1e-6)[:, None], np.array([1.0, 0.0]), unit)
    center = 0.5 * (a + b)
    return np.concatenate([center, direction], axis=1)


def to_local(points: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Express each element's points in its anchor frame (inverse of :func:`from_local`)."""
    offset = points - anchors[:, None, :2]
    cos, sin = anchors[:, None, 2], anchors[:, None, 3]
    x, y = offset[..., 0], offset[..., 1]
    return np.stack([cos * x + sin * y, cos * y - sin * x], axis=-1)


def from_local(local: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    cos, sin = anchors[:, None, 2], anchors[:, None, 3]
    x, y = local[..., 0], local[..., 1]
    return np.stack([cos * x - sin * y, sin * x + cos * y], axis=-1) + anchors[:, None, :2]
