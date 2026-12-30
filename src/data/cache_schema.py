"""Field layout of the memory-mapped scenario cache (design.md §6.2).

Every field is one ``.npy`` file per split, with one row per scenario in the order
of the split CSV. ``SCHEMA_VERSION`` changes whenever a field, dtype or shape
rule changes, so an old cache is never read with a new layout.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.av2_map import NUM_POINTS

SCHEMA_VERSION = 1

NUM_AGENTS = 32
NUM_PRED_AGENTS = 8
HIST_STEPS = 50
FUT_STEPS = 60
DEFAULT_MAX_ELEMENTS = 160  # frozen by the M0.2 audit

# AV2 object types (lowercase in the Parquet files); index NUM_OBJECT_TYPES is padding.
OBJECT_TYPES = (
    "vehicle",
    "pedestrian",
    "motorcyclist",
    "cyclist",
    "bus",
    "static",
    "background",
    "construction",
    "riderless_bicycle",
    "unknown",
)
NUM_OBJECT_TYPES = len(OBJECT_TYPES)
OBJECT_TYPE_PADDING = NUM_OBJECT_TYPES
OBJECT_TYPE_INDEX = {name: i for i, name in enumerate(OBJECT_TYPES)}
SCORED_TRACK = 2
CATEGORY_PADDING = -1

SCENARIO_ID_DTYPE = "S40"

# Fields the model may read; ego_* and *fut* are targets or planner inputs only.
HIVT_LITE_FIELDS = ("agent_hist", "agent_hist_mask", "focal_fut", "focal_fut_mask")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    dtype: np.dtype
    shape: tuple[int, ...]  # per row


def field_specs(max_elements: int = DEFAULT_MAX_ELEMENTS) -> tuple[FieldSpec, ...]:
    """All cache fields in a fixed order."""
    a, p, m, k = NUM_AGENTS, NUM_PRED_AGENTS, max_elements, NUM_POINTS
    rows = [
        ("scenario_id", SCENARIO_ID_DTYPE, ()),
        ("agent_hist", "float32", (a, HIST_STEPS, 6)),
        ("agent_hist_mask", "bool", (a, HIST_STEPS)),
        ("agent_type", "int8", (a,)),
        ("agent_category", "int8", (a,)),
        ("focal_fut", "float32", (FUT_STEPS, 2)),
        ("focal_fut_mask", "bool", (FUT_STEPS,)),
        ("pred_agent_index", "int8", (p,)),
        ("pred_agent_valid", "bool", (p,)),
        ("agent_fut", "float32", (p, FUT_STEPS, 2)),
        ("agent_fut_mask", "bool", (p, FUT_STEPS)),
        ("lane_local", "float16", (m, k, 2)),
        ("lane_width", "float16", (m, k)),
        ("lane_anchor", "float32", (m, 4)),
        ("lane_valid", "bool", (m,)),
        ("lane_kind", "int8", (m,)),
        ("lane_type", "int8", (m,)),
        ("lane_flags", "int8", (m, 3)),
        ("ego_state", "float32", (4,)),
        ("ego_valid", "bool", ()),
        ("map_present", "bool", ()),
    ]
    return tuple(FieldSpec(name, np.dtype(dtype), shape) for name, dtype, shape in rows)


def bytes_per_row(max_elements: int = DEFAULT_MAX_ELEMENTS) -> int:
    return sum(spec.dtype.itemsize * int(np.prod(spec.shape)) for spec in field_specs(max_elements))
