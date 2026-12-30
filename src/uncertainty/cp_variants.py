"""Conformal set geometries and operators for the matched-coverage study (task M1.2).

Three geometries (design.md §4.1), each with two operators:

- ``ISO``: discs of radius ``w * max(hypot(b), 0.1)`` around each step, the
  geometry of :class:`SugenoConformalCalibrator`.
- ``SR``: rectangles along the scale axes ``(e1, e2)`` with half extents
  ``w * max(b, 0.1)``.
- ``PN``: planner-native boxes in the ego reference's ``(s, d)`` frame, one per
  (mode, window), equal to the planner's ``ObstacleBox`` before the footprint is
  added (design.md §3.3–3.4).

Operators, over valid future steps ``t`` and modes ``k``:

- persistent (``P``): ``min_k max_t z_kt``: one mode contains the whole future;
- timewise (``T``): ``max_t min_k z_kt``: at every step, some mode contains it.

``S_T <= S_P`` for every scenario, so timewise sets are never larger. The
planner checks all boxes at every time, so the timewise event is what it needs.

All functions take NumPy arrays or torch tensors and compute in float64.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.uncertainty.frenet_np import Reference, project
from src.uncertainty.sugeno_cp import (
    SCALE_FLOOR_M,
    SugenoConformalCalibrator,
    SugenoWeighting,
    _array,
    conformal_quantile,
    context_features,
)

WINDOW_STEPS = 5
DT = 0.1
OPERATORS = ("persistent", "timewise")


class UnitWeighting:
    """``w = 1`` for every scenario (the "no Sugeno" arms)."""

    def __call__(self, features) -> np.ndarray:
        return np.ones(len(_array(features)))


def resolve_weighting(weighting):
    """``None`` → hand-set Sugeno defaults, ``"none"`` → :class:`UnitWeighting`."""
    if weighting is None:
        return SugenoWeighting()
    if isinstance(weighting, str):
        if weighting == "none":
            return UnitWeighting()
        raise ValueError(f"unknown weighting {weighting!r}")
    return weighting


def scenario_weights(weighting, agent_hist, agent_hist_mask) -> np.ndarray:
    """[B] weights ``w`` from the interaction cues of :func:`context_features`."""
    return resolve_weighting(weighting)(context_features(agent_hist, agent_hist_mask))


def reduce_scores(z, mask, operator: str) -> np.ndarray:
    """Reduce per-mode, per-step ratios ``z`` [B, K, T] to [B] scores.

    Steps where ``mask`` [B, T] is False are ignored; scenarios without any valid
    step get NaN.
    """
    if operator not in OPERATORS:
        raise ValueError(f"operator must be one of {OPERATORS}")
    z = np.asarray(z, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if operator == "persistent":
        per_mode = np.where(mask[:, None], z, -np.inf).max(axis=-1)
        score = per_mode.min(axis=-1)
    else:
        per_step = z.min(axis=1)
        score = np.where(mask, per_step, -np.inf).max(axis=-1)
    return np.where(mask.any(axis=-1), score, np.nan)


def _targets(focal_fut, focal_fut_mask):
    mask = _array(focal_fut_mask, bool)
    return np.where(mask[..., None], _array(focal_fut), 0.0), mask


# -- ISO ---------------------------------------------------------------------------


def iso_radius_scale(scale, weights) -> np.ndarray:
    """[B, K, T] uncalibrated disc radius ``w * max(hypot(b), 0.1)`` in meters."""
    scale = _array(scale)
    base = np.maximum(np.hypot(scale[..., 0], scale[..., 1]), SCALE_FLOOR_M)
    return np.asarray(weights, dtype=np.float64)[:, None, None] * base


class IsoTimewiseCalibrator(SugenoConformalCalibrator):
    """Discs of :class:`SugenoConformalCalibrator` with the timewise operator."""

    operator = "timewise"

    def scores(self, pred, agent_hist, agent_hist_mask, focal_fut, focal_fut_mask) -> np.ndarray:
        loc = _array(pred["loc"])
        if not np.isfinite(loc).all():
            raise ValueError("predicted loc is not finite")
        target, mask = _targets(focal_fut, focal_fut_mask)
        distance = np.linalg.norm(loc - target[:, None], axis=-1)
        ratio = distance / self.tube_scale(pred, agent_hist, agent_hist_mask)
        return reduce_scores(ratio, mask, "timewise")


# -- SR ----------------------------------------------------------------------------


def scale_axes(pred) -> np.ndarray:
    """[B, K, T, 2] first scale axis: ``pred["scale_axes"]``, else the focal +x axis."""
    if "scale_axes" in pred:
        axes = _array(pred["scale_axes"])
        norm = np.linalg.norm(axes, axis=-1, keepdims=True)
        if not (np.isfinite(axes).all() and (norm > 1e-6).all()):
            raise ValueError("scale_axes must be finite and non-zero")
        return axes / norm
    shape = _array(pred["loc"]).shape
    axes = np.zeros(shape)
    axes[..., 0] = 1.0
    return axes


def left_normal(axes) -> np.ndarray:
    return np.stack([-axes[..., 1], axes[..., 0]], axis=-1)


def rect_scale(scale, weights) -> np.ndarray:
    """[B, K, T, 2] uncalibrated half extents ``w * max(b, 0.1)`` along ``(e1, e2)``."""
    floored = np.maximum(_array(scale), SCALE_FLOOR_M)
    return np.asarray(weights, dtype=np.float64)[:, None, None, None] * floored


class ScaleRectCalibrator(SugenoConformalCalibrator):
    """Rectangles along the scale axes, with either operator."""

    def __init__(self, alpha: float = 0.1, weighting=None, operator: str = "persistent") -> None:
        super().__init__(alpha, resolve_weighting(weighting))
        if operator not in OPERATORS:
            raise ValueError(f"operator must be one of {OPERATORS}")
        self.operator = operator

    def rect_scale(self, pred, agent_hist, agent_hist_mask) -> np.ndarray:
        if not np.isfinite(_array(pred["scale"])).all():
            raise ValueError("predicted scale is not finite")
        weights = scenario_weights(self.weighting, agent_hist, agent_hist_mask)
        return rect_scale(pred["scale"], weights)

    def scores(self, pred, agent_hist, agent_hist_mask, focal_fut, focal_fut_mask) -> np.ndarray:
        loc = _array(pred["loc"])
        if not np.isfinite(loc).all():
            raise ValueError("predicted loc is not finite")
        target, mask = _targets(focal_fut, focal_fut_mask)
        error = target[:, None] - loc
        e1 = scale_axes(pred)
        half = self.rect_scale(pred, agent_hist, agent_hist_mask)
        along = np.abs((error * e1).sum(-1)) / half[..., 0]
        across = np.abs((error * left_normal(e1)).sum(-1)) / half[..., 1]
        return reduce_scores(np.maximum(along, across), mask, self.operator)

    def half_extents(self, pred, agent_hist, agent_hist_mask) -> np.ndarray:
        """[B, K, T, 2] calibrated half extents (meters) along ``(e1, e2)``."""
        if self.quantile is None:
            raise RuntimeError("call calibrate() before half_extents()")
        return self.quantile * self.rect_scale(pred, agent_hist, agent_hist_mask)

    def radii(self, pred, agent_hist, agent_hist_mask) -> np.ndarray:
        """[B, K, T] circumscribed radius of each rectangle."""
        half = self.half_extents(pred, agent_hist, agent_hist_mask)
        return np.hypot(half[..., 0], half[..., 1])


# -- PN ----------------------------------------------------------------------------


def window_bounds(num_steps: int = 60, window: int = WINDOW_STEPS) -> list[tuple[int, int]]:
    """Inclusive extended-index ranges ``[5m, min(5m + 5, 60)]``, as in the wrapper."""
    return [(begin, min(begin + window, num_steps)) for begin in range(0, num_steps, window)]


def extend_to_now(loc, *per_step) -> tuple[np.ndarray, ...]:
    """Prepend index 0 (t = 0): ``loc`` by constant velocity, other arrays by copying step 1."""
    loc = np.asarray(loc, dtype=np.float64)
    first = 2 * loc[..., :1, :] - loc[..., 1:2, :] if loc.shape[-2] > 1 else loc[..., :1, :]
    out = [np.concatenate([first, loc], axis=-2)]
    for array in per_step:
        array = np.asarray(array, dtype=np.float64)
        axis = loc.ndim - 2  # the step axis
        out.append(np.concatenate([np.take(array, [0], axis=axis), array], axis=axis))
    return tuple(out)


@dataclass(frozen=True)
class PlannerGeometry:
    """Per (mode, window) quantities of one scenario, all [K, M], in meters."""

    s_center: np.ndarray
    d_center: np.ndarray
    s_spread: np.ndarray  # half range of the mode centers' s inside the window
    d_spread: np.ndarray
    s_sigma: np.ndarray  # window max of the projected scale, floored at 0.1
    d_sigma: np.ndarray
    windows: tuple[tuple[int, int], ...]

    def half_extents(self, weight: float, quantile: float) -> np.ndarray:
        """[K, M, 2] calibrated core half extents ``D + q w σ̄`` along (s, d)."""
        return np.stack(
            [
                self.s_spread + quantile * weight * self.s_sigma,
                self.d_spread + quantile * weight * self.d_sigma,
            ],
            axis=-1,
        )

    def boxes(self, weight: float, quantile: float, dt: float = DT) -> np.ndarray:
        """[K, M, 6] of (s̄, d̄, half_s, half_d, t_start, t_end) core boxes."""
        half = self.half_extents(weight, quantile)
        starts = np.array([begin * dt for begin, _ in self.windows])
        ends = np.array([end * dt for _, end in self.windows])
        shape = self.s_center.shape
        return np.stack(
            [
                self.s_center,
                self.d_center,
                half[..., 0],
                half[..., 1],
                np.broadcast_to(starts, shape),
                np.broadcast_to(ends, shape),
            ],
            axis=-1,
        )


def planner_geometry(
    loc, scale, axes, reference: Reference | np.ndarray, window: int = WINDOW_STEPS
) -> PlannerGeometry:
    """Project one scenario's modes ([K, T, 2] each) into the ego reference frame."""
    ref = reference if isinstance(reference, Reference) else Reference.from_points(reference)
    loc, scale, axes = extend_to_now(loc, scale, axes)  # [K, T + 1, ...]
    projection = project(loc, ref)
    tangent, normal = projection.tangent, projection.normal
    e1 = axes / np.linalg.norm(axes, axis=-1, keepdims=True)
    e2 = left_normal(e1)
    b1, b2 = scale[..., 0], scale[..., 1]
    sigma_s = np.abs((tangent * e1).sum(-1)) * b1 + np.abs((tangent * e2).sum(-1)) * b2
    sigma_d = np.abs((normal * e1).sum(-1)) * b1 + np.abs((normal * e2).sum(-1)) * b2

    windows = tuple(window_bounds(loc.shape[-2] - 1, window))
    columns = {name: [] for name in ("sc", "dc", "sr", "dr", "ss", "ds")}
    for begin, end in windows:
        s = projection.s[:, begin : end + 1]
        d = projection.d[:, begin : end + 1]
        columns["sc"].append(0.5 * (s.max(1) + s.min(1)))
        columns["sr"].append(0.5 * (s.max(1) - s.min(1)))
        columns["dc"].append(0.5 * (d.max(1) + d.min(1)))
        columns["dr"].append(0.5 * (d.max(1) - d.min(1)))
        columns["ss"].append(np.maximum(sigma_s[:, begin : end + 1].max(1), SCALE_FLOOR_M))
        columns["ds"].append(np.maximum(sigma_d[:, begin : end + 1].max(1), SCALE_FLOOR_M))
    stacked = {name: np.stack(values, axis=1) for name, values in columns.items()}
    return PlannerGeometry(
        s_center=stacked["sc"],
        d_center=stacked["dc"],
        s_spread=stacked["sr"],
        d_spread=stacked["dr"],
        s_sigma=stacked["ss"],
        d_sigma=stacked["ds"],
        windows=windows,
    )


def window_membership(windows, num_steps: int = 60) -> np.ndarray:
    """[M, num_steps] bool: future step ``i`` (extended index ``i + 1``) lies in window m."""
    member = np.zeros((len(windows), num_steps), dtype=bool)
    for m, (begin, end) in enumerate(windows):
        member[m, max(begin, 1) - 1 : end] = True
    return member


def planner_ratios(geometry: PlannerGeometry, weight: float, target, reference) -> np.ndarray:
    """[K, M, T] ratios ``z_kmj``; ``inf`` where step ``j`` is not in window ``m``."""
    truth = project(np.asarray(target, dtype=np.float64), reference)
    gap_s = (
        np.abs(truth.s[None, None] - geometry.s_center[..., None]) - geometry.s_spread[..., None]
    )
    gap_d = (
        np.abs(truth.d[None, None] - geometry.d_center[..., None]) - geometry.d_spread[..., None]
    )
    z = np.maximum(
        np.maximum(gap_s, 0.0) / (weight * geometry.s_sigma[..., None]),
        np.maximum(gap_d, 0.0) / (weight * geometry.d_sigma[..., None]),
    )
    member = window_membership(geometry.windows, truth.s.shape[-1])
    return np.where(member[None], z, np.inf)


def planner_score(geometry, weight, target, mask, reference, operator: str) -> float:
    """Planner-native score of one scenario (NaN without valid steps)."""
    z = planner_ratios(geometry, weight, target, reference).min(axis=1)  # [K, T]
    return float(reduce_scores(z[None], np.asarray(mask, dtype=bool)[None], operator)[0])


class PlannerFrameCalibrator:
    """Split conformal calibration of planner-native boxes (design.md §3).

    ``references`` holds one ``[N, 2]`` polyline per scenario (focal frame), or
    ``None`` for scenarios outside the eligible population; those score NaN and
    get NaN boxes.
    """

    def __init__(
        self, alpha: float = 0.1, weighting=None, operator: str = "timewise", window=WINDOW_STEPS
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if operator not in OPERATORS:
            raise ValueError(f"operator must be one of {OPERATORS}")
        self.alpha = alpha
        self.weighting = resolve_weighting(weighting)
        self.operator = operator
        self.window = window
        self.quantile: float | None = None

    def geometries(self, pred, references) -> list[PlannerGeometry | None]:
        loc, scale = _array(pred["loc"]), _array(pred["scale"])
        if not (np.isfinite(loc).all() and np.isfinite(scale).all()):
            raise ValueError("predicted loc and scale must be finite")
        axes = scale_axes(pred)
        if len(references) != len(loc):
            raise ValueError("need one reference (or None) per scenario")
        return [
            None if ref is None else planner_geometry(loc[i], scale[i], axes[i], ref, self.window)
            for i, ref in enumerate(references)
        ]

    def scores(
        self, pred, agent_hist, agent_hist_mask, focal_fut, focal_fut_mask, references
    ) -> np.ndarray:
        weights = scenario_weights(self.weighting, agent_hist, agent_hist_mask)
        target, mask = _targets(focal_fut, focal_fut_mask)
        out = np.full(len(weights), np.nan)
        for i, geometry in enumerate(self.geometries(pred, references)):
            if geometry is not None and mask[i].any():
                out[i] = planner_score(
                    geometry, weights[i], target[i], mask[i], references[i], self.operator
                )
        return out

    def calibrate(self, scores) -> float:
        self.quantile = conformal_quantile(scores, self.alpha)
        return self.quantile

    def boxes(self, pred, agent_hist, agent_hist_mask, references, dt: float = DT) -> np.ndarray:
        """[B, K, M, 6] of (s̄, d̄, half_s_core, half_d_core, t_start, t_end); NaN without reference."""
        if self.quantile is None:
            raise RuntimeError("call calibrate() before boxes()")
        weights = scenario_weights(self.weighting, agent_hist, agent_hist_mask)
        geometries = self.geometries(pred, references)
        num_windows = len(window_bounds(_array(pred["loc"]).shape[-2], self.window))
        out = np.full((len(weights), _array(pred["loc"]).shape[1], num_windows, 6), np.nan)
        for i, geometry in enumerate(geometries):
            if geometry is not None:
                out[i] = geometry.boxes(weights[i], self.quantile, dt)
        return out
