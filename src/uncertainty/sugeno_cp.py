"""Sugeno-weighted split conformal prediction for HiVT-Lite trajectories.

For each scenario a zero-order Type-1 Sugeno system turns three interaction cues
into a weight ``w``. The tube scale of mode k at step t is ``w * |b_kt|``, where
``b`` is the model's Laplace scale. The nonconformity score is::

    min over modes k of  max over valid steps t of  |y_t - loc_kt| / (w * |b_kt|)

so ``score <= q`` means one mode's tube of radius ``q * w * |b_kt|`` contains the
whole observed future. With ``q`` taken from a calibration set, the union of the
K tubes covers a new scenario with probability at least ``1 - alpha``.

That guarantee is marginal (an average over scenarios, not per scenario) and
needs calibration and deployment scenarios to be exchangeable. Do not calibrate
on scenarios used to train the model or to select its checkpoint.

Usage::

    model.eval()  # and run the forward passes under torch.no_grad()
    calibrator = SugenoConformalCalibrator(alpha=0.1)
    scores = [
        calibrator.scores(model(b["agent_hist"], b["agent_hist_mask"]), **b)
        for b in calibration_loader
    ]
    calibrator.calibrate(np.concatenate(scores))
    radii = calibrator.radii(pred, agent_hist, agent_hist_mask)  # [B, K, T] meters

All functions accept NumPy arrays or torch tensors and return NumPy arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ANCHOR_STEP = 49
CURVATURE_WINDOW = 10  # steps (1 s) of focal history
MIN_CHORD_M = 2.0  # below this, heading changes are noise
NEIGHBOR_RANGE_M = 50.0
SCALE_FLOOR_M = 0.1  # keeps an overconfident model from producing near-zero tubes


def _array(value, dtype=np.float64) -> np.ndarray:
    if hasattr(value, "detach"):  # torch tensor; float() because NumPy has no bf16
        value = value.detach().cpu()
        value = value.float().numpy() if value.is_floating_point() else value.numpy()
    return np.asarray(value, dtype=dtype)


def context_features(agent_hist, agent_hist_mask) -> np.ndarray:
    """Interaction cues at ``t = 49`` for the focal agent (slot 0).

    Args:
        agent_hist: [B, A, 50, 6] of (x, y, vx, vy, cos(heading), sin(heading)).
        agent_hist_mask: bool [B, A, 50].

    Returns:
        [B, 3] of (minimum time to collision in s, maximum closing speed in m/s,
        focal path curvature in 1/m). TTC is ``inf`` when nobody is closing in.
    """
    hist = _array(agent_hist)
    mask = _array(agent_hist_mask, bool)
    now = hist[:, :, ANCHOR_STEP]

    offset = now[:, 1:, :2] - now[:, :1, :2]
    velocity = now[:, 1:, 2:4] - now[:, :1, 2:4]
    distance = np.linalg.norm(offset, axis=-1)
    closing = -(offset * velocity).sum(axis=-1) / np.maximum(distance, 1e-6)
    active = (
        mask[:, 1:, ANCHOR_STEP]
        & mask[:, :1, ANCHOR_STEP]
        & (distance <= NEIGHBOR_RANGE_M)
        & (closing > 1e-3)
    )
    closing = np.where(active, closing, 0.0)
    ttc = np.where(active, distance / np.maximum(closing, 1e-3), np.inf)

    before = ANCHOR_STEP - CURVATURE_WINDOW
    old, new = hist[:, 0, before], now[:, 0]
    chord = np.linalg.norm(new[:, :2] - old[:, :2], axis=-1)
    turn = np.arctan2(
        old[:, 4] * new[:, 5] - old[:, 5] * new[:, 4],
        old[:, 4] * new[:, 4] + old[:, 5] * new[:, 5],
    )
    usable = mask[:, 0, before] & mask[:, 0, ANCHOR_STEP] & (chord >= MIN_CHORD_M)
    curvature = np.where(usable, np.abs(turn) / np.maximum(chord, MIN_CHORD_M), 0.0)

    return np.stack(
        [ttc.min(axis=1, initial=np.inf), closing.max(axis=1, initial=0.0), curvature],
        axis=1,
    )


@dataclass(frozen=True)
class SugenoWeighting:
    """Zero-order Sugeno system with complementary ramp memberships.

    Each input has a "low risk" and a "high risk" set, giving 8 rules combined
    with the product t-norm, so the firing strengths sum to 1. The consequents
    are hand-set, not learned. Defaults never decrease as any cue gets riskier.
    Changing them requires recalibration.
    """

    ttc_range: tuple[float, float] = (1.5, 6.0)  # s; fully urgent at the low end
    closing_range: tuple[float, float] = (0.0, 10.0)  # m/s
    curvature_range: tuple[float, float] = (0.0, 0.1)  # 1/m
    # Indexed by the bits (urgent, closing fast, curved).
    consequents: tuple[float, ...] = (1.0, 1.3, 1.2, 1.5, 1.4, 1.7, 1.7, 2.0)

    def __post_init__(self) -> None:
        if len(self.consequents) != 8 or min(self.consequents) <= 0:
            raise ValueError("consequents must be 8 positive values")
        for low, high in (self.ttc_range, self.closing_range, self.curvature_range):
            if not low < high:
                raise ValueError("each membership range must be increasing")

    def __call__(self, features) -> np.ndarray:
        """Map [B, 3] features from :func:`context_features` to [B] weights."""
        ttc, closing, curvature = _array(features).T

        def ramp(value, bounds):
            return np.clip((value - bounds[0]) / (bounds[1] - bounds[0]), 0.0, 1.0)

        memberships = (
            1.0 - ramp(ttc, self.ttc_range),
            ramp(closing, self.closing_range),
            ramp(curvature, self.curvature_range),
        )
        weight = np.zeros_like(ttc)
        for rule, consequent in enumerate(self.consequents):
            strength = np.ones_like(ttc)
            for bit, high in zip((4, 2, 1), memberships):
                strength *= high if rule & bit else 1.0 - high
            weight += strength * consequent
        return weight


def conformal_quantile(scores, alpha: float) -> float:
    """The ``ceil((n + 1)(1 - alpha))``-th smallest score; NaN scores are ignored."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    values = _array(scores).ravel()
    values = np.sort(values[~np.isnan(values)])
    rank = math.ceil((values.size + 1) * (1.0 - alpha) - 1e-9)
    if rank > values.size:
        raise ValueError(f"{values.size} calibration scores are too few for alpha={alpha}")
    return float(values[rank - 1])


class SugenoConformalCalibrator:
    """Split conformal calibration of the Sugeno-weighted tubes."""

    def __init__(self, alpha: float = 0.1, weighting: SugenoWeighting | None = None) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.weighting = weighting or SugenoWeighting()
        self.quantile: float | None = None

    def tube_scale(self, pred, agent_hist, agent_hist_mask) -> np.ndarray:
        """[B, K, T] uncalibrated tube scale in meters."""
        laplace = _array(pred["scale"])
        if not np.isfinite(laplace).all():
            raise ValueError("predicted scale is not finite")
        weight = self.weighting(context_features(agent_hist, agent_hist_mask))
        base = np.maximum(np.hypot(laplace[..., 0], laplace[..., 1]), SCALE_FLOOR_M)
        return weight[:, None, None] * base

    def scores(self, pred, agent_hist, agent_hist_mask, focal_fut, focal_fut_mask) -> np.ndarray:
        """[B] nonconformity scores, NaN for scenarios without any valid step."""
        loc = _array(pred["loc"])
        if not np.isfinite(loc).all():
            raise ValueError("predicted loc is not finite")
        mask = _array(focal_fut_mask, bool)
        target = np.where(mask[..., None], _array(focal_fut), 0.0)

        distance = np.linalg.norm(loc - target[:, None], axis=-1)
        ratio = distance / self.tube_scale(pred, agent_hist, agent_hist_mask)
        ratio = np.where(mask[:, None], ratio, 0.0)
        return np.where(mask.any(axis=1), ratio.max(axis=-1).min(axis=-1), np.nan)

    def calibrate(self, scores) -> float:
        self.quantile = conformal_quantile(scores, self.alpha)
        return self.quantile

    def radii(self, pred, agent_hist, agent_hist_mask) -> np.ndarray:
        """[B, K, T] calibrated tube radius in meters around each mode's ``loc``.

        This covers prediction error only. Vehicle footprints are added when the
        obstacle boxes are built.
        """
        if self.quantile is None:
            raise RuntimeError("call calibrate() before radii()")
        return self.quantile * self.tube_scale(pred, agent_hist, agent_hist_mask)
