import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.uncertainty.cp_variants import (
    IsoTimewiseCalibrator,
    PlannerFrameCalibrator,
    ScaleRectCalibrator,
    UnitWeighting,
    extend_to_now,
    planner_geometry,
    reduce_scores,
    window_bounds,
    window_membership,
)
from src.uncertainty.frenet_np import project, straight_reference
from src.uncertainty.sugeno_cp import SugenoConformalCalibrator

K, T, A = 6, 60, 4


def _history(batch, rng):
    """Agents roughly parallel to the focal agent, so context features are well defined."""
    hist = np.zeros((batch, A, 50, 6))
    steps = (np.arange(50) - 49) * 0.1
    for a in range(A):
        hist[:, a, :, 0] = 10.0 * steps + (0 if a == 0 else rng.uniform(-30, 30))
        hist[:, a, :, 1] = 0 if a == 0 else rng.uniform(-10, 10)
        hist[:, a, :, 2] = 10.0
        hist[:, a, :, 4] = 1.0
    return hist, np.ones((batch, A, 50), dtype=bool)


def _case(batch=50, seed=0, axes=True):
    rng = np.random.default_rng(seed)
    t = (np.arange(T) + 1) * 0.1
    speed = rng.uniform(2, 15, size=(batch, K, 1))
    lateral = rng.normal(size=(batch, K, 1)) * 0.3
    loc = np.stack([speed * t, lateral * t * t], axis=-1)
    scale = 0.2 + rng.uniform(0.05, 0.4, size=(batch, K, T, 2)) * t[None, None, :, None]
    truth = (
        loc[np.arange(batch), rng.integers(0, K, batch)]
        + rng.laplace(size=(batch, T, 2)) * scale[:, 0]
    )
    mask = np.ones((batch, T), dtype=bool)
    mask[0, 40:] = False
    mask[1] = False
    pred = {"loc": loc, "scale": scale, "pi_logits": np.zeros((batch, K))}
    if axes:
        heading = rng.uniform(-0.3, 0.3, size=(batch, K, T))
        pred["scale_axes"] = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    hist, hist_mask = _history(batch, rng)
    return pred, hist, hist_mask, truth, mask


def _references(batch, seed=0):
    rng = np.random.default_rng(seed + 100)
    refs = []
    for i in range(batch):
        if i % 3 == 2:
            angle = np.linspace(-0.2, 1.2, 60)
            radius = rng.uniform(60, 150)
            arc = np.stack([radius * np.sin(angle), radius * (1 - np.cos(angle))], axis=1)
            refs.append(arc + [0.0, rng.uniform(-8, 8)])
        else:
            ego = [rng.uniform(-20, 0), rng.uniform(-6, 6), rng.uniform(-0.3, 0.3), 10.0]
            refs.append(straight_reference(ego))
    refs[5] = None  # outside the eligible population
    return refs


def test_reduce_scores_operators():
    z = np.array([[[1.0, 5.0, 1.0], [4.0, 0.5, 4.0]]])  # [1, K=2, T=3]
    mask = np.ones((1, 3), dtype=bool)
    assert reduce_scores(z, mask, "persistent")[0] == 4.0  # min over modes of max over t
    assert reduce_scores(z, mask, "timewise")[0] == 1.0  # max over t of min over modes
    mask[0, 0] = False
    assert reduce_scores(z, mask, "persistent")[0] == 4.0
    assert np.isnan(reduce_scores(z, np.zeros((1, 3), bool), "timewise")[0])
    with pytest.raises(ValueError):
        reduce_scores(z, mask, "other")


def test_timewise_never_exceeds_persistent_for_every_geometry():
    pred, hist, hist_mask, truth, mask = _case()
    refs = _references(len(mask))
    pairs = [
        (SugenoConformalCalibrator(), IsoTimewiseCalibrator()),
        (ScaleRectCalibrator(operator="persistent"), ScaleRectCalibrator(operator="timewise")),
    ]
    for persistent, timewise in pairs:
        p = persistent.scores(pred, hist, hist_mask, truth, mask)
        t = timewise.scores(pred, hist, hist_mask, truth, mask)
        assert np.isnan(p[1]) and np.isnan(t[1])
        assert (t[~np.isnan(t)] <= p[~np.isnan(p)] + 1e-12).all()
    p = PlannerFrameCalibrator(operator="persistent").scores(
        pred, hist, hist_mask, truth, mask, refs
    )
    t = PlannerFrameCalibrator(operator="timewise").scores(pred, hist, hist_mask, truth, mask, refs)
    assert np.isnan(p[5]) and np.isnan(t[5]) and np.isnan(t[1])
    keep = ~np.isnan(t)
    assert (t[keep] <= p[keep] + 1e-12).all() and keep.sum() == len(t) - 2


def test_rectangle_lies_inside_the_disc_of_the_same_scale():
    pred, hist, hist_mask, truth, mask = _case(axes=False)
    disc = SugenoConformalCalibrator().scores(pred, hist, hist_mask, truth, mask)
    rect = ScaleRectCalibrator(operator="persistent").scores(pred, hist, hist_mask, truth, mask)
    # The disc of radius q*hypot(b) circumscribes the rectangle with half extents q*b,
    # so a truth inside the rectangle is inside the disc: rectangle scores are larger.
    keep = ~np.isnan(disc)
    assert (rect[keep] >= disc[keep] - 1e-12).all()


def test_scale_rect_containment():
    pred, hist, hist_mask, truth, mask = _case()
    for operator in ("persistent", "timewise"):
        calibrator = ScaleRectCalibrator(alpha=0.2, operator=operator)
        scores = calibrator.scores(pred, hist, hist_mask, truth, mask)
        q = calibrator.calibrate(scores)
        half = calibrator.half_extents(pred, hist, hist_mask)
        e1 = pred["scale_axes"] / np.linalg.norm(pred["scale_axes"], axis=-1, keepdims=True)
        e2 = np.stack([-e1[..., 1], e1[..., 0]], -1)
        error = truth[:, None] - pred["loc"]
        inside = (np.abs((error * e1).sum(-1)) <= half[..., 0] + 1e-9) & (
            np.abs((error * e2).sum(-1)) <= half[..., 1] + 1e-9
        )  # [B, K, T]
        if operator == "persistent":
            covered = (inside | ~mask[:, None]).all(-1).any(-1)
        else:
            covered = (inside.any(1) | ~mask).all(-1)
        valid = mask.any(1)
        np.testing.assert_array_equal(covered[valid], scores[valid] <= q)
        np.testing.assert_allclose(
            calibrator.radii(pred, hist, hist_mask), np.hypot(half[..., 0], half[..., 1])
        )


def test_window_layout_matches_wrapper():
    windows = window_bounds(60, 5)
    assert windows[0] == (0, 5) and windows[-1] == (55, 60) and len(windows) == 12
    member = window_membership(windows, 60)
    assert member[0, :5].all() and not member[0, 5:].any()  # steps 0.1..0.5 s
    assert member[1, 4:10].all() and member[1].sum() == 6  # shared boundary at 0.5 s
    assert member.any(axis=0).all()
    loc = np.arange(12, dtype=float).reshape(1, 6, 2)
    extended, copied = extend_to_now(loc, np.ones((1, 6, 2)) * [[[1], [2], [3], [4], [5], [6]]])
    np.testing.assert_allclose(extended[0, 0], 2 * loc[0, 0] - loc[0, 1])
    np.testing.assert_allclose(copied[0, :2, 0], [1, 1])


@pytest.mark.parametrize("operator", ["timewise", "persistent"])
def test_lemma_score_le_q_iff_truth_in_active_core_box(operator):
    """design.md §3.5 on 10,000 random scenarios, straight and curved references."""
    rng = np.random.default_rng(1)
    checked = 0
    for chunk in range(20):
        pred, hist, hist_mask, truth, mask = _case(batch=500, seed=chunk)
        refs = _references(500, seed=chunk)
        calibrator = PlannerFrameCalibrator(alpha=0.1, operator=operator)
        scores = calibrator.scores(pred, hist, hist_mask, truth, mask, refs)
        q = float(rng.choice(scores[~np.isnan(scores)]))  # q at a score: the hardest case
        calibrator.quantile = q
        boxes = calibrator.boxes(pred, hist, hist_mask, refs)  # [B, K, M, 6]
        for i, ref in enumerate(refs):
            if ref is None or not mask[i].any():
                continue
            truth_sd = project(truth[i], ref)
            times = (np.arange(T) + 1) * 0.1
            s, d = truth_sd.s[None, None], truth_sd.d[None, None]
            box = boxes[i][..., None, :]  # [K, M, 1, 6]
            inside = (
                (np.abs(s - box[..., 0]) <= box[..., 2] + 1e-9)
                & (np.abs(d - box[..., 1]) <= box[..., 3] + 1e-9)
                & (times >= box[..., 4] - 1e-9)
                & (times <= box[..., 5] + 1e-9)
            )  # [K, M, T]
            in_any_window = inside.any(axis=1)  # [K, T]
            if operator == "timewise":
                covered = (in_any_window.any(0) | ~mask[i]).all()
            else:
                covered = (in_any_window | ~mask[i]).all(-1).any()
            assert covered == (scores[i] <= q + 1e-12), (chunk, i)
            checked += 1
    assert checked >= 9000


def test_planner_boxes_shrink_with_weight_and_unit_weighting():
    pred, hist, hist_mask, _, mask = _case()
    refs = _references(len(mask))
    calibrator = PlannerFrameCalibrator(weighting="none")
    assert isinstance(calibrator.weighting, UnitWeighting)
    calibrator.quantile = 1.0
    boxes = calibrator.boxes(pred, hist, hist_mask, refs)
    assert np.isnan(boxes[5]).all() and np.isfinite(boxes[0]).all()
    geometry = planner_geometry(pred["loc"][0], pred["scale"][0], pred["scale_axes"][0], refs[0])
    np.testing.assert_allclose(boxes[0], geometry.boxes(1.0, 1.0))
    assert (geometry.half_extents(1.0, 2.0) >= geometry.half_extents(1.0, 1.0)).all()
    assert (geometry.s_sigma >= 0.1).all() and (geometry.d_sigma >= 0.1).all()
    with pytest.raises(RuntimeError):
        PlannerFrameCalibrator().boxes(pred, hist, hist_mask, refs)


def test_planner_projection_of_isotropic_scale_on_straight_reference():
    # Reference along +x through the origin: σs = b1, σd = b2 for axis-aligned scales.
    loc = np.zeros((1, T, 2))
    loc[0, :, 0] = (np.arange(T) + 1) * 1.0
    scale = np.ones((1, T, 2)) * [0.5, 0.25]
    axes = np.zeros((1, T, 2))
    axes[..., 0] = 1.0
    geometry = planner_geometry(loc, scale, axes, straight_reference([0, 0, 0, 0]))
    np.testing.assert_allclose(geometry.s_sigma, 0.5)
    np.testing.assert_allclose(geometry.d_sigma, 0.25)
    np.testing.assert_allclose(geometry.s_spread, 2.5)  # 5 m per window
    np.testing.assert_allclose(geometry.d_spread, 0.0, atol=1e-12)
    # Rotating the scale axes by 90 degrees swaps the planner-frame scales.
    rotated = planner_geometry(loc, scale, axes[..., ::-1], straight_reference([0, 0, 0, 0]))
    np.testing.assert_allclose(rotated.s_sigma, 0.25)
    np.testing.assert_allclose(rotated.d_sigma, 0.5)


def test_synthetic_coverage_is_near_nominal():
    pred, hist, hist_mask, truth, mask = _case(batch=4000, seed=7)
    refs = [straight_reference([-10.0, 0.0, 0.0, 10.0])] * 4000
    calibrator = PlannerFrameCalibrator(alpha=0.1)
    scores = calibrator.scores(pred, hist, hist_mask, truth, mask, refs)
    calibrator.calibrate(scores[:2000])
    test = scores[2000:]
    coverage = (test <= calibrator.quantile).mean()
    assert 0.87 <= coverage <= 0.93
