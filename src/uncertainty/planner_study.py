"""Matched-coverage planner study: arms, scores, planning and statistics (task M1.5).

``scripts/planner_cp_study.py`` is the command-line front end. This module holds
everything that must be importable by worker processes (Windows spawn) and by
tests.

An arm is ``"<GEOMETRY>-<OPERATOR>-<WEIGHTING>"`` with GEOMETRY in ISO, SR, PN
(design.md §4.1), OPERATOR in P (persistent) or T (timewise) and WEIGHTING in
``sugeno`` or ``none``; ``no_cp`` adds no uncertainty at all.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from src.uncertainty.cp_variants import (
    OPERATORS,
    left_normal,
    planner_geometry,
    planner_ratios,
    reduce_scores,
    scale_axes,
)
from src.uncertainty.frenet_np import straight_reference
from src.uncertainty.sugeno_cp import SCALE_FLOOR_M, SugenoWeighting, context_features

GEOMETRIES = ("ISO", "SR", "PN")
OPERATOR_CODES = {"P": "persistent", "T": "timewise"}
WEIGHTINGS = ("sugeno", "none")
ARMS = tuple(f"{g}-{o}-{w}" for g in GEOMETRIES for o in OPERATOR_CODES for w in WEIGHTINGS)
NO_CP = "no_cp"
PRIMARY_ARM, BASELINE_ARM, PRIMARY_ALPHA = "PN-T-sugeno", "ISO-P-sugeno", 0.1
HALF_LENGTH_M, HALF_WIDTH_M = 4.7, 2.0  # as in scripts/eval_sugeno_cp.py
WINDOW_STARTS_S = {"w6": 3.0, "w11": 5.5}
PLAN_FIELDS = ("feasible", "slack", "ms", "overlap", "area", "half_d_w6", "half_d_w11", "boxes")


def parse_arm(arm: str) -> tuple[str, str, str]:
    geometry, operator, weighting = arm.split("-")
    if geometry not in GEOMETRIES or operator not in OPERATOR_CODES or weighting not in WEIGHTINGS:
        raise ValueError(f"unknown arm {arm!r}")
    return geometry, OPERATOR_CODES[operator], weighting


# -- eligibility, references, weights -------------------------------------------------


def eligible(ego_valid, focal_fut_mask) -> np.ndarray:
    """Population E: an AV that is not the focal agent, and at least one future step."""
    return np.asarray(ego_valid, dtype=bool) & np.asarray(focal_fut_mask, dtype=bool).any(-1)


def references_for(ego_state, keep) -> list[np.ndarray | None]:
    return [straight_reference(ego) if k else None for ego, k in zip(ego_state, keep, strict=True)]


def sugeno_weights(agent_hist, agent_hist_mask) -> np.ndarray:
    return SugenoWeighting()(context_features(agent_hist, agent_hist_mask))


# -- scores -----------------------------------------------------------------------------


def unit_ratios(pred, focal_fut, focal_fut_mask, references) -> dict[str, np.ndarray]:
    """Per geometry, [B, K, T] ratios at ``w = 1``; a weight divides them exactly.

    PN entries are ``inf`` for scenarios without a reference.
    """
    loc = np.asarray(pred["loc"], dtype=np.float64)
    scale = np.asarray(pred["scale"], dtype=np.float64)
    mask = np.asarray(focal_fut_mask, dtype=bool)
    target = np.where(mask[..., None], np.asarray(focal_fut, dtype=np.float64), 0.0)
    error = target[:, None] - loc

    iso = np.linalg.norm(error, axis=-1) / np.maximum(
        np.hypot(scale[..., 0], scale[..., 1]), SCALE_FLOOR_M
    )
    e1 = scale_axes(pred)
    floored = np.maximum(scale, SCALE_FLOOR_M)
    sr = np.maximum(
        np.abs((error * e1).sum(-1)) / floored[..., 0],
        np.abs((error * left_normal(e1)).sum(-1)) / floored[..., 1],
    )
    pn = np.full(iso.shape, np.inf)
    for i, ref in enumerate(references):
        if ref is not None and mask[i].any():
            geometry = planner_geometry(loc[i], scale[i], e1[i], ref)
            pn[i] = planner_ratios(geometry, 1.0, target[i], ref).min(axis=1)
    return {"ISO": iso, "SR": sr, "PN": pn}


def arm_scores(ratios, weights_by_name, focal_fut_mask, keep) -> dict[str, np.ndarray]:
    """[B] scores of every arm; NaN outside ``keep``."""
    mask = np.asarray(focal_fut_mask, dtype=bool)
    out = {}
    for arm in ARMS:
        geometry, operator, weighting = parse_arm(arm)
        z = ratios[geometry] / weights_by_name[weighting][:, None, None]
        out[arm] = np.where(keep, reduce_scores(z, mask, operator), np.nan)
    return out


# -- planning -----------------------------------------------------------------------------


@dataclass
class ScenarioInput:
    loc: np.ndarray  # [K, T, 2]
    scale: np.ndarray  # [K, T, 2]
    axes: np.ndarray  # [K, T, 2]
    weight: float  # Sugeno weight
    ego: np.ndarray  # (x, y, yaw, v)
    future: np.ndarray  # [T, 2]
    mask: np.ndarray  # [T] bool


def overlaps_truth(
    wrapper, frenet, future, mask, half_length=HALF_LENGTH_M, half_width=HALF_WIDTH_M
):
    """Same test as ``scripts/eval_sugeno_cp.overlaps_truth``: planned (s, d) vs recorded footprint."""
    for step in np.flatnonzero(mask[: len(frenet) - 1]):
        agent = wrapper.to_frenet((future[step, 0], future[step, 1], 0.0, 0.0))
        s, d = frenet[step + 1]
        if abs(s - agent.s) < half_length and abs(d - agent.d) < half_width:
            return True
    return False


def arm_boxes(wrapper, item: ScenarioInput, arm: str, quantile: float) -> list:
    """The ``ObstacleBox`` list that one arm gives the planner."""
    if arm == NO_CP:
        radii = np.zeros(item.loc.shape[:2])
        return wrapper.obstacles_from_prediction(
            item.loc, radii, half_length=HALF_LENGTH_M, half_width=HALF_WIDTH_M
        )
    geometry, _, weighting = parse_arm(arm)
    weight = item.weight if weighting == "sugeno" else 1.0
    if geometry == "ISO":
        base = np.maximum(np.hypot(item.scale[..., 0], item.scale[..., 1]), SCALE_FLOOR_M)
        return wrapper.obstacles_from_prediction(
            item.loc, quantile * weight * base, half_length=HALF_LENGTH_M, half_width=HALF_WIDTH_M
        )
    if geometry == "SR":
        half = quantile * weight * np.maximum(item.scale, SCALE_FLOOR_M)
        return wrapper.obstacles_from_rectangles(
            item.loc, half, item.axes, half_length=HALF_LENGTH_M, half_width=HALF_WIDTH_M
        )
    planner_frame = planner_geometry(item.loc, item.scale, item.axes, wrapper.reference)
    return wrapper.obstacles_from_frenet_boxes(
        planner_frame.boxes(weight, quantile), half_length=HALF_LENGTH_M, half_width=HALF_WIDTH_M
    )


def box_statistics(boxes) -> tuple[float, float, float]:
    """Mean blocked (s, d) area per box and mean half_d of windows 6 and 11 (NaN if none)."""
    if not boxes:
        return math.nan, math.nan, math.nan
    area = np.mean([4 * (b.half_s + b.radius) * (b.half_d + b.radius) for b in boxes])
    out = []
    for start in WINDOW_STARTS_S.values():
        widths = [b.half_d + b.radius for b in boxes if abs(b.t_start - start) < 1e-6]
        out.append(float(np.mean(widths)) if widths else math.nan)
    return float(area), out[0], out[1]


def plan_scenario(module, item: ScenarioInput, plans: list[tuple[str, float]]) -> np.ndarray:
    """[len(plans), len(PLAN_FIELDS)] results for (arm, quantile) pairs on one scenario."""
    from src.planner.frenet_wrapper import FrenetPlannerWrapper

    wrapper = FrenetPlannerWrapper(straight_reference(item.ego), module=module)
    ego = tuple(float(v) for v in item.ego)
    rows = np.full((len(plans), len(PLAN_FIELDS)), np.nan)
    for p, (arm, quantile) in enumerate(plans):
        boxes = arm_boxes(wrapper, item, arm, quantile)
        start = time.perf_counter()
        out = wrapper.plan(ego, boxes)
        milliseconds = 1000.0 * (time.perf_counter() - start)
        overlap = overlaps_truth(wrapper, out.frenet, item.future, item.mask)
        rows[p] = (
            out.feasible,
            out.slack_violation,
            milliseconds,
            overlap,
            *box_statistics(boxes),
            len(boxes),
        )
    return rows


_WORKER_MODULE = None


def _worker_module():
    global _WORKER_MODULE
    if _WORKER_MODULE is None:
        from src.planner.frenet_wrapper import load_planner

        _WORKER_MODULE = load_planner()
    return _WORKER_MODULE


def plan_chunk(task: dict) -> dict:
    """Plan every scenario of a chunk (runs in a worker process)."""
    module = _worker_module()
    plans = task["plans"]
    results = np.empty((len(task["rows"]), len(plans), len(PLAN_FIELDS)))
    for i in range(len(task["rows"])):
        item = ScenarioInput(*(task[name][i] for name in ScenarioInput.__dataclass_fields__))
        results[i] = plan_scenario(module, item, plans)
    return {"chunk": task["chunk"], "rows": task["rows"], "results": results}


# -- statistics -----------------------------------------------------------------------------


def _log_binom_pmf(k, n, p):
    k = np.asarray(k, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return (
            math.lgamma(n + 1)
            - np.vectorize(math.lgamma)(k + 1)
            - np.vectorize(math.lgamma)(n - k + 1)
            + k * np.log(p)
            + (n - k) * np.log1p(-p)
        )


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    logs = _log_binom_pmf(np.arange(k + 1), n, p)
    top = logs.max()
    return float(min(1.0, math.exp(top) * np.exp(logs - top).sum()))


def clopper_pearson(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact two-sided binomial confidence interval (bisection on the binomial CDF)."""
    if n == 0:
        return math.nan, math.nan
    tail = (1.0 - confidence) / 2.0

    def solve(condition, lo=0.0, hi=1.0):
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if condition(mid) else (lo, mid)
        return 0.5 * (lo + hi)

    lower = 0.0 if successes == 0 else solve(lambda p: 1 - binom_cdf(successes - 1, n, p) < tail)
    upper = 1.0 if successes == n else solve(lambda p: binom_cdf(successes, n, p) > tail)
    return lower, upper


def mcnemar_exact(new, old) -> dict:
    """Exact McNemar test on paired booleans; ``b``: only ``new`` succeeds, ``c``: only ``old``."""
    new, old = np.asarray(new, dtype=bool), np.asarray(old, dtype=bool)
    b, c = int((new & ~old).sum()), int((~new & old).sum())
    n = b + c
    if n == 0:
        return {"b_new_only": b, "c_old_only": c, "p_value": 1.0, "log10_p_value": 0.0}
    # log10 as well: with large n the p-value underflows to 0.0 in double precision.
    logs = _log_binom_pmf(np.arange(min(b, c) + 1), n, 0.5)
    top = logs.max()
    log_p = min(0.0, math.log(2.0) + top + math.log(np.exp(logs - top).sum()))
    return {
        "b_new_only": b,
        "c_old_only": c,
        "p_value": math.exp(log_p),
        "log10_p_value": log_p / math.log(10.0),
    }


def paired_bootstrap_upper(new, old, resamples=10_000, level=0.95, seed=0) -> float:
    """One-sided ``level`` upper bound of mean(new - old) by the paired percentile bootstrap."""
    diff = np.asarray(new, dtype=np.float64) - np.asarray(old, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 500):
        idx = rng.integers(0, len(diff), size=(min(500, resamples - start), len(diff)))
        means[start : start + len(idx)] = diff[idx].mean(axis=1)
    return float(np.quantile(means, level))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p))
        adjusted[name] = running
    return adjusted


def paired_safety(feasible_a, overlap_a, feasible_b, overlap_b) -> dict:
    """True overlap of two arms on the scenarios where both plans are feasible.

    Comparing each arm's own feasible-only rate is confounded, because each arm
    drops a different set of scenarios. ``only_a`` / ``only_b`` count the
    discordant pairs of the exact McNemar test.
    """
    common = np.asarray(feasible_a, dtype=bool) & np.asarray(feasible_b, dtype=bool)
    a = np.asarray(overlap_a, dtype=bool)[common]
    b = np.asarray(overlap_b, dtype=bool)[common]
    test = mcnemar_exact(a, b)
    return {
        "n_common_feasible": int(common.sum()),
        "overlaps_a": int(a.sum()),
        "overlaps_b": int(b.sum()),
        "rate_a": float(a.mean()) if a.size else None,
        "rate_b": float(b.mean()) if b.size else None,
        "only_a": test["b_new_only"],
        "only_b": test["c_old_only"],
        "p_value": test["p_value"],
    }


def executed_safety(feasible, overlap) -> dict:
    """Overlap counts of one arm, with the share of scenarios that are feasible and overlap."""
    feasible, overlap = np.asarray(feasible, dtype=bool), np.asarray(overlap, dtype=bool)
    n_feasible, n_overlap = int(feasible.sum()), int((feasible & overlap).sum())
    return {
        "n": int(feasible.size),
        "n_feasible": n_feasible,
        "overlaps_among_feasible": n_overlap,
        "feasible_only_rate": n_overlap / n_feasible if n_feasible else None,
        # Assumes that an infeasible plan is replaced by a safe fallback, which is not shown.
        "feasible_and_overlap_rate": n_overlap / max(feasible.size, 1),
    }


def planner_hypotheses(
    delta_feasible, p_value, overlap_delta, overlap_upper, half_d_timewise, half_d_persistent
) -> dict:
    """H4 to H6 (requirements.md) from the primary comparison; None where undefined."""
    ratio = (
        half_d_timewise / half_d_persistent
        if half_d_timewise is not None and half_d_persistent
        else None
    )
    h4 = delta_feasible >= 0.05 and p_value < 0.01
    h5 = overlap_upper <= 0.005
    return {
        "H4": {
            "delta_feasible_rate": delta_feasible,
            "p_value": p_value,
            "must": bool(h4),
            "goal": bool(h4 and delta_feasible >= 0.10),
        },
        "H5": {
            "overlap_delta": overlap_delta,
            "overlap_delta_upper95": overlap_upper,
            "must": bool(h5),
            "goal": bool(h5 and overlap_delta <= 0.0),
        },
        "H6": {
            "half_d_window11_ratio_pn_t_over_pn_p": ratio,
            "must": None if ratio is None else bool(ratio <= 1.0 + 1e-9),
            "goal": None if ratio is None else bool(ratio <= 0.9),
        },
    }


def g1_decision(delta_feasible, p_value, overlap_upper, coverage_upper) -> str:
    """Gate G1 (requirements.md): PASS, BORDERLINE (user decides) or FAIL."""
    rest = p_value < 0.01 and overlap_upper <= 0.005 and coverage_upper >= 0.90
    if delta_feasible >= 0.05 and rest:
        return "PASS"
    if delta_feasible >= 0.02 and rest:
        return "BORDERLINE"
    return "FAIL"


assert set(OPERATOR_CODES.values()) == set(OPERATORS)
