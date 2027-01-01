"""Matched-coverage planner study and Gate G1 (tasks M1.5 and M1.6).

Calibrates 12 arms (ISO / SR / PN geometry × persistent / timewise operator ×
Sugeno / unit weighting) at each alpha on ``train_calibration ∩ E``, then plans
every scenario of ``<eval-split> ∩ E`` with every (arm, alpha) and ``no_cp``,
and reports coverage (Clopper–Pearson), planner metrics and the preregistered
primary comparison (PN-T-sugeno vs ISO-P-sugeno at alpha = 0.1).

Predictions come from ``scripts/export_predictions.py``. Planning runs in worker
processes in chunks; finished chunks are saved atomically, so an interrupted run
continues with the same command. Exit codes: 0 finished, 3 stopped by
``--max-hours``.

Run from the repository root::

    python scripts/planner_cp_study.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt ^
        --cache-dir cache --eval-split val_dev --workers 12 --out-dir runs/m1_hivt_lite
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools

from scripts.export_predictions import prediction_dir
from src.data.cache_schema import OBJECT_TYPES
from src.data.cached_dataset import CachedSceneDataset
from src.runtime.checkpoint import atomic_write_bytes, atomic_write_json, config_hash, file_sha256
from src.runtime.prereg import require_val_final_access
from src.runtime.timing import TimingLog, utc_timestamp
from src.uncertainty import planner_study as study
from src.uncertainty.cp_variants import scale_axes
from src.uncertainty.sugeno_cp import conformal_quantile

EXIT_STOPPED = 3
STUDY_VERSION = 1
CACHE_FIELDS = (
    "agent_hist",
    "agent_hist_mask",
    "agent_type",
    "focal_fut",
    "focal_fut_mask",
    "ego_state",
    "ego_valid",
)
SPEED_BINS = (0.0, 2.0, 8.0, 15.0, np.inf)
# From the baseline to the primary arm, one change per step (design.md §4.1): the
# timewise operator, then oriented sets, then calibration in the planner's frame.
CHAIN = ("ISO-P", "ISO-T", "SR-T", "PN-T")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched-coverage planner study (gate G1).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--pred-root", type=Path, default=Path("runs/predictions"))
    parser.add_argument("--calib-split", default="train_calibration")
    parser.add_argument("--eval-split", default="val_dev")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--max-scenarios", type=int, help="plan only the first N eligible (smoke)")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--max-chunks", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/m1_study"))
    parser.add_argument("--prereg", type=Path, help="required for --eval-split val_final")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the analysis config and its hash, then exit without reading any split",
    )
    args = parser.parse_args(argv)
    if args.calib_split == "val_final":
        parser.error("val_final may never be used for calibration")
    if not all(0.0 < a < 1.0 for a in args.alphas) or study.PRIMARY_ALPHA not in args.alphas:
        parser.error(f"--alphas must lie in (0, 1) and include {study.PRIMARY_ALPHA}")
    if args.workers < 0 or args.chunk_size < 1:
        parser.error("--workers must be >= 0 and --chunk-size >= 1")
    return args


# -- data --------------------------------------------------------------------------------


def load_predictions(pred_root: Path, checkpoint_sha: str, split: str, manifest_sha: str) -> dict:
    directory = prediction_dir(pred_root, checkpoint_sha, split)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"no finished predictions in {directory}; run scripts/export_predictions.py "
            f"--split {split} first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["cache_manifest_sha256"] != manifest_sha:
        raise ValueError(f"{directory} was exported from a different cache build")
    return {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in manifest["outputs"]}


def load_split(args, split: str, checkpoint_sha: str, rows=None) -> dict:
    dataset = CachedSceneDataset(args.cache_dir, split, fields=CACHE_FIELDS)
    rows = np.arange(len(dataset)) if rows is None else np.asarray(rows)
    data = {name: [] for name in CACHE_FIELDS}
    for start in range(0, len(rows), 4096):
        batch = dataset.__getitems__(rows[start : start + 4096].tolist())
        for name in CACHE_FIELDS:
            data[name].append(batch[name].numpy())
    data = {name: np.concatenate(values) for name, values in data.items()}
    preds = load_predictions(args.pred_root, checkpoint_sha, split, dataset.manifest_sha256)
    data["pred"] = {name: np.asarray(value[rows]) for name, value in preds.items()}
    data["rows"] = rows
    data["manifest_sha256"] = dataset.manifest_sha256
    data["scenario_id"] = dataset.scenario_ids(rows)
    return data


def compute_scores(data: dict, chunk: int = 2048) -> dict:
    """Per-arm scores, Sugeno weights and eligibility for a loaded split."""
    keep = study.eligible(data["ego_valid"], data["focal_fut_mask"])
    weights = study.sugeno_weights(data["agent_hist"], data["agent_hist_mask"])
    refs = study.references_for(data["ego_state"], keep)
    scores = {arm: np.full(len(keep), np.nan) for arm in study.ARMS}
    for start in range(0, len(keep), chunk):
        part = slice(start, start + chunk)
        pred = {name: value[part] for name, value in data["pred"].items()}
        ratios = study.unit_ratios(
            pred, data["focal_fut"][part], data["focal_fut_mask"][part], refs[part]
        )
        by_name = {"sugeno": weights[part], "none": np.ones(len(weights[part]))}
        for arm, values in study.arm_scores(
            ratios, by_name, data["focal_fut_mask"][part], keep[part]
        ).items():
            scores[arm][part] = values
    return {"keep": keep, "weights": weights, "scores": scores}


# -- planning --------------------------------------------------------------------------------


def _save_npz(path: Path, **arrays) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    atomic_write_bytes(path, buffer.getvalue())


def run_planner(args, data, scored, quantiles, run_hash, log) -> tuple[np.ndarray, list, bool]:
    plans = [(study.NO_CP, 0.0)] + [
        (arm, quantiles[arm][alpha]) for arm in study.ARMS for alpha in args.alphas
    ]
    labels = [study.NO_CP] + [f"{arm}@{alpha}" for arm in study.ARMS for alpha in args.alphas]
    positions = np.flatnonzero(scored["keep"])
    if args.max_scenarios is not None:
        positions = positions[: args.max_scenarios]
    chunk_dir = args.out_dir / "planner_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    marker = chunk_dir / "config.json"
    if marker.is_file() and json.loads(marker.read_text())["run_hash"] != run_hash:
        raise ValueError(f"{chunk_dir} holds results of a different configuration; delete it")
    atomic_write_json(marker, {"run_hash": run_hash, "labels": labels})

    axes = scale_axes(data["pred"])
    chunks = [positions[i : i + args.chunk_size] for i in range(0, len(positions), args.chunk_size)]

    def saved_rows_match(c):
        """A chunk of another ``--chunk-size`` holds other rows and must be planned again."""
        path = chunk_dir / f"chunk_{c:05d}.npz"
        if not path.is_file():
            return False
        with np.load(path) as saved:
            return np.array_equal(saved["rows"], chunks[c])

    todo = [c for c in range(len(chunks)) if not saved_rows_match(c)]
    print(
        f"planner: {len(positions)} scenarios, {len(plans)} plans each, "
        f"{len(todo)}/{len(chunks)} chunks to go",
        flush=True,
    )

    def task(c):
        rows = chunks[c]
        return {
            "chunk": c,
            "rows": rows,
            "plans": plans,
            "loc": data["pred"]["loc"][rows].astype(np.float64),
            "scale": data["pred"]["scale"][rows].astype(np.float64),
            "axes": axes[rows],
            "weight": scored["weights"][rows],
            "ego": data["ego_state"][rows].astype(np.float64),
            "future": data["focal_fut"][rows].astype(np.float64),
            "mask": data["focal_fut_mask"][rows],
        }

    start = time.perf_counter()
    stopped = False

    def record(result):
        _save_npz(
            chunk_dir / f"chunk_{result['chunk']:05d}.npz",
            rows=result["rows"],
            results=result["results"],
        )

    submitted = todo if args.max_chunks is None else todo[: args.max_chunks]
    if args.workers == 0:
        for c in submitted:
            record(study.plan_chunk(task(c)))
            if _over_time(args, start):
                stopped = True
                break
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            queue = iter(submitted)
            pending = set()
            finished = 0
            while True:
                while not stopped and len(pending) < 2 * args.workers:
                    c = next(queue, None)
                    if c is None:
                        break
                    pending.add(pool.submit(study.plan_chunk, task(c)))
                if not pending:
                    break
                complete, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in complete:
                    record(future.result())
                    finished += 1
                    if finished % 10 == 0:
                        print(f"planner: {finished}/{len(submitted)} chunks", flush=True)
                if not stopped and _over_time(args, start):
                    stopped = True  # let running chunks finish and save them
    log.add("planner", "plan_chunks", time.perf_counter() - start)
    missing = [c for c in range(len(chunks)) if not saved_rows_match(c)]
    if stopped or missing:
        return None, labels, True

    results = np.full((len(scored["keep"]), len(plans), len(study.PLAN_FIELDS)), np.nan)
    for c in range(len(chunks)):
        with np.load(chunk_dir / f"chunk_{c:05d}.npz") as saved:
            results[saved["rows"]] = saved["results"]
    # NaN would read as "feasible" and "overlap" in the statistics.
    if np.isnan(results[positions, :, study.PLAN_FIELDS.index("feasible")]).any():
        raise RuntimeError(f"{chunk_dir} does not cover every scenario")
    return results, labels, False


def _over_time(args, start) -> bool:
    return args.max_hours is not None and time.perf_counter() - start >= args.max_hours * 3600.0


# -- report ------------------------------------------------------------------------------------


def _nanmean(values) -> float | None:
    """Mean over finite entries; None if there are none (every box was out of reach)."""
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else None


def coverage_summary(scores, q, keep) -> dict:
    values = scores[keep]
    values = values[~np.isnan(values)]
    if values.size == 0:
        return {"n": 0, "covered": 0, "coverage": None, "ci95": [None, None], "tie_at_zero": None}
    covered = int((values <= q).sum())
    lower, upper = study.clopper_pearson(covered, len(values))
    return {
        "n": len(values),
        "covered": covered,
        "coverage": covered / max(len(values), 1),
        "ci95": [lower, upper],
        "tie_at_zero": float((values == 0).mean()),
    }


def conditional_coverage(scores, q, keep, data, weights, weight_edges) -> dict:
    hist = data["agent_hist"]
    speed = np.hypot(hist[:, 0, 49, 2], hist[:, 0, 49, 3])
    groups = {}
    for lo, hi in itertools.pairwise(SPEED_BINS):
        groups[f"speed_{lo:g}_{hi:g}"] = (speed >= lo) & (speed < hi)
    focal_type = data["agent_type"][:, 0]
    for index, name in enumerate(OBJECT_TYPES):
        groups[f"type_{name}"] = focal_type == index
    for i in range(3):
        groups[f"sugeno_tercile_{i}"] = (weights >= weight_edges[i]) & (
            weights <= weight_edges[i + 1]
        )
    out = {}
    for name, member in groups.items():
        summary = coverage_summary(scores, q, keep & member)
        if summary["n"]:
            out[name] = summary
    return out


def summarize(args, data, scored, quantiles, results, labels, calib_weights) -> dict:
    keep = scored["keep"].copy()
    if args.max_scenarios is not None:
        keep[np.flatnonzero(keep)[args.max_scenarios :]] = False
    edges = np.quantile(calib_weights, [0.0, 1 / 3, 2 / 3, 1.0])
    edges[0], edges[-1] = -np.inf, np.inf
    field = {name: i for i, name in enumerate(study.PLAN_FIELDS)}
    planned = results[keep]

    def planner_metrics(index):
        # Box statistics cover the boxes passed to the planner, after the reach filter.
        rows = planned[:, index]
        return {
            "feasible_rate": float(rows[:, field["feasible"]].mean()),
            "mean_slack": float(rows[:, field["slack"]].mean()),
            "true_overlap_rate": float(rows[:, field["overlap"]].mean()),
            # Exploratory: an infeasible plan is the planner's least bad trajectory,
            # so overlaps can also come from plans that the caller would reject.
            "true_overlap_rate_feasible_only": float(
                rows[rows[:, field["feasible"]] > 0, field["overlap"]].mean()
            )
            if (rows[:, field["feasible"]] > 0).any()
            else None,
            "mean_box_area_m2": _nanmean(rows[:, field["area"]]),
            "mean_half_d_window6_m": _nanmean(rows[:, field["half_d_w6"]]),
            "mean_half_d_window11_m": _nanmean(rows[:, field["half_d_w11"]]),
            "mean_boxes": float(rows[:, field["boxes"]].mean()),
            "p50_ms": float(np.percentile(rows[:, field["ms"]], 50)),
            "p95_ms": float(np.percentile(rows[:, field["ms"]], 95)),
        }

    arms = {study.NO_CP: {"planner": planner_metrics(0)}}
    for arm in study.ARMS:
        for alpha in args.alphas:
            label = f"{arm}@{alpha}"
            arms[label] = {
                "alpha": alpha,
                "q": quantiles[arm][alpha],
                "coverage": coverage_summary(scored["scores"][arm], quantiles[arm][alpha], keep),
                "planner": planner_metrics(labels.index(label)),
            }
    for label in (
        f"{study.PRIMARY_ARM}@{study.PRIMARY_ALPHA}",
        f"{study.BASELINE_ARM}@{study.PRIMARY_ALPHA}",
    ):
        arm = label.split("@")[0]
        arms[label]["conditional_coverage"] = conditional_coverage(
            scored["scores"][arm],
            quantiles[arm][study.PRIMARY_ALPHA],
            keep,
            data,
            scored["weights"],
            edges,
        )

    def outcome(label, name):
        return planned[:, labels.index(label), field[name]].astype(bool)

    primary = f"{study.PRIMARY_ARM}@{study.PRIMARY_ALPHA}"
    baseline = f"{study.BASELINE_ARM}@{study.PRIMARY_ALPHA}"
    feasible_new, feasible_old = outcome(primary, "feasible"), outcome(baseline, "feasible")
    overlap_new, overlap_old = outcome(primary, "overlap"), outcome(baseline, "overlap")
    test = study.mcnemar_exact(feasible_new, feasible_old)
    overlap_upper = study.paired_bootstrap_upper(overlap_new, overlap_old, args.bootstrap)
    delta = float(feasible_new.mean() - feasible_old.mean())
    coverage_upper = arms[primary]["coverage"]["ci95"][1]
    secondary = {}
    for label in arms:
        if label in (primary, baseline, study.NO_CP) or not label.endswith(
            f"@{study.PRIMARY_ALPHA}"
        ):
            continue
        secondary[label] = study.mcnemar_exact(outcome(label, "feasible"), feasible_old)["p_value"]
    adjusted = study.holm(secondary)

    def planned_safety(label):
        return study.executed_safety(outcome(label, "feasible"), outcome(label, "overlap"))

    none_label = f"PN-T-none@{study.PRIMARY_ALPHA}"
    others = (baseline, study.NO_CP, none_label)
    safety = {
        "arms": {label: planned_safety(label) for label in (primary, *others)},
        "paired_common_feasible": {
            f"{primary} vs {other}": study.paired_safety(
                outcome(primary, "feasible"),
                outcome(primary, "overlap"),
                outcome(other, "feasible"),
                outcome(other, "overlap"),
            )
            for other in others
        },
    }
    feasible_none = outcome(none_label, "feasible")
    weighting = {
        "comparison": f"{primary} vs {none_label}",
        "delta_feasible_rate": float(feasible_new.mean() - feasible_none.mean()),
        **study.mcnemar_exact(feasible_new, feasible_none),
    }
    steps = []
    for before, after in itertools.pairwise(CHAIN):
        old_label = f"{before}-sugeno@{study.PRIMARY_ALPHA}"
        new_label = f"{after}-sugeno@{study.PRIMARY_ALPHA}"
        new, old = outcome(new_label, "feasible"), outcome(old_label, "feasible")
        new_overlap, old_overlap = outcome(new_label, "overlap"), outcome(old_label, "overlap")
        steps.append(
            {
                "comparison": f"{new_label} vs {old_label}",
                "delta_feasible_rate": float(new.mean() - old.mean()),
                **study.mcnemar_exact(new, old),
                "delta_true_overlap_rate": float(new_overlap.mean() - old_overlap.mean()),
                "overlap_delta_upper95": study.paired_bootstrap_upper(
                    new_overlap, old_overlap, args.bootstrap
                ),
            }
        )
    persistent = f"PN-P-sugeno@{study.PRIMARY_ALPHA}"
    hypotheses = study.planner_hypotheses(
        delta,
        test["p_value"],
        float(overlap_new.mean() - overlap_old.mean()),
        overlap_upper,
        arms[primary]["planner"]["mean_half_d_window11_m"],
        arms[persistent]["planner"]["mean_half_d_window11_m"],
    )
    return {
        "primary": {
            "comparison": f"{primary} vs {baseline}",
            "n": int(keep.sum()),
            "feasible_rate_new": float(feasible_new.mean()),
            "feasible_rate_baseline": float(feasible_old.mean()),
            "delta_feasible_rate": delta,
            "mcnemar": test,
            "true_overlap_rate_new": float(overlap_new.mean()),
            "true_overlap_rate_baseline": float(overlap_old.mean()),
            "overlap_delta_upper95": overlap_upper,
            "overlap_noninferiority_margin": 0.005,
            "coverage_ci95_new": arms[primary]["coverage"]["ci95"],
            "g1": study.g1_decision(delta, test["p_value"], overlap_upper, coverage_upper),
        },
        "hypotheses": hypotheses,
        "safety": safety,
        "steps": steps,
        "exploratory_sugeno_weighting": weighting,
        "exploratory_feasibility_vs_baseline": {
            label: {
                "delta_feasible_rate": arms[label]["planner"]["feasible_rate"]
                - float(feasible_old.mean()),
                "p_value": secondary[label],
                "p_holm": adjusted[label],
            }
            for label in secondary
        },
        "arms": arms,
    }


def _fmt(value, digits) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _verdict(value) -> str:
    return "n/a" if value is None else ("met" if value else "not met")


def _p_text(p: float) -> str:
    """Large n underflows p to 0.0, which must not be printed as a p-value."""
    return "< 1e-300" if p < 1e-300 else f"= {p:.3g}"


def _hypothesis_lines(hypotheses: dict) -> list[str]:
    h4, h5, h6 = hypotheses["H4"], hypotheses["H5"], hypotheses["H6"]
    return [
        (
            f"- H4 (Δ feasible ≥ +5 pp, McNemar p < 0.01; goal ≥ +10 pp): "
            f"must {_verdict(h4['must'])}, goal {_verdict(h4['goal'])} "
            f"(Δ {100 * h4['delta_feasible_rate']:+.2f} pp, p {_p_text(h4['p_value'])})"
        ),
        (
            f"- H5 (overlap non-inferiority, +0.5 pp margin; goal Δ ≤ 0): "
            f"must {_verdict(h5['must'])}, goal {_verdict(h5['goal'])} "
            f"(Δ {100 * h5['overlap_delta']:+.2f} pp, upper bound "
            f"{100 * h5['overlap_delta_upper95']:+.2f} pp)"
        ),
        (
            f"- H6 (PN-T / PN-P half_d at window 11 ≤ 1.0; goal ≤ 0.9): "
            f"must {_verdict(h6['must'])}, goal {_verdict(h6['goal'])} "
            f"(ratio {_fmt(h6['half_d_window11_ratio_pn_t_over_pn_p'], 3)})"
        ),
    ]


def _safety_lines(safety: dict) -> list[str]:
    lines = [
        "| arm | feasible plans | overlaps among them | feasible and overlap (all scenarios) |",
        "|---|---|---|---|",
    ]
    for label, arm in safety["arms"].items():
        lines.append(
            f"| {label} | {arm['n_feasible']} | {arm['overlaps_among_feasible']} | "
            f"{100 * arm['feasible_and_overlap_rate']:.3f}% |"
        )
    lines += [
        "",
        "Paired on the scenarios where both plans are feasible:",
        "",
        "| comparison | common n | overlaps a / b | only a / only b | exact McNemar p |",
        "|---|---|---|---|---|",
    ]
    for name, pair in safety["paired_common_feasible"].items():
        lines.append(
            f"| {name} | {pair['n_common_feasible']} | {pair['overlaps_a']} / {pair['overlaps_b']} | "
            f"{pair['only_a']} / {pair['only_b']} | {_p_text(pair['p_value']).lstrip('= ')} |"
        )
    return lines


def _weighting_line(test: dict) -> str:
    return (
        f"- {test['comparison']}: Δ feasible {100 * test['delta_feasible_rate']:+.2f} pp "
        f"({test['b_new_only']} / {test['c_old_only']} discordant, "
        f"exact McNemar log10 p = {test['log10_p_value']:.1f})"
    )


def _step_lines(steps: list) -> list[str]:
    lines = [
        "| comparison | Δ feasible | McNemar log10 p | Δ true overlap | upper 95% bound |",
        "|---|---|---|---|---|",
    ]
    for step in steps:
        lines.append(
            f"| {step['comparison']} | {100 * step['delta_feasible_rate']:+.2f} pp | "
            f"{step['log10_p_value']:.1f} | {100 * step['delta_true_overlap_rate']:+.2f} pp | "
            f"{100 * step['overlap_delta_upper95']:+.2f} pp |"
        )
    return lines


def markdown_report(report: dict) -> str:
    primary = report["primary"]
    lines = [
        f"# Planner CP study: {report['eval_split']}",
        "",
        (
            f"Checkpoint `{report['checkpoint']}` (SHA-256 `{report['checkpoint_sha256'][:16]}`), "
            f"calibration `{report['calib_split']}` (n = {report['n_calibration']}), "
            f"eligible evaluation scenarios n = {primary['n']}."
        ),
        "",
        f"## Primary comparison (G1 thresholds): **{primary['g1']}**",
        "",
        (
            f"- {primary['comparison']}: feasible {primary['feasible_rate_new']:.4f} vs "
            f"{primary['feasible_rate_baseline']:.4f} (Δ {100 * primary['delta_feasible_rate']:+.2f} pp, "
            f"exact McNemar log10 p = {primary['mcnemar']['log10_p_value']:.1f})"
        ),
        (
            f"- true overlap {primary['true_overlap_rate_new']:.4f} vs "
            f"{primary['true_overlap_rate_baseline']:.4f}; one-sided 95% upper bound of the "
            f"difference {100 * primary['overlap_delta_upper95']:+.2f} pp (margin +0.50 pp)"
        ),
        (
            f"- coverage 95% CI of the new arm: [{primary['coverage_ci95_new'][0]:.4f}, "
            f"{primary['coverage_ci95_new'][1]:.4f}]"
        ),
        "",
        "## Hypotheses H4–H6 (evaluated on this split)",
        "",
        *_hypothesis_lines(report["hypotheses"]),
        "",
        "## From ISO-P to PN-T, one change per step",
        "",
        *_step_lines(report["steps"]),
        "",
        "## Safety decomposition (exploratory)",
        "",
        *_safety_lines(report["safety"]),
        "",
        "## Sugeno weighting (exploratory)",
        "",
        _weighting_line(report["exploratory_sugeno_weighting"]),
        "",
        "## Arms",
        "",
        "| arm | q | coverage [95% CI] | feasible | overlap | slack | half_d w6 | half_d w11 | area |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, arm in report["arms"].items():
        planner = arm["planner"]
        if "coverage" in arm:
            c = arm["coverage"]
            cov = f"{c['coverage']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]"
            q = f"{arm['q']:.4f}"
        else:
            cov, q = "—", "—"
        lines.append(
            f"| {label} | {q} | {cov} | {planner['feasible_rate']:.4f} | "
            f"{planner['true_overlap_rate']:.4f} | {planner['mean_slack']:.3f} | "
            f"{_fmt(planner['mean_half_d_window6_m'], 2)} | "
            f"{_fmt(planner['mean_half_d_window11_m'], 2)} | {_fmt(planner['mean_box_area_m2'], 1)} |"
        )
    return "\n".join(lines) + "\n"


def build_analysis_config(args: argparse.Namespace, checkpoint_sha: str) -> dict:
    """What the preregistration pins down: everything that changes the reported numbers."""
    return {
        "study_version": STUDY_VERSION,
        "checkpoint_sha256": checkpoint_sha,
        "calib_split": args.calib_split,
        "eval_split": args.eval_split,
        "alphas": sorted(args.alphas),
        "arms": list(study.ARMS),
        "max_scenarios": args.max_scenarios,
        "bootstrap": args.bootstrap,
        "half_length": study.HALF_LENGTH_M,
        "half_width": study.HALF_WIDTH_M,
    }


def run(args: argparse.Namespace) -> int:
    checkpoint_sha = file_sha256(args.checkpoint)
    analysis_config = build_analysis_config(args, checkpoint_sha)
    analysis_hash = config_hash(analysis_config)
    if args.print_config:
        print(json.dumps({"analysis_config_sha256": analysis_hash, **analysis_config}, indent=2))
        return 0
    require_val_final_access(
        args.eval_split, args.prereg, [checkpoint_sha], analysis_hash, purpose="planner_cp_study"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = TimingLog(args.out_dir / "timing.jsonl", run_id=f"study:{analysis_hash[:12]}")

    with log.span("calibrate", "load"):
        calib = load_split(args, args.calib_split, checkpoint_sha)
        evaluation = load_split(args, args.eval_split, checkpoint_sha)
    shared = set(calib["scenario_id"]) & set(evaluation["scenario_id"])
    if shared:
        raise ValueError(f"calibration and evaluation share {len(shared)} scenarios")
    with log.span("calibrate", "scores"):
        calib_scored = compute_scores(calib)
        eval_scored = compute_scores(evaluation)
    with log.span("calibrate", "quantile"):
        quantiles = {
            arm: {
                a: conformal_quantile(calib_scored["scores"][arm][calib_scored["keep"]], a)
                for a in args.alphas
            }
            for arm in study.ARMS
        }
    run_hash = config_hash(
        {
            **analysis_config,
            "eval_manifest": evaluation["manifest_sha256"],
            "calib_manifest": calib["manifest_sha256"],
        }
    )
    results, labels, stopped = run_planner(args, evaluation, eval_scored, quantiles, run_hash, log)
    if stopped:
        log.close()
        print("stopped before all chunks were planned; rerun the same command to continue")
        return EXIT_STOPPED

    with log.span("planner", "statistics"):
        report = {
            "created": utc_timestamp(),
            "checkpoint": args.checkpoint.as_posix(),
            "checkpoint_sha256": checkpoint_sha,
            "analysis_config": analysis_config,
            "analysis_config_sha256": analysis_hash,
            "calib_split": args.calib_split,
            "eval_split": args.eval_split,
            "calib_cache_manifest_sha256": calib["manifest_sha256"],
            "eval_cache_manifest_sha256": evaluation["manifest_sha256"],
            "n_calibration": int(calib_scored["keep"].sum()),
            "n_calibration_total": len(calib_scored["keep"]),
            "n_eval_total": len(eval_scored["keep"]),
            **summarize(
                args,
                evaluation,
                eval_scored,
                quantiles,
                results,
                labels,
                calib_scored["weights"][calib_scored["keep"]],
            ),
        }
    atomic_write_json(args.out_dir / "report.json", report)
    atomic_write_bytes(args.out_dir / "report.md", markdown_report(report).encode("utf-8"))
    log.close()
    print(markdown_report(report))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
