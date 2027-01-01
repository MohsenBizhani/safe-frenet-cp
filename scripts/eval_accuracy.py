"""minADE6, minFDE6, MR6 and brier-minFDE6 with bootstrap confidence intervals (task M4).

Reads the predictions of ``scripts/export_predictions.py`` (float32, the same ones the
planner study uses) and the cache targets, so it needs no GPU. The definitions are
those of ``train.py`` and ``eval_sugeno_cp.py``. ``minADE6`` takes the ADE minimum
over modes on its own; ``minADE6-AV2`` is the Argoverse leaderboard convention, the
ADE of the mode with the lowest FDE. Confidence intervals are percentile
bootstrap intervals over scenarios; differences from the baseline are paired (the
same resample for both models).

Run from the repository root::

    python scripts/eval_accuracy.py --checkpoint runs/m2b_map_focal/final.pt ^
        --baseline-checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt ^
        --cache-dir cache --split val_dev

``--split val_final`` needs ``--prereg`` (see ``src/runtime/prereg.py``).
``--print-config`` prints the analysis hash without reading any split.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_sugeno_cp import brier_min_fde
from scripts.planner_cp_study import load_predictions
from src.data.cached_dataset import CachedSceneDataset
from src.predictor.train import MISS_THRESHOLD_M, compute_forecasting_metrics
from src.runtime.checkpoint import atomic_write_bytes, atomic_write_json, config_hash, file_sha256
from src.runtime.prereg import require_val_final_access
from src.runtime.timing import TimingLog, utc_timestamp

ACCURACY_VERSION = 1
METRICS = ("minADE6", "minADE6-AV2", "minFDE6", "MR6", "brier-minFDE6")
# (metric, must, goal) for the model under test: H1 to H3 in requirements.md.
HYPOTHESES = {
    "H1": ("brier-minFDE6", 2.15, 1.98),
    "H2": ("minFDE6", 1.50, 1.39),
    "H3": ("MR6", 0.20, 0.18),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Accuracy with bootstrap confidence intervals.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="model under test")
    parser.add_argument("--baseline-checkpoint", type=Path, help="paired comparison, HiVT-Lite")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--pred-root", type=Path, default=Path("runs/predictions"))
    parser.add_argument("--split", default="val_dev")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/accuracy"))
    parser.add_argument("--prereg", type=Path, help="required for --split val_final")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the analysis config and its hash, then exit without reading any split",
    )
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be at least 1")
    return args


def build_analysis_config(
    args: argparse.Namespace, checkpoint_sha: str, baseline_sha: str | None
) -> dict:
    return {
        "accuracy_version": ACCURACY_VERSION,
        "checkpoint_sha256": checkpoint_sha,
        "baseline_sha256": baseline_sha,
        "split": args.split,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "miss_threshold_m": MISS_THRESHOLD_M,
    }


def load_targets(cache_dir: Path, split: str) -> tuple[torch.Tensor, torch.Tensor, str]:
    """``focal_fut`` [N, 60, 2], ``focal_fut_mask`` [N, 60] and the cache manifest hash."""
    dataset = CachedSceneDataset(cache_dir, split, fields=("focal_fut", "focal_fut_mask"))
    batch = dataset.__getitems__(list(range(len(dataset))))
    return batch["focal_fut"], batch["focal_fut_mask"], dataset.manifest_sha256


def ade_of_best_fde(loc: torch.Tensor, fut: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[B] ADE of the mode with the lowest FDE at the last valid step."""
    target = torch.where(mask[..., None], fut, 0.0)
    dist = torch.linalg.vector_norm(loc - target[:, None], dim=-1)  # [B, K, T]
    batch = torch.arange(len(mask))
    last = torch.where(mask, torch.arange(mask.shape[1]), -1).amax(dim=1)
    best = dist[batch, :, last].argmin(dim=1)
    ade = torch.where(mask[:, None], dist, 0.0).sum(dim=-1) / mask.sum(dim=-1, keepdim=True)
    return ade[batch, best]


def per_scenario_metrics(pred: dict, fut: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """[n, len(METRICS)] values for scenarios that have at least one future step."""
    keep = mask.any(dim=1)
    loc = torch.from_numpy(np.array(pred["loc"]))[keep]
    logits = torch.from_numpy(np.array(pred["pi_logits"]))[keep]
    metrics = compute_forecasting_metrics(loc, fut[keep], mask[keep])
    brier = brier_min_fde(loc, logits, fut[keep], mask[keep])
    columns = (
        metrics["min_ade"],
        ade_of_best_fde(loc, fut[keep], mask[keep]),
        metrics["min_fde"],
        metrics["miss"].float(),
        brier,
    )
    return np.stack([c.double().numpy() for c in columns], axis=1)


def bootstrap_means(values: np.ndarray, resamples: int, seed: int, chunk: int = 500) -> np.ndarray:
    """[resamples, m] column means of resampled rows of ``values`` [n, m]."""
    rng = np.random.default_rng(seed)
    out = np.empty((resamples, values.shape[1]))
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        index = rng.integers(0, len(values), size=(size, len(values)))
        for column in range(values.shape[1]):
            out[start : start + size, column] = values[:, column][index].mean(axis=1)
    return out


def interval(samples: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(samples, [2.5, 97.5])]


def summarize(columns: dict[str, np.ndarray], resamples: int, seed: int) -> dict:
    """Means and 95% intervals per model, paired differences and H1 to H3.

    ``columns`` maps ``"model"`` (and optionally ``"baseline"``) to [n, 5] arrays over
    the same scenarios. H1 to H3 use the point estimate of the model under test.
    """
    names = list(columns)
    stacked = np.concatenate([columns[name] for name in names], axis=1)
    samples = bootstrap_means(stacked, resamples, seed)
    width = len(METRICS)
    models = {}
    for i, name in enumerate(names):
        block = samples[:, i * width : (i + 1) * width]
        models[name] = {
            metric: {"mean": float(columns[name][:, j].mean()), "ci95": interval(block[:, j])}
            for j, metric in enumerate(METRICS)
        }
    out = {"n_scenarios": len(columns[names[0]]), "models": models}
    if "baseline" in columns:
        difference = samples[:, :width] - samples[:, width:]
        delta = columns["model"].mean(axis=0) - columns["baseline"].mean(axis=0)
        out["model_minus_baseline"] = {
            metric: {"mean": float(delta[j]), "ci95": interval(difference[:, j])}
            for j, metric in enumerate(METRICS)
        }
    out["hypotheses"] = {}
    for name, (metric, must, goal) in HYPOTHESES.items():
        value = models["model"][metric]["mean"]
        out["hypotheses"][name] = {
            "metric": metric,
            "value": value,
            "must_threshold": must,
            "goal_threshold": goal,
            "must": value <= must,
            "goal": value <= goal,
        }
    return out


def markdown_report(report: dict) -> str:
    lines = [
        f"# Accuracy: {report['split']} (n = {report['n_scenarios']})",
        "",
        "| model | " + " | ".join(f"{m} [95% CI]" for m in METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    rows = dict(report["models"])
    if "model_minus_baseline" in report:
        rows["model − baseline"] = report["model_minus_baseline"]
    for name, values in rows.items():
        cells = [
            f"{values[m]['mean']:.4f} [{values[m]['ci95'][0]:.4f}, {values[m]['ci95'][1]:.4f}]"
            for m in METRICS
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Hypotheses (model under test, point estimate)", ""]
    for name, h in report["hypotheses"].items():
        lines.append(
            f"- {name} ({h['metric']} = {h['value']:.4f}): must ≤ {h['must_threshold']} "
            f"{'met' if h['must'] else 'not met'}; goal ≤ {h['goal_threshold']} "
            f"{'met' if h['goal'] else 'not met'}"
        )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    checkpoints = {"model": args.checkpoint}
    if args.baseline_checkpoint is not None:
        checkpoints["baseline"] = args.baseline_checkpoint
    shas = {name: file_sha256(path) for name, path in checkpoints.items()}
    analysis_config = build_analysis_config(args, shas["model"], shas.get("baseline"))
    analysis_hash = config_hash(analysis_config)
    if args.print_config:
        print(json.dumps({"analysis_config_sha256": analysis_hash, **analysis_config}, indent=2))
        return 0
    require_val_final_access(
        args.split, args.prereg, list(shas.values()), analysis_hash, purpose="eval_accuracy"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = TimingLog(args.out_dir / "timing.jsonl", run_id=f"accuracy:{analysis_hash[:12]}")
    with log.span("eval", "metrics"):
        fut, mask, manifest_sha = load_targets(args.cache_dir, args.split)
        columns = {
            name: per_scenario_metrics(
                load_predictions(args.pred_root, sha, args.split, manifest_sha), fut, mask
            )
            for name, sha in shas.items()
        }
        summary = summarize(columns, args.bootstrap, args.seed)
    report = {
        "created": utc_timestamp(),
        "split": args.split,
        "checkpoints": {name: path.as_posix() for name, path in checkpoints.items()},
        "analysis_config": analysis_config,
        "analysis_config_sha256": analysis_hash,
        "cache_manifest_sha256": manifest_sha,
        **summary,
    }
    atomic_write_json(args.out_dir / f"accuracy_{args.split}.json", report)
    text = markdown_report(report)
    atomic_write_bytes(args.out_dir / f"accuracy_{args.split}.md", text.encode("utf-8"))
    log.close()
    print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
