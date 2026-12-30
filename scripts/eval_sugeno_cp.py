"""Calibrate the Sugeno conformal tubes on train, evaluate them on validation.

``brier-minFDE6`` is the AV2 definition: with k* the mode of lowest final
displacement error and p = softmax(pi_logits), ``FDE_k* + (1 - p_k*)^2``.

Both the calibration and the validation split need recorded futures, so
history-only test splits are rejected.

Run from the repository root, after building ``_frenet_planner``::

    python scripts/eval_sugeno_cp.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt

Planner comparison: the ego is the recorded ``AV`` track at ``t = 49`` and the
only obstacle is the focal agent's predicted modes. The reference line is
straight along the AV's heading (no map is loaded). ``no_cp`` uses the vehicle
footprints only; ``sugeno_cp`` adds the calibrated tube radius. Because the two
arms have different obstacle sizes, compare safety with ``true_overlap_rate``,
not ``mean_slack``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.planner.frenet_wrapper import FrenetPlannerWrapper, load_planner
from src.predictor.dataset import ANCHOR_STEP, AV2MotionDataset
from src.predictor.hivt_lite import HiVTLite
from src.predictor.train import compute_forecasting_metrics, read_scenario_ids
from src.uncertainty.sugeno_cp import SugenoConformalCalibrator

EGO_TRACK_ID = "AV"
# Sum of half sizes of two 4.7 m x 2.0 m cars.
HALF_LENGTH_M = 4.7
HALF_WIDTH_M = 2.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Sugeno conformal tubes on AV2.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calib-csv", type=Path, default=Path("splits/train_calibration.csv"))
    parser.add_argument("--train-dir", type=Path, default=Path("dataset/train"))
    parser.add_argument("--val-dir", type=Path, default=Path("dataset/val"))
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--planner-samples",
        type=int,
        default=500,
        help="validation scenarios to plan in; 0 skips the planner",
    )
    parser.add_argument("--out-json", type=Path, default=Path("runs/sugeno_cp_eval.json"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42, help="selects the planner scenarios")
    args = parser.parse_args(argv)
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must be between 0 and 1")
    if args.planner_samples < 0 or args.num_workers < 0 or args.batch_size < 1:
        parser.error("invalid --planner-samples, --num-workers or --batch-size")
    return args


def _scenario_id(path: Path) -> str:
    return path.stem.removeprefix("scenario_")


def _require_disjoint(calib_ids: set[str], other: set[str], name: str) -> None:
    shared = calib_ids & other
    if shared:
        raise ValueError(
            f"data leak: {len(shared)} calibration scenarios are also in {name}, "
            f"for example {min(shared)}"
        )


def check_splits(calib_ids: list[str], val_ids: list[str], calib_csv: Path) -> None:
    """Reject duplicate ids and any overlap with validation or the fit split."""
    unique = set(calib_ids)
    if len(unique) != len(calib_ids):
        raise ValueError(f"{calib_csv} lists some scenarios more than once")
    _require_disjoint(unique, set(val_ids), "the validation set")
    fit_csv = calib_csv.parent / "train_fit.csv"
    if fit_csv.is_file():  # read only to prove that it is not being reused
        _require_disjoint(unique, set(read_scenario_ids(fit_csv)), str(fit_csv))


def check_training_split(checkpoint: Path, calib_ids: list[str]) -> bool:
    """Use the run's ``metrics.json`` to confirm the model never saw calibration data.

    Returns False, with a warning, when that cannot be determined.
    """
    log_path = checkpoint.parent / "metrics.json"
    if not log_path.is_file():
        warnings.warn(f"{log_path} not found; cannot verify the training split", stacklevel=2)
        return False
    run_args = json.loads(log_path.read_text(encoding="utf-8"))["args"]
    train_csv = run_args.get("train_csv")
    if train_csv is None:
        raise ValueError(
            f"data leak: {log_path} shows training without --train-csv, "
            "so the model saw the calibration scenarios"
        )
    if not Path(train_csv).is_file():
        warnings.warn(f"{train_csv} not found; cannot verify the training split", stacklevel=2)
        return False
    _require_disjoint(set(calib_ids), set(read_scenario_ids(Path(train_csv))), train_csv)
    return True


def require_future(mask: torch.Tensor, paths: Sequence[Path], split: str) -> int:
    """Reject scenarios without any future ground truth.

    Args:
        mask: bool [B, T] ``focal_fut_mask``.
        paths: the B scenario files, for the error message.
        split: split name, for the error message.

    Returns:
        How many of the scenarios have only part of the future.
    """
    available = mask.any(dim=1)
    missing = torch.nonzero(~available).flatten().tolist()
    if missing:
        raise ValueError(
            f"{split} split lacks future ground truth: {len(missing)} of {len(mask)} scenarios "
            f"checked have no focal state after t={ANCHOR_STEP}, for example {paths[missing[0]]}. "
            "History-only splits such as dataset/test cannot be used here."
        )
    return int((~mask.all(dim=1)).sum())


def brier_min_fde(
    loc: torch.Tensor,
    pi_logits: torch.Tensor,
    focal_fut: torch.Tensor,
    focal_fut_mask: torch.Tensor,
) -> torch.Tensor:
    """[B] values of ``FDE_k* + (1 - p_k*)^2``; k* has the lowest FDE.

    Args:
        loc: [B, K, T, 2].
        pi_logits: [B, K].
        focal_fut: [B, T, 2].
        focal_fut_mask: bool [B, T] with at least one valid step per scenario.
            FDE is measured at the last valid step.
    """
    mask = focal_fut_mask.bool()
    if not mask.any(dim=1).all():
        raise ValueError("every scenario needs at least one valid future step")
    batch = torch.arange(len(mask))
    last = torch.where(mask, torch.arange(mask.shape[1]), -1).amax(dim=1)
    end = loc.float()[batch, :, last]  # [B, K, 2]
    fde = torch.linalg.vector_norm(end - focal_fut.float()[batch, last].unsqueeze(1), dim=-1)
    best_fde, best = fde.min(dim=1)
    probability = pi_logits.float().softmax(dim=1)[batch, best]
    return best_fde + (1.0 - probability) ** 2


def load_ego_state(path: Path) -> tuple[float, float, float, float] | None:
    """The AV's (x, y, yaw, v) at t = 49 in the focal frame, or None if unavailable."""
    columns = [
        "track_id",
        "timestep",
        "position_x",
        "position_y",
        "heading",
        "velocity_x",
        "velocity_y",
        "focal_track_id",
    ]
    table = pq.ParquetFile(path).read(columns=columns)
    col = {name: table[name].to_numpy() for name in columns}
    track_ids = col["track_id"].astype(str)
    focal_id = str(col["focal_track_id"][0])
    at_anchor = col["timestep"] == ANCHOR_STEP
    ego = np.flatnonzero(at_anchor & (track_ids == EGO_TRACK_ID))
    focal = np.flatnonzero(at_anchor & (track_ids == focal_id))
    if focal_id == EGO_TRACK_ID or not ego.size or not focal.size:
        return None

    i, j = ego[0], focal[0]
    theta = col["heading"][j]
    dx = col["position_x"][i] - col["position_x"][j]
    dy = col["position_y"][i] - col["position_y"][j]
    return (
        float(np.cos(theta) * dx + np.sin(theta) * dy),
        float(np.cos(theta) * dy - np.sin(theta) * dx),
        float(col["heading"][i] - theta),
        float(np.hypot(col["velocity_x"][i], col["velocity_y"][i])),
    )


def overlaps_truth(
    wrapper: FrenetPlannerWrapper, frenet: np.ndarray, future: np.ndarray, mask: np.ndarray
) -> bool:
    """Whether the planned (s, d) overlaps the agent's recorded footprint.

    ``frenet`` starts at t = 0, ``future`` at the first step after it. Footprints
    are treated as aligned with the reference.
    """
    for step in np.flatnonzero(mask[: len(frenet) - 1]):
        agent = wrapper.to_frenet((future[step, 0], future[step, 1], 0.0, 0.0))
        s, d = frenet[step + 1]
        if abs(s - agent.s) < HALF_LENGTH_M and abs(d - agent.d) < HALF_WIDTH_M:
            return True
    return False


def plan_statistics(records: list[tuple[bool, float, float, bool]]) -> dict[str, float | None]:
    """Summarize (feasible, slack, milliseconds, true overlap) records."""
    if not records:
        keys = ("feasible_rate", "mean_slack", "p50_ms", "p95_ms", "true_overlap_rate")
        return dict.fromkeys(keys)
    feasible, slack, milliseconds, overlap = map(np.asarray, zip(*records, strict=True))
    return {
        "feasible_rate": float(feasible.mean()),
        "mean_slack": float(slack.mean()),
        "p50_ms": float(np.percentile(milliseconds, 50)),
        "p95_ms": float(np.percentile(milliseconds, 95)),
        "true_overlap_rate": float(overlap.mean()),
    }


def evaluate_planner(module, samples: list[dict]) -> dict:
    """Plan every sample twice: without and with the calibrated radius."""
    records: dict[str, list] = {"no_cp": [], "sugeno_cp": []}
    skipped = 0
    for sample in samples:
        ego = load_ego_state(sample["path"])
        if ego is None:
            skipped += 1
            continue
        x, y, yaw, _ = ego
        direction = np.array([np.cos(yaw), np.sin(yaw)])
        wrapper = FrenetPlannerWrapper(
            np.array([x, y]) + np.outer([-50.0, 400.0], direction), module=module
        )
        arms = {"no_cp": np.zeros_like(sample["radii"]), "sugeno_cp": sample["radii"]}
        for name, radii in arms.items():
            boxes = wrapper.obstacles_from_prediction(
                sample["loc"], radii, half_length=HALF_LENGTH_M, half_width=HALF_WIDTH_M
            )
            start = time.perf_counter()
            out = wrapper.plan(ego, boxes)
            milliseconds = 1000.0 * (time.perf_counter() - start)
            overlap = overlaps_truth(wrapper, out.frenet, sample["future"], sample["mask"])
            records[name].append((out.feasible, out.slack_violation, milliseconds, overlap))
    return {
        "n_scenarios": len(samples) - skipped,
        "n_skipped_no_av": skipped,
        **{name: plan_statistics(rows) for name, rows in records.items()},
    }


@torch.no_grad()
def _predictions(model, dataset, device, args):
    """Yield (batch, prediction) in dataset order, in full precision."""
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    for batch in loader:
        pred = model(
            batch["agent_hist"].to(device, non_blocking=True),
            batch["agent_hist_mask"].to(device, non_blocking=True),
        )
        yield batch, {key: value.cpu() for key, value in pred.items()}


def run(args: argparse.Namespace) -> dict:
    # Fail on a missing planner or a leak before spending time on inference.
    module = load_planner() if args.planner_samples else None
    calib_ids = read_scenario_ids(args.calib_csv)
    val_set = AV2MotionDataset(args.val_dir)
    check_splits(calib_ids, [_scenario_id(path) for path in val_set.files], args.calib_csv)
    split_verified = check_training_split(args.checkpoint, calib_ids)
    calib_set = AV2MotionDataset(args.train_dir, scenario_ids=calib_ids)
    # Catch a history-only directory before spending time on inference. Every
    # scenario is checked again while it is processed.
    for dataset, split in ((calib_set, "calibration"), (val_set, "validation")):
        require_future(dataset[0]["focal_fut_mask"][None], dataset.files[:1], split)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = HiVTLite()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    print(f"device={device} calibration={len(calib_set)} validation={len(val_set)}")

    calibrator = SugenoConformalCalibrator(alpha=args.alpha)
    scores = []
    offset = partial_calib = 0
    for batch, pred in _predictions(model, calib_set, device, args):
        paths = calib_set.files[offset : offset + len(pred["loc"])]
        partial_calib += require_future(batch["focal_fut_mask"], paths, "calibration")
        scores.append(calibrator.scores(pred, **batch))
        offset += len(paths)
    scores = np.concatenate(scores)
    q = calibrator.calibrate(scores)
    print(f"conformal_quantile_q={q:.4f}")

    rng = np.random.default_rng(args.seed)
    count = min(args.planner_samples, len(val_set))
    chosen = set(rng.choice(len(val_set), size=count, replace=False).tolist())

    metrics: dict[str, list] = {"min_ade": [], "min_fde": [], "miss": [], "brier": []}
    val_scores, samples = [], []
    offset = partial_val = 0
    for batch, pred in _predictions(model, val_set, device, args):
        paths = val_set.files[offset : offset + len(pred["loc"])]
        partial_val += require_future(batch["focal_fut_mask"], paths, "validation")
        metrics["brier"].append(
            brier_min_fde(
                pred["loc"], pred["pi_logits"], batch["focal_fut"], batch["focal_fut_mask"]
            )
        )
        for key, value in compute_forecasting_metrics(
            pred["loc"], batch["focal_fut"], batch["focal_fut_mask"]
        ).items():
            metrics[key].append(value)
        val_scores.append(calibrator.scores(pred, **batch))
        picked = [i for i in range(len(pred["loc"])) if offset + i in chosen]
        if picked:
            radii = calibrator.radii(pred, batch["agent_hist"], batch["agent_hist_mask"])
            samples += [
                {
                    "path": val_set.files[offset + i],
                    "loc": pred["loc"][i].numpy(),
                    "radii": radii[i],
                    "future": batch["focal_fut"][i].numpy(),
                    "mask": batch["focal_fut_mask"][i].numpy(),
                }
                for i in picked
            ]
        offset += len(pred["loc"])

    val_scores = np.concatenate(val_scores)
    merged = {key: torch.cat(values).double() for key, values in metrics.items()}
    return {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "training_split_verified": split_verified,
        "alpha": args.alpha,
        "n_calibration": len(scores),
        "n_validation": len(val_scores),
        "n_partial_future": {"calibration": partial_calib, "validation": partial_val},
        "conformal_quantile_q": q,
        "minADE6": merged["min_ade"].mean().item(),
        "minFDE6": merged["min_fde"].mean().item(),
        "MR6": merged["miss"].mean().item(),
        "brier-minFDE6": merged["brier"].mean().item(),
        # Fraction whose whole future lies inside the tube of at least one mode.
        "empirical_coverage": float((val_scores <= q).mean()),
        "planner": evaluate_planner(module, samples) if args.planner_samples else None,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    report = run(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    args.out_json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
