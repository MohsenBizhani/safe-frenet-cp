"""Batch-1 latency of the planning pipeline, per stage (requirements.md R5.4).

One call plans one scenario: ``cache_read`` (memory-mapped row, warm page cache),
``h2d``, ``forward`` (CUDA-synchronized), ``d2h``, ``calibrate`` (Sugeno weight and
planner-frame core boxes), ``boxes`` (``ObstacleBox`` construction) and ``plan`` (C++
planner). Reported as p50 / p95 / p99 over ``--calls`` calls after ``--warmup``
discarded calls. The conformal quantile comes from the planner study of the same
checkpoint. Nothing here evaluates quality, and ``val_final`` is refused.

Run from the repository root (close other GPU applications first)::

    python scripts/latency_report.py --checkpoint runs/m2b_map_focal/final.pt ^
        --study-report runs/m3b_map_focal/report.json --cache-dir cache
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_predictions import load_model
from src.data.cached_dataset import CachedSceneDataset
from src.planner.frenet_wrapper import FrenetPlannerWrapper, load_planner
from src.predictor.hivt_lite_map import HiVTLiteMap
from src.predictor.train import forward_batch
from src.runtime.checkpoint import atomic_write_bytes, atomic_write_json, file_sha256
from src.runtime.timing import TimingLog, utc_timestamp
from src.uncertainty import planner_study as study
from src.uncertainty.cp_variants import planner_geometry
from src.uncertainty.frenet_np import straight_reference
from src.uncertainty.sugeno_cp import SugenoWeighting, context_features

STAGES = ("cache_read", "h2d", "forward", "d2h", "calibrate", "boxes", "plan")
PERCENTILES = (50, 95, 99)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-stage batch-1 latency.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--study-report", type=Path, required=True, help="report.json of this checkpoint's study"
    )
    parser.add_argument("--arm", default=study.PRIMARY_ARM, help="a PN arm of the study")
    parser.add_argument("--alpha", type=float, default=study.PRIMARY_ALPHA)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--split", default="val_dev")
    parser.add_argument("--calls", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--amp", choices=("off", "bf16"), default="off")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/latency"))
    args = parser.parse_args(argv)
    if args.split == "val_final":
        parser.error("val_final is locked; measure latency on val_dev")
    if args.calls < 1 or args.warmup < 0:
        parser.error("--calls must be >= 1 and --warmup >= 0")
    if study.parse_arm(args.arm)[0] != "PN":
        parser.error("--arm must be a planner-native (PN) arm")
    return args


def read_quantile(report_path: Path, checkpoint_sha: str, arm: str, alpha: float) -> float:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError(f"{report_path} was computed for a different checkpoint")
    label = f"{arm}@{alpha}"
    if label not in report["arms"]:
        raise KeyError(f"{report_path} has no arm {label}")
    return float(report["arms"][label]["q"])


def pick_rows(cache_dir: Path, split: str, count: int, seed: int) -> np.ndarray:
    """``count`` rows with an AV (the planner's ego), drawn without replacement if possible."""
    flags = CachedSceneDataset(cache_dir, split, fields=("ego_valid",))
    valid = np.flatnonzero(
        flags.__getitems__(list(range(len(flags))))["ego_valid"].numpy().astype(bool)
    )
    if not valid.size:
        raise ValueError(f"{flags.root} has no scenario with an AV state")
    rng = np.random.default_rng(seed)
    return rng.choice(valid, size=count, replace=count > valid.size)


def environment(device: torch.device) -> dict:
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }


class _Clock:
    """Wall-clock laps in milliseconds; waits for the GPU before each reading."""

    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self.last = self._now()

    def _now(self) -> float:
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def lap(self) -> float:
        now = self._now()
        elapsed, self.last = (now - self.last) * 1000.0, now
        return elapsed


def model_keys(model) -> tuple[str, ...]:
    """The batch fields the model reads."""
    if isinstance(model, HiVTLiteMap):
        return HiVTLiteMap.input_keys
    return ("agent_hist", "agent_hist_mask")


def measure(args, model, module, dataset, rows, quantile, device) -> tuple[np.ndarray, dict]:
    """[calls, stages] milliseconds and the planner outcomes of the timed calls."""
    keys = model_keys(model)
    weighting = study.parse_arm(args.arm)[2]
    sugeno = SugenoWeighting()
    times = np.empty((len(rows), len(STAGES)))
    feasible, obstacles_per_call = [], []
    for call, row in enumerate(rows):
        clock = _Clock(device)
        batch = dataset.__getitems__([int(row)])
        lap = [clock.lap()]  # cache_read
        inputs = {k: batch[k].to(device) for k in keys}
        lap.append(clock.lap())  # h2d
        with (
            torch.inference_mode(),
            torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp == "bf16"),
        ):
            pred = forward_batch(model, inputs)
        lap.append(clock.lap())  # forward
        loc = pred["loc"][0].float().cpu().numpy()
        scale = pred["scale"][0].float().cpu().numpy()
        if "scale_axes" in pred:
            axes = pred["scale_axes"][0].float().cpu().numpy()
        else:
            axes = np.zeros_like(loc)
            axes[..., 0] = 1.0
        lap.append(clock.lap())  # d2h
        ego = batch["ego_state"][0].numpy().astype(np.float64)
        weight = 1.0
        if weighting == "sugeno":
            features = context_features(
                batch["agent_hist"].numpy(), batch["agent_hist_mask"].numpy()
            )
            weight = float(sugeno(features)[0])
        reference = straight_reference(ego)
        core = planner_geometry(loc, scale, axes, reference).boxes(weight, quantile)
        lap.append(clock.lap())  # calibrate
        wrapper = FrenetPlannerWrapper(reference, module=module)
        boxes = wrapper.obstacles_from_frenet_boxes(
            core.reshape(-1, 6), half_length=study.HALF_LENGTH_M, half_width=study.HALF_WIDTH_M
        )
        lap.append(clock.lap())  # boxes
        out = wrapper.plan(tuple(float(v) for v in ego), boxes)
        lap.append(clock.lap())  # plan
        times[call] = lap
        feasible.append(out.feasible)
        obstacles_per_call.append(len(boxes))
    keep = slice(args.warmup, None)
    outcomes = {
        "feasible_rate": float(np.mean(feasible[keep])),
        "mean_obstacle_boxes": float(np.mean(obstacles_per_call[keep])),
    }
    return times[keep], outcomes


def summarize(times: np.ndarray) -> dict:
    columns = {name: times[:, i] for i, name in enumerate(STAGES)}
    columns["total"] = times.sum(axis=1)
    return {
        name: {
            **{f"p{p}_ms": float(np.percentile(values, p)) for p in PERCENTILES},
            "mean_ms": float(values.mean()),
            "max_ms": float(values.max()),
        }
        for name, values in columns.items()
    }


def markdown_report(report: dict) -> str:
    env = report["environment"]
    lines = [
        f"# Latency: {report['checkpoint']}",
        "",
        (
            f"Batch 1, {report['calls']} calls after {report['warmup']} warm-up calls, "
            f"precision {report['precision']}, {env['device']}, {env['platform']}."
        ),
        "",
        "| stage | p50 ms | p95 ms | p99 ms | mean ms | max ms |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in report["stages"].items():
        lines.append(
            f"| {name} | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | {s['p99_ms']:.2f} | "
            f"{s['mean_ms']:.2f} | {s['max_ms']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    checkpoint_sha = file_sha256(args.checkpoint)
    quantile = read_quantile(args.study_report, checkpoint_sha, args.arm, args.alpha)
    module = load_planner()
    model, _ = load_model(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    fields = (*model_keys(model), "ego_state")
    dataset = CachedSceneDataset(args.cache_dir, args.split, fields=fields)
    rows = pick_rows(args.cache_dir, args.split, args.warmup + args.calls, args.seed)
    dataset.__getitems__(rows.tolist())  # pull the rows into the page cache

    times, outcomes = measure(args, model, module, dataset, rows, quantile, device)
    report = {
        "created": utc_timestamp(),
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": checkpoint_sha,
        "split": args.split,
        "arm": f"{args.arm}@{args.alpha}",
        "quantile": quantile,
        "calls": args.calls,
        "warmup": args.warmup,
        "precision": "bf16" if args.amp == "bf16" else "float32",
        "parameters": sum(p.numel() for p in model.parameters()),
        "environment": environment(device),
        **outcomes,
        "stages": summarize(times),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"latency_{checkpoint_sha[:16]}"
    atomic_write_json(args.out_dir / f"{stem}.json", report)
    text = markdown_report(report)
    atomic_write_bytes(args.out_dir / f"{stem}.md", text.encode("utf-8"))
    with TimingLog(args.out_dir / "timing.jsonl", run_id=f"latency:{checkpoint_sha[:12]}") as log:
        for i, stage in enumerate(STAGES):
            for value in times[:, i]:
                log.add("latency", stage, value / 1000.0)
        log.flush_summaries(calls=args.calls)
    print(text)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
