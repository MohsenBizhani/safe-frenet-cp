"""Train and validate HiVT-Lite on Argoverse 2, resumably.

Run from the repository root::

    python -m src.predictor.train --amp bf16

With the memory-mapped cache (``python -m src.data.build_cache``) and the daily
14:00–16:00 power outage in mind::

    python -m src.predictor.train --cache-dir cache --amp bf16 --save-dir runs/x ^
        --resume auto --stop-at 13:40 --checkpoint-minutes 20

``--resume auto`` continues from ``<save-dir>/last.pt`` (or ``last.prev.pt``) if one
exists and starts fresh otherwise, so the same command can be rerun every day.
Exit codes: 0 training finished, 3 stopped by ``--max-hours`` / ``--stop-at`` (rerun
the same command), anything else is an error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.data.cache_schema import HIVT_LITE_FIELDS
from src.data.cached_dataset import CachedSceneDataset, ResumableBatchSampler, identity_collate
from src.data.splits import DEFAULT_VAL_FINAL_CSV, val_final_overlap
from src.predictor.dataset import AV2MotionDataset
from src.predictor.hivt_lite import HiVTLite, HiVTLiteLoss
from src.predictor.hivt_lite_map import HiVTLiteMap, HiVTLiteMapLoss, batch_inputs
from src.predictor.timing import estimate_remaining, format_duration
from src.runtime.checkpoint import (
    CheckpointError,
    capture_rng_state,
    check_resume_compatible,
    config_hash,
    load_checkpoint,
    prev_path,
    restore_rng_state,
    save_checkpoint,
)
from src.runtime.timing import TimingLog, memory_snapshot, utc_timestamp
from src.uncertainty.sugeno_cp import SugenoWeighting

MISS_THRESHOLD_M = 2.0
MAX_GRAD_NORM = 5.0
CHECKPOINT_NAME = "best_hivt_lite.pt"
FINAL_NAME = "final.pt"
RESUME_NAME = "last.pt"
METRICS_NAME = "metrics.json"
TIMING_NAME = "timing.jsonl"
EXIT_STOPPED = 3
SUMMARY_EVERY_STEPS = 200
STOP_MARGIN_SECONDS = 30.0
# Flags that control how a run is executed, not what it computes. They may change
# between a stop and a resume without changing the config hash.
_EXECUTION_ONLY = frozenset(
    {
        "resume",
        "allow_config_change",
        "max_hours",
        "stop_at",
        "checkpoint_minutes",
        "max_steps_this_run",
        "num_workers",
        "timing_every",
        "save_dir",
    }
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HiVT-Lite on Argoverse 2.")
    parser.add_argument("--train-dir", type=Path, default=Path("dataset/train"))
    parser.add_argument("--val-dir", type=Path, default=Path("dataset/val"))
    parser.add_argument(
        "--train-csv",
        type=Path,
        help="CSV with a scenario_id column; train on those scenarios only",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        help="CSV with a scenario_id column; validate on those scenarios only",
    )
    parser.add_argument(
        "--val-final-csv",
        type=Path,
        default=DEFAULT_VAL_FINAL_CSV,
        help="locked final split; validating on any of its scenarios is refused",
    )
    parser.add_argument(
        "--allow-val-final",
        action="store_true",
        help="validate even if the validation set overlaps val_final (recorded in metrics.json)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="read the memory-mapped cache instead of Parquet (src.data.build_cache)",
    )
    parser.add_argument("--train-split", default="train_fit", help="cache split for training")
    parser.add_argument("--val-split", default="val_dev", help="cache split for validation")
    parser.add_argument("--model", choices=("hivt_lite", "hivt_lite_map"), default="hivt_lite")
    parser.add_argument(
        "--head",
        choices=("oriented", "isotropic"),
        default="oriented",
        help="hivt_lite_map: Laplace scales along the motion direction or the agent heading",
    )
    parser.add_argument(
        "--other-agent-weight", type=float, default=0.5, help="hivt_lite_map loss weight"
    )
    parser.add_argument(
        "--mode-query",
        choices=("add", "concat"),
        default="add",
        help="hivt_lite_map: add the mode embedding to the agent token, or concatenate them",
    )
    parser.add_argument(
        "--agent-neighbors",
        choices=("knn", "all_agents"),
        default="knn",
        help="hivt_lite_map fusion: agents attend to their nearest tokens, or to every "
        "agent plus their --agent-map-knn nearest map elements",
    )
    parser.add_argument("--agent-map-knn", type=int, default=32)
    parser.add_argument(
        "--decoder-knn",
        type=int,
        default=48,
        help="hivt_lite_map decoder tokens per agent; >= 32 + M means every valid token",
    )
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="micro-batches per optimizer step"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        help="AdamW weight decay; hivt_lite_map applies it to weight matrices only "
        "(default: 0.01 on every parameter, the torch AdamW default)",
    )
    parser.add_argument(
        "--train-subset-fraction",
        type=float,
        help="train on a fixed hash subset of the training split (cache only)",
    )
    parser.add_argument("--train-subset-seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--lr-schedule",
        choices=("epoch", "step"),
        default="epoch",
        help="epoch: cosine constant within each epoch (the original schedule); "
        "step: per-step linear warm-up then cosine",
    )
    parser.add_argument("--warmup-epochs", type=float, default=0.0)
    parser.add_argument(
        "--min-lr-ratio", type=float, default=0.0, help="final lr / peak lr for --lr-schedule step"
    )
    parser.add_argument(
        "--select",
        choices=("best_val", "last"),
        default="best_val",
        help=f"best_val writes {CHECKPOINT_NAME} at the best val minFDE6; "
        f"last writes {FINAL_NAME} after the last epoch",
    )
    parser.add_argument("--max-train-scenarios", type=int)
    parser.add_argument("--max-val-scenarios", type=int)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--amp",
        nargs="?",
        choices=("off", "fp16", "bf16"),
        const="fp16",
        default="off",
        help="mixed precision on CUDA; a bare --amp means fp16",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("checkpoints"),
        help="files from an earlier run in this directory are overwritten unless resuming",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        default="none",
        help="'none', 'auto' (continue from <save-dir>/last.pt if present) or a checkpoint path",
    )
    parser.add_argument("--allow-config-change", action="store_true")
    parser.add_argument("--max-hours", type=float, help="checkpoint and exit 3 before this")
    parser.add_argument("--stop-at", help="local time HH:MM; checkpoint and exit 3 before it")
    parser.add_argument("--checkpoint-minutes", type=float, default=20.0)
    parser.add_argument(
        "--timing-every", type=int, default=50, help="time GPU substages every N steps"
    )
    parser.add_argument("--max-steps-this-run", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    for name in (
        "epochs",
        "batch_size",
        "max_train_scenarios",
        "max_val_scenarios",
        "timing_every",
        "max_steps_this_run",
        "grad_accum",
        "agent_map_knn",
        "decoder_knn",
    ):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.num_workers < 0:
        parser.error("--num-workers must not be negative")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.warmup_epochs < 0 or not 0.0 <= args.min_lr_ratio <= 1.0:
        parser.error("--warmup-epochs must be >= 0 and --min-lr-ratio in [0, 1]")
    if args.train_subset_fraction is not None:
        if not 0.0 < args.train_subset_fraction <= 1.0:
            parser.error("--train-subset-fraction must lie in (0, 1]")
        if args.cache_dir is None:
            parser.error("--train-subset-fraction needs --cache-dir")
    if args.model == "hivt_lite_map" and args.cache_dir is None:
        parser.error("--model hivt_lite_map reads map fields from the cache: pass --cache-dir")
    if args.max_hours is not None and args.max_hours <= 0:
        parser.error("--max-hours must be positive")
    if args.checkpoint_minutes <= 0:
        parser.error("--checkpoint-minutes must be positive")
    if args.stop_at is not None:
        try:
            datetime.strptime(args.stop_at, "%H:%M")
        except ValueError:
            parser.error("--stop-at must be HH:MM (24-hour local time)")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices


def read_scenario_ids(csv_path: Path) -> list[str]:
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "scenario_id" not in (reader.fieldnames or []):
            raise ValueError(f"{csv_path} has no scenario_id column")
        ids = [row["scenario_id"] for row in reader]
    if not ids:
        raise ValueError(f"{csv_path} lists no scenarios")
    return ids


def _dataset_ids(dataset) -> list[str]:
    if hasattr(dataset, "scenario_ids"):
        return dataset.scenario_ids()
    return [path.stem.removeprefix("scenario_") for path in dataset.files]


def check_validation_split(val_set, val_final_csv: Path, allow_val_final: bool = False) -> None:
    """Refuse to validate on scenarios of the locked ``val_final`` split.

    ``val_set`` is an ``AV2MotionDataset`` (or anything with ``files``) or a
    ``CachedSceneDataset``. Does nothing when ``val_final_csv`` does not exist. With
    ``allow_val_final`` the overlap is only reported; the flag is saved in ``metrics.json``.
    """
    ids = _dataset_ids(val_set)
    shared = val_final_overlap(ids, val_final_csv)
    if not shared:
        return
    message = (
        f"{len(shared)} of {len(ids)} validation scenarios are in the locked split "
        f"{val_final_csv}, for example {min(shared)}. Pass --val-csv splits/val_dev.csv"
    )
    if not allow_val_final:
        raise ValueError(message + ", or --allow-val-final to override.")
    print(f"WARNING: {message}; continuing because of --allow-val-final.")


def compute_forecasting_metrics(
    loc: Tensor,
    focal_fut: Tensor,
    focal_fut_mask: Tensor,
    miss_threshold: float = MISS_THRESHOLD_M,
) -> dict[str, Tensor]:
    """Per-scenario minADE, minFDE and miss flag over the K modes.

    Args:
        loc: [B, K, T, 2] predicted positions.
        focal_fut: [B, T, 2] ground truth.
        focal_fut_mask: bool [B, T].

    The two minima are taken independently, so they may come from different
    modes. FDE is measured at each scenario's last valid step. Scenarios without
    any valid step are dropped, so each returned tensor has one entry per
    remaining scenario.
    """
    mask = focal_fut_mask.bool()
    keep = mask.any(dim=1)
    loc, mask = loc[keep].float(), mask[keep]
    target = focal_fut[keep].float()
    target = torch.where(mask.unsqueeze(-1), target, 0.0)

    dist = torch.linalg.vector_norm(loc - target.unsqueeze(1), dim=-1)  # [B, K, T]
    valid = mask.unsqueeze(1)
    ade = torch.where(valid, dist, 0.0).sum(dim=-1) / mask.sum(dim=-1, keepdim=True)

    steps = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, steps, -1).amax(dim=1)
    fde = dist.gather(2, last[:, None, None].expand(-1, dist.shape[1], 1)).squeeze(2)

    min_fde = fde.amin(dim=1)
    return {"min_ade": ade.amin(dim=1), "min_fde": min_fde, "miss": min_fde > miss_threshold}


def _to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _autocast(device: torch.device, amp: str) -> torch.amp.autocast:
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.amp.autocast(device.type, dtype=dtype, enabled=amp != "off")


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: str, forward=None
) -> dict[str, float]:
    """Return minADE6, minFDE6 and MR6 averaged over scenarios.

    ``forward(model, batch)`` runs the model; by default ``model(agent_hist, agent_hist_mask)``.
    """
    model.eval()
    results: dict[str, list[Tensor]] = {"min_ade": [], "min_fde": [], "miss": []}
    for batch in loader:
        batch = _to_device(batch, device)
        with _autocast(device, amp):
            if forward is None:
                pred = model(batch["agent_hist"], batch["agent_hist_mask"])
            else:
                pred = forward(model, batch)
        metrics = compute_forecasting_metrics(
            pred["loc"], batch["focal_fut"], batch["focal_fut_mask"]
        )
        for key, value in metrics.items():
            results[key].append(value.cpu())

    merged = {key: torch.cat(values).double() for key, values in results.items()}
    if merged["min_fde"].numel() == 0:
        raise RuntimeError("no validation scenario has a valid future step")
    return {
        "minADE6": merged["min_ade"].mean().item(),
        "minFDE6": merged["min_fde"].mean().item(),
        "MR6": merged["miss"].mean().item(),
    }


# -- schedule and time limits -----------------------------------------------------


def lr_factor(args: argparse.Namespace, epoch: int, batch: int, batches_per_epoch: int) -> float:
    """Learning-rate multiplier for ``batch`` (0-based) of ``epoch`` (1-based).

    ``epoch`` reproduces the original ``CosineAnnealingLR(T_max=epochs)`` stepped once
    per epoch. Both schedules depend only on the position, so a resumed run gets
    exactly the same learning rates.
    """
    if args.lr_schedule == "epoch":
        return 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / args.epochs))
    total = args.epochs * batches_per_epoch
    position = (epoch - 1) * batches_per_epoch + batch
    warmup = args.warmup_epochs * batches_per_epoch
    if position < warmup:
        return (position + 1) / warmup
    progress = (position - warmup) / max(total - warmup - 1, 1)  # the last step reaches floor
    floor = args.min_lr_ratio
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def compute_deadline(
    max_hours: float | None, stop_at: str | None, start: float, now: datetime | None = None
) -> float | None:
    """The earliest stop time as a ``time.perf_counter`` value, or None.

    ``stop_at`` is the next occurrence of that local wall-clock time (today if it
    is still ahead, otherwise tomorrow).
    """
    deadlines = []
    if max_hours is not None:
        deadlines.append(start + max_hours * 3600.0)
    if stop_at is not None:
        now = now or datetime.now()
        clock = datetime.strptime(stop_at, "%H:%M")
        target = now.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        deadlines.append(start + (target - now).total_seconds())
    return min(deadlines) if deadlines else None


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _write_json_atomic(path: Path, obj) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp_path.replace(path)


# -- models ---------------------------------------------------------------------------

TARGET_FIELDS = ("focal_fut", "focal_fut_mask", "agent_fut", "agent_fut_mask")


def build_model(args: argparse.Namespace) -> tuple[nn.Module, nn.Module]:
    if args.model == "hivt_lite":
        return HiVTLite(), HiVTLiteLoss()
    model = HiVTLiteMap(
        head=args.head,
        mode_query=args.mode_query,
        agent_neighbors=args.agent_neighbors,
        agent_map_knn=args.agent_map_knn,
        decoder_knn=args.decoder_knn,
    )
    return model, HiVTLiteMapLoss(other_weight=args.other_agent_weight)


def model_fields(args: argparse.Namespace) -> tuple[str, ...]:
    if args.model == "hivt_lite":
        return HIVT_LITE_FIELDS
    return (*HiVTLiteMap.input_keys, *TARGET_FIELDS)


def model_config(model: nn.Module) -> dict:
    return dict(getattr(model, "config", {}))


def forward_batch(model: nn.Module, batch: dict) -> dict:
    """Run either model on a batch dict, reading only its input fields."""
    if isinstance(model, HiVTLiteMap):
        args, kwargs = batch_inputs(batch)
        return model(*args, **kwargs)
    return model(batch["agent_hist"], batch["agent_hist_mask"])


def loss_batch(criterion: nn.Module, pred: dict, batch: dict) -> dict:
    if isinstance(criterion, HiVTLiteMapLoss):
        return criterion(pred, batch["agent_fut"], batch["agent_fut_mask"])
    return criterion(pred, batch["focal_fut"], batch["focal_fut_mask"])


def build_optimizer(args: argparse.Namespace, model: nn.Module) -> torch.optim.Optimizer:
    if args.model == "hivt_lite":
        kwargs = {} if args.weight_decay is None else {"weight_decay": args.weight_decay}
        return torch.optim.AdamW(model.parameters(), lr=args.lr, **kwargs)
    decay = 0.01 if args.weight_decay is None else args.weight_decay
    no_decay_modules = (nn.LayerNorm, nn.Embedding)
    skip = set()
    for module in model.modules():
        if isinstance(module, no_decay_modules):
            skip.update(id(p) for p in module.parameters(recurse=False))
    groups = {"decay": [], "no_decay": []}
    for name, param in model.named_parameters():
        plain = (
            param.dim() < 2
            or id(param) in skip
            or name.endswith(("mode_embed", "summary_token", "time_embed", "freqs"))
        )
        groups["no_decay" if plain else "decay"].append(param)
    return torch.optim.AdamW(
        [
            {"params": groups["decay"], "weight_decay": decay},
            {"params": groups["no_decay"], "weight_decay": 0.0},
        ],
        lr=args.lr,
    )


def subset_rows(scenario_ids: Sequence[str], fraction: float, seed: int) -> list[int]:
    """Rows whose id hashes below ``fraction`` (independent of order and other ids)."""
    rows = []
    for row, scenario_id in enumerate(scenario_ids):
        digest = hashlib.sha256(f"{seed}:{scenario_id}".encode()).digest()
        if int.from_bytes(digest[:8], "big") / 2**64 < fraction:
            rows.append(row)
    return rows


# -- data ---------------------------------------------------------------------------


def build_datasets(args: argparse.Namespace):
    """Train and validation datasets plus the cache manifest hash (None for Parquet)."""
    if args.cache_dir is None:
        val_ids = read_scenario_ids(args.val_csv) if args.val_csv else None
        train_ids = read_scenario_ids(args.train_csv) if args.train_csv else None
        train_set = AV2MotionDataset(
            args.train_dir, scenario_ids=train_ids, max_scenarios=args.max_train_scenarios
        )
        val_set = AV2MotionDataset(
            args.val_dir, scenario_ids=val_ids, max_scenarios=args.max_val_scenarios
        )
        return train_set, val_set, None

    fields = model_fields(args)
    train_set = CachedSceneDataset(args.cache_dir, args.train_split, fields=fields)
    val_set = CachedSceneDataset(args.cache_dir, args.val_split, fields=fields)
    ids_csv = Path(train_set.manifest["ids_csv"])
    if args.train_csv is None:
        # Recorded in metrics.json, where eval_sugeno_cp.py checks the training split.
        args.train_csv = ids_csv
    elif read_scenario_ids(args.train_csv) != train_set.scenario_ids():
        raise ValueError(f"--train-csv {args.train_csv} does not match cache split {ids_csv}")
    if args.val_csv is not None and read_scenario_ids(args.val_csv) != val_set.scenario_ids():
        raise ValueError(f"--val-csv {args.val_csv} does not match cache split {args.val_split}")
    cache_hash = config_hash({"train": train_set.manifest_sha256, "val": val_set.manifest_sha256})
    return train_set, val_set, cache_hash


def _rows(dataset, limit: int | None, args=None) -> int | list[int]:
    rows = list(range(len(dataset)))
    if args is not None and args.train_subset_fraction is not None:
        rows = subset_rows(
            dataset.scenario_ids(), args.train_subset_fraction, args.train_subset_seed
        )
    if limit is not None:
        rows = rows[:limit]
    return len(dataset) if len(rows) == len(dataset) else rows


def build_loader(dataset, sampler: ResumableBatchSampler, args, device) -> DataLoader:
    cached = isinstance(dataset, CachedSceneDataset)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=identity_collate if cached else None,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        # A private generator: creating an iterator must not consume the global RNG,
        # or a resumed run would diverge from an uninterrupted one.
        generator=torch.Generator().manual_seed(args.seed),
    )


# -- training -----------------------------------------------------------------------


class _Stop(Exception):
    """Raised inside the epoch loop when the time or step limit is reached."""


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    process_start = time.perf_counter()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp
    if device.type == "cpu":
        print("CUDA is not available; running on CPU.")
        if amp != "off":
            print("Mixed precision is disabled on CPU.")
            amp = "off"

    train_set, val_set, cache_hash = build_datasets(args)
    check_validation_split(val_set, args.val_final_csv, args.allow_val_final)
    train_sampler = ResumableBatchSampler(
        _rows(train_set, args.max_train_scenarios, args), args.batch_size, seed=args.seed
    )
    val_sampler = ResumableBatchSampler(
        _rows(val_set, args.max_val_scenarios), args.batch_size, shuffle=False
    )
    train_loader = build_loader(train_set, train_sampler, args, device)
    val_loader = build_loader(val_set, val_sampler, args, device)
    batches_per_epoch = train_sampler.batches_per_epoch()
    print(
        f"pid={os.getpid()} device={device} amp={amp} train={len(train_sampler.rows)} "
        f"val={len(val_sampler.rows)} cache={'on' if cache_hash else 'off'}"
    )

    model, criterion = build_model(args)
    model.to(device)
    optimizer = build_optimizer(args, model)
    print(f"model={args.model} parameters={sum(p.numel() for p in model.parameters())}")
    # Loss scaling is only needed for fp16.
    scaler = torch.amp.GradScaler(device.type, enabled=amp == "fp16")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_hash = config_hash({k: v for k, v in config.items() if k not in _EXECUTION_ONLY})
    log = {"args": config, "device": device.type, "amp": amp, "history": [], "sessions": []}

    progress = {
        "epoch": 1,
        "next_batch": 0,
        "global_step": 0,
        "best_fde": math.inf,
        "epoch_totals": {"loss": 0.0, "reg_loss": 0.0, "cls_loss": 0.0},
        "epoch_scenarios": 0,
        "epoch_seconds": 0.0,
        "train_seconds": 0.0,
    }
    resumed_from = _maybe_resume(
        args, model, optimizer, scaler, progress, log, run_hash, cache_hash
    )
    log["args"] = config
    log["sessions"].append(
        {
            "started": utc_timestamp(),
            "resumed_from": resumed_from,
            "epoch": progress["epoch"],
            "next_batch": progress["next_batch"],
        }
    )
    if progress["epoch"] > args.epochs:
        print(f"training already finished ({args.epochs} epochs); nothing to do")
        return 0

    timing = TimingLog(args.save_dir / TIMING_NAME, run_id=f"train:{run_hash[:12]}")
    deadline = compute_deadline(args.max_hours, args.stop_at, process_start)
    session_start = time.perf_counter()
    session = {"steps": 0, "last_save": session_start, "save_seconds": 0.0}
    seconds_before_session = progress["train_seconds"]
    step_times: list[float] = []

    def elapsed() -> float:
        """Wall-clock training time over all sessions, evaluation included."""
        return seconds_before_session + time.perf_counter() - session_start

    def save_resume(epoch: int, next_batch: int) -> None:
        start = time.perf_counter()
        progress["train_seconds"] = elapsed()
        state = {
            "model_name": args.model,
            "model_config": model_config(model),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": {
                "schedule": args.lr_schedule,
                "epoch": epoch,
                "next_batch": next_batch,
                "batches_per_epoch": batches_per_epoch,
            },
            "scaler_state_dict": scaler.state_dict(),
            **{k: v for k, v in progress.items() if k not in ("epoch", "next_batch")},
            "epoch": epoch,
            "next_batch": next_batch,
            "sampler_seed": args.seed,
            "rng": capture_rng_state(),
            "sugeno_consequents": list(SugenoWeighting().consequents),
            "config_hash": run_hash,
            "cache_manifest_sha256": cache_hash,
            "git_commit": _git_commit(),
            "log": log,
        }
        save_checkpoint(state, args.save_dir / RESUME_NAME, timing_log=timing)
        timing.fsync()
        session["last_save"] = time.perf_counter()
        session["save_seconds"] = session["last_save"] - start

    def should_stop() -> bool:
        if args.max_steps_this_run is not None and session["steps"] >= args.max_steps_this_run:
            return True
        if deadline is None:
            return False
        recent = step_times[-50:]
        # step_times holds micro-batches; an optimizer step takes grad_accum of them.
        step_estimate = args.grad_accum * sum(recent) / len(recent) if recent else 0.0
        needed = step_estimate + session["save_seconds"] + STOP_MARGIN_SECONDS
        return time.perf_counter() + needed >= deadline

    exit_code = 0
    try:
        start_epoch = progress["epoch"]
        for epoch in range(start_epoch, args.epochs + 1):
            start_batch = progress["next_batch"] if epoch == start_epoch else 0
            if epoch != start_epoch:
                progress.update(
                    epoch_totals={key: 0.0 for key in progress["epoch_totals"]},
                    epoch_scenarios=0,
                    epoch_seconds=0.0,
                )
            train_sampler.set_epoch(epoch, start_batch=start_batch)
            epoch_start = time.perf_counter() - progress["epoch_seconds"]
            lr = args.lr * lr_factor(args, epoch, 0, batches_per_epoch)
            model.train()

            last_tick = time.perf_counter()
            accum = args.grad_accum
            for batch_index, batch in enumerate(train_loader, start=start_batch):
                timing.add("train", "data_wait", time.perf_counter() - last_tick)
                group_start = batch_index - batch_index % accum
                group_size = min(accum, batches_per_epoch - group_start)
                first, final = (
                    batch_index == group_start,
                    batch_index - group_start + 1 == group_size,
                )
                # Stops and saves happen only between optimizer steps.
                if first and should_stop():
                    raise _Stop(epoch, batch_index)
                step_start = time.perf_counter()
                if first:
                    optimizer.zero_grad(set_to_none=True)
                    for group in optimizer.param_groups:
                        group["lr"] = args.lr * lr_factor(
                            args, epoch, batch_index, batches_per_epoch
                        )
                timed = progress["global_step"] % args.timing_every == 0
                _micro_step(
                    batch,
                    model,
                    criterion,
                    scaler,
                    device,
                    amp,
                    progress,
                    timing,
                    timed,
                    group_size,
                )
                if final:
                    _optimizer_step(model, optimizer, scaler, progress, timing, timed)
                    session["steps"] += 1
                now = time.perf_counter()
                step_times.append(now - step_start)
                timing.add("train", "step_total", now - step_start)
                progress["next_batch"] = batch_index + 1
                progress["epoch_seconds"] = now - epoch_start
                if progress["global_step"] % SUMMARY_EVERY_STEPS == 0:
                    timing.flush_summaries(epoch=epoch, step=progress["global_step"])
                    timing.write_memory(epoch=epoch, step=progress["global_step"])
                if final and now - session["last_save"] >= args.checkpoint_minutes * 60.0:
                    save_resume(epoch, batch_index + 1)
                last_tick = time.perf_counter()

            if progress["epoch_scenarios"] == 0:
                raise RuntimeError("no training scenario has a valid future step")
            train_losses = {
                key: value / progress["epoch_scenarios"]
                for key, value in progress["epoch_totals"].items()
            }
            with timing.span("eval", "inference"):
                val_metrics = evaluate(model, val_loader, device, amp, forward_batch)
            epoch_seconds = time.perf_counter() - epoch_start
            _end_of_epoch(
                args,
                epoch,
                lr,
                train_losses,
                val_metrics,
                model,
                optimizer,
                progress,
                log,
                epoch_seconds,
                max(elapsed(), epoch_seconds),
            )
            timing.flush_summaries(epoch=epoch, step=progress["global_step"])
            timing.write_memory(epoch=epoch, step=progress["global_step"])
            progress["epoch"] = epoch + 1
            progress["next_batch"] = 0
            save_resume(epoch + 1, 0)

        if args.select == "last":
            last = {k: log["history"][-1][k] for k in ("minADE6", "minFDE6", "MR6")}
            _save_eval_checkpoint(args.save_dir / FINAL_NAME, model, optimizer, args.epochs, last)
    except _Stop as stop:
        epoch, next_batch = stop.args
        progress["epoch"], progress["next_batch"] = epoch, next_batch
        save_resume(epoch, next_batch)
        print(
            f"stopped before epoch {epoch} batch {next_batch} "
            f"(time or step limit); rerun with --resume auto to continue",
            flush=True,
        )
        exit_code = EXIT_STOPPED
    finally:
        timing.close()
    return exit_code


def _micro_step(batch, model, criterion, scaler, device, amp, progress, timing, timed, group):
    """Forward and backward of one micro-batch; gradients are divided by the group size."""
    with timing.cuda_span("train", "h2d", enabled=timed):
        batch = _to_device(batch, device)
    count = int(batch["focal_fut_mask"].any(dim=1).sum())
    if count == 0:
        return
    with _autocast(device, amp):
        with timing.cuda_span("train", "forward", enabled=timed):
            pred = forward_batch(model, batch)
        with timing.cuda_span("train", "loss", enabled=timed):
            losses = loss_batch(criterion, pred, batch)
    if not torch.isfinite(losses["loss"]):
        raise FloatingPointError("training loss is not finite; try --amp bf16 or --amp off")
    with timing.cuda_span("train", "backward", enabled=timed):
        scaler.scale(losses["loss"] / group).backward()
    for key in progress["epoch_totals"]:
        progress["epoch_totals"][key] += losses[key].item() * count
    progress["epoch_scenarios"] += count


def _optimizer_step(model, optimizer, scaler, progress, timing, timed):
    with timing.cuda_span("train", "optimizer", enabled=timed):
        scaler.unscale_(optimizer)  # so that clipping sees the true gradient norm
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
        scaler.step(optimizer)
        scaler.update()
    progress["global_step"] += 1


def _save_eval_checkpoint(path: Path, model, optimizer, epoch: int, val_metrics: dict) -> None:
    """The checkpoint format read by eval_sugeno_cp.py (unchanged keys for HiVT-Lite).

    Other models also store ``model_name`` and ``model_config``.
    """
    tmp_path = path.with_name(path.name + ".tmp")
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_metrics": val_metrics,
    }
    if isinstance(model, HiVTLiteMap):
        state.update(model_name="hivt_lite_map", model_config=model_config(model))
    torch.save(state, tmp_path)
    tmp_path.replace(path)


def best_checkpoint_name(model_name: str) -> str:
    return CHECKPOINT_NAME if model_name == "hivt_lite" else f"best_{model_name}.pt"


def _end_of_epoch(
    args,
    epoch,
    lr,
    train_losses,
    val_metrics,
    model,
    optimizer,
    progress,
    log,
    epoch_seconds,
    elapsed_seconds,
):
    if args.select == "best_val" and val_metrics["minFDE6"] < progress["best_fde"]:
        progress["best_fde"] = val_metrics["minFDE6"]
        path = args.save_dir / best_checkpoint_name(args.model)
        _save_eval_checkpoint(path, model, optimizer, epoch, val_metrics)

    eta_seconds = estimate_remaining(elapsed_seconds, epoch, args.epochs)
    memory = memory_snapshot()
    log["history"].append(
        {
            "epoch": epoch,
            "lr": lr,
            **{f"train_{key}": value for key, value in train_losses.items()},
            **val_metrics,
            "epoch_seconds": epoch_seconds,
            "elapsed_seconds": elapsed_seconds,
            "eta_seconds": eta_seconds,
            **(memory or {}),
        }
    )
    _write_json_atomic(args.save_dir / METRICS_NAME, log)
    print(
        f"epoch {epoch}/{args.epochs} lr={lr:.2e} loss={train_losses['loss']:.4f} "
        f"minADE6={val_metrics['minADE6']:.3f} minFDE6={val_metrics['minFDE6']:.3f} "
        f"MR6={val_metrics['MR6']:.3f} time={epoch_seconds:.1f}s "
        f"elapsed={format_duration(elapsed_seconds)} eta={format_duration(eta_seconds)}",
        flush=True,  # so that redirected logs show progress as it happens
    )


def _maybe_resume(args, model, optimizer, scaler, progress, log, run_hash, cache_hash):
    """Restore state for ``--resume``; returns the checkpoint path used, or None."""
    if args.resume == "none":
        return None
    path = args.save_dir / RESUME_NAME if args.resume == "auto" else Path(args.resume)
    if args.resume == "auto" and not path.exists() and not prev_path(path).exists():
        print(f"no checkpoint in {args.save_dir}; starting a new run")
        return None
    try:
        state, used = load_checkpoint(path, map_location="cpu")
    except CheckpointError as error:
        raise SystemExit(f"cannot resume: {error}") from error
    check_resume_compatible(state, run_hash, cache_hash, args.allow_config_change)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scaler.load_state_dict(state["scaler_state_dict"])
    for key in progress:
        progress[key] = state[key]
    log.update({k: v for k, v in state["log"].items() if k != "args"})
    restore_rng_state(state["rng"])
    print(
        f"resumed from {used}: epoch {progress['epoch']} batch {progress['next_batch']} "
        f"(step {progress['global_step']})"
    )
    return str(used)


if __name__ == "__main__":
    sys.exit(main())
