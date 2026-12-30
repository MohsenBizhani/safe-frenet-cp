"""Train and validate HiVT-Lite on Argoverse 2.

Run from the repository root::

    python -m src.predictor.train --amp bf16
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.data.splits import DEFAULT_VAL_FINAL_CSV, val_final_overlap
from src.predictor.dataset import AV2MotionDataset
from src.predictor.hivt_lite import HiVTLite, HiVTLiteLoss
from src.predictor.timing import estimate_remaining, format_duration

MISS_THRESHOLD_M = 2.0
MAX_GRAD_NORM = 5.0
CHECKPOINT_NAME = "best_hivt_lite.pt"
METRICS_NAME = "metrics.json"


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
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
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
        help="files from an earlier run in this directory are overwritten",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    for name in ("epochs", "batch_size", "max_train_scenarios", "max_val_scenarios"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.num_workers < 0:
        parser.error("--num-workers must not be negative")
    if args.lr <= 0:
        parser.error("--lr must be positive")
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


def check_validation_split(
    val_set: AV2MotionDataset, val_final_csv: Path, allow_val_final: bool = False
) -> None:
    """Refuse to validate on scenarios of the locked ``val_final`` split.

    Does nothing when ``val_final_csv`` does not exist. With ``allow_val_final``
    the overlap is only reported; the flag itself is saved in ``metrics.json``.
    """
    ids = [path.stem.removeprefix("scenario_") for path in val_set.files]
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


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: HiVTLiteLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: str,
) -> dict[str, float]:
    """Return the loss terms averaged over scenarios that have a future."""
    model.train()
    totals = {"loss": 0.0, "reg_loss": 0.0, "cls_loss": 0.0}
    num_scenarios = 0
    for batch in loader:
        batch = _to_device(batch, device)
        count = int(batch["focal_fut_mask"].any(dim=1).sum())
        if count == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            pred = model(batch["agent_hist"], batch["agent_hist_mask"])
            losses = criterion(pred, batch["focal_fut"], batch["focal_fut_mask"])
        if not torch.isfinite(losses["loss"]):
            raise FloatingPointError("training loss is not finite; try --amp bf16 or --amp off")

        scaler.scale(losses["loss"]).backward()
        scaler.unscale_(optimizer)  # so that clipping sees the true gradient norm
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)
        scaler.step(optimizer)
        scaler.update()

        for key in totals:
            totals[key] += losses[key].item() * count
        num_scenarios += count

    if num_scenarios == 0:
        raise RuntimeError("no training scenario has a valid future step")
    return {key: value / num_scenarios for key, value in totals.items()}


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: str
) -> dict[str, float]:
    """Return minADE6, minFDE6 and MR6 averaged over scenarios."""
    model.eval()
    results: dict[str, list[Tensor]] = {"min_ade": [], "min_fde": [], "miss": []}
    for batch in loader:
        batch = _to_device(batch, device)
        with _autocast(device, amp):
            pred = model(batch["agent_hist"], batch["agent_hist_mask"])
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


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp
    if device.type == "cpu":
        print("CUDA is not available; running on CPU.")
        if amp != "off":
            print("Mixed precision is disabled on CPU.")
            amp = "off"

    val_ids = read_scenario_ids(args.val_csv) if args.val_csv else None
    train_ids = read_scenario_ids(args.train_csv) if args.train_csv else None
    train_set = AV2MotionDataset(
        args.train_dir, scenario_ids=train_ids, max_scenarios=args.max_train_scenarios
    )
    val_set = AV2MotionDataset(
        args.val_dir, scenario_ids=val_ids, max_scenarios=args.max_val_scenarios
    )
    check_validation_split(val_set, args.val_final_csv, args.allow_val_final)
    print(f"device={device} amp={amp} train={len(train_set)} val={len(val_set)}")

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        **loader_kwargs,
    )
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    model = HiVTLite().to(device)
    criterion = HiVTLiteLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # Loss scaling is only needed for fp16.
    scaler = torch.amp.GradScaler(device.type, enabled=amp == "fp16")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    log = {"args": config, "device": device.type, "amp": amp, "history": []}
    best_fde = math.inf

    training_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_losses = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp
        )
        val_metrics = evaluate(model, val_loader, device, amp)
        scheduler.step()

        if val_metrics["minFDE6"] < best_fde:
            best_fde = val_metrics["minFDE6"]
            tmp_path = args.save_dir / f"{CHECKPOINT_NAME}.tmp"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                tmp_path,
            )
            tmp_path.replace(args.save_dir / CHECKPOINT_NAME)

        now = time.perf_counter()
        epoch_seconds = now - epoch_start
        elapsed_seconds = now - training_start
        eta_seconds = estimate_remaining(elapsed_seconds, epoch, args.epochs)

        log["history"].append(
            {
                "epoch": epoch,
                "lr": lr,
                **{f"train_{key}": value for key, value in train_losses.items()},
                **val_metrics,
                "epoch_seconds": epoch_seconds,
                "elapsed_seconds": elapsed_seconds,
                "eta_seconds": eta_seconds,
            }
        )
        tmp_path = args.save_dir / f"{METRICS_NAME}.tmp"
        tmp_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        tmp_path.replace(args.save_dir / METRICS_NAME)

        print(
            f"epoch {epoch}/{args.epochs} lr={lr:.2e} loss={train_losses['loss']:.4f} "
            f"minADE6={val_metrics['minADE6']:.3f} minFDE6={val_metrics['minFDE6']:.3f} "
            f"MR6={val_metrics['MR6']:.3f} time={epoch_seconds:.1f}s "
            f"elapsed={format_duration(elapsed_seconds)} eta={format_duration(eta_seconds)}",
            flush=True,  # so that redirected logs show progress as it happens
        )


if __name__ == "__main__":
    main()
