"""Summarize a training run's ``timing.jsonl`` and ``metrics.json`` (gate G2a, task 2.5).

    python scripts/summarize_run.py runs/m2a_oriented

Prints per-substage means, the memory peaks, the projected time of one epoch on
full ``train_fit`` and the G2a checks: reserved VRAM <= 5.0 GB, free VRAM >= 0.75 GB
at every sample, projected full epoch <= 30 min and the last ``val_dev`` minFDE6
<= 2.709 m, the score of HiVT-Lite on the same 25% subset and 20-epoch schedule
(requirements.md, G2a; revised from 1.75 after M2a). ``--gate-min-fde6`` overrides it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

FULL_TRAIN_ROWS = 180_018
GATE = {"max_reserved_gb": 5.0, "min_free_gb": 0.75, "epoch_minutes": 30.0, "minFDE6": 2.709}


def summarize(
    run_dir: Path, full_rows: int = FULL_TRAIN_ROWS, gate_min_fde6: float = GATE["minFDE6"]
) -> dict:
    lines = [
        json.loads(line)
        for line in (run_dir / "timing.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    args = metrics["args"]
    totals = defaultdict(lambda: [0.0, 0])
    memory = [line for line in lines if line["stage"] == "memory"]
    for line in lines:
        if "count" in line:
            entry = totals[(line["stage"], line["substage"])]
            entry[0] += line["mean_s"] * line["count"]
            entry[1] += line["count"]
    means = {f"{s}/{sub}": total / count for (s, sub), (total, count) in totals.items() if count}
    micro = means.get("train/step_total", 0.0) + means.get("train/data_wait", 0.0)
    eval_seconds = means.get("eval/inference", 0.0)
    epoch_minutes = (full_rows / args["batch_size"] * micro + eval_seconds) / 60.0
    history = metrics.get("history", [])
    report = {
        "run_dir": str(run_dir),
        "model": args.get("model", "hivt_lite"),
        "head": args.get("head"),
        "batch_size": args["batch_size"],
        "grad_accum": args.get("grad_accum", 1),
        "epochs_done": len(history),
        "substage_mean_seconds": dict(sorted(means.items())),
        "micro_batch_seconds": micro,
        "projected_full_epoch_minutes": epoch_minutes,
        "max_allocated_gb": max((m["max_allocated_gb"] for m in memory), default=None),
        "max_reserved_gb": max((m["max_reserved_gb"] for m in memory), default=None),
        "min_free_gb": min((m["free_gb"] for m in memory), default=None),
        "last_val": {k: history[-1][k] for k in ("minADE6", "minFDE6", "MR6")} if history else None,
    }
    checks = {
        "reserved": report["max_reserved_gb"] is not None
        and report["max_reserved_gb"] <= GATE["max_reserved_gb"],
        "free": report["min_free_gb"] is not None and report["min_free_gb"] >= GATE["min_free_gb"],
        "epoch_time": epoch_minutes <= GATE["epoch_minutes"],
        "minFDE6": bool(history) and history[-1]["minFDE6"] <= gate_min_fde6,
    }
    report["g2a_min_fde6_threshold"] = gate_min_fde6
    report["g2a_checks"] = checks
    report["g2a"] = "PASS" if all(checks.values()) else "FAIL"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--full-rows", type=int, default=FULL_TRAIN_ROWS)
    parser.add_argument("--gate-min-fde6", type=float, default=GATE["minFDE6"])
    args = parser.parse_args(argv)
    report = summarize(args.run_dir, args.full_rows, args.gate_min_fde6)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
