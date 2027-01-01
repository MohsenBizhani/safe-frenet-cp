"""Print the values and commands for ``docs/preregistration.md`` (task 5.2).

Builds the analysis configs from the exact ``val_final`` commands, so the hashes
cannot drift from what will be run. Reads checkpoint files and cache manifests only;
it does not load any split.

Run from the repository root, after committing all code::

    python scripts/prereg_values.py --map-checkpoint runs/m2b_map_focal/final.pt ^
        --lite-checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import eval_accuracy, planner_cp_study
from src.runtime.checkpoint import config_hash, file_sha256
from src.runtime.prereg import CODE_PATHS

PREREG = "docs/preregistration.md"
MAP_LITE_OUT = ("runs/m4_map_focal", "runs/m4_hivt_lite")


def study_command(checkpoint: str, cache: str, out_dir: str) -> list[str]:
    return [
        "--checkpoint",
        checkpoint,
        "--cache-dir",
        cache,
        "--eval-split",
        "val_final",
        "--prereg",
        PREREG,
        "--out-dir",
        out_dir,
    ]


def accuracy_command(map_checkpoint: str, lite_checkpoint: str, cache: str) -> list[str]:
    return [
        "--checkpoint",
        map_checkpoint,
        "--baseline-checkpoint",
        lite_checkpoint,
        "--cache-dir",
        cache,
        "--split",
        "val_final",
        "--prereg",
        PREREG,
        "--out-dir",
        "runs/m4_accuracy",
    ]


def export_command(checkpoint: str, cache: str) -> list[str]:
    return [
        "--checkpoint",
        checkpoint,
        "--cache-dir",
        cache,
        "--split",
        "val_final",
        "--prereg",
        PREREG,
    ]


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, cwd=ROOT
    ).stdout.rstrip()


def preregistered_values(map_checkpoint: str, lite_checkpoint: str, cache_dir: str) -> dict:
    """The JSON block of the preregistration."""
    shas = [file_sha256(map_checkpoint), file_sha256(lite_checkpoint)]
    hashes = []
    for checkpoint, sha, out_dir in zip(
        (map_checkpoint, lite_checkpoint), shas, MAP_LITE_OUT, strict=True
    ):
        args = planner_cp_study.parse_args(study_command(checkpoint, cache_dir, out_dir))
        hashes.append(config_hash(planner_cp_study.build_analysis_config(args, sha)))
    args = eval_accuracy.parse_args(accuracy_command(map_checkpoint, lite_checkpoint, cache_dir))
    hashes.append(config_hash(eval_accuracy.build_analysis_config(args, shas[0], shas[1])))
    values = {
        "code_commit": _git("rev-parse", "HEAD"),
        "checkpoint_sha256": shas,
        "analysis_config_sha256": hashes,
        "analyses": ["planner_cp_study map", "planner_cp_study hivt_lite", "eval_accuracy"],
        "cache_manifest_sha256": {},
    }
    for split in ("train_calibration", "val_final"):
        manifest = Path(cache_dir) / split / "manifest.json"
        if manifest.is_file():
            values["cache_manifest_sha256"][split] = file_sha256(manifest)
    return values


def commands(map_checkpoint: str, lite_checkpoint: str, cache_dir: str) -> list[str]:
    """The ``val_final`` commands, one PowerShell line each, in the order to run them."""
    lines = []
    for checkpoint in (map_checkpoint, lite_checkpoint):
        lines.append(("export_predictions", export_command(checkpoint, cache_dir)))
    for checkpoint, out_dir in zip((map_checkpoint, lite_checkpoint), MAP_LITE_OUT, strict=True):
        lines.append(("planner_cp_study", study_command(checkpoint, cache_dir, out_dir)))
    lines.append(("eval_accuracy", accuracy_command(map_checkpoint, lite_checkpoint, cache_dir)))
    return [f"python scripts/{script}.py " + " ".join(args) for script, args in lines]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Values for the preregistration.")
    parser.add_argument("--map-checkpoint", required=True)
    parser.add_argument("--lite-checkpoint", required=True)
    parser.add_argument("--cache-dir", default="cache")
    args = parser.parse_args(argv)
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    if dirty:
        print(
            "WARNING: uncommitted code changes; code_commit would not describe them:\n" + dirty,
            file=sys.stderr,
        )
    values = preregistered_values(args.map_checkpoint, args.lite_checkpoint, args.cache_dir)
    print("```json")
    print(json.dumps(values, indent=2))
    print("```")
    print("\nval_final commands (after the preregistration is committed):")
    for line in commands(args.map_checkpoint, args.lite_checkpoint, args.cache_dir):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
