"""Split ``dataset/val`` into ``val_dev`` and ``val_final``, and guard ``val_final``.

``val_dev`` is for development: training-time validation, gates and exploratory
analysis. ``val_final`` stays untouched until a preregistered final evaluation.
Each scenario is assigned by hashing its id (see ``split_train_scenarios``), so the
split does not depend on file order and is reproducible on any machine.

Run once from the repository root::

    python -m src.data.splits --val-dir dataset/val --out-dir splits
"""

from __future__ import annotations

import argparse
import csv
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from src.uncertainty.sugeno_cp import list_scenario_ids, split_train_scenarios

VAL_SPLIT_SEED = 1001
VAL_FINAL_FRACTION = 0.5
VAL_DEV_NAME = "val_dev.csv"
VAL_FINAL_NAME = "val_final.csv"
DEFAULT_VAL_FINAL_CSV = Path("splits") / VAL_FINAL_NAME


def split_val_scenarios(
    scenario_ids: Iterable[str], seed: int = VAL_SPLIT_SEED
) -> tuple[list[str], list[str]]:
    """Return disjoint, sorted ``(val_dev, val_final)`` id lists."""
    return split_train_scenarios(scenario_ids, VAL_FINAL_FRACTION, seed)


def read_ids(csv_path: Path) -> list[str]:
    """Scenario ids from a CSV with a ``scenario_id`` column."""
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "scenario_id" not in (reader.fieldnames or []):
            raise ValueError(f"{csv_path} has no scenario_id column")
        return [row["scenario_id"] for row in reader]


def write_ids(csv_path: Path, ids: Sequence[str]) -> None:
    """Write ids atomically: a crash leaves either the old file or the new one."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["scenario_id"])
        writer.writerows([scenario_id] for scenario_id in ids)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, csv_path)


def check_disjoint(named_ids: dict[str, Iterable[str]]) -> None:
    """Raise ``ValueError`` if any two named id sets share an id."""
    sets = {name: set(ids) for name, ids in named_ids.items()}
    names = list(sets)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = sets[first] & sets[second]
            if shared:
                raise ValueError(
                    f"{len(shared)} scenarios are in both {first} and {second}, "
                    f"for example {min(shared)}"
                )


def val_final_overlap(ids: Iterable[str], val_final_csv: Path = DEFAULT_VAL_FINAL_CSV) -> set[str]:
    """Ids that are also in ``val_final``; empty if ``val_final_csv`` does not exist."""
    if not val_final_csv.is_file():
        return set()
    return set(ids) & set(read_ids(val_final_csv))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Split dataset/val into val_dev and val_final.")
    parser.add_argument("--val-dir", type=Path, default=Path("dataset/val"))
    parser.add_argument("--out-dir", type=Path, default=Path("splits"))
    parser.add_argument("--seed", type=int, default=VAL_SPLIT_SEED)
    args = parser.parse_args(argv)

    ids = list_scenario_ids(args.val_dir)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{args.val_dir} lists some scenario ids more than once")
    val_dev, val_final = split_val_scenarios(ids, args.seed)

    # The new split must not touch the training splits.
    others = {}
    for name in ("train_fit.csv", "train_calibration.csv"):
        path = args.out_dir / name
        if path.is_file():
            others[name] = read_ids(path)
    check_disjoint({VAL_DEV_NAME: val_dev, VAL_FINAL_NAME: val_final, **others})

    outputs = {VAL_DEV_NAME: val_dev, VAL_FINAL_NAME: val_final}
    for name, new_ids in outputs.items():
        path = args.out_dir / name
        if path.is_file():
            if read_ids(path) == new_ids:
                print(f"{path}: unchanged, {len(new_ids)} scenarios")
                continue
            # A different val_final would silently change the locked evaluation set.
            raise FileExistsError(
                f"{path} exists with different content; "
                "delete it deliberately if the split must change"
            )
        write_ids(path, new_ids)
        print(f"{path}: {len(new_ids)} scenarios")
    print(f"total {len(ids)} = {len(val_dev)} val_dev + {len(val_final)} val_final")


if __name__ == "__main__":
    main()
