# M0 runbook: full cache build (0.8) and Gate G0 (0.9)

Run everything from the repository root on branch `feat/planner-native-cp`, in
PowerShell, with the project's Python environment active. Each command is a single line.

Optional but recommended before starting (Windows Security → Virus & threat protection →
Exclusions): exclude the repository's `cache`, `cache_g0_ref`, `cache_g0_kill` and `runs`
folders from real-time scanning, and disable sleep while jobs run.

## 0.8 Full cache build

About 15.2 GB in total (train_fit 12.2, train_calibration 1.35, val_dev 0.84,
val_final 0.85). Each split is resumable: if it is interrupted (outage, `taskkill`,
`--max-hours`), rerun the same command. Exit code 0 = finished, 3 = stopped early.

```powershell
python -m src.data.build_cache --split-name train_fit --split-dir dataset/train --ids splits/train_fit.csv --cache-root cache --workers 12
python -m src.data.build_cache --split-name train_calibration --split-dir dataset/train --ids splits/train_calibration.csv --cache-root cache --workers 12
python -m src.data.build_cache --split-name val_dev --split-dir dataset/val --ids splits/val_dev.csv --cache-root cache --workers 12
python -m src.data.build_cache --split-name val_final --split-dir dataset/val --ids splits/val_final.csv --cache-root cache --workers 12
```

Each run ends by checking 200 random rows against `AV2MotionDataset` (bit-exact).
Per-substage timings go to `cache/timing.jsonl`. Building `val_final` only caches its
inputs; evaluating it stays locked until preregistration.

## 0.9 Gate G0

```powershell
pip install psutil
```

### A. Warm loader (target ≥ 400 scenarios/s, private memory growth < 5%)

```powershell
python scripts/bench_loader.py --cache-dir cache --label warm --minutes 20 --workers 6
```

The script first reads the whole `train_fit` split once so that the page cache is warm.
The report is `runs/g0/loader_warm.json`, and the script prints PASS or FAIL.

### B. Cold loader (target ≥ 150 scenarios/s)

Reboot, then make this the first thing that touches `cache/`:

```powershell
python scripts/bench_loader.py --cache-dir cache --label cold --minutes 5 --workers 6
```

The report is `runs/g0/loader_cold.json`.

### C. Cache build survives `taskkill /F`

Build a 40,000-scenario reference split, then build the same split again and kill it
part-way through.

```powershell
python -c "from pathlib import Path; p=Path('runs/g0'); p.mkdir(parents=True, exist_ok=True); lines=Path('splits/train_fit.csv').read_text().splitlines(); (p/'g0_ids.csv').write_text('\n'.join(lines[:40001])+'\n')"
python -m src.data.build_cache --split-name g0 --split-dir dataset/train --ids runs/g0/g0_ids.csv --cache-root cache_g0_ref --workers 12
python -m src.data.build_cache --split-name g0 --split-dir dataset/train --ids runs/g0/g0_ids.csv --cache-root cache_g0_kill --workers 12
```

While the third command runs (it prints `pid=...` first), wait about 20 seconds, then
from a second PowerShell window kill the whole process tree:

```powershell
taskkill /F /T /PID <pid>
```

Rerun the third command until it prints `finalized` (it reports `resuming` and only
redoes unfinished blocks), then compare:

```powershell
python scripts/compare_cache.py cache_g0_ref/g0 cache_g0_kill/g0
```

Pass: exit code 0 and `identical`. Afterwards `cache_g0_ref` and `cache_g0_kill` can be
deleted.

### D. Training survives `taskkill /F` and stops cleanly

A small HiVT-Lite run on the cache, saving every 30 seconds:

```powershell
python -m src.predictor.train --cache-dir cache --max-train-scenarios 6400 --max-val-scenarios 1000 --epochs 3 --batch-size 32 --num-workers 6 --amp bf16 --save-dir runs/g0/train --resume auto --checkpoint-minutes 0.5
```

1. Kill it at a random moment (it prints `pid=...`): `taskkill /F /T /PID <pid>`.
   Repeat this two or three times at different moments, rerunning the same command
   each time. A kill during a save is covered by the `last.prev.pt` fallback.
2. Let it finish. It must print `resumed from ...` after each kill and end with
   exit code 0 (`echo $LASTEXITCODE`).
3. Run the same command again: it must print `training already finished` and exit 0.
4. Clean-stop check: delete `runs/g0/train`, then add `--stop-at HH:MM` with a time
   about 3 minutes ahead. It must print `stopped before epoch ...` and exit with code 3.
   Rerun without `--stop-at` to finish.

### What to send back

- `runs/g0/loader_warm.json` and `runs/g0/loader_cold.json`
- the output of `compare_cache.py`
- the last lines of each training run in D, and `"sessions"` from
  `runs/g0/train/metrics.json`
- `cache/timing.jsonl` (or the per-substage means) from 0.8

## Later: daily schedule for long runs (M2)

Create a Windows Task Scheduler task that starts at 16:05 every day and runs the
training command with `--resume auto --stop-at 13:40`. The run checkpoints and exits
with code 3 at 13:40. The next day's trigger resumes it. Once training has finished,
the trigger only prints `training already finished` and exits 0.
