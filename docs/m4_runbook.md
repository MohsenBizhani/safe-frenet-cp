# M4 runbook: dry runs, latency, preregistration and `val_final`

Run from the repository root on branch `feat/hivt-lite-map`, in PowerShell, with the
project's virtual environment active. Every command is one line. Start with:

```powershell
git pull origin feat/hivt-lite-map
```

## 1. Dry runs on `val_dev` (CPU, a few minutes)

These run the analysis code that `val_final` will use, so a problem shows up before the
lock. They read the predictions exported for M1 and M3b.

Planner studies. The same `--out-dir` reuses the saved planner chunks and adds H4–H6, the
step-by-step and safety tables and the Sugeno-weighting test:

```powershell
python scripts/planner_cp_study.py --checkpoint runs/m2b_map_focal/final.pt --cache-dir cache --eval-split val_dev --workers 12 --out-dir runs/m3b_map_focal
python scripts/planner_cp_study.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --eval-split val_dev --workers 12 --out-dir runs/m1_hivt_lite
```

Accuracy with confidence intervals:

```powershell
python scripts/eval_accuracy.py --checkpoint runs/m2b_map_focal/final.pt --baseline-checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --split val_dev --out-dir runs/dev_accuracy
```

Head-choice rule (task 3.2), from the M3a reports:

```powershell
python -c "import json; a=json.load(open('runs/m3a_oriented/report.json'))['arms']['PN-T-sugeno@0.1']; b=json.load(open('runs/m3a_isotropic/report.json'))['arms']['PN-T-sugeno@0.1']; o,i=a['planner']['mean_half_d_window11_m'],b['planner']['mean_half_d_window11_m']; print(f'half_d at 6 s: oriented {o:.3f} m, isotropic {i:.3f} m, ratio {o/i:.3f}; rule picks', 'oriented' if o <= 0.9*i else 'isotropic', '| coverage', a['coverage']['coverage'], b['coverage']['coverage'])"
```

## 2. Latency on `val_dev` (GPU, a few minutes)

Close other GPU applications. Each run times 1,000 warm calls, split into stages (R5.4). It
needs the study report of the same checkpoint for the conformal quantile.

```powershell
python scripts/latency_report.py --checkpoint runs/m2b_map_focal/final.pt --study-report runs/m3b_map_focal/report.json --cache-dir cache
python scripts/latency_report.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --study-report runs/m1_hivt_lite/report.json --cache-dir cache
```

## 3. Send back

- `runs/m3b_map_focal/report.md` and `runs/m1_hivt_lite/report.md`
- `runs/dev_accuracy/accuracy_val_dev.md`
- the head-rule line
- the two `.md` files in `runs/latency/`

## 4. Lock (after the draft is approved)

Pull the final code, then print the locked values:

```powershell
git pull origin feat/hivt-lite-map
python scripts/prereg_values.py --map-checkpoint runs/m2b_map_focal/final.pt --lite-checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache
```

It hashes the checkpoints and cache manifests and reads no split. Send back the whole JSON
block; it is committed into `docs/preregistration.md` §12. Do not change code after this.

## 5. `val_final`, once

Pull, rebuild the planner, then run the five commands in `docs/preregistration.md` §11 in
order, outside the 14:00–16:00 outage if possible (each command resumes if interrupted).

```powershell
git pull origin feat/hivt-lite-map
cmake --build cpp/planner/build --config Release
git status --short --untracked-files=no
Test-Path runs/val_final_access.jsonl
```

The third command must print nothing and the fourth `False`. If a command is refused or
fails, stop and send the message; do not change code.

Send back both `report.md` files from `runs/m4_map_focal` and `runs/m4_hivt_lite`,
`runs/m4_accuracy/accuracy_val_final.md` and `runs/val_final_access.jsonl`.
