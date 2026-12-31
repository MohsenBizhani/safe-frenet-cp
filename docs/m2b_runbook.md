# M3a and M2b runbook: head choice, full training run, Gate G2b

Run from the repository root on branch `feat/hivt-lite-map`, in PowerShell, with the
project's virtual environment active. Pull once now, then **do not pull again until M2b has
finished**, so that every resumed session runs the same code.

```powershell
git pull origin feat/hivt-lite-map
```

Before the long run: close GPU-heavy applications (the subset run had 0.85 GB of VRAM to
spare), keep sleep disabled, and pause Windows Update for a day.

## 1. M3a before launch (about 20 min)

### 1.1 Exports (GPU, about 1 min per command)

```powershell
foreach ($run in "m2a_fix2_focal", "m2a_oriented", "m2a_isotropic") { foreach ($split in "train_calibration", "val_dev") { python scripts/export_predictions.py --checkpoint "runs/$run/final.pt" --cache-dir cache --split $split } }
```

Optional, about 1 min: HiVT-Lite trained on all of `train_fit`, scored on `val_dev`. This
gives the like-for-like number for "the 25% map model beats the full-data HiVT-Lite"
(2.254 was measured on all of `dataset/val`). Ignore its D0 "could not reproduce the logged
val minFDE6" flag: the logged value is from epoch 30 on all of `dataset/val`.

```powershell
python scripts/diagnose_m2a.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --no-bf16 --no-train --grad-batches 0 --out runs/hivt_fit_baseline/diagnosis_val_dev.json
```

### 1.2 Head choice (task 3.2; CPU, about 5 min per study)

```powershell
python scripts/planner_cp_study.py --checkpoint runs/m2a_oriented/final.pt --cache-dir cache --eval-split val_dev --workers 12 --out-dir runs/m3a_oriented
python scripts/planner_cp_study.py --checkpoint runs/m2a_isotropic/final.pt --cache-dir cache --eval-split val_dev --workers 12 --out-dir runs/m3a_isotropic
python -c "import json; a=json.load(open('runs/m3a_oriented/report.json'))['arms']['PN-T-sugeno@0.1']; b=json.load(open('runs/m3a_isotropic/report.json'))['arms']['PN-T-sugeno@0.1']; o,i=a['planner']['mean_half_d_window11_m'],b['planner']['mean_half_d_window11_m']; print(f'half_d at 6 s: oriented {o:.3f} m, isotropic {i:.3f} m, ratio {o/i:.3f}; rule picks', 'oriented' if o <= 0.9*i else 'isotropic', '| coverage', a['coverage']['coverage'], b['coverage']['coverage'])"
```

- **Rule picks oriented:** launch M2b as below.
- **Rule picks isotropic:** the rule looks only at planner sharpness. The oriented head was
  also more accurate in this matched pair (`val_dev` minFDE6 2.953 vs 3.086), and the
  metric includes the fixed 2 m footprint, which makes a 10% cut hard to reach. My
  recommendation is to keep oriented. Record the choice in `docs/decisions.md` before
  launching. Choosing isotropic means changing `--head` in the command below, to a
  configuration that has not been run on the subset.

## 2. M2b launch (GPU, about 15.5 h)

Identical to `m2a_fix2_focal` except: all of `train_fit` (no subset flags), 40 epochs and a
new save directory.

```powershell
python -m src.predictor.train --model hivt_lite_map --head oriented --mode-query concat --agent-neighbors all_agents --agent-map-knn 32 --decoder-knn 192 --other-agent-weight 0 --cache-dir cache --epochs 40 --batch-size 32 --grad-accum 2 --lr 1e-3 --lr-schedule step --warmup-epochs 3 --min-lr-ratio 0.01 --amp bf16 --num-workers 6 --select last --save-dir runs/m2b_map_focal --resume auto --stop-at 13:40 --checkpoint-minutes 20
```

Recommended for an unattended night: the same command in a retry loop. It restarts after a
crash, for example a CUDA out-of-memory error caused by another application, and stops on
success (exit 0) or the clean 13:40 stop (exit 3). Each restart resumes from `last.pt`
and loses at most 20 minutes.

```powershell
for ($i = 1; $i -le 5; $i++) { python -m src.predictor.train --model hivt_lite_map --head oriented --mode-query concat --agent-neighbors all_agents --agent-map-knn 32 --decoder-knn 192 --other-agent-weight 0 --cache-dir cache --epochs 40 --batch-size 32 --grad-accum 2 --lr 1e-3 --lr-schedule step --warmup-epochs 3 --min-lr-ratio 0.01 --amp bf16 --num-workers 6 --select last --save-dir runs/m2b_map_focal --resume auto --stop-at 13:40 --checkpoint-minutes 20; if ($LASTEXITCODE -in 0, 3) { break }; Start-Sleep -Seconds 60 }
```

- Started before about 21:30, it finishes before 13:40 the next day. Started later, it
  stops at 13:40 with exit code 3; run the same command after 16:00.
- If it stops with `training loss is not finite`, do not delete anything; send me the step.
  A resume would repeat the same batch.
- Each epoch prints a `val_dev` line. The last epoch is the reported model (`final.pt`);
  no best-epoch checkpoint is written.

### 2.1 During the run: Gate G3a (task 3.3; CPU, about 6 min)

The fix2 predictions were exported in 1.1, so this needs no GPU. Use 8 workers so that
training keeps CPU headroom.

```powershell
python scripts/planner_cp_study.py --checkpoint runs/m2a_fix2_focal/final.pt --cache-dir cache --eval-split val_dev --workers 8 --out-dir runs/m3a_fix2_focal
```

G3a passes if the verdict line in `runs/m3a_fix2_focal/report.md` says PASS (its
thresholds include G3a's: ≥ +5 pp feasibility and overlap non-inferiority). A failure
does not stop M2b. The failure action is to report C2 for HiVT-Lite only and skip M5.

## 3. After the run: Gate G2b and M3b

```powershell
python scripts/summarize_run.py runs/m2b_map_focal
python scripts/diagnose_m2a.py --checkpoint runs/m2b_map_focal/final.pt
```

- `summarize_run.py` reports time and memory. Its `g2a` field does not apply to this run.
- G2b uses `diagnose_m2a.py`, line "D1 val": minFDE6 ≤ 1.50 and brier ≤ 2.15. If it fails,
  the result is reported as it is. The thresholds are not changed afterwards.

M3b, the planner study on the full model (GPU about 2 min, then CPU about 5 min):

```powershell
python scripts/export_predictions.py --checkpoint runs/m2b_map_focal/final.pt --cache-dir cache --split train_calibration
python scripts/export_predictions.py --checkpoint runs/m2b_map_focal/final.pt --cache-dir cache --split val_dev
python scripts/planner_cp_study.py --checkpoint runs/m2b_map_focal/final.pt --cache-dir cache --eval-split val_dev --workers 12 --out-dir runs/m3b_map_focal
```

Send back the `summarize_run.py` output, the `diagnose_m2a.py` console summary and
`runs/m3b_map_focal/report.md`. M4 (preregistration, then the single `val_final`
evaluation) comes next.
