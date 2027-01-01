# M2a runbook: HiVT-Lite-Map on the 25% subset (tasks 2.3–2.5)

Run from the repository root on branch `feat/hivt-lite-map`, in PowerShell, one command
per line. All runs read the cache built in M0 (`cache/`) and validate on `val_dev`.

## 0. Before the long runs: the missing G0 training kill test

Runbook `docs/m0_runbook.md`, section D, steps 1–3 (`taskkill /F` during training,
then resume to the end). It takes about 10 minutes and must pass before 2.4.

## 2.3 Smoke run and profile (about 15–30 min in total)

Smoke run, 2,000 scenarios, 1 epoch:

```powershell
python -m src.predictor.train --model hivt_lite_map --cache-dir cache --max-train-scenarios 2000 --max-val-scenarios 1000 --epochs 1 --batch-size 32 --amp bf16 --num-workers 6 --save-dir runs/m2a_smoke
```

Profile of 500 optimizer steps at batch 32 (16,000 scenarios), every step timed:

```powershell
python -m src.predictor.train --model hivt_lite_map --cache-dir cache --max-train-scenarios 16000 --max-val-scenarios 2000 --epochs 1 --batch-size 32 --amp bf16 --num-workers 6 --timing-every 1 --save-dir runs/m2a_profile_b32
python scripts/summarize_run.py runs/m2a_profile_b32
```

Only if `max_reserved_gb` at batch 32 is below about 3.3 GB, also try batch 48:

```powershell
python -m src.predictor.train --model hivt_lite_map --cache-dir cache --max-train-scenarios 24000 --max-val-scenarios 2000 --epochs 1 --batch-size 48 --amp bf16 --num-workers 6 --timing-every 1 --save-dir runs/m2a_profile_b48
python scripts/summarize_run.py runs/m2a_profile_b48
```

Send back both `summarize_run.py` outputs before starting 2.4. If memory or the projected
epoch time is over budget, I will adjust (activation checkpointing, `knn` 24) first.

## 2.4 Two subset runs, 20 epochs each

Same settings except the head. 25% hash subset of `train_fit` (seed 7, about 45,000
scenarios), effective batch 64 (32 × 2), AdamW peak lr 1e-3 with 3 warm-up epochs and a
cosine decay to 1e-5, last epoch reported (`--select last`).

```powershell
python -m src.predictor.train --model hivt_lite_map --head oriented --cache-dir cache --train-subset-fraction 0.25 --train-subset-seed 7 --epochs 20 --batch-size 32 --grad-accum 2 --lr 1e-3 --lr-schedule step --warmup-epochs 3 --min-lr-ratio 0.01 --amp bf16 --num-workers 6 --select last --save-dir runs/m2a_oriented --resume auto --stop-at 13:40 --checkpoint-minutes 20
python -m src.predictor.train --model hivt_lite_map --head isotropic --cache-dir cache --train-subset-fraction 0.25 --train-subset-seed 7 --epochs 20 --batch-size 32 --grad-accum 2 --lr 1e-3 --lr-schedule step --warmup-epochs 3 --min-lr-ratio 0.01 --amp bf16 --num-workers 6 --select last --save-dir runs/m2a_isotropic --resume auto --stop-at 13:40 --checkpoint-minutes 20
```

- Exit code 3 means stopped by `--stop-at`; run the same command again after 16:00.
  Exit code 0 means finished; a rerun prints `training already finished`.
- `--stop-at` is the next 13:40 on the local clock. A run started at 16:05 stops the next
  day at 13:40.
- For a daily Windows Task Scheduler trigger at 16:05, run the same command and check
  `$LASTEXITCODE` (3 = continue tomorrow, 0 = done).

## 2.5 Gate G2a

```powershell
python scripts/summarize_run.py runs/m2a_oriented
python scripts/summarize_run.py runs/m2a_isotropic
```

Pass: reserved VRAM ≤ 5.0 GB and free VRAM ≥ 0.75 GB at every sample, projected full
`train_fit` epoch ≤ 30 min, last `val_dev` minFDE6 ≤ 2.709 m (HiVT-Lite on the same subset
and schedule; revised from 1.75). `summarize_run.py` still prints its `g2a` verdict
against 1.75, so judge the minFDE6 check by hand until it is updated. Send back both outputs and
`runs/m2a_*/final.pt` stays on your machine for M3a.

## 2.6 Diagnosis before M2b (G2a failed on accuracy)

Background and the code audit: `docs/m2a_audit.md`. Inference only, plus about 20 backward
passes for D9; a few minutes per checkpoint on the RTX 4060.

```powershell
python scripts/diagnose_m2a.py --checkpoint runs/m2a_oriented/final.pt
python scripts/diagnose_m2a.py --checkpoint runs/m2a_isotropic/final.pt
python scripts/diagnose_m2a.py --checkpoint runs/m2a_hivt_lite_subset/final.pt
```

Each run writes `diagnosis.json` next to the checkpoint and prints a summary with
heuristic flags. The training subset and loss weights come from the run's
`metrics.json`. For a quicker first look add `--no-bf16 --grad-batches 0`.
`--model-free` runs only the map geometry (D4) and the kinematic reference (D8),
without a checkpoint.

Send back the three console summaries (or the `diagnosis.json` files).

## 2.7 Fix experiment `m2a_fix1`

Optional 1-minute check first, on the existing oriented checkpoint: it reports how alike
the 6 decoder queries are and where dead and collapsed modes occur (premise of F1).

```powershell
python scripts/diagnose_m2a.py --checkpoint runs/m2a_oriented/final.pt --no-bf16 --no-ablation --no-train --grad-batches 0 --out runs/m2a_oriented/diagnosis_queries.json
```

The run: identical to `m2a_oriented` except for the three fixes in `docs/m2a_audit.md`.

```powershell
python -m src.predictor.train --model hivt_lite_map --head oriented --mode-query concat --agent-neighbors all_agents --agent-map-knn 32 --decoder-knn 192 --cache-dir cache --train-subset-fraction 0.25 --train-subset-seed 7 --epochs 20 --batch-size 32 --grad-accum 2 --lr 1e-3 --lr-schedule step --warmup-epochs 3 --min-lr-ratio 0.01 --amp bf16 --num-workers 6 --select last --save-dir runs/m2a_fix1 --resume auto --stop-at 13:40 --checkpoint-minutes 20
python scripts/summarize_run.py runs/m2a_fix1
python scripts/diagnose_m2a.py --checkpoint runs/m2a_fix1/final.pt
```

Expected about 2.1 h and about 3.7–3.9 GB reserved VRAM. If it runs out of memory,
close other GPU applications, or rerun with `--decoder-knn 128` (still 98% endpoint-lane
coverage) in a new `--save-dir`.

## 2.8 Slow-agent investigation and the focal-only run `m2a_fix2_focal`

Background: `docs/m2a_audit.md`, "Result of `m2a_fix1`". After `git pull`:

1. Motion diagnostics on the two existing models (GPU, about 4 min and 1 min). These add
   D10 (focal agents by motion category, and the motion mix the training loss saw),
   the stationary/moving split of the regression gradient (D9) and the "best mode dead"
   rate (D6).

```powershell
python scripts/diagnose_m2a.py --checkpoint runs/m2a_fix1/final.pt --no-bf16 --no-ablation --out runs/m2a_fix1/diagnosis_motion.json
python scripts/diagnose_m2a.py --checkpoint runs/m2a_hivt_lite_subset/final.pt --no-bf16 --out runs/m2a_hivt_lite_subset/diagnosis_motion.json
```

   Go on to step 2 if most of the `m2a_fix1` excess over HiVT-Lite in the D10 lines is in
   `still_starts` and `creeping`. If it is mostly in `slowing` or `moving`, send me the D10
   lines first: the prior is then not the main cause.

2. The focal-only run (GPU, about 2 h), identical to `m2a_fix1` except
   `--other-agent-weight 0`:

```powershell
python -m src.predictor.train --model hivt_lite_map --head oriented --mode-query concat --agent-neighbors all_agents --agent-map-knn 32 --decoder-knn 192 --other-agent-weight 0 --cache-dir cache --train-subset-fraction 0.25 --train-subset-seed 7 --epochs 20 --batch-size 32 --grad-accum 2 --lr 1e-3 --lr-schedule step --warmup-epochs 3 --min-lr-ratio 0.01 --amp bf16 --num-workers 6 --select last --save-dir runs/m2a_fix2_focal --resume auto --stop-at 13:40 --checkpoint-minutes 20
python scripts/summarize_run.py runs/m2a_fix2_focal
python scripts/diagnose_m2a.py --checkpoint runs/m2a_fix2_focal/final.pt
```

   Decision rules are in the audit. `summarize_run.py` now checks G2a against 2.709 m.

3. Optional, while step 2 trains: M3a (Gate G3a and the head rule) is still due before M2b.
   Export first (GPU, about 2 min per model), then start step 2, then run the CPU study
   with 8 workers so that training keeps its CPU headroom:

```powershell
python scripts/export_predictions.py --checkpoint runs/m2a_fix1/final.pt --cache-dir cache --split train_calibration
python scripts/export_predictions.py --checkpoint runs/m2a_fix1/final.pt --cache-dir cache --split val_dev
python scripts/planner_cp_study.py --checkpoint runs/m2a_fix1/final.pt --cache-dir cache --eval-split val_dev --workers 8 --out-dir runs/m3a_fix1
```

   Repeat for `runs/m2a_oriented/final.pt` and `runs/m2a_isotropic/final.pt` (out dirs
   `runs/m3a_oriented`, `runs/m3a_isotropic`) for the head rule: keep the oriented head if
   its PN-T-sugeno@0.1 `mean_half_d_window11_m` is at least 10% below the isotropic one.
   In each `report.md` the "Gate G1" verdict line applies the G3a thresholds.
