# M1 runbook: post-hoc study on frozen HiVT-Lite and Gate G1 (task 1.6)

Run from the repository root on branch `feat/planner-native-cp`, in PowerShell, with the
project's Python environment active. Each command is one line. The C++ planner must be
built for this Python (`cmake -S cpp/planner -B cpp/planner/build` and
`cmake --build cpp/planner/build --config Release`).

## 1. Export predictions (GPU, about 1–2 min per split)

Inference runs in float32. Outputs go to `runs/predictions/<checkpoint sha256[:16]>/<split>/`.
Both commands are resumable (exit code 3 = stopped, rerun to continue).

```powershell
python scripts/export_predictions.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --split train_calibration
python scripts/export_predictions.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --split val_dev
```

`val_final` is refused without a committed preregistration; do not export it now.

## 2. Run the study (CPU, 12 processes, estimated 15–45 min)

```powershell
python scripts/planner_cp_study.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --eval-split val_dev --workers 12 --out-dir runs/m1_hivt_lite
```

- Calibrates 12 arms × α ∈ {0.05, 0.1, 0.2} on `train_calibration ∩ E`, then plans every
  scenario of `val_dev ∩ E` with all 37 (arm, α) combinations, `no_cp` included.
- Finished planner chunks are saved in `runs/m1_hivt_lite/planner_chunks/`. If the run is
  interrupted (outage, `--max-hours`), rerun the same command; only missing chunks are planned.
- To try it on a small subset first, add `--max-scenarios 500 --out-dir runs/m1_smoke`.

## 3. What to send back

- `runs/m1_hivt_lite/report.md` (G1 verdict, primary comparison and the arm table)
- the `"primary"` block of `runs/m1_hivt_lite/report.json`
- the per-substage means from `runs/m1_hivt_lite/timing.jsonl`

## Reading the result

The gate compares PN-T-sugeno against ISO-P-sugeno at α = 0.1 (requirements.md, G1):

- **PASS**: Δ `feasible_rate` ≥ +5 pp, exact McNemar p < 0.01, the one-sided 95% upper
  bound of the `true_overlap_rate` difference ≤ +0.5 pp, and the upper Clopper–Pearson
  bound of PN-T coverage ≥ 0.90.
- **BORDERLINE**: the same, but +2 ≤ Δ < +5 pp. You decide whether to run M2a, and the
  decision goes into `docs/decisions.md`.
- **FAIL**: stop the planner-geometry line before any GPU training.

ISO-P-sugeno is the existing Sugeno-CP, recalibrated on the eligible part of
`train_calibration`; its q will differ slightly from the earlier 2.1552 (all of
`train_calibration`). Disclosure: HiVT-Lite's checkpoint was selected by minFDE6 on all
of `dataset/val`, which includes `val_dev`.
