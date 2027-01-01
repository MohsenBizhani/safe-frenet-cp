# Requirements: planner-native conformal tubes + HiVT-Lite-Map

Status: **approved direction (pivot v2), not implemented.** No branch or commit exists.
Baseline: `main` at `cd4b0f1`. Design: [design.md](design.md). Plan: [tasks.md](tasks.md).

## Introduction

Version 1 of this spec (ChartTube) was rejected by an external review. The pivot moves the
contribution from the forecasting architecture to the interface between conformal
calibration and the planner:

- **C1 (method).** A planner-native nonconformity score. Its sublevel sets are exactly the
  time-windowed `(s, d)` boxes that the C++ Frenet planner checks. A timewise operator
  (`max_t min_k`) matches the planner's check, so coverage is a statement about the
  planner's own obstacle set.
- **C2 (empirical).** A matched-coverage study on AV2 with the existing planner: 3 set
  geometries × 2 operators × 2 weightings, two predictors, paired statistics.
- **C3 (engineering, no novelty claim).** HiVT-Lite-Map, a lean map-aware predictor with an
  oriented (along/across-motion) Laplace head.
- **C4 (optional).** A conformal-training estimator study, run only if gate G3a passes.

Frozen baseline (HiVT-Lite, `runs/hivt_fit_baseline/best_hivt_lite.pt`): on full
`dataset/val`, minADE6 0.976, minFDE6 2.254, MR6 0.334, brier-minFDE6 2.896; Sugeno-CP
q = 2.1552, coverage 0.902; planner `feasible_rate` 0.974 (no CP) vs 0.746 (Sugeno-CP).

## Glossary

- **Focal frame**: origin at the focal position at `t = 49`, `+x` along its heading.
- **Planner timeline**: `t = 0` is history step 49. Predicted step `i ∈ {0..59}` is at
  `(i + 1) · 0.1 s`. The extended index `j = i + 1 ∈ {1..60}`, and `j = 0` is the
  extrapolated current state.
- **Window** `ω_m`: extended indices `[5m, min(5m + 5, 60)]`, `m = 0..11`. Adjacent windows
  share their boundary index, as in `obstacles_from_prediction(window=5)`.
- **Ego reference** `ρ`: the planner's reference polyline. For M0–M4 this is the existing
  straight line along the AV heading at `t = 49`, from 50 m behind to 400 m ahead.
- **Eligible population E**: scenarios where the AV track exists at `t = 49`, the focal
  agent is not the AV, and at least one future step is valid. Calibration and evaluation
  both use E.
- **Arm**: one (geometry, operator, weighting, α) combination of conformal sets fed to the
  planner.
- **Splits**: `splits/train_fit.csv` (180,018), `splits/train_calibration.csv` (19,890),
  `splits/val_dev.csv` and `splits/val_final.csv` (about 12.5k each, a deterministic hash
  split of `dataset/val`). `dataset/test` has no future.

## Requirements

### R1. Splits and the `val_final` lock

1. A CLI SHALL split the 24,988 `dataset/val` scenario ids into `val_dev.csv` and
   `val_final.csv` with `split_train_scenarios(ids, calibration_fraction=0.5, seed=1001)`,
   where the held-out side is `val_final`. The CLI SHALL print both counts and SHALL be
   reproducible bit for bit.
2. THE split SHALL be disjoint and complete. A test SHALL check this together with zero
   overlap with `train_fit` and `train_calibration`.
3. Training-time validation and every gate SHALL use `val_dev` only. `train.py` SHALL refuse
   a validation set that shares any id with `val_final.csv`.
4. WHEN an analysis script is asked to evaluate `val_final`, IT SHALL refuse unless:
   `--prereg <file>` points to a committed preregistration file; the git working tree is
   clean; the code under `src/`, `scripts/`, `cpp/` and `splits/` is that of the recorded
   commit; and the checkpoint SHA-256 values and the analysis config hash are among those
   recorded in that file. Every access SHALL append a line to `runs/val_final_access.jsonl`.
5. Model weights SHALL be fit on `train_fit` (or a fixed hash subset of it) only.
   Conformal quantiles SHALL be computed on `train_calibration ∩ E` only. No checkpoint
   selection, early stopping, hyperparameter choice or normalization statistic SHALL use
   `train_calibration`.
6. Reported checkpoints SHALL be the last epoch of a fixed schedule.

### R2. Map parsing (no `av2` dependency)

1. THE parser SHALL read `log_map_archive_<scenario_id>.json` with the standard library
   `json` module and SHALL NOT import `av2`.
2. FOR each lane segment, THE parser SHALL resample the left and right boundaries to 20
   points by arc fraction. The centerline is their midpoint and the width is their distance.
   THE parser SHALL keep `lane_type`, `is_intersection` and both lane mark types.
3. FOR each pedestrian crossing, THE parser SHALL emit its two edges as separate elements of
   kind `crosswalk`.
4. THE dataset SHALL keep the `M` elements nearest to the focal position at `t = 49`, within
   150 m. `M` (160 or 192) SHALL be fixed in M0 by the audit rule in design.md §6.1.
5. IF the map file is missing, THEN preprocessing SHALL record the scenario id in the
   manifest's `missing_map` list and store all lane masks as False. It SHALL NOT silently
   skip the scenario.

### R3. Memory-mapped cache

1. Preprocessing SHALL write one preallocated `.npy` file per field per split with
   `numpy.lib.format.open_memmap`, one row per scenario, with the fields and dtypes in
   design.md §6.2.
2. Cached `agent_hist`, `agent_hist_mask`, `focal_fut` and `focal_fut_mask` SHALL be
   bit-identical to `AV2MotionDataset(max_agents=32)` for the same scenario.
3. THE build SHALL run in parallel processes that write disjoint row blocks. A worker SHALL
   flush and `fsync` its rows before reporting a block done.
4. Block completion SHALL be recorded in a `done.npy` bitmap that is rewritten atomically
   (`*.tmp` → flush → `fsync` → `os.replace`). WHEN restarted, THE build SHALL redo only
   blocks that are not marked done.
5. A split SHALL be finalized only after every row is done. Finalizing writes per-field
   SHA-256 values into `manifest.json` atomically and renames `<split>.partial` to
   `<split>` with `os.replace`.
6. THE build SHALL accept `--max-hours` and SHALL stop cleanly at a block boundary.
7. THE loader SHALL open memory maps lazily inside each DataLoader worker, so the dataset
   object pickles only paths (Windows spawn). It SHALL fetch a batch with one gather per
   field (`__getitems__`).

### R4. Resumable training (daily 14:00–16:00 outage)

1. THE trainer SHALL save a resume checkpoint at the end of every epoch and every
   `--checkpoint-minutes` (default 20) minutes. The checkpoint SHALL hold: model, optimizer,
   step-based LR scheduler, GradScaler, epoch, next batch index within the epoch, global
   step, Python/NumPy/torch CPU/CUDA RNG states, sampler seed, Sugeno parameters, config
   hash, cache manifest hash, git commit, metrics history and accumulated training time.
2. Each save SHALL write `last.pt.tmp`, flush, `fsync`, rename the existing `last.pt` to
   `last.prev.pt`, rename the temp file to `last.pt` with `os.replace`, and then write a
   sidecar `last.pt.json` holding the payload size and SHA-256.
3. `--resume auto` SHALL load `last.pt`, falling back to `last.prev.pt` when the file is
   missing, unreadable or fails its SHA-256 check. IT SHALL refuse to resume when the config
   hash or cache manifest hash differs, unless `--allow-config-change` is given.
4. AFTER resuming, THE trainer SHALL continue with the same per-epoch permutation and skip
   the batches already consumed. On CPU with deterministic algorithms, the parameters after
   N steps SHALL be bit-identical to an uninterrupted run.
5. `--max-hours H` and `--stop-at HH:MM` (local time) SHALL make the trainer checkpoint and
   exit with code 3 before the limit is reached. Exit code 0 SHALL mean training is
   finished. Any other code is an error.
6. A training process killed with `taskkill /F`, including during a save, SHALL resume from
   `last.pt` or `last.prev.pt` without manual repair.
7. Inference and the planner study SHALL also be resumable: per-split prediction memmaps
   and planner result chunks, each with a `done.npy` bitmap.

### R5. Timing and resource logs

1. Every pipeline stage SHALL append records to `timing.jsonl` with the schema in
   design.md §7.4. Stages: preprocessing, training, evaluation, checkpointing, calibration
   and planner.
2. Training SHALL record `data_wait` every step, and `h2d`, `forward`, `loss`, `backward`,
   `optimizer` every `--timing-every` steps (default 50) with CUDA events. It SHALL write
   summaries (count, mean, p50, p95, max) every 200 steps.
3. Training SHALL log `max_memory_allocated`, `max_memory_reserved` and
   `torch.cuda.mem_get_info()` free/total every 200 steps and per epoch in `metrics.json`.
4. Batch-1 latency SHALL be reported per stage (cache read, host-to-device, forward,
   calibration, box construction, planning) as CUDA-synchronized p50/p95/p99 over 1,000 warm
   calls.

### R6. HiVT-Lite-Map predictor

1. THE model SHALL encode agents and map elements in their own local frames and combine them
   only through relative-pose features (design.md §5.2).
2. WHEN the scene is transformed rigidly, THE focal-frame outputs SHALL change by at most
   1e-4 m in float32.
3. `forward(agent_hist, agent_hist_mask, **map_inputs)` SHALL return `loc` [B, 6, 60, 2],
   `scale` [B, 6, 60, 2] (> 0, meters), `pi_logits` [B, 6] and `scale_axes` [B, 6, 60, 2]
   (unit first scale axis, focal frame), all float32 and finite, also under bf16 autocast.
4. `HiVTLiteMap.input_keys` SHALL list every batch key the forward pass reads, and SHALL NOT
   contain any key with `fut`, `label` or `ego` in its name. A test SHALL show that removing
   every `t ≥ 50` row from a scenario file leaves all `input_keys` fields bit-identical.
5. THE model SHALL have at most 5.0 M trainable parameters.
6. THE loss SHALL include winner-takes-all Laplace NLL on proposals (agent frame) and
   refined trajectories (oriented frame), and cross-entropy plus the brier term
   `(1 − p_{k_F})²` on the mode of lowest final displacement (design.md §5.5).

### R7. Calibrators

1. `SugenoConformalCalibrator` SHALL keep its behavior. WHEN `scale_axes` is present, it
   SHALL still read only `loc` and `scale`.
2. `PlannerFrameCalibrator(alpha, weighting, operator, window=5, dt=0.1)` SHALL implement
   the score in design.md §3.4. It SHALL return per scenario the box parameters
   `(s̄, d̄, half_s, half_d, t_start, t_end)` for every (mode, window).
3. THE iso-timewise and scale-frame-rectangle variants (design.md §4.1) SHALL subclass
   `SugenoConformalCalibrator` with the same `scores` / `calibrate` API.
4. A unit test SHALL check the lemma in design.md §3.5: `S ≤ q` holds exactly when every
   valid step lies in some emitted core box active at that step. It SHALL use 10,000 random
   cases with straight and curved references.
5. THE Frenet projector used for calibration SHALL agree with the C++
   `cartesian_to_frenet` to within 1e-9 m on random points and references.
6. Coverage on `val_dev` and `val_final` SHALL be reported as an estimate with an exact
   Clopper–Pearson 95% interval. There is no fixed acceptance band.

### R8. Planner interface

1. THE C++ planner and `ObstacleBox` SHALL NOT change.
2. `obstacles_from_prediction` SHALL keep its behavior.
3. `obstacles_from_frenet_boxes(boxes, half_length, half_width)` SHALL add the footprint
   (with the existing curvature stretch) and emit `ObstacleBox(s̄, d̄, half_s + …, half_d + …,
   radius=0, t_start, t_end)`.
4. `obstacles_from_rectangles(loc, half_extents, axes, half_length, half_width, window=5)`
   SHALL emit one box per (mode, window) from the projected corners of every rectangle in
   the window.
5. A box SHALL be dropped only when its footprint-inflated `d` extent lies entirely outside
   `|d| ≤ MAX_LATERAL_OFFSET_M`.

### R9. Matched-coverage study

1. THE study SHALL evaluate every scenario in `val_dev ∩ E` (not a 500-scenario sample) for
   the arms in design.md §4.1 and α ∈ {0.05, 0.1, 0.2}, plus `no_cp`.
2. FOR every arm THE study SHALL report q, coverage (Clopper–Pearson), `feasible_rate`,
   `mean_slack`, `true_overlap_rate`, mean blocked `(s, d)` area per window and mean
   `half_d` at windows 6 and 11.
3. Primary comparison (preregistered): `PN-T-sugeno` vs `ISO-P-sugeno` at α = 0.1 on
   `feasible_rate` (exact McNemar test), with `true_overlap_rate` non-inferiority (paired
   bootstrap, 10,000 resamples, one-sided 95% upper bound ≤ +0.5 pp).
4. Secondary comparisons SHALL be labeled exploratory, with Holm-corrected p-values.

### R10. Compatibility

1. All existing tests SHALL pass.
2. `scripts/eval_sugeno_cp.py` SHALL reproduce the frozen HiVT-Lite report on full
   `dataset/val` within 1e-6 on CPU (1e-3 on CUDA).
3. HiVT-Lite predictions computed from the cache SHALL equal predictions from the Parquet
   path within 1e-6.

## Gates

| Gate | Condition | Failure action |
|---|---|---|
| G0 | Warm loader ≥ 400 scenarios/s and cold ≥ 150 scenarios/s end to end (including host-to-device), RSS growth < 5% over 20 min; cache build and training survive `taskkill /F` | Fix the pipeline before any model code |
| G1 | On `val_dev`, frozen HiVT-Lite: R9.3 primary comparison gives Δ`feasible_rate` ≥ +5 pp with McNemar p < 0.01 and passes non-inferiority; the upper Clopper–Pearson bound of PN-T coverage ≥ 0.90 | Stop the planner-geometry line before GPU training. If +2 ≤ Δ < +5 pp, the user decides whether to run M2a, and the decision is recorded in `docs/decisions.md` |
| G2a | 25% subset run: reserved VRAM ≤ 5.0 GB, free VRAM ≥ 0.75 GB throughout, projected full epoch ≤ 30 min, and `val_dev` minFDE6 ≤ 2.709 m, which is the score map-free HiVT-Lite reaches on the same 25% subset (seed 7) with the same 20-epoch schedule (`runs/m2a_hivt_lite_subset`). Revised after M2a; the original threshold of 1.75 was an unmeasured guess. | Shrink the model or fix the pipeline |
| G3a | On the subset models, the primary comparison gives ≥ +5 pp (or ≥ half of the G1 gain) and passes non-inferiority | Report C2 for HiVT-Lite only; skip M5 |
| G2b | Full run: `val_dev` minFDE6 ≤ 1.50 and brier-minFDE6 ≤ 2.15 | Report it; no claim of a strong predictor |

## Success criteria (hypotheses, reported on `val_final`)

| ID | Metric | Baseline | Must | Goal |
|---|---|---|---|---|
| H1 | brier-minFDE6 (HiVT-Lite-Map) | 2.896 | ≤ 2.15 | ≈ 1.98 |
| H2 | minFDE6 | 2.254 | ≤ 1.50 | ≤ 1.39 |
| H3 | MR6 | 0.334 | ≤ 0.20 | ≤ 0.18 |
| H4 | Δ`feasible_rate`, PN-T vs ISO-P at α = 0.1 (each predictor) | — | ≥ +5 pp | ≥ +10 pp |
| H5 | `true_overlap_rate` non-inferiority (R9.3) | — | pass | pass with Δ ≤ 0 |
| H6 | Mean `half_d` at window 11, PN-T / PN-P | — | ≤ 1.0 (sanity check: T boxes lie inside P boxes, but only boxes that reach the ego are averaged) | ≤ 0.9 |
| H7 | Δ`feasible_rate`, PN-T vs SR-T at α = 0.1, with the preregistration's overlap and coverage conditions (each predictor; added after M3b, before `val_final`) | — | ≥ +2 pp | — |
