# Tasks: planner-native conformal tubes + HiVT-Lite-Map

Status: **M0–M3a and the M3b planner study done. G0, G1, G2a and G3a passed; G2b not met.
M4: `val_final` was run once; both primary comparisons and H7 pass, H1–H3 are not met
(`docs/val_final_results.md`).** M0–M1 are merged (`bfca94e`); M2 onwards is on `feat/hivt-lite-map`
(PR #9).
PRs follow milestone boundaries.

Each task lists the requirements it covers. A gate blocks every later milestone until it
passes or you decide otherwise.

## M0 — Infrastructure (CPU only)

- [x] 0.1 `src/data/splits.py`: write `splits/val_dev.csv` / `splits/val_final.csv` (hash,
  seed 1001, 50/50). Tests: deterministic, disjoint, complete, no overlap with `train_fit` /
  `train_calibration`. Add the `train.py` guard against `val_final` ids. _R1.1–R1.3_
  Done: CSVs generated from the official AV2 S3 val listing (24,988 ids → 12,439 / 12,549).
  Rerunning the CLI on the local `dataset/val` must print `unchanged` for both files.
- [x] 0.2 `src/data/av2_map.py`: JSON parser (lanes, crosswalks, resampling, width, flags);
  no `av2` import (test greps imports). Audit on 2,000 `train_fit` scenarios: element counts
  within 100/150 m, truncation at M = 160, missing maps, per-substage parse time.
  **Decision:** freeze `M`. _R2.1–R2.5_
  Done. 2,000-scenario audit on the target machine: **M = 160 frozen** (0.45% lose an
  element within 100 m; 0 missing maps).
- [x] 0.3 `src/runtime/timing.py`: `timing.jsonl` writer, CUDA-event timers, step summaries,
  memory sampling. Tests: schema, flush, summary statistics. _R5.1–R5.3_
- [x] 0.4 `src/runtime/checkpoint.py`: atomic save (tmp → fsync → rotate `.prev` → replace →
  sidecar), verified load with fallback, config and manifest hash checks. Tests: a corrupt or
  truncated `last.pt` falls back to `.prev`; an exception during save leaves `last.pt`
  intact. _R4.1–R4.3_
- [x] 0.5 `src/data/build_cache.py`: `open_memmap` fields (design.md §6.2), 12-process block
  writer, per-block fsync, atomic `done.npy`, `--max-hours`, finalize with SHA-256 manifest
  and `os.replace`. Tests: cache rows bit-identical to `AV2MotionDataset`; a killed build
  resumes and produces identical field hashes. _R3.1–R3.6_
- [x] 0.6 `src/data/cached_dataset.py`: lazy memmaps, `__getitems__` gather,
  `ResumableBatchSampler`. Test: HiVT-Lite predictions from the cache match the Parquet path
  within 1e-6. _R3.7, R10.3_
- [x] 0.7 `train.py` harness: `--cache-dir`, `--resume auto`, `--max-hours`, `--stop-at`,
  `--checkpoint-minutes`, exit code 3, step-based scheduler, memory and timing logs. HiVT-Lite
  defaults unchanged. Tests: CPU deterministic run with an interruption at step 150 is
  bit-identical to an uninterrupted 300-step run; existing tests pass. _R4.4–R4.5, R10.1_
- [x] 0.8 (commands in `docs/m0_runbook.md`) Build the full cache for `train_fit`, `train_calibration`, `val_dev` and
  `val_final` on your machine (resumable across the outage). Report sizes and time per
  substage.
  Done: 180,018 / 19,890 / 12,439 / 12,549 rows, 0 missing maps, 200/200 rows equal to
  `AV2MotionDataset` in every split.
- [x] 0.9 (commands in `docs/m0_runbook.md`) **Gate G0** on your machine:
  - loader benchmark with batch 32, 6 workers, pinned memory and host-to-device copy: warm
    ≥ 400 scenarios/s, cold ≥ 150, RSS growth < 5% over 20 min;
  - `taskkill /F` during a cache build and during a training save, both followed by a
    successful resume. _R4.6_
  **Passed** (Windows 11, RTX 4060, Defender exclusions on `cache/` and `runs/`):
  warm 15,704 scenarios/s (min 30 s window 5,931), memory growth 0.23%; cold (after reboot)
  19,139 scenarios/s (min window 14,662, first full pass 16.9 s), growth 0.04%; cache build
  killed mid-run resumed at 12,288/40,000 rows and finished with all 21 fields identical to
  the reference; training `--stop-at` stopped cleanly before epoch 3 batch 67.
  Not reported: the `taskkill /F` during training (runbook D.1–D.3). It is covered by the
  CPU bit-identity tests and a `kill -9` test in the sandbox; rerun it before M2a.

## M1 — Post-hoc study on frozen HiVT-Lite (≈ 0.3 GPU-h)

- [x] 1.1 `src/uncertainty/frenet_np.py`: vectorized projector. Test: agrees with C++
  `cartesian_to_frenet` within 1e-9 m on random straight and curved references. _R7.5_
- [x] 1.2 `src/uncertainty/cp_variants.py`: `IsoTimewiseCalibrator`, `ScaleRectCalibrator`,
  `PlannerFrameCalibrator` (P and T). Tests: lemma property test (10,000 cases, R7.4);
  `S_T ≤ S_P` on every case; NaN handling; synthetic coverage. _R7.1–R7.4_
- [x] 1.3 Wrapper additions `obstacles_from_frenet_boxes`, `obstacles_from_rectangles`, and
  the d-extent reach filter. Tests: windows and `t = 0` layout match
  `obstacles_from_prediction`; corner projection on a straight reference; C++ contract tests
  unchanged. _R8.1–R8.5_
- [x] 1.4 `scripts/export_predictions.py`: resumable per-split memmaps keyed by checkpoint
  SHA-256. Run it for HiVT-Lite on `train_calibration` and `val_dev`. _R4.7_
- [x] 1.5 `scripts/planner_cp_study.py`: E filter, 12 arms × 3 α + `no_cp`, 12-process
  resumable planner runs, the metrics of R9.2, McNemar, paired bootstrap, Clopper–Pearson,
  Holm, curves, Markdown and JSON report. Refuses `val_final` without preregistration.
  _R1.4, R7.6, R9.1–R9.4_
- [x] 1.6 (commands in `docs/m1_runbook.md`) **Gate G1:** run the study on `val_dev` and
  report the primary comparison.
  **Passed** (12,439 eligible `val_dev` scenarios; calibration n = 19,890; checkpoint
  SHA-256 `2c242d9193711b6f…`): PN-T-sugeno@0.1 vs ISO-P-sugeno@0.1 `feasible_rate`
  0.8518 vs 0.7423 (Δ +10.95 pp; McNemar b = 1362, c = 0, p below double precision),
  `true_overlap_rate` 0.0203 vs 0.0282 (one-sided 95% upper bound of Δ −0.64 pp, margin
  +0.5 pp), PN-T coverage 0.9022 [0.8969, 0.9074]. Whole study 4.4 min (planning 3.9 min,
  12 workers). Exploratory: PN-T-none@0.1 reached 0.8570 feasible, 0.0199 overlap,
  coverage 0.9051 [0.8999, 0.9102], so Sugeno weighting did not help on `val_dev`. If it
  fails, stop (or record your decision in the +2 to +5 pp band).

## M2a — HiVT-Lite-Map on the 25% subset (≈ 5–6 GPU-h)

- [x] 2.1 `src/predictor/hivt_lite_map.py`: encoder (type embedding, map PointNet, kNN fusion
  on anchors only), proposal + refinement decoder, oriented head and `scale_axes`, isotropic
  variant. Tests: output contract, rigid-transform invariance ≤ 1e-4 m, masked inputs
  ignored, `input_keys` excludes targets, future-row removal leaves inputs identical,
  ≤ 5.0 M parameters, kNN candidate tensor shape. _R6.1–R6.5_
- [x] 2.2 `HiVTLiteMapLoss`. Tests: finite bf16 backward pass; NLL equals a closed form on a
  toy case; `k_F` selection matches brier's `k*`. _R6.6_
- [ ] 2.3 (commands in `docs/m2a_runbook.md`) Smoke run on 2,000 scenarios plus a 500-step profile at batch 32 (and 48, if it
  fits).
  2.1/2.2 done: 2.75 M parameters; trainer flags `--model hivt_lite_map`, `--head`,
  `--grad-accum`, `--train-subset-fraction/--train-subset-seed`, `--weight-decay`; resume is
  bit-identical with gradient accumulation (CPU test); export and the planner study accept
  the new checkpoints. Before 2.4: rerun the G0 training kill test (runbook D.1–D.3).
- [x] 2.4 Two subset runs (oriented and isotropic head), 20 epochs each, `--stop-at 13:40`.
- [x] 2.5 **Gate G2a** (memory, time projection, `val_dev` minFDE6 ≤ 2.709 m, the score of
  HiVT-Lite on the same subset and schedule; revised from an unmeasured 1.75 guess).
  **Failed on accuracy**, against both the old and the revised threshold. 25% subset (44,960 scenarios), 20 epochs, effective batch 64:
  `val_dev` minFDE6 2.953 oriented / 3.088 isotropic (minADE6 1.178 / 1.204, MR6 0.408 /
  0.412). Reserved VRAM 3.39 GB (pass). Projected full epoch 19.7 / 19.4 min (pass). Free
  VRAM 0.49 GB on the oriented run (fail; reserved memory was identical on both runs, so
  the desktop used it). The 2.3 profile measured 3.375 GB reserved and 17.4 min per epoch.
  A `KeyboardInterrupt` and `--resume auto` at epoch 14 worked cleanly.
- [x] 2.6 Diagnosis before M2b (`docs/m2a_audit.md`, commands in `docs/m2a_runbook.md`):
  `scripts/diagnose_m2a.py` D0–D9 on both subset checkpoints, plus D3, HiVT-Lite on the
  same subset and schedule.
  D3 done: HiVT-Lite on the same 25% subset and schedule reaches `val_dev` minFDE6 2.709 /
  MR6 0.385 (minADE6 1.137), better than HiVT-Lite-Map (2.953 / 0.408). At equal data
  and schedule the map model is 9% worse. HiVT-Lite diagnosis: val/seen minFDE6 1.04 and
  unseen train 2.645, so no overfitting; 86% of the 1/b weight falls on 0–2 s, but the
  regression gradient norm splits 43/28.5/28.5% over 0–2/2–4/4–6 s. The map-model
  diagnoses wait on the D9 cuDNN fix.
  Done. No overfitting (val/seen 1.04 for all three). The map is used (+27% without it,
  +73% with a wrong map). The whole gap to HiVT-Lite comes from endpoints within 25 m
  (+0.31 m), while the map model is better at 50–80 m. Dead modes 6.4% against 0.1%,
  collapsed 3.7% against 0.0%. Details and the per-bin table: `docs/m2a_audit.md`.
- [x] 2.7 Fix experiment `m2a_fix1` (`docs/m2a_audit.md`, command in `docs/m2a_runbook.md`):
  `--mode-query concat --agent-neighbors all_agents --decoder-knn 192`, otherwise identical
  to `m2a_oriented`. Compare with 2.953 (M2a) and 2.709 (HiVT-Lite, same data); decision
  rules in the audit. G2a passes if `val_dev` minFDE6 ≤ 2.709 m and the resource checks pass.
  **Done; G2a passes.** `val_dev` minFDE6 2.702 (training log, bf16) / 2.707 (fp32),
  brier-minFDE6 3.237, minADE6 1.110, MR6 0.375. Reserved VRAM 4.29 GB, min free 0.78 GB,
  projected full epoch 22.6 min. The minFDE6 margin over HiVT-Lite is within noise: the
  map model loses 0.227 m on endpoints within 25 m and gains 0.230 m beyond. The brier
  gain over HiVT-Lite is all in mode probabilities. `summarize_run.py` now checks 2.709.
- [x] 2.8 Slow-agent deficit: motion diagnostics (D10, D9 stationary/moving gradient, D6
  best mode dead) on `m2a_fix1` and HiVT-Lite, then `m2a_fix2_focal` (`m2a_fix1` +
  `--other-agent-weight 0`). Cause, predictions and decision rules: `docs/m2a_audit.md`;
  commands: `docs/m2a_runbook.md` §2.8.
  **Done. `m2a_fix2_focal` passes G2a on all four checks:** `val_dev` minFDE6 2.136 (fp32;
  2.137 in the training log), brier-minFDE6 2.706, minADE6 0.963, MR6 0.318 (`m2a_fix1`:
  2.707 / 3.237 / 1.110 / 0.375). Reserved VRAM 4.29 GB, min free 0.85 GB, 23.2 min per
  full epoch. The gain over `m2a_fix1` comes from endpoints at 0–50 m (−0.571 m); against
  HiVT-Lite on the same data it is −0.573 m, mostly 10–50 m (−0.473 m). No collapsed modes
  in any bin. Non-focal minFDE6 rose from 0.755 to 3.297 (they are no longer trained).
  **Locked M2b configuration:** `--head oriented --mode-query concat --agent-neighbors
  all_agents --agent-map-knn 32 --decoder-knn 192 --other-agent-weight 0` (design.md §5;
  decisions in `docs/decisions.md`).

## M3a — Post-hoc study on the subset models (CPU)

Commands: `docs/m2b_runbook.md` §1. The results were reported after M2b had run.

- [x] 3.1 Export predictions and run the study on `val_dev` for `m2a_fix2_focal` (the
  configuration M2b scales up) and for the matched head pair `m2a_oriented` /
  `m2a_isotropic`.
  Done. PN-T-sugeno vs ISO-P-sugeno at α = 0.1:

  | run | feasible | Δ | true overlap | PN-T coverage |
  |---|---|---|---|---|
  | `m2a_oriented` | 0.8327 vs 0.7218 | +11.09 pp | 0.0191 vs 0.0313 | 0.9010 |
  | `m2a_isotropic` | 0.8359 vs 0.7189 | +11.70 pp | 0.0198 vs 0.0311 | 0.9000 |
  | `m2a_fix2_focal` | 0.8623 vs 0.7534 | +10.89 pp | 0.0173 vs 0.0283 | 0.9030 |
- [x] 3.2 **Head choice** (before M2b): oriented if its PN-T-sugeno@0.1
  `mean_half_d_window11_m` is ≥ 10% below the isotropic one at matched coverage; otherwise
  isotropic. The rule ignores accuracy, and the oriented head was also more accurate in the
  matched pair (`val_dev` minFDE6 2.953 vs 3.086). If the rule picks isotropic, the
  recommendation is to keep oriented anyway; either way the user decides and the decision
  goes into `docs/decisions.md`.
  **Rule overridden by the user; M2b used oriented.** The rule picks isotropic (`half_d`
  6.688 m oriented, 6.642 m isotropic, ratio 1.007); reasons in `docs/decisions.md` (7).
- [x] 3.3 **Gate G3a** on `m2a_fix2_focal` (can run on the CPU while M2b trains): the
  primary comparison gives ≥ +5 pp and passes non-inferiority. Failure action
  (requirements.md): report C2 for HiVT-Lite only and skip M5; M2b still runs.
  **Passed:** +10.89 pp, with lower true overlap than ISO-P (0.0173 vs 0.0283).

## M2b — Full run (≈ 10–16 GPU-h)

- [x] 4.1 40 epochs on full `train_fit` with the locked configuration (2.8) and the head
  from 3.2, outage-safe schedule, last epoch reported (`--select last`). Command:
  `docs/m2b_runbook.md` §2. Expected about 15.5 h. Do not pull code changes while it runs.
  Scaling estimate from the subset (not a gate): `val_dev` minFDE6 about 1.6–1.8,
  brier-minFDE6 about 2.2–2.4.
  **Done:** `runs/m2b_map_focal/final.pt` (SHA-256 `191fa2448ba76b90…`). `val_dev`
  (12,439): minFDE6 1.622, brier-minFDE6 2.161, minADE6 0.773, MR6 0.230.
- [x] 4.2 **Gate G2b** (`val_dev` minFDE6 ≤ 1.50, brier-minFDE6 ≤ 2.15), from
  `scripts/diagnose_m2a.py` (D1 val). `summarize_run.py` reports resources only for this
  run; its `g2a` field does not apply. If G2b fails, the failure action is to report it;
  the thresholds are not changed after the result.
  **Not met:** minFDE6 1.622 > 1.50 and brier-minFDE6 2.161 > 2.15 (by 0.011). Report the
  numbers as they are and make no claim of a strong predictor (requirements.md, G2b).

## M3b / M4 — Final evaluation

- [x] 5.1 Post-hoc study on the M2b model (`val_dev`), latency report (R5.4).
  **Study done** (`runs/m3b_map_focal`; calibration n = 19,890, 12,439 eligible, checkpoint
  `191fa2448ba76b90…`). The report's verdict line reads "Gate G1" because the script labels
  every study that way; no gate is defined for M3b.
  - PN-T-sugeno@0.1 vs ISO-P-sugeno@0.1: feasible 0.8854 vs 0.7907 (**+9.47 pp**, McNemar
    log10 p = −351.8); true overlap 0.0162 vs 0.0258 (one-sided 95% upper bound of Δ
    −0.81 pp, margin +0.5 pp); coverage 0.9017 [0.8963, 0.9069].
  - PN-T-sugeno@0.1: mean slack 0.389, `half_d` window 6 / 11 = 3.45 / 4.93 m, box area
    140.6 m² (ISO-P-sugeno 215.6).
  - PN-T-none@0.1: feasible 0.8916, overlap 0.0165, coverage 0.9059, area 135.5 m²,
    `half_d` 3.40 / 4.82 m.
  - `no_cp` reference: feasible 0.9692, overlap 0.0164, area 53.3 m².
  - PN-T overlap over all scenarios is about the same as with no tubes (0.0162 vs 0.0164).
  - Among each arm's feasible plans, true overlaps were: `no_cp` 114 of 12,056, ISO-P 1 of
    9,835, PN-T-sugeno 4 of 11,013, PN-T-none 7 of 11,091. Paired on scenarios where both
    plans are feasible: PN-T vs `no_cp` 4 vs 88 (n = 11,013, McNemar p = 1.0e-25), vs ISO-P
    3 vs 1 (n = 9,834, p = 0.5), vs PN-T-none 4 vs 7 (n = 10,934, p = 0.25).
  - H6 ratio 0.939. Sugeno weighting lowered feasibility in all 18 geometry × operator × α
    cells; PN-T-sugeno vs PN-T-none: −0.63 pp, log10 p = −6.4.
  - Latency (R5.4) done: batch 1, float32, RTX 4060, 1,000 calls. Total p50 / p95 / p99:
    HiVT-Lite-Map 38.2 / 54.2 / 78.4 ms (forward 29.8 ms p50, plan 4.2 ms p50 and 42.3 ms
    p99); HiVT-Lite 8.0 / 20.0 / 43.0 ms.
- [x] 5.2 Write and commit `docs/preregistration.md` (checkpoint hashes, commit, config
  hashes, primary endpoint, margins, thresholds).
  **Locked** with H7 (decision 11). Scripts: `scripts/eval_accuracy.py` (accuracy with
  bootstrap CIs), `scripts/prereg_values.py` (locked values and commands); the lock now also
  checks the code commit. `val_dev` accuracy dry run: HiVT-Lite-Map minFDE6 1.6225
  [1.5879, 1.6578], brier 2.1609 [2.1263, 2.1968]; HiVT-Lite 2.2347, 2.8773. `val_dev`
  steps ISO-P → ISO-T → SR-T → PN-T: map model +2.88 / +3.24 / +3.35 pp, HiVT-Lite
  +4.20 / +1.89 / +4.86 pp.
- [x] 5.3 Single `val_final` run of the study for HiVT-Lite and HiVT-Lite-Map; accuracy
  metrics with bootstrap CIs; H1–H7 marked met or not met; disclosures (design.md §9).
  **Done** (`docs/val_final_results.md`): PN-T vs ISO-P +9.04 pp (map) and +10.62 pp
  (HiVT-Lite), H7 +3.32 and +4.68 pp, all four confirmatory tests pass. H1–H3 not met. One
  deviation: the planner was not rebuilt (`cpp/` unchanged). The map model's full planner
  report is not archived (excerpt in `docs/val_final/`). Recommended configuration after
  the run: HiVT-Lite-Map with PN-T-none (decision 12).
- [ ] 5.4 (Optional) AV2 test-server export, accuracy only.

## Optional

- [ ] M5 — C4 conformal-training study (only if G3a passed): post-hoc vs hard quantile vs
  smooth quantile vs CVaR vs VR-ConfTr-style; 3 seeds; CP batch 32/64/128; gradient
  variance and floor fraction per mode. Scoped in a separate spec before starting.
- [ ] M6 — Map-derived curved ego reference (only if G1 passed): rerun M1/M3 arms with the
  AV's lane centerline as `ρ`.
