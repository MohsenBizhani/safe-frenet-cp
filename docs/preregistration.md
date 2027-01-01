# Preregistration: final evaluation on `val_final`

**Status: draft for review.** `val_final` stays locked: this file has no JSON block yet,
and the scripts refuse `val_final` until a committed version has one (section 12).

## 1. Claim under test

At the same nominal coverage (90%), planner-native timewise conformal tubes
(PN-T-sugeno) give the Frenet planner a feasible plan in more scenarios than the existing
Sugeno-CP discs (ISO-P-sugeno), without more overlap with the focal agent's recorded track
than a margin of 0.5 percentage points (pp).

## 2. Data

| Role | Split | Population |
|---|---|---|
| Conformal calibration | `train_calibration` (19,890) | E |
| Planner evaluation | `val_final` (12,549) | E |
| Accuracy | `val_final` | all scenarios with at least one valid future step |

**E:** the AV track exists at t = 49, the focal agent is not the AV, and at least one future
step is valid. `val_final` is a 50% hash split of `dataset/val` (seed 1001). Since the split
was made, it has only been preprocessed into the cache. The lock logs every granted access
to `runs/val_final_access.jsonl`, which should not exist before the first run. Disclosures 1
and 2 cover the time before the split.

## 3. Predictors

| Role | Checkpoint | SHA-256 starts | Weights | Checkpoint choice |
|---|---|---|---|---|
| Primary: HiVT-Lite-Map | `runs/m2b_map_focal/final.pt` | `191fa2448ba76b90` | 40 epochs on `train_fit` | last epoch |
| Replication: HiVT-Lite | `runs/hivt_fit_baseline/best_hivt_lite.pt` | `2c242d9193711b6f` | `train_fit` | best minFDE6 on all of `dataset/val` |

HiVT-Lite-Map is primary because HiVT-Lite's checkpoint was selected on data that includes
`val_final`.

## 4. Fixed method

- **Arms:** 3 geometries (ISO, SR, PN) × 2 operators (persistent P, timewise T) × 2
  weightings (Sugeno, none), as in design.md §4.1, plus `no_cp` (no tubes).
- **Conformal quantile:** per arm, the ⌈(n + 1)(1 − α)⌉-th smallest calibration score.
  Primary α = 0.1; α = 0.05 and 0.2 are also reported.
- **Sugeno weighting:** the hand-set consequents in the code.
- **Ego reference:** a straight line along the AV's heading at t = 49.
- **Planner:** default `PlannerConfig` (6 s horizon, 0.1 s step, 64 initial candidates, 500
  annealing iterations, seed 42).
- **Obstacles:** the focal agent only. The footprint of ego plus agent adds 4.7 m in s and
  2.0 m in d on each side, for every agent type.
- **Feasible:** the planner's `feasible` flag (no obstacle penetration, within its kinematic
  limits).
- **True overlap:** at some valid future step, the planned point is within 4.7 m in s and
  2.0 m in d of the focal agent's recorded position. All plans count, including infeasible
  ones.

## 5. Primary comparison and decision rule

For each predictor, PN-T-sugeno against ISO-P-sugeno at α = 0.1 on the same scenarios. The
predictor **passes** if all three hold:

1. **Feasibility:** the feasible rate rises by at least 5 pp, with exact two-sided McNemar
   p < 0.01.
2. **Safety:** the one-sided 95% upper bound of the true-overlap-rate difference is at most
   +0.5 pp (paired percentile bootstrap, 10,000 resamples, seed 0).
3. **Validity:** the upper end of the 95% Clopper–Pearson interval of PN-T-sugeno coverage
   is at least 0.90.

With about 12,500 scenarios McNemar rejects even small differences, so the 5 pp effect size
is the binding part of condition 1.

**Order (fixed sequence):** HiVT-Lite-Map is tested first. HiVT-Lite counts as a
confirmatory replication only if HiVT-Lite-Map passes; otherwise its result is reported as
exploratory. No further multiplicity correction is applied.

## 6. Hypotheses

Each is reported as met or not met on `val_final`.

| ID | Quantity | Must | Goal |
|---|---|---|---|
| H1 | brier-minFDE6, HiVT-Lite-Map | ≤ 2.15 | ≤ 1.98 |
| H2 | minFDE6, HiVT-Lite-Map | ≤ 1.50 m | ≤ 1.39 m |
| H3 | MR6, HiVT-Lite-Map | ≤ 0.20 | ≤ 0.18 |
| H4 | feasible rate, PN-T minus ISO-P (each predictor) | ≥ +5 pp and McNemar p < 0.01 | ≥ +10 pp |
| H5 | overlap non-inferiority (condition 2, each predictor) | pass | pass with difference ≤ 0 |
| H6 | mean `half_d` in window 11 (5.5 to 6 s), PN-T / PN-P (each predictor) | ≤ 1.0 | ≤ 0.9 |

H1–H3 are decided on the point estimate and reported with a 95% bootstrap interval. No claim
depends on them; HiVT-Lite-Map misses all three on `val_dev`. H6 is a sanity check. Each
PN-T box lies inside the matching PN-P box, but the mean covers only boxes that reach the
ego's lateral range, so H6 is not strictly implied.

## 7. Metric definitions

- **minFDE6** is measured at the last valid future step. **MR6** is the share of scenarios
  with minFDE6 > 2 m. **brier-minFDE6** is minFDE6 + (1 − p)², where p is the probability of
  the lowest-FDE mode.
- **minADE6** takes the smallest ADE over modes on its own. **minADE6-AV2** is the ADE of the
  lowest-FDE mode, the
  [Argoverse convention](https://github.com/argoverse/argoverse-api/blob/master/argoverse/evaluation/eval_forecasting.py).
- **Coverage** is the share of E with score at most q, with an exact Clopper–Pearson 95%
  interval.
- **Accuracy intervals** are percentile bootstraps over scenarios (10,000 resamples, seed 0).
  Differences between the two predictors are paired.

## 8. Exploratory analyses (no claims)

- All other arms and α values, and `no_cp`. McNemar p-values of the other α = 0.1 arms
  against ISO-P-sugeno are Holm-adjusted.
- Sugeno weighting: PN-T-sugeno against PN-T-none (paired McNemar on feasibility).
- Safety decomposition: overlaps among feasible plans, and paired overlap on the scenarios
  where both plans are feasible, against ISO-P-sugeno, `no_cp` and PN-T-none.
- Conditional coverage by speed bin, agent type and Sugeno-weight tercile.
- Latency is measured on `val_dev`, not on `val_final`.

## 9. Seen before locking (`val_dev`)

| | HiVT-Lite-Map | HiVT-Lite |
|---|---|---|
| Feasible, PN-T-sugeno / ISO-P-sugeno | 0.8854 / 0.7907 (+9.47 pp) | 0.8518 / 0.7423 (+10.95 pp) |
| True overlap, PN-T-sugeno / ISO-P-sugeno | 0.0162 / 0.0258 | 0.0203 / 0.0282 |
| Upper bound of the overlap difference | −0.81 pp | −0.64 pp |
| PN-T-sugeno coverage [95% CI] | 0.9017 [0.8963, 0.9069] | 0.9022 [0.8969, 0.9074] |
| Feasible, PN-T-none | 0.8916 | 0.8570 |
| `no_cp` feasible / true overlap | 0.9692 / 0.0164 | to be filled |
| minFDE6 / brier-minFDE6 | 1.622 / 2.161 | to be filled |
| MR6 / minADE6 | 0.230 / 0.773 | to be filled |
| H6 ratio | to be filled | to be filled |

The blanks come from the `val_dev` dry runs in `docs/m4_runbook.md` §1.

## 10. Disclosures

1. Before the split existed, the original HiVT-Lite, Sugeno-CP and planner pipeline was
   evaluated on all of `dataset/val`, which includes `val_final` (minFDE6 2.254,
   `feasible_rate` 0.974 without CP and 0.746 with it).
2. HiVT-Lite's best epoch was selected on all of `dataset/val`.
3. HiVT-Lite-Map's configuration was chosen on `val_dev`, which also served all gates.
4. The G2a accuracy threshold was revised after a failed run, from an unmeasured 1.75 m to
   2.709 m (HiVT-Lite on the same data). G2b was not met.
5. The head-choice rule (task 3.2) was not recorded before the full run, which used the
   oriented head. The rule applied to `val_dev`: to be filled.
6. The planner avoids only the focal agent. HiVT-Lite-Map's predictions for other agents are
   untrained and are never used as obstacles.
7. AV2 picks focal agents using the future. Focal-only training may have learned from this
   (for example that stopped agents start moving), so results hold for focal agents.
8. Evaluation is open loop: one plan from t = 49 against the recorded, non-reactive focal
   track, along a straight ego reference.
9. Coverage is marginal over E and assumes that calibration and test scenarios are
   exchangeable. Footprints are assumed aligned with the reference, and motion between
   0.1 s samples is covered only under bounded motion.
10. The primary arms certify different events. PN-T-sugeno covers the timewise event (at
    every step some mode's box holds the truth), which is what the planner needs.
    ISO-P-sugeno covers the stronger persistent event (one mode holds the whole future).
    The comparison measures the gain from calibrating the planner's event in the planner's
    coordinates; the ISO-T arms separate the two parts.
11. On `val_dev` with HiVT-Lite-Map, true overlap over all scenarios was about the same with
    PN-T tubes as with no tubes (0.0162 and 0.0164).

## 11. Running `val_final`

1. Freeze the code and run `scripts/prereg_values.py` (`docs/m4_runbook.md` §4). Its JSON
   block goes into section 12, and this file is committed. The lock then refuses if any file
   under `src/`, `scripts/`, `cpp/` or `splits/` differs from `code_commit`.
2. Rebuild the C++ planner from that commit. The lock does not hash the binary.
3. Run these commands once, in this order, from the repository root:

```powershell
python scripts/export_predictions.py --checkpoint runs/m2b_map_focal/final.pt --cache-dir cache --split val_final --prereg docs/preregistration.md
python scripts/export_predictions.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --split val_final --prereg docs/preregistration.md
python scripts/planner_cp_study.py --checkpoint runs/m2b_map_focal/final.pt --cache-dir cache --eval-split val_final --prereg docs/preregistration.md --out-dir runs/m4_map_focal
python scripts/planner_cp_study.py --checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --eval-split val_final --prereg docs/preregistration.md --out-dir runs/m4_hivt_lite
python scripts/eval_accuracy.py --checkpoint runs/m2b_map_focal/final.pt --baseline-checkpoint runs/hivt_fit_baseline/best_hivt_lite.pt --cache-dir cache --split val_final --prereg docs/preregistration.md --out-dir runs/m4_accuracy
```

4. An interrupted command is rerun unchanged and resumes.
5. Any other rerun after a `val_final` number has been seen is a deviation: report both
   results and the reason. A code change needs a new version of this file, and
   `runs/m4_*` and `runs/predictions/*/val_final` must be deleted first.

## 12. Locked values

To be filled with the output of `scripts/prereg_values.py`: the code commit, both checkpoint
SHA-256 values, the three analysis config hashes and the cache manifest hashes.
