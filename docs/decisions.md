# Decisions log

Decisions that change the plan in `.kiro/specs/planner-native-cp/`, with their evidence.
Development data only (`train_fit`, `train_calibration`, `val_dev`); `val_final` is
untouched.

| # | Milestone | Decision | Evidence | Status |
|---|---|---|---|---|
| 1 | M1 | No decision needed: Gate G1 passed outright (+10.95 pp feasibility), not in the +2 to +5 pp band that requires a user decision. | `runs/m1_hivt_lite/report.md` | Closed |
| 2 | M2a | Gate G2a accuracy threshold revised from 1.75 m (an unmeasured guess) to 2.709 m: HiVT-Lite's `val_dev` minFDE6 on the same 25% subset and 20-epoch schedule. Approved by the user before `m2a_fix1` finished. | `runs/m2a_hivt_lite_subset`; commit `c868ca3` | Closed |
| 3 | M2a | Adopt F1–F3: concatenated mode queries, all-agent fusion, full decoder view. | `m2a_fix1` matched HiVT-Lite (2.707 vs 2.710) where `m2a_oriented` lost (2.953); `docs/m2a_audit.md` | Closed |
| 4 | M2a | Supervise only the focal agent (`--other-agent-weight 0`) instead of 0.5 for the other predicted agents. | `m2a_fix2_focal`: `val_dev` minFDE6 2.707 → 2.136, brier-minFDE6 3.237 → 2.706. Non-focal scored tracks are 77% stationary at t = 49 and only 9% of those start, against 75–84% of stationary focal agents. | Closed |
| 5 | M2a | Consequences of decision 4, to be disclosed in the paper. Non-focal predictions are untrained (minFDE6 0.755 → 3.297) and must not be used as obstacles. The learned "stopped agents start" prior reflects AV2's focal-track selection, which uses the future. Results hold for that focal-agent population. | `runs/m2a_fix2_focal/diagnosis.json` (D7, D10) | Closed |
| 6 | M2b | Lock the M2b configuration: `--head oriented --mode-query concat --agent-neighbors all_agents --agent-map-knn 32 --decoder-knn 192 --other-agent-weight 0`, 40 epochs on all of `train_fit`, last epoch reported. | Decisions 3–4; design.md §5 | Closed, pending 7 |
| 7 | M3a | Head for M2b (task 3.2): oriented unless the half_d rule picks isotropic and the user follows the rule. M2b used `--head oriented` before the comparison was recorded. Both studies ran; PN-T-sugeno feasibility was 0.8327 (oriented) and 0.8359 (isotropic) at coverage 0.901 and 0.900. | `runs/m3a_oriented`, `runs/m3a_isotropic` | Open: record the `half_d` rule result before locking, and disclose it |
| 8 | M4 | Keep PN-T-sugeno as the primary planner arm. It was fixed before any study ran and differs from the baseline ISO-P-sugeno only in geometry and operator. PN-T-none was slightly more often feasible on `val_dev` for both predictors (0.8570 vs 0.8518, 0.8916 vs 0.8854), so the Sugeno weighting has shown no benefit; PN-T-sugeno vs PN-T-none is a listed exploratory test. The feasible-only overlap counts (4 vs 7) are too small to separate the two. | `runs/m1_hivt_lite/report.json`, `runs/m3b_map_focal/report.json` | Closed |
| 9 | M2b | Gate G2b not met: `val_dev` minFDE6 1.622 > 1.50 and brier-minFDE6 2.161 > 2.15. Per requirements.md, report it, claim no strong predictor and keep the thresholds. | `runs/m2b_map_focal` (user-reported diagnosis) | Closed by the gate's failure action |
| 10 | M4 | Test order on `val_final`: HiVT-Lite-Map first, HiVT-Lite as a confirmatory replication only if it passes. HiVT-Lite's checkpoint was selected on all of `dataset/val`, which includes `val_final`. | `docs/preregistration.md` §3 and §5 | Proposed, awaiting review |
