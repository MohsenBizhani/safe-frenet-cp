# Results on `val_final` (task 5.3)

Preregistration: [preregistration.md](preregistration.md), locked in `cc8fbe3` (code commit
`bdafd11`). Each preregistered command ran once, in order, all at `cc8fbe3`
([access log](val_final/access_log.jsonl)). Calibration: `train_calibration`, n = 19,890.
Evaluation: `val_final`, n = 12,549. The disclosures in the preregistration (§10) apply.

Reports: [HiVT-Lite planner study](val_final/report_hivt_lite.md),
[HiVT-Lite-Map excerpt](val_final/report_map_excerpt.md),
[accuracy](val_final/accuracy_val_final.md),
[conditional coverage](val_final/conditional_coverage.txt). The full HiVT-Lite-Map planner
report is not archived; its numbers are as the user pasted them. Its conditional coverage
counts add up to its reported coverage (11,239 of 12,549).

## 1. Confirmatory tests (fixed sequence, α = 0.1)

| # | Test | Δ feasible | McNemar log10 p | Δ true overlap, upper 95% bound | PN-T coverage [95% CI] | Result |
|---|---|---|---|---|---|---|
| 1 | PN-T vs ISO-P, HiVT-Lite-Map | +9.04 pp (0.8864 vs 0.7959) | −341.4 | −0.91 pp | 0.8956 [0.8901, 0.9009] | **pass** |
| 2 | PN-T vs ISO-P, HiVT-Lite | +10.62 pp (0.8554 vs 0.7491) | −401.0 | −0.84 pp | 0.8974 [0.8920, 0.9027] | **pass** |
| 3 | H7: PN-T vs SR-T, HiVT-Lite-Map | +3.32 pp | −124.9 | −0.30 pp | as test 1 | **pass** |
| 4 | H7: PN-T vs SR-T, HiVT-Lite | +4.68 pp | −174.2 | −0.36 pp | as test 2 | **pass** |

All four pass, so all four are confirmatory. Coverage point estimates are 0.44 pp
(HiVT-Lite-Map) and 0.26 pp (HiVT-Lite) below the nominal 0.90, and both intervals include
0.90. The validity condition for HiVT-Lite-Map passes by 0.09 pp.

## 2. Hypotheses

| ID | Quantity (must / goal) | HiVT-Lite-Map | HiVT-Lite |
|---|---|---|---|
| H1 | brier-minFDE6 (≤ 2.15 / ≤ 1.98) | 2.1928: **not met** | — |
| H2 | minFDE6 (≤ 1.50 / ≤ 1.39 m) | 1.6532: **not met** | — |
| H3 | MR6 (≤ 0.20 / ≤ 0.18) | 0.2369: **not met** | — |
| H4 | Δ feasible vs ISO-P (≥ +5 / ≥ +10 pp) | +9.04: must met, goal not | +10.62: must and goal met |
| H5 | overlap non-inferiority (pass / Δ ≤ 0) | must and goal met | must and goal met |
| H6 | `half_d` at 6 s, PN-T / PN-P (≤ 1.0 / ≤ 0.9) | 0.938: must met, goal not | 0.908: must met, goal not |
| H7 | Δ feasible vs SR-T (≥ +2 pp) | +3.32: met | +4.68: met |

## 3. Accuracy

Means with 95% bootstrap intervals; differences are paired.

| | HiVT-Lite-Map | HiVT-Lite | Difference |
|---|---|---|---|
| minFDE6 (m) | 1.6532 [1.6167, 1.6898] | 2.2726 [2.2193, 2.3272] | −0.6194 [−0.6629, −0.5762] |
| brier-minFDE6 | 2.1928 [2.1562, 2.2298] | 2.9148 [2.8611, 2.9697] | −0.7220 [−0.7654, −0.6787] |
| MR6 | 0.2369 [0.2295, 0.2445] | 0.3359 [0.3277, 0.3441] | −0.0990 [−0.1069, −0.0910] |
| minADE6 (m) | 0.7917 [0.7779, 0.8055] | 0.9853 [0.9666, 1.0045] | −0.1937 [−0.2081, −0.1794] |
| minADE6-AV2 (m) | 0.8640 [0.8494, 0.8784] | 1.0699 [1.0503, 1.0898] | −0.2059 [−0.2213, −0.1907] |

Use minADE6-AV2 when comparing with published Argoverse numbers, which are on other splits.
HiVT-Lite's values are not fully held out (disclosure 2).

## 4. `val_dev` against `val_final`

| | Map `val_dev` | Map `val_final` | HiVT-Lite `val_dev` | HiVT-Lite `val_final` |
|---|---|---|---|---|
| Δ feasible, PN-T vs ISO-P | +9.47 pp | +9.04 pp | +10.95 pp | +10.62 pp |
| Δ feasible, PN-T vs SR-T | +3.35 pp | +3.32 pp | +4.86 pp | +4.68 pp |
| PN-T coverage | 0.9017 | 0.8956 | 0.9022 | 0.8974 |
| minFDE6 (m) | 1.6225 | 1.6532 | 2.2347 | 2.2726 |

minFDE6 is 0.03–0.04 m worse on `val_final` for both predictors, including the one whose
configuration was not chosen on `val_dev`, so `val_final` is slightly harder.

## 5. Exploratory

### 5.1 Where the gain comes from

| Step | HiVT-Lite-Map | HiVT-Lite |
|---|---|---|
| Timewise operator (ISO-P → ISO-T) | +2.71 pp | +4.06 pp |
| Oriented sets (ISO-T → SR-T) | +3.02 pp | +1.89 pp |
| Planner-frame calibration (SR-T → PN-T, H7) | +3.32 pp | +4.68 pp |

HiVT-Lite predicts no scale axes, so its oriented sets follow the focal agent's axes.

### 5.2 Safety

Over **all plans** (the preregistered measure), PN-T overlaps less than ISO-P: 0.0193
against 0.0300 (map) and 0.0241 against 0.0342 (HiVT-Lite). For HiVT-Lite it overlaps
**more than with no tubes** (0.0198). Most overlaps come from infeasible plans, for which
the planner returns its least bad trajectory.

Among **feasible plans**, which a system would execute (HiVT-Lite):

| arm | feasible plans | with true overlap | share of all scenarios |
|---|---|---|---|
| `no_cp` | 12,086 | 120 | 0.956% |
| ISO-P-sugeno | 9,401 | 0 | 0.000% |
| PN-T-sugeno | 10,734 | 8 | 0.064% |
| PN-T-none | 10,798 | 8 | 0.064% |

Paired on scenarios where both plans are feasible:

| comparison | HiVT-Lite | HiVT-Lite-Map |
|---|---|---|
| PN-T vs `no_cp` | 8 vs 80 of 10,734 (p = 7.8e-20) | 5 vs 93 of 11,123 (p = 6.5e-27) |
| PN-T vs ISO-P | 6 vs 0 of 9,401 (p = 0.031) | 5 vs 1 of 9,988 (p = 0.125) |
| PN-T vs PN-T-none | 8 vs 6 of 10,611 (p = 0.5) | 5 vs 9 of 11,054 (p = 0.22) |

The tubes remove most overlaps among executed plans. PN-T's smaller sets also let through a
few that ISO-P's larger sets avoided, for both predictors (p values are uncorrected).

### 5.3 Sugeno weighting

For HiVT-Lite, the unweighted arm is feasible more often in all 18 geometry × operator × α
cells. PN-T-sugeno against PN-T-none: −0.51 pp (123 / 187 discordant, log10 p = −3.5). For
HiVT-Lite-Map at α = 0.1: −0.46 pp (0.8864 against 0.8910). `val_dev` showed the same
direction for both predictors.

### 5.4 Latency (`val_dev`, RTX 4060, batch 1, float32, 1,000 calls)

| | total p50 | p95 | p99 | planning stage p99 |
|---|---|---|---|---|
| HiVT-Lite-Map | 38.2 ms | 54.2 ms | 78.4 ms | 42.3 ms |
| HiVT-Lite | 8.0 ms | 20.0 ms | 43.0 ms | 30.6 ms |

Both p99 totals fit a 100 ms (10 Hz) cycle; the stages exclude perception. The planning
stage varies most: 4.2 ms at p50 and 42.3 ms at p99 for the map model.

### 5.5 Conditional coverage (α = 0.1)

| group (focal agent) | n | Map PN-T | Map ISO-P | Lite PN-T | Lite ISO-P |
|---|---|---|---|---|---|
| Sugeno weight, lowest third | 4,204 | 0.830 | 0.810 | 0.839 | 0.802 |
| Sugeno weight, middle third | 4,126 | 0.918 | 0.939 | 0.914 | 0.938 |
| Sugeno weight, highest third | 4,219 | 0.939 | 0.958 | 0.940 | 0.959 |
| speed 0–2 m/s | 3,297 | 0.868 | 0.856 | 0.872 | 0.853 |
| speed 2–8 m/s | 4,869 | 0.904 | 0.913 | 0.902 | 0.911 |
| speed 8–15 m/s | 3,793 | 0.909 | 0.923 | 0.916 | 0.922 |
| speed ≥ 15 m/s | 590 | 0.893 | 0.927 | 0.885 | 0.917 |
| vehicle | 11,112 | 0.897 | 0.902 | 0.898 | 0.900 |
| pedestrian | 799 | 0.892 | 0.929 | 0.894 | 0.935 |
| bus | 414 | 0.860 | 0.833 | 0.899 | 0.821 |
| cyclist | 157 | 0.904 | 0.936 | 0.873 | 0.904 |
| motorcyclist | 67 | 0.836 | 0.940 | 0.881 | 0.910 |

Speed and type refer to the focal agent. The thirds split the Sugeno weight at the terciles
of the calibration set. Confidence intervals are in
[conditional_coverage.txt](val_final/conditional_coverage.txt); they lie entirely below
0.90 for the lowest third and for agents slower than 2 m/s in all four columns, and for
buses in three. All four columns use the Sugeno weighting.

**The weighting causes most of the gap between the thirds, and the slow-agent
under-coverage.** A check run after the results, on `val_dev` with HiVT-Lite-Map, computed
PN-T coverage by third with and without it:

| Sugeno weight third | n | PN-T-sugeno [95% CI] | PN-T-none [95% CI] |
|---|---|---|---|
| lowest | 4,102 | 0.8354 [0.8237, 0.8467] | 0.9093 [0.9001, 0.9179] |
| middle | 4,208 | 0.9292 [0.9210, 0.9368] | 0.9128 [0.9039, 0.9211] |
| highest | 4,129 | 0.9395 [0.9317, 0.9465] | 0.8956 [0.8859, 0.9048] |

The spread falls from 10.4 pp to 1.7 pp without the weighting. The counts add up to the
`val_dev` coverages of the two arms (0.9017 and 0.9059). The remaining 1.7 pp is small but
may not be noise (chi-square over the three thirds, p = 0.018, post hoc). Without weights the
highest third is covered least, so the risk cues may carry some information, which the
hand-set values overcorrect by a wide margin.

The check was run by the user with:

```powershell
python -c "import sys, numpy as np; sys.path.insert(0,'.'); from scripts import planner_cp_study as p; a=p.parse_args(['--checkpoint','runs/m2b_map_focal/final.pt']); sha=p.file_sha256(a.checkpoint); c=p.load_split(a,'train_calibration',sha); d=p.load_split(a,'val_dev',sha); cs=p.compute_scores(c); ds=p.compute_scores(d); e=np.quantile(cs['weights'][cs['keep']],[0,1/3,2/3,1]); e[0],e[-1]=-np.inf,np.inf; [print(arm, g, s['n'], round(s['coverage'],4)) for arm in ('PN-T-sugeno','PN-T-none') for g,s in p.conditional_coverage(ds['scores'][arm], p.conformal_quantile(cs['scores'][arm][cs['keep']],0.1), ds['keep'], d, ds['weights'], e).items() if g.startswith('sugeno')]"
```

The same command without `if g.startswith('sugeno')` gives speed and type (`val_dev`,
HiVT-Lite-Map; — means not reported):

| group (focal agent) | n | PN-T-sugeno | PN-T-none |
|---|---|---|---|
| speed 0–2 m/s | 3,179 | 0.881 | 0.926 |
| speed 2–8 m/s | — | — | 0.902 |
| speed 8–15 m/s | — | — | 0.895 |
| speed ≥ 15 m/s | — | — | 0.903 |
| vehicle | 11,022 | 0.903 | 0.905 |
| pedestrian | 773 | 0.903 | 0.926 |
| bus | 431 | 0.870 | 0.886 |
| cyclist | 146 | 0.890 | 0.897 |

Focal agents under 2 m/s are under-covered only with the weighting (0.881, against 0.926
without, which is above the target). The lowest reported PN-T-none group is buses (0.886,
95% interval 0.852 to 0.915).

## 6. Deviation from the preregistration

**§11 step 2, planner rebuild.** `cmake --build` failed because the PowerShell session had no
MSVC environment, so the existing binary ran. `cpp/` has not changed since `200fe5f`
(2026-12-30). Builds from before that commit cannot accept the time windows the wrapper
passes, so the binary was built from the current C++ source. Compiler version and flags were
not checked. An optional check is to rebuild in a Developer PowerShell and rerun the map
model's `val_dev` study into a new `--out-dir`; identical rates would confirm the binary.

## 7. What the results support

Supported:
- At the same nominal coverage, planner-native timewise tubes give more feasible plans than
  Sugeno-CP discs for both predictors (+9.0 and +10.6 pp), without more overlap over all
  plans.
- Calibrating in the planner's frame adds +3.3 and +4.7 pp beyond timewise, oriented sets.
- The Sugeno weighting causes most of the coverage gap between weight groups, and the
  under-coverage of focal agents under 2 m/s (`val_dev`, post hoc).

Not supported:
- That PN-T is safer than ISO-P. Among feasible plans ISO-P had fewer overlaps.
- A benefit from the Sugeno weighting.
- A strong predictor (H1–H3 and gate G2b not met).
- Anything about agents other than the focal one, or closed-loop driving.

## 8. Recommended configuration (post hoc)

**HiVT-Lite-Map with PN-T-none at α = 0.1**, chosen by the user after the `val_final` results
were seen. The preregistered primary arm stays PN-T-sugeno, and the confirmatory results in
section 1 are for it.

| HiVT-Lite-Map, `val_final` | PN-T-none | PN-T-sugeno |
|---|---|---|
| Feasible | 0.8910 | 0.8864 |
| Coverage [95% CI] | 0.8982 [0.8928, 0.9035] | 0.8956 [0.8901, 0.9009] |
| Overlaps where both are feasible (n = 11,054) | 9 | 5 |

The case for it: slightly more feasible plans with one component fewer, and `val_dev` showed
the same direction (0.8916 against 0.8854). On `val_dev` its coverage is also far more even
across the Sugeno-weight thirds (0.896 to 0.913 against 0.835 to 0.940), and it does not
under-cover slow agents (section 5.5). It is not shown to be safer, and its conditional
coverage has not been computed on `val_final`. Its box area is 134.9 m² and `half_d` at 6 s
is 4.81 m. Latency (38 ms p50, 78 ms p99) was measured with PN-T-sugeno boxes on `val_dev`.
