# safe-frenet-cp

Motion forecasting and trajectory planning on Argoverse 2 with conformal prediction sets
built for the planner: a vector-transformer forecaster, split conformal calibration in the
planner's Frenet frame, and a C++ Frenet planner. Built for a single RTX 4060 (8 GB).

## Recommended configuration

**HiVT-Lite-Map with `PN-T-none` at α = 0.1:** split conformal prediction with the
planner-native (`PN`), timewise (`T`) score and no Sugeno weighting (`none`). It was chosen
after the `val_final` results were seen; `val_dev` pointed the same way. The preregistered
primary arm is `PN-T-sugeno`.

| HiVT-Lite-Map on `val_final` (n = 12,549) | `PN-T-none` (recommended) | `PN-T-sugeno` (preregistered primary) | `ISO-P-sugeno` (baseline) |
|---|---|---|---|
| Scenarios with a feasible plan | 0.8910 | 0.8864 | 0.7959 |
| Coverage [95% CI] | 0.8982 [0.8928, 0.9035] | 0.8956 [0.8901, 0.9009] | 0.9020 [0.8966, 0.9071] |

Each arm's coverage is of its own event. `ISO-P` covers the stronger one: a single mode
holds the whole future.

`PN-T-none` blocks 134.9 m² per box on average, with a mean lateral half-width of 4.81 m at
6 s (both include the ego and agent footprint). One planning cycle at batch 1 takes 38 ms
(p50) and 78 ms (p99) on the RTX 4060, without perception. Latency was measured on `val_dev`
with the `PN-T-sugeno` boxes.

## Interactive demo

[`docs/demo/`](docs/demo/) replays selected `val_dev` scenarios with the three tube sets side
by side: pan, zoom, scrub and overlay. `python scripts/export_demo_json.py` picks the
scenarios by fixed rules, replans them, checks them against the planner study and embeds the
data, so `docs/demo/index.html` also works offline. With GitHub Pages serving the `/docs`
folder it is at <https://mohsenbizhani.github.io/safe-frenet-cp/demo/>. The scenario data
is derived from Argoverse 2 and licensed CC BY-NC-SA 4.0.

## Preregistered results

The protocol was [locked](docs/preregistration.md) before the final evaluation on `val_final`.
Full results are in [docs/val_final_results.md](docs/val_final_results.md).

- `PN-T-sugeno` against the per-step discs of `ISO-P-sugeno`: +9.04 pp more scenarios with a
  feasible plan (HiVT-Lite-Map) and +10.62 pp (map-free HiVT-Lite), with no more overlap
  over all plans.
- Calibrating in the planner's frame, against per-step rectangles (`SR-T`): +3.32 pp and
  +4.68 pp.
- The accuracy targets were not met. HiVT-Lite-Map reaches minFDE6 1.65 m and
  brier-minFDE6 2.19.
- The hand-set Sugeno weighting lowered feasibility: in all 18 matched comparisons for
  HiVT-Lite, and at α = 0.1 for HiVT-Lite-Map. It also causes most of the coverage gap
  between weight groups and the under-coverage of slow focal agents. On `val_dev`
  (HiVT-Lite-Map, `PN-T`, checked after the results) the spread across three weight groups is
  10.4 pp with it and 1.7 pp without, and coverage under 2 m/s is 0.881 with it and 0.926
  without.

## Limits

- Coverage is marginal, not per scenario. The weighted arm under-covers some groups: on
  `val_final`, `PN-T-sugeno` on HiVT-Lite-Map covers 0.830 in the lowest third of Sugeno
  weights and 0.868 for focal agents slower than 2 m/s. The recommended `PN-T-none` shows
  neither on `val_dev` (its lowest group is buses, 0.886). Its conditional coverage has not
  been computed on `val_final`.
- Neither `PN-T` arm is shown to be safer than the discs. Where both plans were feasible,
  `PN-T-sugeno` overlapped the recorded track more often than `ISO-P-sugeno` (5 scenarios
  against 1 on HiVT-Lite-Map, 6 against 0 on HiVT-Lite). On HiVT-Lite-Map, `PN-T-none`
  overlapped in 9 scenarios against 5 for `PN-T-sugeno` (p = 0.22).
- The planner avoids the focal agent only. HiVT-Lite-Map's predictions for other agents are
  untrained and must not be used as obstacles.
- Evaluation is open loop with a straight ego reference.

## Components

- **`src/predictor/`**: two forecasters, each predicting 6 Laplace mixture modes over 6 s at
  10 Hz. HiVT-Lite (1.3 M parameters) reads agent histories. HiVT-Lite-Map (2.75 M)
  adds the HD map and oriented scales, and is supervised on the focal agent only.
- **`src/uncertainty/`**: split conformal prediction, calibrated on a held-out split of
  19,890 scenarios. Sets are per-step discs (`ISO`), oriented rectangles (`SR`) or the
  planner's time-windowed `(s, d)` boxes (`PN`), with a persistent or timewise operator. The
  optional Sugeno weighting scales sets by time-to-collision, closing speed and curvature;
  its values are set by hand, not learned.
- **`cpp/planner/`**: quintic Frenet candidates and slack-aware simulated annealing (sigmoid
  cooling, 500 iterations, fixed seed) with time-windowed obstacle boxes, bound with
  `nanobind`.
- **`scripts/`**: prediction export, planner study, accuracy, latency, diagnostics and
  preregistration tools.
- **`data/sql/`**: DuckDB scenario mining.

Design documents are in `.kiro/specs/planner-native-cp/`, and decisions in
[docs/decisions.md](docs/decisions.md).
