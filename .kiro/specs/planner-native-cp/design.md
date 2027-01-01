# Design: planner-native conformal tubes for a Frenet planner on AV2

Status: **implemented through M4** (results: `docs/val_final_results.md`). Requirements:
[requirements.md](requirements.md). Plan: [tasks.md](tasks.md).

---

## 1. Scope and what changed from v1

Version 1 proposed a new forecaster (ChartTube) with three novelty claims. An external
review rejected it. These parts are dropped:

- proposal snapping and chart refinement, the lane-graph route search and route labels;
- `L_route`, `L_div`, and conformal sharpness training as a default;
- learned Sugeno consequents during training;
- the "exact containment theorem" wording and the fixed coverage band;
- the goal of closing the gap to the AV2 leaderboard on one RTX 4060.

Two of my rebuttals to the review were accepted:

1. The persistent-mode operator `min_k max_t` is not new. It appears in Tumu et al.
   (hyperrectangle template over the stacked trajectory residual, Eq. 8 with the
   min-over-shapes score of Eq. 11), in Bhadani and Head (joint coverage defined as "some
   mode contains every step", Eq. 17) and in this repo's `SugenoConformalCalibrator.scores`.
   For a planner that checks all (mode, window) boxes at once, the timewise operator
   `max_t min_k` is the sufficient one, and it is never looser.
2. The AV2 test server has no ground truth, so it cannot measure coverage or planner
   safety. A locked local split (`val_final`) is used instead.

Hardware and environment: Windows 11, i7-13700K (16 cores, 24 threads), 32 GB DDR5,
RTX 4060 8 GB shared with the display (5–6 GB safe), about 210 GB free on `C:`. Power is
off daily 14:00–16:00, so every long job must be resumable.

---

## 2. Contributions and prior work

| ID | Contribution | Closest prior work | Difference |
|---|---|---|---|
| C1 | Planner-native score: sublevel sets equal the planner's time-windowed `(s, d)` boxes; timewise operator | Lindemann et al. 2023 (norm balls around predictions); Tumu et al. 2024 (templates in residual space, `min_k max_t`); Shu et al. 2025 (intervals in the predicted agent's route frame); Cleaveland et al. 2024 (max-over-time) | Calibrates in the ego planner's own coordinates and windows, so coverage holds for the planner's obstacle set without a containment argument. Not found in our search; still incremental |
| C2 | Matched-coverage planner study: 3 geometries × 2 operators × 2 weightings × 3 α values, two predictors, paired tests | Planner evaluations in the works above are small or single-geometry | Every eligible `val_dev` / `val_final` scenario, preregistered primary endpoint |
| C3 | HiVT-Lite-Map with an oriented Laplace head | HiVT, QCNet, EMP, SIMPL | No novelty claim. It exists so that C2 has a map-aware predictor |
| C4 (optional) | Conformal-training estimator comparison | ConfTr, CP-Gen, CUQDS, VR-ConfTr | Only if G3a passes |

The paper is pitched as a robotics systems paper (RA-L / ICRA / IROS).

---

## 3. Planner-native conformal score (C1)

### 3.1 Inputs per scenario

- Predicted modes `loc_kj` for `k = 1..6` and extended index `j = 1..60` (focal frame).
  `j = 0` is added by constant-velocity extrapolation, `loc_k0 = 2 loc_k1 − loc_k2`, as
  `obstacles_from_prediction` does.
- Per-axis Laplace scales `(b1_kj, b2_kj)` along the scale axes `(e1_kj, e2_kj)`, with `e2`
  the left normal of `e1`.
  - HiVT-Lite has no `scale_axes`, so `e1 = (1, 0)` and `e2 = (0, 1)` in the focal frame.
  - HiVT-Lite-Map uses `e1 = scale_axes` (the direction of motion).
  - For `j = 0` the scales and axes of `j = 1` are reused.
- Sugeno weight `w > 0` from the existing `context_features` and `SugenoWeighting`
  (hand-set defaults), or `w ≡ 1`.
- The ego reference `ρ`, derived from the scenario: for M0–M4, the straight line built by
  `evaluate_planner` from the AV state at `t = 49`.

### 3.2 Projection into the planner frame

`π_ρ(p) = (s, d)` follows the semantics of the C++ `cartesian_to_frenet`: nearest point on
the polyline, end segments extended, `d` positive to the left. A vectorized NumPy projector
implements it (R7.5). Straight references have a closed form.

- Mode centers: `c_kj = π_ρ(loc_kj) = (cs_kj, cd_kj)`.
- Reference tangent `τ_kj` at `cs_kj`, normal `ν_kj`.
- Scales projected onto the planner axes, for any per-axis Laplace output:

  ```text
  σs_kj = |⟨τ, e1⟩| b1 + |⟨τ, e2⟩| b2
  σd_kj = |⟨ν, e1⟩| b1 + |⟨ν, e2⟩| b2
  ```

  This bounds the mean absolute projected error (triangle inequality on independent
  Laplace components). The score in §3.4 is valid for any positive `σ`; the formula only
  affects efficiency.

### 3.3 Windowed core boxes

For mode `k` and window `ω_m` (extended indices `5m .. min(5m+5, 60)`):

```text
s̄_km = (max_{j∈ω} cs_kj + min_{j∈ω} cs_kj) / 2      Ds_km = (max − min) / 2
d̄_km, Dd_km likewise from cd_kj
σ̄s_km = max(0.1 m, max_{j∈ω} σs_kj)                 σ̄d_km likewise
CoreBox_km(q) = { (s, d) : |s − s̄| ≤ Ds + q·w·σ̄s,  |d − d̄| ≤ Dd + q·w·σ̄d }
active during [5m·dt, min(5m+5, 60)·dt]
```

`Ds` and `Dd` are the deterministic spread of the mode inside the window. Only the
`q·w·σ̄` part is calibrated.

### 3.4 Score

For a valid future step `j ∈ V` with truth `y_j` and `(ys_j, yd_j) = π_ρ(y_j)`:

```text
z_kmj = max( (|ys_j − s̄_km| − Ds_km)₊ / (w σ̄s_km),  (|yd_j − d̄_km| − Dd_km)₊ / (w σ̄d_km) )
Timewise   (T):  S_T = max_{j∈V} min_{k, m∋j} z_kmj
Persistent (P):  S_P = min_k max_{j∈V} min_{m∋j} z_kmj
```

`S = NaN` when `V` is empty, as in the existing calibrator. Scenarios outside E are not
scored. `S_T ≤ S_P` holds for every scenario, so `q_T ≤ q_P` and every T box lies inside
the matching P box.

### 3.5 Lemma (exact, proven in the unit test of R7.4)

For `q ≥ 0`: `S_T ≤ q` if and only if, for every `j ∈ V`, some `(k, m)` with `m ∋ j` has
`π_ρ(y_j) ∈ CoreBox_km(q)`.

Proof: `(a)₊ ≤ q c ⟺ a ≤ q c` for `q, c ≥ 0`. Apply it to both axes, then to the minimum
over `(k, m)` and the maximum over `j`. ∎

This is elementary, and it is presented as a lemma, not a theorem. Its value is that the
certified object is the planner's own box set, in the planner's own projection, for any
reference shape. No corner-containment argument is needed, so curved references raise no
proof gap.

### 3.6 Guarantee and its assumptions

- The score function is fixed before calibration. It depends only on the model (trained on
  `train_fit`), the hand-set Sugeno consequents, the window size, the projector and the
  ego-reference rule.
- `q̂` is the `⌈(n + 1)(1 − α)⌉`-th smallest score over `train_calibration ∩ E`
  (existing `conformal_quantile`).
- If calibration and test scenarios are exchangeable within E, then
  `P(S_T(X, Y) ≤ q̂) ≥ 1 − α`. The upper bound `1 − α + 1/(n + 1)` needs continuous
  scores. Here scores can tie at 0 (the truth lies inside the deterministic spread), which
  makes coverage conservative.
- Combined with §3.5: with probability at least `1 − α`, at every sampled future time the
  truth's `(s, d)` lies in a core box that is active at that time.

What the guarantee does not cover (stated in the paper):

1. **Footprint.** The agent and ego footprints are added deterministically (§3.7), assuming
   the agent footprint is aligned with the reference, as the existing wrapper assumes.
   `footprint="disc"` (circumscribed radius) removes this assumption at the cost of area.
2. **Between samples.** Motion between 0.1 s samples is covered only under the existing
   bounded-motion assumption of shared window boundaries.
3. **Scope.** The guarantee is marginal over E, not per scenario, agent type or speed.
   Conditional coverage is reported by speed bin, agent type and Sugeno-weight tercile.
4. **Exchangeability.** Scenarios from the same log may be correlated. This is the standard
   AV2 split assumption.

### 3.7 Box emission

`obstacles_from_frenet_boxes` turns each core box into an `ObstacleBox`:

- `half_s = Ds + q w σ̄s + half_length · stretch`, with the existing curvature stretch
  (1 on a straight reference).
- `half_d = Dd + q w σ̄d + half_width`.
- `radius = 0`; `t_start`, `t_end` from the window.

**Reach filter:** a box is dropped only if `|d̄| − half_d > MAX_LATERAL_OFFSET_M`, meaning
its inflated extent lies entirely outside the ego's lateral range. A truth point inside a
dropped box therefore cannot overlap the ego's reachable strip (under assumption 1). The
filter is exact in `d`.

---

## 4. Matched-coverage study (C2)

### 4.1 Arms

| Geometry | Per-step region | Boxes | Calibrator |
|---|---|---|---|
| ISO (existing) | disc of radius `q w max(hypot(b1, b2), 0.1)` | `obstacles_from_prediction` | `SugenoConformalCalibrator` (P); `IsoTimewiseCalibrator` (T) |
| SR (scale-frame rectangle) | rectangle along `(e1, e2)`, half-extents `q w max(b, 0.1)`; score `max(|⟨e, e1⟩|/(w b̄1), |⟨e, e2⟩|/(w b̄2))` | `obstacles_from_rectangles` (projected corners, window union) | `ScaleRectCalibrator` (P, T) |
| PN (planner-native) | §3.3 core box | `obstacles_from_frenet_boxes` | `PlannerFrameCalibrator` (P, T) |

The arms cross: 3 geometries × {P, T} × {Sugeno, `w ≡ 1`} = 12 arms, each at α ∈ {0.05, 0.1,
0.2}, plus `no_cp`.

- SR versus ISO isolates anisotropy.
- PN versus SR isolates calibrating in the planner frame. This is the comparison the
  review asked for, which separates C1 from "oriented scales".
- T versus P isolates the operator.

ISO-P is recalibrated on `train_calibration ∩ E`. The earlier q = 2.1552 on the full
calibration split is reported alongside for continuity.

### 4.2 Protocol

- **Population.** Every scenario in `val_dev ∩ E` for gates, `val_final ∩ E` once for the
  final report. The ego and reference rule are the same as `evaluate_planner`.
- **Planner.** The default `PlannerConfig`, deterministic seed 42. The C++ module is
  imported inside worker processes; 12 processes run in parallel. Results go to chunked,
  resumable files.
- **Metrics per arm:** q; coverage with a Clopper–Pearson 95% interval; `feasible_rate`;
  `mean_slack`; `true_overlap_rate` (existing `overlaps_truth`); mean blocked `(s, d)` area
  per window; mean `half_d` at windows 6 (3 s) and 11 (6 s); p50/p95 planning time.
- **Primary endpoint (preregistered):** PN-T-sugeno vs ISO-P-sugeno at α = 0.1.
  - Feasibility: exact McNemar test on paired outcomes.
  - Safety: `true_overlap_rate` difference, with a paired-bootstrap (10,000) one-sided 95%
    upper bound that must be ≤ +0.5 pp.
- **Second confirmatory test (H7, added before `val_final`):** PN-T-sugeno vs SR-T-sugeno,
  in the order fixed by `docs/preregistration.md` §5.
- **Everything else** is exploratory, with Holm-adjusted p-values.
- **Curves.** `feasible_rate` and blocked area against empirical coverage across the three
  α values, per geometry.

### 4.3 Expected cost

About 12.5k scenarios × (12 × 3 + 1) arms ≈ 460k plans. At 5–15 ms each over 12 processes
that is roughly 4–10 min, to be measured. Calibration and box construction are vectorized
NumPy.

---

## 5. HiVT-Lite-Map predictor (C3)

### 5.1 Units and frames

- **I/O:** meters, seconds, radians in the focal frame at `t = 49` (unchanged).
- **Token frames:** an agent uses its last observed position and heading. A map element uses
  its centerline midpoint and the tangent there.
- **Network scale:** lengths divided by 10 m (`_LENGTH_SCALE`).
- **Outputs:** computed in each predicted agent's frame, then transformed into the focal
  frame. For the focal agent this is the identity.

### 5.2 Encoder

- **Agents:** the existing HiVT-Lite temporal encoder (2 layers, D = 128, summary token), with
  an object-type embedding added (10 AV2 types + padding). Attention uses
  `scaled_dot_product_attention`.
- **Map elements:** a two-stage PointNet over 20 points. Point features: local `(x, y)/10`,
  segment vector, width/10. Embeddings for kind (lane, crosswalk), lane type and flags.
- **Fusion:** 3 relative-pose attention layers over `A + M` tokens (32 + M).
  - Each agent token attends to all 32 agent slots (masked by presence, as in HiVT-Lite)
    plus its 32 nearest valid map elements (`--agent-neighbors all_agents
    --agent-map-knn 32`). Each map token attends to its 32 nearest valid tokens of either
    kind.
  - In M2a every token attended to its 32 nearest tokens of either kind. The focal agent
    then saw a median of only 9 of its 32 agents; the change is F2 in
    `docs/m2a_audit.md`.
  - The candidate tensor for kNN is `cdist` on the `[B, A + M, 2]` anchors only, never on
    lane points (asserted in a test).
  - The relation feature is a Fourier embedding (8 frequencies) of distance, bearing
    `(cos, sin)` and relative heading `(cos, sin)`, shared by the 3 layers.

### 5.3 Decoder

Up to 8 predicted agents per scene: the focal agent, then SCORED_TRACK agents by distance.
All 8 slots are decoded, but with the focal-only loss (§5.5) only slot 0 is supervised and
used downstream. The other slots' outputs are not trained predictions.

1. **Proposal** (2 layers): each of the 6 mode queries is an MLP of
   `[LayerNorm(agent token); mode embedding]` (`--mode-query concat`, as in HiVT-Lite's
   decoder; M2a added the mode embedding to the much larger agent token, F1 in the audit).
   Each layer cross-attends to every valid scene token (`--decoder-knn 192`; M2a used the
   48 nearest, which missed the lane nearest the true endpoint in 35% of scenarios, F3),
   with a relation embedding per (agent, token) shared over modes, then self-attends over
   modes. Outputs are Cartesian deltas (cumulative sum, agent frame) and per-axis scales.
2. **Refinement** (1 layer, QCNet-style): a GRU embeds the proposal, followed by scene
   cross-attention and mode self-attention. Gradients are stopped at the proposal output.
   Outputs: offsets `Δxy` (agent frame), oriented scales `(b_along, b_across)` and `π`.
3. **Scale axes:** `e1_kj` is the normalized central difference of the refined `loc`,
   detached. When the 2-step displacement is below 0.1 m, the last valid axis is carried
   forward, with the agent's heading at `t = 49` as the initial value.

### 5.4 Ablation in M2a

An isotropic-head variant keeps per-axis scales in the agent frame
(`e1 = agent heading`). This is the only training ablation in the core plan.

### 5.5 Loss

Only the focal agent is supervised: weight 1.0 for slot 0 and 0 for the other predicted
agents (`--other-agent-weight 0`). The M2a plan weighted the others 0.5. That taught a
"stationary agents stay put" prior from parked non-focal agents: 77% of non-focal scored
tracks are stationary at t = 49 and only 9% of those start, against 75–84% of stationary
focal agents. Focal-only training lowered `val_dev` minFDE6 from 2.707 to 2.136 on the 25%
subset (`docs/m2a_audit.md`). The cost: non-focal predictions are untrained (minFDE6
0.755 → 3.297), so they must not be used as planner obstacles. AV2 selects focal tracks
using their future, so this prior is specific to the focal-agent population on which the
conformal guarantee and the planner study are stated.
Losses and frame transforms run in float32 inside the bf16 autocast region.

```text
k_p = argmin_k ‖p_k(T_last) − y(T_last)‖          proposal endpoint winner
L_prop = Laplace NLL of proposal k_p, agent-frame axes
L_ref  = Laplace NLL of refined k_p, residual projected on detached (e1, e2)
k_F = argmin_k FDE_k of the refined output       mode scored by brier-minFDE6
L_cls  = CE(π, k_F) + (1 − softmax(π)_{k_F})²
L = Σ_a w_a (L_prop + L_ref + L_cls)
```

Mode diversity comes from winner-takes-all with anchor-free queries (as in QCNet and DeMo).
No extra diversity term is used.

### 5.6 Budget (measured on the RTX 4060 in M2a, `m2a_fix2_focal`)

- **Parameters:** 2,848,753 (M2a model 2,749,297 plus 0.1 M for the concat query MLP).
  Cap 5.0 M.
- **Memory at batch 32, bf16:** 3.76 GB allocated, 4.29 GB reserved, at least 0.78 GB free
  with the Windows desktop on the same GPU. Gate: reserved ≤ 5.0 GB and free ≥ 0.75 GB.
- **Fallbacks:** activation checkpointing of the fusion layers, then k = 24.
- `torch.compile` is not used, because Triton is not officially supported on Windows.
- **Optimizer:** AdamW, effective batch 64 (32 × 2 accumulation), peak lr 1e-3. A step-based
  schedule (3 warm-up epochs, cosine to 1e-5) makes mid-epoch resume exact. Weight decay
  0.01 (none on norms or embeddings), gradient clip 5.0, 40 epochs on full `train_fit`, 20
  epochs on the 25% subset.
- **Time:** 0.242 s per micro-batch of 32, so 23.2 min per full `train_fit` epoch
  including `val_dev` evaluation, and about 15.5 h for the 40-epoch M2b run.

---

## 6. Data pipeline

### 6.1 Selection and the M audit

- **Agents:** the existing rule in `AV2MotionDataset._select_agents`, `A = 32`.
- **Predicted agents:** 8 slots as in §5.3.
- **Map elements:** within 150 m of the focal position at `t = 49`, the nearest `M`.
- **Audit (M0.2, 2,000 `train_fit` scenarios):** choose `M = 160`, unless more than 5% of
  scenarios lose an element within 100 m; then choose `M = 192`. The choice is frozen before
  the full cache build because it fixes the array shapes.

### 6.2 Cache layout

`<cache_root>/<split>/`, one `.npy` per field, row `r` = the `r`-th id of the split CSV:

| Field | Shape per row | Dtype | Bytes |
|---|---|---|---|
| `scenario_id` | — | `S40` | 40 |
| `agent_hist` | [32, 50, 6] | float32 | 38,400 |
| `agent_hist_mask` | [32, 50] | bool | 1,600 |
| `agent_type`, `agent_category` | [32] each | int8 | 64 |
| `focal_fut`, `focal_fut_mask` | [60, 2], [60] | float32, bool | 540 |
| `pred_agent_index`, `pred_agent_valid` | [8], [8] | int8, bool | 16 |
| `agent_fut`, `agent_fut_mask` | [8, 60, 2], [8, 60] | float32, bool | 4,320 |
| `lane_local` | [M, 20, 2] | float16 (element-local frame) | 12,800 (M = 160) |
| `lane_width` | [M, 20] | float16 | 6,400 |
| `lane_anchor` | [M, 4] (x, y, cos, sin) | float32 | 2,560 |
| `lane_valid`, `lane_kind`, `lane_type` | [M] each | bool, int8, int8 | 480 |
| `lane_flags` | [M, 3] | int8 | 480 |
| `ego_state`, `ego_valid` | [4] (x, y, yaw, v), [] | float32, bool | 17 |
| `done.npy` (one entry per row, set a block at a time) | [] | bool | 1 |

- **Size:** about 68 KB per scenario. `train_fit` is about 12.2 GB, all splits about 15.3 GB.
  Most of `train_fit` fits in the 32 GB page cache after the first epoch.
- **Precision:** float16 is used only for geometry in local frames, where values stay within
  a few tens of meters. Everything compared with `AV2MotionDataset` stays float32.
- **Not inputs:** `ego_*` is used only by calibration and the planner study, and is excluded
  from `input_keys`.

### 6.3 Build (CLI `python -m src.data.build_cache`)

1. The parent process reads the split CSV and preallocates every field with
   `open_memmap(mode="w+")` in `<split>.partial/`.
2. A `ProcessPoolExecutor(max_workers=12)` processes blocks of 512 rows. A worker opens the
   memmaps with `mode="r+"`, fills its rows (Parquet → focal-frame transform → agent and
   predicted-agent selection → map JSON → element selection → ego state), calls `flush()`,
   then `os.fsync` on each file, and returns block timings.
3. The parent marks the block done and rewrites `done.npy` atomically every 8 blocks and at
   exit.
4. `--max-hours` stops cleanly at a block boundary. On restart, only blocks not marked done
   are recomputed. A block that a crash interrupted is never marked done, so partial rows
   are always rewritten.
5. **Finalize:** check that every row is done, compute per-field SHA-256, write
   `manifest.json` atomically (schema version, `M`, CSV SHA-256, git commit, `missing_map`
   ids, field hashes), then `os.replace("<split>.partial", "<split>")`.
6. **Sub-stage timings** are written to `timing.jsonl`: `parquet_read`, `transform`,
   `agent_select`, `map_read`, `json_parse`, `lane_geometry`, `ego_state`, `write`,
   `fsync`.

### 6.4 Loader

- `CachedSceneDataset(cache_root, split, fields)` stores only paths. Memmaps open on first
  access in each worker (`mode="r"`).
- `__getitems__(indices)` sorts the indices and does one fancy-index gather per field. Lane
  fields stay float16 and are converted on the GPU after transfer.
- `ResumableBatchSampler(n, batch_size, seed, epoch, start_batch)`: the permutation is
  `np.random.default_rng([seed, epoch]).permutation(n)`, and batches start at `start_batch`.
- DataLoader settings: `batch_sampler=…`, `collate_fn=identity` (a top-level function,
  picklable on Windows), `num_workers=6`, `pin_memory=True`, `persistent_workers=True`.
- **Windows notes (user actions):** add a Microsoft Defender exclusion for `<cache_root>`
  and the run directory, and disable sleep during runs.

---

## 7. Resumable jobs and logging

### 7.1 Checkpoint content (`last.pt`)

`format_version`, `model_name`, `model_config`, `model_state_dict`,
`optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `epoch`,
`next_batch`, `global_step`, `sampler_seed`, RNG states (`random.getstate()`,
`np.random.get_state()`, `torch.get_rng_state()`, `torch.cuda.get_rng_state_all()`),
`sugeno_consequents`, `config_hash` (SHA-256 of the canonical JSON config),
`cache_manifest_sha256`, `git_commit`, `history`, `train_seconds`.

Compatibility: the end-of-run `final.pt` also has the keys that
`scripts/eval_sugeno_cp.py` reads (`model_state_dict`, `epoch`, `val_metrics`).

### 7.2 Save protocol

```text
write  last.pt.tmp   (open "wb", torch.save, flush, os.fsync)
if last.pt exists: os.replace(last.pt, last.prev.pt)
os.replace(last.pt.tmp, last.pt)
write  last.pt.json.tmp → fsync → os.replace   ({"bytes": …, "sha256": …})
```

Windows cannot `fsync` a directory. Durability of the rename relies on NTFS journaling;
the `.prev` copy plus the SHA-256 sidecar cover a lost or torn rename. Saves happen at each
epoch end and every `--checkpoint-minutes` (20). Each save's `serialize`, `fsync` and
`replace` durations go to `timing.jsonl`.

### 7.3 Resume and time limits

- `--resume auto` tries `last.pt`, verified against its sidecar, then `last.prev.pt`, and
  aborts with a message if both fail. Config and cache hashes must match.
- The sampler restarts at `(epoch, next_batch)`. The step-based scheduler resumes exactly.
- `--max-hours H` and `--stop-at HH:MM`: before each optimizer step, the trainer checks
  whether elapsed time plus the running mean step time plus the last save duration would
  cross the limit. If so, it saves and exits with code 3.
- **Daily schedule (user-configured Windows Task Scheduler):** start at 16:05 with
  `--resume auto --stop-at 13:40`, and rerun the same command while the exit code is 3.
  The outage then costs at most the time since the last save (≤ 20 min), or nothing with a
  clean stop.
- The same `--resume` / `--max-hours` / `done.npy` mechanics apply to the cache build,
  prediction export (per-split memmaps of `loc`, `scale`, `pi_logits`, `scale_axes`, keyed
  by checkpoint SHA-256) and planner-study chunks.

### 7.4 `timing.jsonl` schema

One JSON object per line:

```json
{"ts": "2025-…Z", "run_id": "…", "stage": "train", "substage": "forward",
 "epoch": 3, "step": 12400, "count": 200, "mean_s": 0.041, "p50_s": 0.040,
 "p95_s": 0.047, "max_s": 0.061}
```

| Stage | Substages |
|---|---|
| `preprocess` | §6.3 list |
| `train` | `data_wait`, `h2d`, `forward`, `loss`, `backward`, `optimizer`, `step_total` |
| `eval` | `inference`, `metrics` |
| `checkpoint` | `serialize`, `fsync`, `replace` |
| `calibrate` | `project`, `scores`, `quantile` |
| `planner` | `boxes`, `plan`, `overlap` |
| `latency` | `cache_read`, `h2d`, `forward`, `calibrate`, `boxes`, `plan` |

- GPU sub-stages use CUDA events every `--timing-every` (50) steps; `data_wait` is measured
  every step.
- Lines are flushed on write and fsynced at every checkpoint.
- Memory records (`stage: "memory"`) hold `max_allocated_gb`, `max_reserved_gb`,
  `free_gb` and `total_gb` from `torch.cuda.mem_get_info()`.

---

## 8. Interfaces

### 8.1 Unchanged

`AV2MotionDataset`, `HiVTLite`, `HiVTLiteLoss`, `SugenoConformalCalibrator`,
`SugenoWeighting`, `context_features`, `conformal_quantile`,
`FrenetPlannerWrapper.obstacles_from_prediction`, the C++ planner and `ObstacleBox`,
`scripts/eval_sugeno_cp.py`.

### 8.2 New modules

| Module | Contents |
|---|---|
| `src/data/av2_map.py` | JSON map parser, centerline and width resampling |
| `src/data/build_cache.py` | parallel resumable cache builder (CLI) |
| `src/data/cached_dataset.py` | `CachedSceneDataset`, `ResumableBatchSampler` |
| `src/data/splits.py` | `val_dev` / `val_final` CLI and the `val_final` lock |
| `src/predictor/hivt_lite_map.py` | `HiVTLiteMap`, `HiVTLiteMapLoss` |
| `src/runtime/checkpoint.py` | atomic save/load, sidecar, resume |
| `src/runtime/timing.py` | `timing.jsonl` writer, CUDA-event timers, memory sampling |
| `src/uncertainty/frenet_np.py` | vectorized projector matching C++ |
| `src/uncertainty/cp_variants.py` | `IsoTimewiseCalibrator`, `ScaleRectCalibrator`, `PlannerFrameCalibrator` |
| `src/planner/frenet_wrapper.py` (additive) | `obstacles_from_frenet_boxes`, `obstacles_from_rectangles` |
| `scripts/export_predictions.py` | resumable per-split prediction memmaps |
| `scripts/planner_cp_study.py` | arms, calibration, planner runs, statistics, report |

### 8.3 Model contract

```text
HiVTLiteMap.forward(agent_hist [B,32,50,6], agent_hist_mask [B,32,50], *,
    agent_type [B,32], lane_local [B,M,20,2], lane_width [B,M,20], lane_anchor [B,M,4],
    lane_valid [B,M], lane_kind [B,M], lane_type [B,M], lane_flags [B,M,3],
    pred_agent_index [B,8], pred_agent_valid [B,8])
→ loc [B,6,60,2], scale [B,6,60,2], pi_logits [B,6], scale_axes [B,6,60,2],
  agents {loc, scale, pi_logits, proposal_loc, proposal_scale: [B,8,6,…]}
```

### 8.4 Calibrator contract

```text
PlannerFrameCalibrator(alpha, weighting=None|SugenoWeighting|"none",
                       operator="timewise"|"persistent", window=5, dt=0.1)
  .scores(pred, agent_hist, agent_hist_mask, focal_fut, focal_fut_mask, references) → [B]
  .calibrate(scores) → q
  .boxes(pred, agent_hist, agent_hist_mask, references)
      → [B, K, 12, 6] of (s̄, d̄, half_s_core, half_d_core, t_start, t_end)
references: list of [N_i, 2] float64 polylines (focal frame), one per scenario
```

---

## 9. Splits and preregistration

| Data | Used for | Never used for |
|---|---|---|
| `train_fit` (180,018); 25% hash subset (seed 7) for M2a | weights | — |
| `train_calibration` (19,890) ∩ E | conformal quantiles | selection, tuning, statistics |
| `val_dev` (about 12.5k) | training-time validation, all gates, exploratory analysis | calibration |
| `val_final` (about 12.5k) | one preregistered final evaluation | anything before preregistration |
| `dataset/test` | optional accuracy-only server submission | coverage, planner, calibration |

- **Preregistration (`docs/preregistration.md`, committed before any `val_final` access).**
  It records:
  - checkpoint SHA-256 values;
  - code commit and one analysis config hash per preregistered analysis;
  - the primary endpoint and tests (§4.2) and the non-inferiority margin;
  - α values and the arm list;
  - the H1–H6 thresholds.
- **Disclosure:** HiVT-Lite's best-epoch choice used all of `dataset/val`. Its numbers on
  `val_final` are therefore not fully held out, and the paper says so.

---

## 10. Milestones and gates

| Milestone | Content | GPU-h | Gate |
|---|---|---|---|
| M0 | Splits, map parser, audit, cache, loader, checkpoint/resume/timing harness | 0 | G0 |
| M1 | Post-hoc study with frozen HiVT-Lite on `val_dev` | ≈ 0.3 | **G1 (scientific go/no-go)** |
| M2a | HiVT-Lite-Map, 25% subset, 20 epochs, oriented vs isotropic head | ≈ 5–6 | G2a |
| M3a | Post-hoc study on the M2a models | 0 | G3a; choose the head for M2b |
| M2b | Full run, 40 epochs, outage-safe | ≈ 10–16 | G2b |
| M3b | Post-hoc study on M2b | 0 | — |
| M4 | Preregistration, then one `val_final` evaluation | ≈ 0.5 | — |
| M5 (optional) | C4 estimator study | ≈ 30–40 | needs G3a |
| M6 (optional) | Map-derived curved ego reference | ≈ 0.5 | needs G1 |

The core path costs about 16–23 GPU-hours. Gate conditions are listed in requirements.md.

---

## 11. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| G1 fails because HiVT-Lite is weak, not because the idea is | False negative | M1 also reports per-speed and per-type effects. If the gain is between +2 and +5 pp, you decide whether to run M2a, and the decision is recorded (requirements.md, G1 row) |
| Many scores tie at 0 (truth within the deterministic spread) | Conservative coverage, `q` near 0 | Report the tie fraction; the guarantee still holds |
| `true_overlap_rate` rises as boxes shrink | Fails non-inferiority | The primary endpoint requires it; report it per arm |
| Cold-cache throughput below 150 scenarios/s on NTFS | Slow first epoch | Warm the page cache with a sequential pre-read; Defender exclusion |
| Memmap writes from several processes on Windows | Corrupt rows | Disjoint blocks, fsync before done, SHA-256 at finalize, a kill test in G0 |
| `fsync` cost on large checkpoints | Slow saves | About 30 MB per checkpoint; measured in `timing.jsonl` |
| Display use of VRAM varies | OOM | Gate on free memory, not allocated memory |

---

## 12. References

- QCNet — https://openaccess.thecvf.com/content/CVPR2023/papers/Zhou_Query-Centric_Trajectory_Prediction_CVPR_2023_paper.pdf
- HiVT — https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_HiVT_Hierarchical_Vector_Transformer_for_Multi-Agent_Motion_Prediction_CVPR_2022_paper.html
- EMP — https://arxiv.org/abs/2409.16154
- DeMo — https://arxiv.org/abs/2410.05982 ; DONUT — https://arxiv.org/abs/2506.06854
- PBP — https://arxiv.org/abs/2309.03750 ; Stay on Track — https://arxiv.org/abs/2306.00605
- Tumu et al., L4DC 2024 — https://arxiv.org/abs/2312.07434
- Bhadani and Head — https://arxiv.org/abs/2408.00374
- Shu et al. — https://arxiv.org/abs/2512.05682
- Lindemann et al. — https://arxiv.org/abs/2210.10254
- Cleaveland et al., AAAI 2024 — https://ojs.aaai.org/index.php/AAAI/article/view/30089
- ConfTr — https://arxiv.org/abs/2110.09192 ; CP-Gen — https://arxiv.org/abs/2202.11091
- CUQDS — https://arxiv.org/abs/2406.12100 ; VR-ConfTr — https://proceedings.mlr.press/v337/noorani26a.html
- AV2 motion forecasting format — https://argoverse.github.io/user-guide/datasets/motion_forecasting.html
- AV2 lane segment schema — https://github.com/argoverse/av2-api/blob/main/src/av2/map/lane_segment.py
