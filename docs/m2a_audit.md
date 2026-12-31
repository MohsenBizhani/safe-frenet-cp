# M2a code audit: HiVT-Lite-Map, its loss and its data path

Context: both 25% subset runs failed Gate G2a on accuracy (`val_dev` minFDE6 2.95 oriented,
3.09 isotropic; the target was 1.75, since revised to 2.709, the HiVT-Lite score on the same data). The map-free HiVT-Lite baseline reaches 2.25 on all of
`train_fit`. This audit looked for causes that unit tests would not catch. Measurements
marked "real data" come from 300 `train_fit` scenarios in the development sandbox. They
are model-free, so the trained checkpoints were not needed. `scripts/diagnose_m2a.py`
repeats every measurement on all of `val_dev` with the trained models.

## Verified, no bug found

| Area | Evidence |
|---|---|
| Agents and map share the focal frame | Real data, 261 focal vehicles. At t = 49 the focal agent is a median 0.30 m from the nearest lane centerline (p90 1.15 m). Its heading agrees with that lane: cosine p10 0.99, and only 1.5% are below 0.5. Future positions lie a median 0.31 m from a lane and the endpoint 0.29 m. A rotation or sign error would put these at meters. |
| Decoder and refinement frames | Outputs are computed in each agent's frame and rotated into agent 0's frame. The rigid-transform invariance test passes at ≤ 1e-4 m for both heads. |
| kNN masking and ranking | Invalid tokens get +inf before `topk` and the query is forced first, so padding never displaces a valid token. All anchors are in one frame (the focal frame). |
| Refinement parameterization | `loc = proposal.detach() + offset`. This is the same residual form as QCNet (`loc_refine_pos + loc_propose_pos.detach()`). The refinement loss trains the shared query and encoder but not the proposal trajectory. |
| Loss indexing | The endpoint is taken at the last valid step, and the winners are gathered per mode. A closed-form toy test passes. |
| Weight decay | Decay applies to weight matrices only. Biases, LayerNorm, embeddings, `mode_embed`, `summary_token`, `time_embed` and the Fourier frequencies are excluded. |
| Gradient accumulation | Each micro-batch loss is divided by the group size, and the optimizer steps after the group. The learning rate comes from the micro-batch position. Resume is bit-identical with accumulation 2 (CPU test). |
| LR schedule | Warm-up over 3 of 20 epochs, then cosine decay to 1e-5 (tested). |
| bf16 | Losses, frames and outputs are float32. Attention logits have bf16 precision (q·k is multiplied in bf16). D0 compares bf16 against float32. |

## Suspicious, ranked by likely impact

| # | Severity | Finding | Evidence | Test | Candidate fix |
|---|---|---|---|---|---|
| S1 | High (design) | The decoder sees too little of the map. Each predicted agent cross-attends to its 48 nearest tokens: agents and map elements together, ranked by anchor (midpoint) distance from the agent's current position, in all directions. Refinement reuses the same context. | Real data. The 48 tokens reach a median 42.6 m (p10 27.9 m, p90 83.8 m), made up of 34 map tokens and 14 agents (p50). The lane nearest the true 6 s endpoint is among them in only 66% of scenarios (k = 32: 50%, 64: 79%, 96: 93%, 128: 98%, all: 100%; the 48 nearest map tokens alone: 81%). The endpoint lies beyond the view radius in 33%. QCNet's decoder attends to all map polygons and agents within 150 m (`pl2m_radius 150`, `a2m_radius 150` in its AV2 command). | D4, including minFDE6 by endpoint distance split by whether the endpoint lane is in view | Attend to every valid map token (up to 160) plus the nearest agents in the decoder. The measured memory headroom allows it. |
| S2 | High (loss) | The Laplace NLL weights each step's location gradient by 1/b, with a scale floor of 1e-3 m. Sharp early steps dominate, and the NLL keeps falling as early scales shrink (log 2b → −6.2 per axis at the floor) while endpoints barely improve. | Arithmetic: even a calibrated b ∝ t puts 77% of the 1/b weight on the first 2 s (Σ 1/t over t ≤ 20 against t ≤ 60). QCNet floors scales at 0.1 m (`elu + 1 + 0.1`) and makes proposal scales cumulative over time. EMP (Huber) and DeMo (smooth L1) use plain regression losses. | D6 (1/b share, scale floor fraction, calibration by second), D9 (regression gradient norm by horizon) | Raise the floor to 0.1 m, and/or add an L1 term on the winner's location. |
| S3 | Medium (init) | `nn.Embedding` uses PyTorch's N(0, 1) default. Categorical embeddings swamp the map geometry. | Real data, at initialization. The kind, lane-type and 3 mark embeddings sum to a median norm of 23.2, against 4.5 for the PointNet geometry part (ratio 5.2). Geometry-only tokens are nearly identical (mean cosine 0.92). The agent type embedding (11.8) exceeds the temporal summary (9.1). QCNet and HiVT initialize embeddings with N(0, 0.02). Embeddings are excluded from weight decay, so they never shrink. | D2 token composition on the trained weights; D2 map ablation (no map, wrong map) | Initialize embeddings with std 0.02. |
| S4 | Medium | Classification targets the refined min-FDE mode `k_F`, but regression trains the proposal endpoint winner `k_p`. QCNet uses one winner (proposal ADE) for both stages and a mixture NLL at the endpoint for the probabilities. | Code reading | D5 winner mismatch rate and proposal vs refined metrics | Use one winner for both. |
| S5 | Medium (reading) | The epoch 15–20 plateau coincides with the cosine decay to 1e-5, so it is not evidence of overfitting. The subset runs made about 14k optimizer steps, against about 84k for the 2.25 baseline. | Schedule arithmetic | D1 (seen vs unseen train vs val), D3 (HiVT-Lite on the same subset) | — |
| S6 | Low | Map point features mix scales: segment vectors are raw meters, while coordinates and width are divided by 10. | Code reading | — | Divide the segment vectors by 10. |
| S7 | Low | float32 `torch.cdist` takes the matrix-multiplication path. | Real data: 7 of 300 top-48 sets differ from float64, all through near-tie swaps | — | `compute_mode="donot_use_mm_for_euclid_dist"` |
| S8 | Info | Unused predicted-agent slots decode a copy of the focal agent (`pred_agent_index` 0). | Most scenes have 1–4 predicted agents. These slots are masked in the loss, so they cost compute but not accuracy. | — | Skip invalid slots for speed. |
| S9 | Info | Under winner-takes-all, non-winning modes' scales get no gradient. | Matters for conformal prediction (min over modes), not for accuracy | — | — |

## How to read the diagnostics (decision rules)

- **D1:** if val is much worse than seen-train and close to unseen-train, the model is
  data-limited. M2b on all of `train_fit` should help, and D3 shows how much the map
  contributes at equal data.
- **D2 and D4:** a small no-map or wrong-map effect, together with worse minFDE6 when the
  endpoint lane is out of view, points to S1 and S3. Fix the decoder view (and the
  embedding init) before M2b.
- **D6 and D9:** most of the 1/b weight or the regression gradient in the first 2 s, or
  many scales near the floor, points to S2.
- **D5:** refinement that does not beat the proposals, or a high winner mismatch, points
  to S4.
- Any fix gets one 25% subset run (about 1.8 h) against the 2.95 reference before M2b.

## Diagnosis results on `val_dev` (12,439 scenarios)

Three checkpoints, all trained on the same 25% subset with the same 20-epoch schedule:
HiVT-Lite-Map oriented (2.953), isotropic (3.086) and the map-free HiVT-Lite (2.709).

- **No overfitting.** val/seen minFDE6 is 1.04 for all three, and unseen `train_fit` rows
  score close to `val_dev`.
- **The map is used.** Without the map minFDE6 rises 27% (oriented) and 31% (isotropic).
  With another scenario's map it rises 73% and 66%. The map branch works.
- **The whole gap to HiVT-Lite comes from slow agents.** Oriented map model vs HiVT-Lite,
  by distance to the true endpoint:

  | Endpoint distance | Share | Map model | HiVT-Lite | Contribution to the 0.244 m gap |
  |---|---|---|---|---|
  | 0–10 m | 19.0% | 1.578 (MR6 0.269) | 1.014 (MR6 0.118) | +0.107 m |
  | 10–25 m | 17.3% | 4.725 (MR6 0.599) | 3.562 (MR6 0.521) | +0.201 m |
  | 25–50 m | 31.7% | 3.681 | 3.724 | −0.014 m |
  | 50–80 m | 24.6% | 2.030 | 2.252 | −0.055 m |
  | 80 m+ | 7.4% | 2.282 | 2.237 | +0.003 m |

  In the 0–25 m bins the endpoint lane is in view 95–99.5% of the time, so S1 does not
  cause the deficit. S1 matters beyond 50 m, where minFDE6 with the endpoint lane in view
  is 1.855 against 2.108 out of view (50–80 m), and 2.094 against 2.331 (80 m+).
- **Modes are less healthy than HiVT-Lite's.** Dead modes (p < 0.01) are 6.4% against
  0.1%, and collapsed scenarios (all endpoints within 2 m) 3.7% against 0.0%. A slow agent
  that starts moving is missed when every mode says "stay": MR6 at 0–10 m is 2.3× HiVT-Lite's.
- **S2 is shared, not a differentiator.** The 1/b share on 0–2 s is 84% for the map model
  and 86% for HiVT-Lite. The regression gradient splits 42/32/26% and 43/28.5/28.5% over
  0–2/2–4/4–6 s. Calibration at 5–6 s is good for all three (error/scale 1.02–1.13). Every
  model exceeds the 5.0 clip on every step. Both are deferred, because they cannot explain
  why the map model loses to HiVT-Lite.
- **S3 is real but secondary.** Categorical embeddings are 2× the map geometry part after
  training (26.0 against 12.6), but geometry tokens are diverse (cosine 0.53) and the map
  is clearly used.
- **Refinement is weak, not harmful.** Oriented: 3.041 → 2.953 (better in 54%). Isotropic:
  3.086 → 3.086 (50/50, effectively no change).

### New findings from the diagnosis

| # | Finding | Evidence |
|---|---|---|
| S10 | Mode queries are the agent token plus a mode embedding. After training the agent's temporal part has a norm of about 57, against about 10 for the mode embedding, so the 6 queries start nearly alike. HiVT-Lite concatenates `[agent; mode]` before an MLP and has healthy modes. QCNet uses the mode embedding alone as the query and reaches the agent through attention. | Dead and collapsed modes above; `diagnose_m2a.py` now reports the decoder queries' cosine (D6) and dead and collapsed rates per endpoint bin (D4). |
| S11 | Interaction is thinner than HiVT-Lite's. With kNN over agents and map elements together, the focal agent attends to a median of 9 of its 32 agents (p10 4, p90 17) in fusion, and each agent token to 10. HiVT-Lite attends to all of them in every layer. Slow agents' futures (queues, yielding, starting) depend most on other agents. | Real data, 300 `train_fit` scenarios; D4 now reports it on `val_dev`. |

## Fix experiment `m2a_fix1` (task 2.7)

The fixes are new `HiVTLiteMap` options. The defaults reproduce the M2a model exactly:
same parameters, identical outputs on the old checkpoints, and a strict `load_state_dict`.

| Fix | Flag | Targets |
|---|---|---|
| F1: mode queries from `[LayerNorm(agent token); mode embedding]` through an MLP | `--mode-query concat` | S10: dead and collapsed modes, slow-agent misses |
| F2: every agent attends to all 32 agent slots plus its 32 nearest map elements; map tokens keep their 32 nearest tokens | `--agent-neighbors all_agents --agent-map-knn 32` | S11: interaction bandwidth |
| F3: the decoder attends to every valid token (32 + 160) | `--decoder-knn 192` | S1: endpoint lanes beyond the 48-token view |

Cost, measured on the CPU with real data: +3.6% parameters (2.85 M), +14% tensors saved
for backward (about 3.7 GB instead of 3.27 GB allocated), +20% time per step (about 24
min per full `train_fit` epoch).

Deliberately left out, so that the run tests one hypothesis (an architectural deficit on
slow agents):

- scale floor 0.1 m and the clip threshold (S2, shared with HiVT-Lite);
- embedding init (S3);
- focal-only supervision. Non-focal agents carry about 57% of the loss weight and are
  mostly easy (minFDE6 0.83), so this is the next suspect if slow agents still lag.

Decision rules (val_dev):

- minFDE6 at or below 2.709 (Gate G2a), with the 0–25 m bins at or below HiVT-Lite's and 50–80 m at or
  below 2.03: the deficit was architectural. Go to M2b with this configuration.
- Between 2.709 and 2.953: one more subset run, focal-only (`--other-agent-weight 0`) or
  the 0.1 m scale floor, chosen by which bins still lag.
- 2.953 or worse: stop and re-examine before any long run.
