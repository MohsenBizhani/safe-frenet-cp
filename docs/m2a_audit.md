# M2a code audit: HiVT-Lite-Map, its loss and its data path

Context: both 25% subset runs failed Gate G2a on accuracy (`val_dev` minFDE6 2.95 oriented,
3.09 isotropic; target 1.75). The map-free HiVT-Lite baseline reaches 2.25 on all of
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
