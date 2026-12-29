# safe-frenet-cp

**Uncertainty-aware motion forecasting and real-time trajectory planning on Argoverse 2** using a lightweight vector transformer (**HiVT-Lite**), a **Conformal-Calibrated Type-1 Sugeno** nonconformity layer, and a **C++ Frenet-lattice + Slack-Aware SA** planner (`nanobind`).

> Designed for single-GPU research (**RTX 4060, 8 GB VRAM**) and real-time 10 Hz planning loops.

---

## Architecture

1. **`src/predictor/` — HiVT-Lite Vector Transformer (PyTorch)**
   Rotation-invariant local/global attention predicting $K=6$ Laplace mixture modes over a 6s horizon at 10 Hz.
2. **`src/uncertainty/` — Conformal-Calibrated Sugeno Nonconformity Layer**
   Replaces black-box heteroscedastic heads with a trainable Type-1 Sugeno layer conditioned on kinematic risk cues (TTC, closing speed, curvature), calibrated via adaptive conformal prediction for distribution-free $1-\alpha$ coverage.
3. **`cpp/planner/` — Frenet-Lattice + Slack-Aware SA Hybrid (C++ / nanobind)**
   Generates kinematically feasible quintic Frenet candidates and runs a deterministic, time-budgeted Slack-Aware Simulated Annealing optimizer (nonlinear S-curve cooling) targeting <15 ms replanning latency.
4. **`data/sql/` & `benchmarks/` — DuckDB ETL & Eval Harness**
   Fast Parquet scenario mining over Argoverse 2 and automated evaluation for forecasting (`minADE6`, `minFDE6`, `MR6`), calibration (coverage vs. set area), planning safety/comfort, and P99 latency.

---

## Repository Structure

```text
safe-frenet-cp/
├── data/sql/          # DuckDB mining queries over AV2 Parquet shards
├── src/predictor/     # HiVT-Lite PyTorch model + AMP trainer
├── src/uncertainty/   # Sugeno nonconformity layer + adaptive CP calibrator
├── cpp/planner/       # Frenet + Slack-Aware SA (CMake + nanobind)
├── benchmarks/        # Automated ADE/FDE/Collision/P99 evaluation scripts
└── docs/              # Replay GIFs, ablation CSVs, architecture notes