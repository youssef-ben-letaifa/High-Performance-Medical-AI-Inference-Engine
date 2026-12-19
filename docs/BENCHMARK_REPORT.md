# Benchmark report (v2, paired ABBA CIs + extended E7 + E9)

Date: 2026-12-19.
Raw data: `results/raw/*.jsonl`; summary: `artifacts/analysis_summary.json`; plots: `artifacts/plots/*.svg`.
Protocol and deviations: [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md).
Real clinical cohort (ACDC): `NOT RUN` (no external dataset supplied in `data/`).

## Hypothesis scorecard (both unpaired and paired ABBA-block CIs)

Unpaired session-level resampling pairs session 0 against session 1 across `Balanced` power-plan frequency drift. Paired ABBA-block resampling (`n=6` blocks/volume, 10,000 resamples) pairs `RS-ORT-B` and `PY-ORT` inside each adjacent block so both arms experience the same CPU governor state (`L-PAIR-001`).

| Hypothesis | Rule | Unpaired session CI | Paired ABBA-block CI (`L-PAIR-001`) | Verdict |
|---|---|---|---|---|
| H1 Parity | All 10 stages pass | `0.0` diff, `0/5,122,048` flips (`L-PARITY-001`) | n/a | **Supported** |
| H2 `T_ort` non-inferiority | Upper 95% CI `<= 1.05` | `1.006–1.028`, CIs `[0.55, 1.91]` (`L-E4-001`) | `3/5` strictly `<= 1.05` (`1.008 [0.980, 1.037]`, `1.028 [1.013, 1.045]`, `1.031 [1.022, 1.040]`); `sa_cine_x12` `1.017 [0.973, 1.051]`, `sa_256x256x4` `1.024 [0.990, 1.062]` | **Borderline / mostly supported** |
| H3 Non-ORT stages | Upper 95% CI `< 1.00` | `0.627–0.743`, `1/5` `< 1.00` (`L-E4-001`) | `5/5` strictly `< 1.00` (`0.621` to `0.742`, max upper CI `0.759`) | **Supported** |
| H4 Cold launch | Upper 95% CI `< 1.00` | `5/5` `< 0.948` (`L-E5-001`) | `5/5` strictly `< 0.658` (`0.268` to `0.637`) | **Supported** |
| H5 Peak RSS & 4D bound | Upper 95% CI `< 1.00`; flat | `5/5` `<= 0.603` (`L-E6-001`) | `5/5` strictly `<= 0.603` (`0.579` to `0.602`); streaming `56.93` vs `56.90` MiB | **Supported** |
| H6 Concurrency & spinning | Interior optimum / cliff | Monotonic in 1..16 threads (`L-E7-001`) | Extended to 64 threads (`L-E7-002`): with `spin=0` plateaus around `54.6–55.2 slices/s`; with `spin=1` collapses `-42.5%` (Rust) and `-46.6%` (Python) at `16x4` | **Spinning cliff verified; `spin=0` plateaus** |

## E3 binding overhead (100,000 calls, 1 thread)

| Arm | Median (us/call) | IQR (us/call) | Unpaired ratio (95% CI, `L-E3-001`) | Paired ratio (95% CI, `L-PAIR-001`) |
|---|---:|---:|---|---|
| `RS-ORT-B` | `8.85` (`L-E3-001`) | `0.38` (`L-E3-001`) | `0.528 [0.511, 0.545]` (`L-E3-001`) | `0.528 [0.520, 0.534]` (`L-PAIR-001`) |
| `PY-ORT` | `16.73` (`L-E3-001`) | `0.72` (`L-E3-001`) | baseline | baseline |

## E4, E5, and E6 summary (4 threads, `allow_spinning=0`)

| Volume | `RS` cold (ms) | `PY-ORT` cold (ms) | `PY-TORCH` cold (ms) | `RS` RSS (MiB) | `PY-ORT` RSS (MiB) | `PY-TORCH` RSS (MiB) | Paired `T_ort` `RS/PY` | Paired non-ORT `RS/PY` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `sa_192x224x6` | `216.2` (`L-E5-001`) | `757.9` (`L-E5-001`) | `5547.3` (`L-E5-001`) | `56.22` (`L-E6-001`) | `93.45` (`L-E6-001`) | `319.29` (`L-E6-001`) | `1.008 [0.980, 1.037]` (`L-PAIR-001`) | `0.621 [0.578, 0.668]` (`L-PAIR-001`) |
| `sa_256x256x4` | `193.9` (`L-E5-001`) | `724.4` (`L-E5-001`) | `5282.3` (`L-E5-001`) | `56.56` (`L-E6-001`) | `95.12` (`L-E6-001`) | `319.18` (`L-E6-001`) | `1.024 [0.990, 1.062]` (`L-PAIR-001`) | `0.696 [0.644, 0.730]` (`L-PAIR-001`) |
| `sa_320x280x4` | `354.3` (`L-E5-001`) | `893.7` (`L-E5-001`) | `5547.6` (`L-E5-001`) | `58.42` (`L-E6-001`) | `98.67` (`L-E6-001`) | `329.92` (`L-E6-001`) | `1.028 [1.013, 1.045]` (`L-PAIR-001`) | `0.707 [0.685, 0.728]` (`L-PAIR-001`) |
| `sa_cine_...x4` | `432.1` (`L-E5-001`) | `1003.5` (`L-E5-001`) | `NOT RUN` | `56.93` (`L-E6-001`) | `96.38` (`L-E6-001`) | `NOT RUN` | `1.031 [1.022, 1.040]` (`L-PAIR-001`) | `0.666 [0.633, 0.699]` (`L-PAIR-001`) |
| `sa_cine_...x12` | `1358.9` (`L-E5-001`) | `2235.5` (`L-E5-001`) | `NOT RUN` | `56.90` (`L-E6-001`) | `98.35` (`L-E6-001`) | `NOT RUN` | `1.017 [0.973, 1.051]` (`L-PAIR-001`) | `0.742 [0.723, 0.759]` (`L-PAIR-001`) |

## E7 extended oversubscription sweep (`sa_320x280x4`, 16 cases = 64 slices, real Python RSS)

Measured with `sys._base_executable` (real Python interpreter RSS verified at `97.8` to `100.0 MiB` vs Rust `58.0` to `59.7 MiB`, `L-E7-002`):

- Peak `RS-ORT-B`: `55.15 slices/s` (`w=16, t=4, spin=0`, `58.6 MiB`, `L-E7-002`).
- Peak `PY-ORT`: `27.59 slices/s` (`w=16, t=4, spin=0`, `99.4 MiB`, `L-E7-002`).
- **Thread-spinning collapse under oversubscription:** enabling `session.intra_op.allow_spinning=1` at `16x4 = 64` threads drops throughput from `55.15` to `31.73 slices/s` (`-42.5%`) in Rust and from `27.59` to `14.72 slices/s` (`-46.6%`) in Python (`L-E7-002`).

## E9 graph optimization level ablation (`sa_256x256x4`, 4 threads, `spin=0`)

| Level | `RS-ORT-B` ORT median (ms) | `PY-ORT` ORT median (ms) |
|---|---:|---:|
| `disable` | `67.90` (`L-E9-001`) | `67.37` (`L-E9-001`) |
| `basic` | `65.22` (`L-E9-001`) | `66.33` (`L-E9-001`) |
| `extended` | `65.60` (`L-E9-001`) | `67.11` (`L-E9-001`) |
| `all` | `63.52` (`L-E9-001`) | `66.95` (`L-E9-001`) |

## Publication figures

- [h_forest_plot.svg](../artifacts/plots/h_forest_plot.svg)
- [e4_stage_decomposition.svg](../artifacts/plots/e4_stage_decomposition.svg)
- [e5_cold_wall_ms.svg](../artifacts/plots/e5_cold_wall_ms.svg)
- [e6_peak_rss_mib.svg](../artifacts/plots/e6_peak_rss_mib.svg)
- [e7_scaling_curve.svg](../artifacts/plots/e7_scaling_curve.svg)
