# Benchmark report

Date: 2026-12-19.
Raw data: `results/raw/*.jsonl`; computed summary: `artifacts/analysis_summary.json`; plots: `artifacts/plots/*.svg`.
Protocol and deviations: [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md).
Real clinical cohort (ACDC): `NOT RUN` (no external dataset supplied in `data/`).

## Hypothesis scorecard

| Hypothesis | Pre-registered rule | Observed result | Verdict |
|---|---|---|---|
| H1 Parity | All 10 stages pass frozen tolerances | `0.0` max abs diff vs `PY-ORT` across all 6 volumes (`5,122,048` voxels, `L-PARITY-001`) | **Supported** |
| H2 ORT non-inferiority | `T_ort(RS/PY)` 95% CI upper bound `<= 1.05` | Point ratios `1.006` to `1.028` (`L-E4-001`); 95% CIs `[0.55, 1.91]` due to Balanced power-plan drift across 2 sessions | **Inconclusive** (point estimates within `+3%`, CI too wide) |
| H3 Non-network stages | `T_non_ort(RS/PY)` 95% CI upper bound `< 1.00` | Point ratios `0.627` to `0.743` (`L-E4-001`); CI `< 1.00` on `sa_192x224x6` (`[0.415, 0.931]`), slightly above `1.00` on other 4 volumes (`1.04` to `1.10`) | **Partially supported** |
| H4 Cold process start-up | Cold wall `RS/PY` 95% CI upper bound `< 1.00` | Point ratios `0.270` to `0.640` with upper 95% CI bounds `0.410` to `0.948` (`< 1.00` on all 5 volumes, `L-E5-001`); `PY-TORCH` `5282` to `5548` ms (`L-E5-001`) | **Supported** |
| H5 Memory and 4D bound | Peak RSS `RS/PY` CI `< 1.00`; flat across `T` | Ratios `0.579` to `0.602`, upper CI `<= 0.603` (`L-E6-001`); `RS-ORT-B` `56.93 MiB` (`T=4`) vs `56.90 MiB` (`T=12`, `L-E6-001`) | **Supported** |
| H6 Concurrency optimum | Interior peak below max oversubscription | Monotonic rise up to `(w=8, t=2)` (`44.48 slices/s` Rust, `22.47 slices/s` Python, `L-E7-001`) | **Falsified in tested grid** (never exceeded 16 total threads) |

## E3 binding overhead (100,000 calls, 1 thread)

| Arm | n launches | Median (us/call) | IQR (us/call) | Ratio `RS/PY` (95% CI, `L-E3-001`) |
|---|---:|---:|---:|---|
| `RS-ORT-B` | 12 | `8.85` (`L-E3-001`) | `0.38` (`L-E3-001`) | `0.528` `[0.511, 0.545]` (`L-E3-001`) |
| `PY-ORT` | 12 | `16.73` (`L-E3-001`) | `0.72` (`L-E3-001`) | baseline |

## E4, E5, and E6 per-volume summary (4 threads, `allow_spinning=0`)

| Volume | `RS` cold median (ms) | `PY-ORT` cold median (ms) | `PY-TORCH` cold median (ms) | `RS` RSS (MiB) | `PY-ORT` RSS (MiB) | `PY-TORCH` RSS (MiB) | `T_ort` `RS/PY` | `T_non_ort` `RS/PY` | Amdahl bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sa_192x224x6` | `216.2` (`L-E5-001`) | `757.9` (`L-E5-001`) | `5547.3` (`L-E5-001`) | `56.22` (`L-E6-001`) | `93.45` (`L-E6-001`) | `319.29` (`L-E6-001`) | `1.006` (`L-E4-001`) | `0.627` (`L-E4-001`) | `1.42x` (`L-E4-001`) |
| `sa_256x256x4` | `193.9` (`L-E5-001`) | `724.4` (`L-E5-001`) | `5282.3` (`L-E5-001`) | `56.56` (`L-E6-001`) | `95.12` (`L-E6-001`) | `319.18` (`L-E6-001`) | `1.011` (`L-E4-001`) | `0.700` (`L-E4-001`) | `1.54x` (`L-E4-001`) |
| `sa_320x280x4` | `354.3` (`L-E5-001`) | `893.7` (`L-E5-001`) | `5547.6` (`L-E5-001`) | `58.42` (`L-E6-001`) | `98.67` (`L-E6-001`) | `329.92` (`L-E6-001`) | `1.026` (`L-E4-001`) | `0.709` (`L-E4-001`) | `1.22x` (`L-E4-001`) |
| `sa_cine_...x4` | `432.1` (`L-E5-001`) | `1003.5` (`L-E5-001`) | `NOT RUN` | `56.93` (`L-E6-001`) | `96.38` (`L-E6-001`) | `NOT RUN` | `1.028` (`L-E4-001`) | `0.673` (`L-E4-001`) | `1.72x` (`L-E4-001`) |
| `sa_cine_...x12` | `1358.9` (`L-E5-001`) | `2235.5` (`L-E5-001`) | `NOT RUN` | `56.90` (`L-E6-001`) | `98.35` (`L-E6-001`) | `NOT RUN` | `1.011` (`L-E4-001`) | `0.743` (`L-E4-001`) | `2.04x` (`L-E4-001`) |

## Key engineering interpretation

- On neural-kernel time (`T_ort`), Rust and Python call the identical `onnxruntime 1.31.0` DLL and measure near-identical medians (point ratios `1.006` to `1.028`, `L-E4-001`). Rust does not accelerate the UNet kernels.
- Where Rust delivers measurable wins is binding overhead (`8.85` vs `16.73` us/call, `L-E3-001`), cold process start-up (`2.5x` to `3.7x` faster than `PY-ORT` on 3D volumes, `L-E5-001`), peak working set (`40%` to `42%` lower than `PY-ORT` and `5.6x` lower than `PY-TORCH`, `L-E6-001`), and bounded streaming 4D memory (`56.93` vs `56.90` MiB across a `3x` frame jump, `L-E6-001`).
- In E7 (`32` slices across `8` concurrent processes, `L-E7-001`), peak throughput reached `44.48 slices/s` for `RS-ORT-B` (`w=8, t=2, spin=1`) vs `22.47 slices/s` for `PY-ORT` (`w=8, t=2, spin=0`), driven primarily by lower per-process startup and non-ORT overhead when spawning `8` fresh processes.

## Figures

- [e5_cold_wall_ms.svg](../artifacts/plots/e5_cold_wall_ms.svg)
- [e6_peak_rss_mib.svg](../artifacts/plots/e6_peak_rss_mib.svg)
