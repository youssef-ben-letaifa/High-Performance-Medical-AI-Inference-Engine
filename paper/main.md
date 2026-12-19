# MedInfer-RS: A Conformance-Tested Rust Runtime for Geometry-Preserving Medical Image Segmentation Inference, with a Latency Decomposition Against Python

Status: Draft scaffold generated after synthetic parity and benchmark execution on 2026-12-19. Real clinical cohort results are `NOT RUN`. Venue selection pending author decision.

## Abstract

We present MedInfer-RS, a modular CPU-only Rust runtime, independent oracle conformance suite, and pre-registered benchmark harness targeting the MONAI `ventricular_short_axis_3label` 2D cardiac MRI segmentation pipeline. Calling the identical ONNX Runtime `1.31.0` binary (`L-ORT-001`) from both Rust (`ort =2.0.0-rc.15`) and Python (`onnxruntime 1.31.0`), MedInfer-RS achieves `0.0` maximum absolute difference across all verified pipeline stages and `0` mismatched voxels across `5,122,048` synthetic 3D and 4D voxels (`L-PARITY-001`). A controlled latency decomposition shows near-identical neural-kernel point ratios (`1.006` to `1.028`, 95% CIs inconclusive due to Balanced power-plan drift across two sessions, `L-E4-001`), alongside lower tiny-graph binding overhead (`8.85` vs `16.73` us/call, ratio `0.528`, 95% CI `[0.511, 0.545]`, `L-E3-001`), lower cold start-up latency (`193.9` to `354.3` ms vs `724.4` to `893.7` ms on 3D volumes, `L-E5-001`), and lower peak working set (`56.22` to `58.42` MiB vs `93.45` to `98.67` MiB for `PY-ORT` and `319.18` to `329.92` MiB for `PY-TORCH`, `L-E6-001`). Streaming 4D cine inference remains flat across a `3x` frame increase (`56.93` vs `56.90` MiB, `L-E6-001`).

## Related work

See [related_work.md](related_work.md).

## Method

- Contracts frozen prior to implementation (`docs/CONTRACTS.md`, tag `prereg-v1`).
- Traps A through D resolved directly from installed `monai 1.6.2` source.
- Independent `W-Oracle` fixture generator (`tests/oracle/generate_fixtures.py`, seed `20261219`) built without reading Rust or reference code (`L-ORACLE-001`).
- Tolerances calibrated from E0 noise floor (`0.0` across `9,437,184` voxels, `L-E0-001`) and tagged `tolerances-frozen-v1`.
- Kalibera & Jones multi-level benchmark protocol with ABBA interleaving and 10,000-resample hierarchical bootstrap CIs (`docs/BENCHMARK_PROTOCOL.md`).

## Results

See [docs/PARITY_REPORT.md](../docs/PARITY_REPORT.md) and [docs/BENCHMARK_REPORT.md](../docs/BENCHMARK_REPORT.md). Real clinical cohort evaluation (`ACDC`): `NOT RUN`.

## Key methodological lessons

1. **System32 DLL hazard on Windows:** A stale `onnxruntime.dll` (`1.17`) resides in `C:\WINDOWS\system32\`, requiring explicit `ORT_DYLIB_PATH` and SHA-256 verification (`L-ENV-002`).
2. **InstanceNorm amplification on constant inputs:** Seventeen stacked `InstanceNormalization(eps=1e-5)` layers amplify sub-ULP PyTorch-vs-ORT Conv rounding differences to `73.7017` max logit diff on zero-variance patches (`L-TIERB-001`).
3. **Windows venv trampoline RSS trap:** Measuring `.venv\Scripts\python.exe` reports a `4.5 MiB` launcher stub instead of the Python interpreter (`L-E6-001`, `docs/BENCHMARK_PROTOCOL.md`).

## Limitations

CPU-only evaluation on one Windows 11 host (`Balanced` power plan, same-day session separation, no external clinical dataset). Negative and inconclusive outcomes (H2 CI width, H6 within tested grid) are reported explicitly.
