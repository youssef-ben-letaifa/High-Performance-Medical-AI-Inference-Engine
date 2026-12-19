# MedInfer-RS: A Conformance-Tested Rust Runtime for Geometry-Preserving Medical Image Segmentation Inference, with a Latency Decomposition Against Python

Status: Draft manuscript updated with paired ABBA CIs, extended E7/E9 ablations, and Stretch S1-S3 (2026-12-19). Real clinical cohort (ACDC): `NOT RUN`.

## Abstract

We present MedInfer-RS, a zero-`unsafe`, CPU-only Rust inference runtime, independent oracle conformance suite, and pre-registered benchmark harness for 2D medical image segmentation. Executing the MONAI `ventricular_short_axis_3label` graph over the identical ONNX Runtime `1.31.0` binary (`L-ORT-001`) from Rust (`ort =2.0.0-rc.15`) and Python (`onnxruntime 1.31.0`), MedInfer-RS achieves `0.0` maximum absolute difference across pipeline stages `S04` through `S08` and `0` mismatched voxels across `5,122,048` synthetic 3D and 4D voxels (`L-PARITY-001`). Declarative `ModelSpec` support generalizes to a second MONAI architecture (`BasicUNet`, z-score, `128x128` ROI, 5 classes, non-default tensor names) with `0 / 258,048` mismatched voxels (`L-S1-001`). Using paired ABBA-block bootstrap CIs (`10,000` resamples, `L-PAIR-001`), neural-kernel ratios remain near unity (`1.008` to `1.031`), while Rust reduces binding overhead (`8.85` vs `16.73` us/call, ratio `0.528 [0.520, 0.534]`, `L-E3-001`), non-network pipeline stages (`0.621` to `0.742`, `5/5` upper CI `<= 0.759`), cold process launch (`193.9` to `354.3` ms vs `724.4` to `893.7` ms `PY-ORT` and `5282` to `5548` ms `PY-TORCH`, `L-E5-001`), and peak working set (`56.22` to `58.42` MiB vs `93.45` to `98.67` MiB `PY-ORT` and `319.18` to `329.92` MiB `PY-TORCH`, `L-E6-001`). Streaming 4D cine inference stays flat across a `3x` frame jump (`56.93` vs `56.90` MiB, `L-E6-001`). Under `64`-thread oversubscription (`16x4`), leaving `allow_spinning=1` collapses throughput by `-42.5%` (Rust) and `-46.6%` (Python) (`L-E7-002`). Dynamic `QUInt8` quantization shrinks the graph to `38.8%` of FP32 size while slowing `T_ort` to `0.75x–0.78x` and flipping `451–1,381` voxels/volume (`L-S2-001`).

## Related work

See [related_work.md](related_work.md).

## Method and artifacts

- Frozen contracts and E0-calibrated tolerances: `docs/CONTRACTS.md` (tags `prereg-v1`, `tolerances-frozen-v1`).
- Independent `W-Oracle` generator (no Rust reads): `tests/oracle/generate_fixtures.py` (`L-ORACLE-001`).
- Multi-level and paired ABBA-block benchmark protocol: `docs/BENCHMARK_PROTOCOL.md`.
- Offline HTML dashboard: `artifacts/report/index.html` (`L-S3-001`).
- Single-command synthetic repro: `scripts/repro.ps1 -Quick` (exit `0`, `220 s`, `L-REPRO-001`).

## Results

See [docs/PARITY_REPORT.md](../docs/PARITY_REPORT.md), [docs/BENCHMARK_REPORT.md](../docs/BENCHMARK_REPORT.md), and [docs/ABLATIONS_AND_GENERALITY.md](../docs/ABLATIONS_AND_GENERALITY.md).

## Key systems lessons

1. **System32 DLL hazard on Windows:** `C:\WINDOWS\system32\onnxruntime.dll` (`1.17`) mandates explicit `ORT_DYLIB_PATH` plus SHA-256 verification (`L-ENV-002`).
2. **InstanceNorm amplification on constant inputs:** 17 `InstanceNormalization(eps=1e-5)` layers amplify sub-ULP PyTorch-vs-ORT rounding differences to `73.7017` max logit diff (`L-TIERB-001`).
3. **Windows venv trampoline RSS trap:** Measuring `.venv\Scripts\python.exe` captures a `4.5 MiB` stub instead of the Python interpreter (`L-E6-001`, `docs/BENCHMARK_PROTOCOL.md`).
4. **Thread-spinning cliff under oversubscription:** `allow_spinning=1` costs `-42.5%` to `-46.6%` throughput at `64` total threads on an 8C/16T CPU (`L-E7-002`).
5. **Dynamic INT8 negative speed result:** Per-call activation quantization overhead makes dynamic `QUInt8` slower than FP32 for small 2D UNets (`L-S2-001`).

## Limitations

CPU-only evaluation on one Windows 11 host, same-day session separation, synthetic phantoms only (`ACDC: NOT RUN`), and `static QDQ INT8` not evaluated.
