# MedInfer-RS

**Research use only. Not intended for clinical diagnosis or treatment.**

MedInfer-RS is a modular, `#![forbid(unsafe_code)]`, CPU-only Rust runtime, independent oracle conformance suite, and pre-registered benchmark harness for 2D medical image segmentation inference (default workload: MONAI `ventricular_short_axis_3label`, plus declarative `ModelSpec` support for arbitrary 2D ONNX segmentation models).

## Quick start

1. Confirm prerequisites (Windows 11 x86_64, `rustc 1.100.0` MSVC, Python `3.11.9` with `venv`, no Conda) in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
2. Run the verified one-command synthetic reproduction (`220 s`, exit `0`, `L-REPRO-001`):

```powershell
.\scripts\repro.ps1 -Quick
```

3. Build with strict zero-warning clippy and run all tests (`--locked`):

```powershell
cargo build --release --locked --bin medinfer
cargo test --workspace --locked
cargo clippy --workspace --locked --all-targets -- -D warnings
```

4. Open the offline self-contained HTML dashboard (`L-S3-001`): `artifacts\report\index.html`.

## Key verified results (synthetic suite)

- **Safety:** Zero `unsafe` blocks across all 8 crates (`#![forbid(unsafe_code)]`); zero Rust compiler or clippy warnings under `-D warnings`.
- **Tier A parity (`RS-ORT-B` vs `PY-ORT`):** `0.0` max abs diff on `S04` through `S08`, `0/5,122,048` mismatched voxels, and `0.0` mm affine drift across all 6 synthetic 3D and 4D volumes (`L-PARITY-001`).
- **Oracle and robustness:** `12/12` geometry fixtures and `17/17` MONAI E2 tiling cases passed with `0.0` max abs diff (`L-ORACLE-001`); `15/15` E8 hostile CLI tests exited nonzero with zero partial files (`L-E8-001`).
- **ModelSpec generality (S1):** MONAI `BasicUNet` 2D (`z_score`, `128x128` ROI, 5 classes, `"image"` -> `"segmentation_logits"`) matched Python ORT with `0/258,048` mismatched voxels (`L-S1-001`).
- **Performance decomposition (paired ABBA-block CIs over identical `onnxruntime 1.31.0` DLL, `L-PAIR-001`):**
  - `E3` binding overhead: `8.85` vs `16.73` us/call (ratio `0.528`, 95% CI `[0.520, 0.534]`, `L-E3-001`, `L-PAIR-001`).
  - `H2` neural kernel (`T_ort`): ratios `1.008` to `1.031` (`3/5` strictly `<= 1.05`; other two upper bounds `1.051` and `1.062`, `L-PAIR-001`).
  - `H3` non-ORT stages: ratios `0.621` to `0.742` (`5/5` upper CI `<= 0.759`, `L-PAIR-001`).
  - `H4` cold start-up: `193.9` to `354.3` ms vs `724.4` to `893.7` ms `PY-ORT` and `5282` to `5548` ms `PY-TORCH` (`L-E5-001`, `L-PAIR-001`).
  - `H5` peak working set: `56.22` to `58.42` MiB vs `93.45` to `98.67` MiB `PY-ORT` and `319.18` to `329.92` MiB `PY-TORCH`; streaming 4D cine flat at `56.93` vs `56.90` MiB (`L-E6-001`, `L-PAIR-001`).
  - `E7` extended scaling (up to `64` threads, real Python RSS): peak `55.15 slices/s` (`58.6 MiB`) vs `27.59 slices/s` (`99.4 MiB`); `allow_spinning=1` at `16x4` collapses throughput by `-42.5%` (Rust) and `-46.6%` (Python) (`L-E7-002`).
  - `E9` graph optimization ablation: `67.90 ms` (`disable`) to `63.52 ms` (`all`) in Rust (`-6.5%`, `L-E9-001`).
- **Dynamic INT8 quantization (S2, negative speed finding):** model size dropped to `38.8%` (`2.55 MB`), while `T_ort` slowed to `0.75x–0.78x` of FP32 and flipped `451–1,381` voxels/volume (`L-S2-001`).
- **Real clinical cohort (ACDC):** `NOT RUN`.

## Documentation

- [Contracts](docs/CONTRACTS.md) and [Preregistration](docs/PREREGISTRATION.md)
- [Parity report](docs/PARITY_REPORT.md) and [Benchmark report](docs/BENCHMARK_REPORT.md)
- [Ablations and generality (S1-S3)](docs/ABLATIONS_AND_GENERALITY.md)
- [Verification report](docs/VERIFICATION_REPORT.md) and [Artifact checklist](docs/ARTIFACT_CHECKLIST.md)
- [Model card](MODEL_CARD.md), [Data card](DATA_CARD.md), and [Paper scaffold](paper/main.md)
