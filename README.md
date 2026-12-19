# MedInfer-RS

**Research use only. Not intended for clinical diagnosis or treatment.**

MedInfer-RS is a modular CPU-only Rust runtime, independent oracle conformance suite, and pre-registered benchmark harness for the MONAI `ventricular_short_axis_3label` 2D cardiac MRI segmentation pipeline.

## Quick start

1. Install prerequisites (Windows 11 x86_64, `rustc 1.100.0` MSVC, Python `3.11.9` with `venv`, no Conda) as described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
2. Run the synthetic one-command verification:

```powershell
.\scripts\repro.ps1 -Quick
```

3. Build and inspect directly with Cargo (`--locked`):

```powershell
cargo build --release --locked --bin medinfer
cargo test --workspace --locked
.\target\release\medinfer.exe info --ort-dll .\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll --expected-dll-sha256 7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952
```

## Key verified results (synthetic suite)

- **Safety:** All 8 crates compile with `#![forbid(unsafe_code)]` (zero `unsafe` blocks across the workspace).
- **Parity (`RS-ORT-B` vs `PY-ORT`):** `0.0` max abs diff on `S04`, `S05`, `S06`, `S07`, and `S08`, `0` mismatched voxels across `5,122,048` voxels, and `0.0` mm affine drift across all 6 synthetic 3D/4D volumes (`L-PARITY-001`).
- **Oracle checks:** `12/12` geometry fixtures and `17/17` MONAI `sliding_window_inference` E2 cases passed with `0.0` max abs diff (`L-ORACLE-001`); `15/15` E8 hostile CLI tests exited nonzero with zero partial files (`L-E8-001`).
- **Performance decomposition (identical `onnxruntime 1.31.0` DLL):**
  - Neural kernel (`T_ort`) point ratios `1.006` to `1.028` (Rust does not accelerate UNet kernels; CIs inconclusive under `Balanced` power plan, `L-E4-001`).
  - Tiny-graph binding overhead `8.85` vs `16.73` us/call (ratio `0.528`, 95% CI `[0.511, 0.545]`, `L-E3-001`).
  - Cold start-up to output mask on 3D volumes `193.9` to `354.3` ms vs `724.4` to `893.7` ms `PY-ORT` and `5282` to `5548` ms `PY-TORCH` (`L-E5-001`).
  - Peak working set `56.22` to `58.42` MiB vs `93.45` to `98.67` MiB `PY-ORT` and `319.18` to `329.92` MiB `PY-TORCH`; streaming 4D cine flat at `56.93` MiB (`T=4`) vs `56.90` MiB (`T=12`, `L-E6-001`).
  - Concurrent throughput peak `44.48 slices/s` vs `22.47 slices/s` (`w=8, t=2`, `L-E7-001`).
- **Real clinical cohort (ACDC):** `NOT RUN`.

## Repository layout

- `crates/`: `medinfer-core`, `medinfer-io`, `medinfer-preprocessing`, `medinfer-tiling`, `medinfer-runtime`, `medinfer-postprocessing`, `medinfer-benchmark`, `medinfer-cli`
- `python_reference/`: MONAI/PyTorch and Python ORT reference pipeline (`ruff`, `mypy`, `pytest`)
- `tests/`: independent `W-Oracle` generator, fixture manifests, and synthetic `tiny_model`
- `benchmarks/`: language-neutral Windows subprocess harness (`run_benchmarks.py`)
- `analysis/`: hierarchical bootstrap analyzer and SVG plot generator (`analyze_results.py`)
- `docs/`: audits, contracts, preregistration, parity report, benchmark report, evidence ledger, artifact checklist
- `paper/`: draft manuscript scaffold and related work
- `tools/check_claims.py`: verifies every numeric claim references a ledger ID

## Documentation

- [Contracts](docs/CONTRACTS.md)
- [Parity report](docs/PARITY_REPORT.md)
- [Benchmark report](docs/BENCHMARK_REPORT.md)
- [Prior work delta](docs/PRIOR_WORK_DELTA.md)
- [Artifact checklist](docs/ARTIFACT_CHECKLIST.md)
- [Model card](MODEL_CARD.md) and [Data card](DATA_CARD.md)
