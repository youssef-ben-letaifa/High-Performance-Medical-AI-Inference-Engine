# MedInfer-RS

**A conformance-tested, zero-`unsafe` Rust runtime for geometry-preserving 2D medical image segmentation inference, with a controlled latency decomposition against Python/MONAI.**

![Platform](https://img.shields.io/badge/platform-Windows%2011%20x86__64%20(CPU)-0f172a)
![Rust](https://img.shields.io/badge/rust-1.100.0%20%7C%20forbid(unsafe__code)-b7410e)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31.0%20(api--31)-2563eb)
![Verification](https://img.shields.io/badge/verifier%20V2-PASS%20%7C%200%20warnings-15803d)
![License](https://img.shields.io/badge/license-MIT-475569)

> **Research use only.** MedInfer-RS is an experimental systems-engineering and reproducibility artifact. It is not a medical device, is not clinically validated, and must not be used for diagnosis, screening, or treatment. No patient data is committed to this repository; evaluation on external clinical cohorts (such as ACDC) is explicitly reported as `NOT RUN`.

---

## Why MedInfer-RS

Medical segmentation pipelines authored in Python and MONAI excel for model research, yet production CPU deployments often suffer from slow interpreter startup, heavy framework footprints, and silent bugs at the systems boundary (coordinate frames, padding symmetry, intensity scaling scope, stale system DLLs, and thread-pool oversubscription).

Rather than claiming ``Rust is faster'' on neural-network kernels, MedInfer-RS answers a falsifiable systems question:

> For a fixed ONNX graph and a **SHA-256-verified identical ONNX Runtime binary** (`RS-ORT-B` vs `PY-ORT`), does a Rust pipeline reproduce the MONAI reference's numerics and geometry within noise-floor-calibrated tolerances, and which stages show a statistically supported difference?

## Architecture

![MedInfer-RS architecture showing NIfTI input, preprocessing, tiled ONNX Runtime inference, postprocessing, and verified output writing](docs/assets/architecture.svg)

Every crate in the 8-crate workspace compiles with `#![forbid(unsafe_code)]`, zero `.unwrap()` or `.expect()` calls in library code, and zero warnings under `cargo clippy --workspace --locked --all-targets -- -D warnings`.

## Results at a glance

The figures below summarize the measured trade-offs. All examples use synthetic fixtures. The segmentation panel is illustrative and does not represent a clinical cohort.

| Paired latency and memory | Cold start and peak memory |
|---|---|
| [![Paired ABBA-block confidence intervals for Rust and Python latency and memory ratios](docs/assets/forest_paired_ci.svg)](docs/BENCHMARK_REPORT.md) | [![Cold launch latency and peak resident memory comparison](docs/assets/e5_e6_cold_and_rss.svg)](docs/BENCHMARK_REPORT.md) |
| [Open benchmark report](docs/BENCHMARK_REPORT.md) | [Open benchmark protocol](docs/BENCHMARK_PROTOCOL.md) |

| Stage-level latency | Oversubscription behavior |
|---|---|
| [![Rust and Python in-process inference stage latency decomposition](docs/assets/e4_stage_decomposition.svg)](docs/BENCHMARK_REPORT.md) | [![Throughput impact of thread spinning under concurrency](docs/assets/e7_spinning_cliff.svg)](docs/BENCHMARK_REPORT.md) |
| [Open benchmark report](docs/BENCHMARK_REPORT.md) | [Open benchmark report](docs/BENCHMARK_REPORT.md) |

<details>
<summary>View synthetic segmentation examples</summary>

![Synthetic input, segmentation overlay, parity comparison, and numerical difference maps](docs/assets/synthetic_overlays_panel.png)

These are generated phantom examples for engineering verification. No patient images or clinical cohort data are included.

</details>

## Headline results (synthetic suite, identical `onnxruntime 1.31.0` DLL)

All numeric claims cite verifiable entries in [docs/EVIDENCE_LEDGER.jsonl](docs/EVIDENCE_LEDGER.jsonl), enforced by `tools/check_claims.py`.

### Conformance, geometry, generality, and robustness

| Suite | Scope | Result | Ledger ID |
|---|---|---|---|
| `E0` noise floor | `PY-ORT` vs `PY-ORT`, 3 reps x `{1, 4, 8}` threads x spin `{0, 1}` | `0.0` max diff, `0` flips (9.44M voxels) | `L-E0-001` |
| Geometry oracle | 12 randomized NIfTI-1.1 headers vs `nibabel` | `12/12` exact SHA-256 & affine | `L-ORACLE-001` |
| `E2` tiling oracle | 17 MONAI `sliding_window_inference` boundary cases | `0.000e0` max abs diff | `L-ORACLE-001` |
| `E1` 10-stage parity | 6 synthetic 3D/4D phantoms (`RS-ORT-B` vs `PY-ORT`) | `0.0` max diff, `0 / 5,122,048` flips | `L-PARITY-001` |
| Tier B vs PyTorch | 3 non-degenerate 3D phantoms | `S07` max `<= 1.0738e-3`, `0` flips | `L-PARITY-001` |
| `E8` hostile CLI | 13 malformed NIfTI + missing file + bad DLL SHA-256 | `15/15` nonzero, zero partial files | `L-E8-001` |
| `S1` `ModelSpec` | `MONAI BasicUNet` 2D (`z_score`, `128x128` ROI, 5 classes) | `0 / 258,048` flips, `0.0` mm drift | `L-S1-001` |

### Controlled performance decomposition (paired ABBA-block CIs)

Measured on Windows 11 Build `26300`, AMD Ryzen 9 270 (8C/16T), `31.26 GiB` RAM (`Balanced` power plan, Defender RTP enabled, `L-ENV-001`, disclosed in [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md)).

| Metric | Rust (`RS-ORT-B`) | Python (`PY-ORT`) | PyTorch (`PY-TORCH`) | Ratio `RS/PY` (95% paired CI, `L-PAIR-001`) | Ledger ID |
|---|---|---|---|---|---|
| `E3` binding (`100k` calls) | `8.85` us/call | `16.73` us/call | `NOT RUN` | `0.528 [0.520, 0.534]` | `L-E3-001`, `L-PAIR-001` |
| `H2` ORT kernel (`T_ort`) | near-identical | baseline | `NOT RUN` | `1.008` to `1.031` (`3/5 <= 1.05`) | `L-PAIR-001` |
| `H3` non-ORT stages | faster | baseline | `NOT RUN` | `0.621` to `0.742` (`5/5 < 1.00`) | `L-PAIR-001` |
| `H4` cold launch (3D) | `193.9` to `354.3` ms | `724.4` to `893.7` ms | `5282` to `5548` ms | `0.268` to `0.390` (`5/5 < 1.00`) | `L-E5-001`, `L-PAIR-001` |
| `H5` peak RSS (3D) | `56.22` to `58.42` MiB | `93.45` to `98.67` MiB | `319.18` to `329.92` MiB | `0.592` to `0.602` (`5/5 < 1.00`) | `L-E6-001`, `L-PAIR-001` |
| `H5` 4D streaming (`T=4` vs `12`) | `56.93` vs `56.90` MiB | `96.38` vs `98.35` MiB | `NOT RUN` | `0.591` to `0.579` (flat) | `L-E6-001`, `L-PAIR-001` |
| `E7` peak throughput (`16x4`, `spin=0`) | `55.15 slices/s` | `27.59 slices/s` | `NOT RUN` | `2.00x` throughput | `L-E7-002` |

### Notable engineering findings and negative results

1. **Windows `System32` DLL hazard:** `C:\WINDOWS\system32\onnxruntime.dll` (`1.17`) exists on Windows 11 and breaks `load-dynamic` if `PATH` fallback is allowed (`L-ENV-002`). MedInfer-RS enforces explicit DLL paths and SHA-256 verification before initialization.
2. **`InstanceNorm` amplification on constant patches:** 17 stacked `InstanceNormalization(eps=1e-5)` layers amplify sub-ULP PyTorch-vs-ORT rounding differences to `73.7017` max logit diff on zero-variance inputs (`L-TIERB-001`), while Rust-vs-Python over the identical ORT binary stays at `0.0`.
3. **Thread-spinning cliff under oversubscription:** Leaving `session.intra_op.allow_spinning=1` at `64` total threads (`16x4` on 8C/16T) collapses throughput by `-42.5%` in Rust and `-46.6%` in Python (`L-E7-002`).
4. **Dynamic `QUInt8` quantization slowdown (`S2`):** Shrinking the graph from `6.55 MB` to `2.55 MB` (`38.8%`) made `T_ort` *slower* (`0.75x` to `0.78x` of FP32) and flipped `451` to `1,381` voxels per volume (Dice `0.965` to `0.999`, `L-S2-001`).
5. **Windows venv trampoline RSS trap:** Measuring `.venv\Scripts\python.exe` captures a `4.5 MiB` stub launcher rather than Python; the harness launches `sys._base_executable` directly (`L-E6-001`, [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md)).

## Quick start

Prerequisites: Windows 11 x86\_64, `rustc 1.100.0` (MSVC), Visual Studio C++ Build Tools, Python `3.11.9` (`venv` + `pip` only, no Conda). Full setup instructions live in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```powershell
# 1. One-command synthetic verification (fixtures, ruff, mypy, pytest, locked build/test/clippy, parity, quick bench, claim check)
.\scripts\repro.ps1 -Quick    # verified exit 0 in 220 s (L-REPRO-001)

# 2. Build and test Rust workspace directly (--locked, zero warnings)
cargo build --release --locked --bin medinfer
cargo test --workspace --locked
cargo clippy --workspace --locked --all-targets -- -D warnings

# 3. Run inference with declarative ModelSpec (any 2D ONNX segmentation model)
.\target\release\medinfer.exe infer `
  --model models\ventricular_short_axis_3label.onnx `
  --model-spec configs\models\ventricular_short_axis_3label.json `
  --ort-dll .\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll `
  --expected-dll-sha256 7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952 `
  --input tests\fixtures\synthetic\sa_320x280x4.nii.gz `
  --output artifacts\out_mask.nii.gz

# 4. Run benchmarks, ablations, and offline HTML dashboard
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --only-e7
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --only-e9
.\.venv\Scripts\python.exe analysis\analyze_results.py
.\.venv\Scripts\python.exe scripts\build_html_report.py   # -> artifacts\report\index.html (L-S3-001)
```

## Repository structure

| Path | Description |
|---|---|
| `crates/` | 8 `#![forbid(unsafe_code)]` Rust crates (`core`, `io`, `preprocessing`, `tiling`, `runtime`, `postprocessing`, `benchmark`, `cli`) |
| `configs/models/` | Declarative `ModelSpec` manifests (`ventricular_short_axis_3label.json`, `synthetic_basicunet_128_zscore_5cls.json`) |
| `python_reference/` | Pinned MONAI/PyTorch and Python ORT reference (`ruff`, `mypy`, `pytest`) |
| `tests/` | Independent `W-Oracle` generator, fixture manifests, and 501-byte synthetic `tiny_model` |
| `benchmarks/` | Language-neutral Windows subprocess harness (`run_benchmarks.py`) |
| `analysis/` | Unpaired + paired ABBA-block bootstrap analyzer and pure-SVG chart generator |
| `scripts/` | ONNX export, S1 generality, S2 INT8 ablation, S3 HTML dashboard, parity campaign, `repro.ps1` |
| `tools/check_claims.py` | Fails CI on numeric claims missing a valid `docs/EVIDENCE_LEDGER.jsonl` ID |
| `docs/` | Contracts, preregistration, parity/benchmark/ablation/verification reports, evidence ledger, artifact checklist |
| `paper/` | Manuscript scaffold (`main.md`) and related work (`related_work.md`) |

## Documentation index

- Engineering contracts: [docs/CONTRACTS.md](docs/CONTRACTS.md) · [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) · [docs/NIFTI_GEOMETRY.md](docs/NIFTI_GEOMETRY.md)
- Results: [docs/PARITY_REPORT.md](docs/PARITY_REPORT.md) · [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) · [docs/ABLATIONS_AND_GENERALITY.md](docs/ABLATIONS_AND_GENERALITY.md)
- Audits & governance: [docs/VERIFICATION_REPORT_V2.md](docs/VERIFICATION_REPORT_V2.md) · [docs/PRIOR_WORK_DELTA.md](docs/PRIOR_WORK_DELTA.md) · [docs/RELATED_WORK_MATRIX.md](docs/RELATED_WORK_MATRIX.md) · [docs/ARTIFACT_CHECKLIST.md](docs/ARTIFACT_CHECKLIST.md)
- Cards & notices: [MODEL_CARD.md](MODEL_CARD.md) · [DATA_CARD.md](DATA_CARD.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

## Honest gaps and limitations

- Real cardiac MRI cohort (`ACDC` or equivalent) is `NOT RUN` (no external dataset supplied in `data/`).
- Two of five paired `H2` upper CIs slightly exceed `1.05` (`1.0513` and `1.0619`) under `Balanced` power plan with Defender RTP active.
- Static QDQ INT8, GPU execution providers, `RS-ORT-A` (default `download-binaries`), and `cargo-audit`/`cargo-deny`/`cargo-mutants`/`cargo-llvm-cov` were not executed.
- Single-platform evaluation (Windows 11 CPU-only); cross-vendor verifier model diversity was unavailable in this session.

## Citation and license

Original code is licensed under the MIT License ([LICENSE](LICENSE)). Third-party dependencies and the MONAI bundle remain under their respective upstream licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Citation metadata is provided in [CITATION.cff](CITATION.cff).
