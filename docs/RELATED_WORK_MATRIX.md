# Related work matrix

Access date 2026-12-19. Search protocol, exact queries, endpoints, dates, and raw hit counts are logged in [search_protocol_2026-12-19.md](research/search_protocol_2026-12-19.md).

## Novelty statement

To our knowledge, as of 2026-12-19, with the search protocol documented in this file and in `docs/research/search_protocol_2026-12-19.md`, no prior open-source crate or peer-reviewed paper combines a CPU-only Rust runtime executing MONAI `ventricular_short_axis_3label` via ONNX Runtime with stage-wise MONAI differential conformance, independent NIfTI-1 geometry oracle tests, and a Kalibera & Jones multi-level latency decomposition comparing Rust and Python over the identical ONNX Runtime DLL. This statement reflects only the queried indexes (crates.io, GitHub repository search, arXiv API, OpenAlex, and targeted web search) on 2026-12-19 and does not rule out private repositories, unindexed theses, or work published under different keywords.

## Closest systems and crates

| System / work | URL / identifier | Language / runtime | Medical I/O & geometry | Inference backend | Conformance / oracle testing | Latency decomposition | Relation to MedInfer-RS |
|---|---|---|---|---|---|---|---|
| CardioQuant-RS (same author, uninspected) | No URL or path supplied | Rust (reported by spec) | Present (uninspected) | Rust inference matching PyTorch for `ventricular_short_axis_3label` (reported) | Zero-shot ACDC audit and PyTorch match (reported) | Not primary focus (reported) | Closest prior work by the same author. Positioned as a model audit with TTA, topology cleanup, 4D quantification, and measurement-aware QC. Not inspected or reused in this repository. |
| `med-rs` / `medrs` (`0.3.0`) | https://github.com/liamchalcroft/med-rs | Rust (PyO3 bindings) | NIfTI I/O, crop-first reads, parallel gzip, spatial transforms, affine metadata | None (data loader for MONAI, PyTorch, JAX) | Transform parity focus is preprocessing, not full ONNX segmentation pipeline | I/O throughput focus | Complementary data-loading library. Does not host ONNX Runtime inference, `SliceInferer` tiling equivalence, or Rust vs Python runtime latency decomposition. |
| `nifti` / `nifti-rs` (`0.18.0`) | https://github.com/Enet4/nifti-rs | Rust | Pure-Rust NIfTI-1.1 parser and `ndarray`-gated writer | None | Unit tests in crate | None | Dependency used by `medinfer-io`. Does not implement NIfTI-2, MONAI scaling transforms, or inference. |
| `ritk` (`ritk-core 0.13.0` and siblings) | https://github.com/ryancinsight/ritk | Rust | Native medical image storage, spatial geometry, interpolation, filters, VTK I/O | Not indicated in queried metadata | Not audited in this phase | None observed | General Rust medical image toolkit (ITK-style). Query returned crates for geometry/filters rather than an ONNX MONAI bundle runtime or conformance harness. |
| `brainiac` (`0.2.0`) | https://github.com/eugenehp/brainiac | Rust | Brain MRI focus (metadata only) | Burn ML (not ONNX Runtime) | Not audited in this phase | None observed | Different model domain (brain MRI foundation model) and backend (Burn ML). |
| `semikap` | https://github.com/ArioMoniri/semikap | TypeScript (browser PWA) | DICOM, NIfTI, NRRD (reported in repo description) | ONNX WebGPU (browser) | Not audited in this phase | None observed | Browser WebGPU client, not a CPU-only native Rust runtime or Python-parity benchmark. |
| `MONAI Deploy App SDK` (`4.0.0`) | https://github.com/Project-MONAI/monai-deploy-app-sdk | Python | DICOM/NIfTI operators and inverse transforms | Python ML backends | Verification tooling for Python apps | Not a Rust/Python ORT decomposition | Reference production framework in Python. Does not address Rust runtimes or cross-language ORT binding overhead. |
| `MONAI Label` | https://github.com/Project-MONAI/MONAI-Label | Python | Medical imaging annotation server/client | PyTorch / MONAI | Active-learning workflow | Not a CPU-only Rust runtime benchmark | Interactive annotation framework rather than a contract-frozen CPU inference runtime. |

## Search count summary (2026-12-19)

| Source | Query | Total count | Relevant hits |
|---|---|---|---|
| crates.io API | `nifti onnx` | 20 | 0 direct NIfTI+ONNX inference crates (top hits were `ritk-*` keyword matches) |
| crates.io API | `medical segmentation onnx` | 22 | 0 direct segmentation ONNX runtimes (top hits were `memvid-core` and `ritk-*`) |
| crates.io API | `monai` | 8 | 1 closely related (`medrs`), plus `brainiac` (Burn ML) |
| crates.io API | `cardiac mri` | 0 | 0 |
| crates.io API | `dicom onnx` | 20 | 0 direct DICOM+ONNX inference crates |
| crates.io API | `nifti inference` | 31 | 0 direct NIfTI+ONNX runtimes (top hits were `lalrpop-*` and `ritk-*`) |
| crates.io API | `nifti` | 163 | `nifti` (`0.18.0`) as core format library |
| GitHub repo API | `nifti onnx rust` | 1 | `ArioMoniri/semikap` (TypeScript WebGPU PWA) |
| GitHub repo API | `monai rust` | 1 | `liamchalcroft/med-rs` (Rust NIfTI I/O) |
| GitHub repo API | `medical segmentation onnx rust` | 1 | `ArioMoniri/semikap` |
| GitHub repo API | `cardiac mri rust` | 0 | 0 |
| GitHub repo API | `monai deploy app sdk` | 1 | `Project-MONAI/monai-deploy-app-sdk` |
| arXiv API | `all:onnx AND all:nifti AND all:rust` | 0 | 0 |
| arXiv API | `all:rust AND all:monai` | 0 | 0 |
| arXiv API | `all:rust AND all:medical AND all:segmentation` | 0 | 0 |
| arXiv API | `all:onnx AND all:medical AND all:segmentation AND all:latency` | 0 | 0 |
| OpenAlex API | `Rust ONNX NIfTI medical segmentation` | 0 | 0 |
| OpenAlex API | `MONAI Deploy latency benchmark ONNX` | 0 | 0 |
| OpenAlex API | `cardiac MRI segmentation Rust inference` | 0 | 0 |

## Limitations of this search

- crates.io keyword search returns noisy substring matches (for example `lalrpop` and `x25519-dalek` under `nifti`), so top-ranked results were inspected manually rather than taking raw counts as relevant counts.
- GitHub search is restricted to repository names, descriptions, and READMEs matched by default GitHub ranking. Repositories with alternative wording (for example "neuroimaging" plus "ort") may be absent.
- Google Scholar, Scopus, and IEEE Xplore were not queried directly because no API credentials or browser automation were used in this phase.
- `med-rs`, `ritk`, `brainiac`, and `semikap` were inspected at registry/API metadata level only, not source-audited.
