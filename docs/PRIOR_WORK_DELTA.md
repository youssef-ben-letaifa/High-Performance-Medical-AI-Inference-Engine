# Prior work delta: CardioQuant-RS vs MedInfer-RS

Date: 2026-12-19.
Inspection status: **CardioQuant-RS codebase not inspected.** No path to CardioQuant-RS was supplied prior to execution. Per project rules, sibling directories outside this workspace were not opened. Everything in the CardioQuant-RS column below is *reported by project specification* and marked accordingly.

## Capability delta table

| Capability | CardioQuant-RS (reported by specification, not inspected) | MedInfer-RS (this project) | Delta |
|---|---|---|---|
| Rust inference engine | Rust engine matching PyTorch for `ventricular_short_axis_3label` | Modular 8-crate Rust workspace (`core`, `io`, `preprocessing`, `tiling`, `runtime`, `postprocessing`, `benchmark`, `cli`) with typed errors and `#![forbid(unsafe_code)]` outside ORT FFI | Reusable runtime architecture with strict crate boundaries and explicit contract freeze |
| NIfTI I/O and geometry | Present (exact header policy uninspected) | Explicit NIfTI-1 policy rejecting NIfTI-2 and exotic headers, explicit `scl_slope`/`scl_inter` and qform/sform preservation, tested against an independent `nibabel` oracle | Independent geometry property tests covering oblique affines, flips, anisotropic spacing, and odd dimensions |
| Sliding-window tiling | Present (exact algorithm uninspected) | Dedicated `medinfer-tiling` crate reproducing pinned MONAI `SliceInferer` / `SlidingWindowInferer` source line-by-line | Equivalence test suite (E2) over sizes below, at, above, and non-multiples of 256, plus overlaps and odd shapes |
| Parity testing | Zero-shot ACDC audit and PyTorch match | 10-stage differential conformance against frozen reference artifacts, noise-floor study (E0), calibrated Tier A/B/C tolerances, logit-margin analysis | Pre-registered stage-wise conformance harness with evidence ledger |
| Benchmarking | Not the primary focus | Kalibera & Jones multi-level protocol, dimensioning run, ABBA interleaving, hierarchical bootstrap ratio-of-means CIs, `RS-ORT-A` vs `RS-ORT-B` (identical Python wheel DLL SHA-256), E3 through E7 decomposition | Controlled latency decomposition separating binding, I/O, preprocessing, tiling, ORT, postprocessing, start-up, memory, and concurrency |
| Downstream clinical / quantification features | Test-time augmentation, topology cleanup, 4D quantification, measurement-aware QC | Out of scope (non-goal) | Narrower focus; MedInfer-RS stops at geometry-preserving segmentation masks |
| Robustness and supply chain | Uninspected | Hostile-input suite (E8) with atomic temp-verify-rename outputs, DLL SHA-256 startup guard, claim-checking script | Hardened runtime boundary and auditable artifact checklist |

## One-sentence delta

CardioQuant-RS is a model audit with 4D cardiac quantification and measurement-aware QC, whereas MedInfer-RS is a reusable, contract-frozen runtime layer that isolates stage-wise MONAI conformance, tiling equivalence, independent geometry oracle tests, and a controlled latency-decomposition study against Python using the identical ONNX Runtime binary.

## Related-work citation note

In `paper/` related work, cite CardioQuant-RS as the closest prior work by the same author, explicitly noting that this repository does not reuse or inspect CardioQuant-RS source files unless the author later supplies a path and approves comparison.
