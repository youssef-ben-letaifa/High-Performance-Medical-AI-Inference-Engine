# Parity and robustness report

Date: 2026-12-19.
Raw source: `artifacts/parity_results.json` (SHA-256 `62c616e77ddadc1c6ee1f1b466b831d4774495cc3e8cb93937f374747e4efb4f`).
Frozen tolerance tag: `tolerances-frozen-v1` (commit `40f320d`).
Real cardiac MRI cohort (ACDC): `NOT RUN` (no external dataset supplied in `data/`).

## Summary

All 6 synthetic volumes (3D smaller than ROI, exact ROI, larger than ROI with overlap, constant `42.0`, 4D cine `T=4`, and 4D cine `T=12`) passed Tier A parity against `PY-ORT` over the identical `onnxruntime 1.31.0` DLL (`L-ORT-001`, `L-PARITY-001`). Across `5,122,048` voxels total, `RS-ORT-B` matched `PY-ORT` bit-for-bit (`0.0` max abs diff on `S04`, `S05`, `S06`, `S07`, `S08`; `0` mismatched mask voxels; `0.0` mm affine drift).

## Stage-wise results: `RS-ORT-B` vs `PY-ORT` (Tier A)

| Volume | Total voxels | `S04` max diff | `S07` max diff | `S08` max diff | Mask mismatches | Dice (0/1/2/3) | Header / affine diff | Pass |
|---|---:|---:|---:|---:|---:|---|---|---|
| `sa_192x224x6.nii.gz` | 258,048 | `0.0` | `0.0` | `0.0` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | exact / `0.0` mm | PASS |
| `sa_256x256x4.nii.gz` | 262,144 | `0.0` | `0.0` | `0.0` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | exact / `0.0` mm | PASS |
| `sa_320x280x4.nii.gz` | 358,400 | `0.0` | `0.0` | `0.0` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | exact / `0.0` mm | PASS |
| `sa_constant_128x128x3.nii.gz` | 49,152 | `0.0` | `0.0` | `0.0` | 0 | 1.0 / null / null / null | exact / `0.0` mm | PASS |
| `sa_cine_256x256x4x4.nii.gz` (4D streaming) | 1,048,576 | `0.0` | `0.0` | `0.0` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | exact / `0.0` mm | PASS |
| `sa_cine_256x256x4x12.nii.gz` (4D streaming) | 3,145,728 | `0.0` | `0.0` | `0.0` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | exact / `0.0` mm | PASS |

All values above are cited to ledger `L-PARITY-001`.

## Cross-runtime check: `RS-ORT-B` vs `PY-TORCH` (Tier B / Tier C)

| Volume | `S07` max abs diff | `S07` mean abs diff | Mask mismatches | Dice (0/1/2/3) | Min logit margin (slice 0) |
|---|---:|---:|---:|---|---:|
| `sa_192x224x6.nii.gz` | `1.0738e-3` | `6.0487e-5` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | `1.4890e-2` |
| `sa_256x256x4.nii.gz` | `6.4278e-4` | `1.1662e-5` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | `6.1493e-3` |
| `sa_320x280x4.nii.gz` | `2.5368e-4` | `6.9608e-6` | 0 | 1.0 / 1.0 / 1.0 / 1.0 | `1.1921e-5` |
| `sa_constant_128x128x3.nii.gz` (degenerate) | `73.7017` | `3.8537` | 0 | 1.0 / null / null / null | `5.5591e-1` |

On the 3 non-degenerate 3D phantoms, `S07` max abs diff sits well inside the frozen Tier B limit (`0.0191783905`, `L-TIERB-001`), with 0 label mismatches (`L-PARITY-001`). On the degenerate constant volume, all 17 `InstanceNormalization(eps=1e-5, track_running_stats=False)` layers amplify sub-ULP PyTorch-vs-ORT rounding differences to `73.7017` on the padded `(256, 256)` tile (`L-TIERB-001`, `L-PARITY-001`); after unpadding to `(128, 128)`, predicted masks match `PY-TORCH` with 0 mismatches (background only).

## E8 CLI robustness results

Executed through `target\release\medinfer.exe infer` on all 13 hostile fixtures plus missing file and wrong DLL SHA-256 checks (`15` total cases, `L-E8-001`). Every case returned exit code nonzero with a specific error message and left zero partial output files or temp files.

## Oracle unit tests (independent of ONNX model)

- Geometry oracle (`crates/medinfer-io/tests/geometry_oracle.rs`, `L-ORACLE-001`): 12/12 NIfTI-1.1 fixtures passed exact header, affine, world-coordinate (`<= 1e-5` mm), and C/F-order `scaled_sha256` verification.
- Tiling equivalence E2 (`crates/medinfer-tiling/tests/e2_oracle.rs`, `L-ORACLE-001`): 17/17 MONAI `sliding_window_inference` cases passed with `0.0` max abs diff.
- Tiny-graph ORT golden (`crates/medinfer-runtime/tests/tiny_model.rs`, `L-ORT-001`): `0.0` max abs diff.

## Limitations and remaining gaps

- Real clinical NIfTI volumes (ACDC or equivalent) were not supplied, so real-cohort Tier B/C and Dice-vs-ground-truth tables are `NOT RUN`.
- `PY-TORCH` 4D cine parity was not executed separately because the bundle `inference.json` specifies 3D volumes; 4D streaming equivalence was verified between `RS-ORT-B` and `PY-ORT`.
- `RS-ORT-A` (default `download-binaries` ORT build) was not executed separately because `ort 2.0.0-rc.15` `load-dynamic` (`RS-ORT-B`) already pins the exact matching `onnxruntime 1.31.0` binary without redundant downloads.
