# Data card: synthetic fixtures and optional clinical cohorts

**Intended use:** Research and software-conformance testing only. No patient data is committed to this repository.

## Committed / reproducible synthetic fixtures

All test and benchmark fixtures in this repository are synthetic and generated deterministically by `tests/oracle/generate_fixtures.py` (RNG seed `20261219`, `L-ORACLE-001`):

- `tests/fixtures/geometry/`: 12 synthetic NIfTI-1.1 volumes exercising anisotropic spacing, axis flips, oblique orthonormal rotations, qform/sform precedence, odd dimensions, 7 datatypes, `scl_slope`/`scl_inter`, and `.nii`/`.nii.gz`.
- `tests/fixtures/synthetic/`: 6 cardiac-like phantom volumes (`sa_192x224x6`, `sa_256x256x4`, `sa_320x280x4`, `sa_constant_128x128x3`, `sa_cine_256x256x4x4`, `sa_cine_256x256x4x12`) built analytically from ellipsoids/rings. Zero real patient anatomy.
- `tests/fixtures/tiling/`: 8 synthetic 2D arrays and 17 MONAI `sliding_window_inference` reference outputs under `linear_spatial_poly_4ch_v1`.
- `tests/fixtures/hostile/`: 13 intentionally malformed NIfTI files for E8 robustness testing.
- `tests/tiny_model/tiny_conv.onnx`: 501-byte synthetic 1-conv+ReLU graph (no medical weights) used for CI and E3 binding overhead.

## External clinical datasets

No external dataset (such as ACDC or Sunnybrook) was downloaded, stored, or evaluated in this run. All real-cohort tables are marked `NOT RUN`. If you supply local clinical data later, place it in git-ignored `data/`, follow its access license, record SHA-256 checksums, and scrub patient identifiers before sharing logs.
