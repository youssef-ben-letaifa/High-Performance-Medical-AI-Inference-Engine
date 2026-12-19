# Verification report (V2)

Independent red-team verification of the MedInfer-RS v2 upgrade at commit `f9c72e0eb8aa6d7c4db519d970b59a3e21aaef1a` (`f9c72e0`).

Verdict: **PASS** with minor provenance observations documented below. No blocking defects or failing gates were found.

## Verified items

### 1. Git hygiene and preregistration ancestry

- `git rev-parse HEAD`: `f9c72e0eb8aa6d7c4db519d970b59a3e21aaef1a` (`2026-12-19 10:47:53 +0100`).
- `git status --short`: clean working tree (empty output) prior to writing this report.
- `git ls-files`: 86 tracked files. No `.nii`/`.nii.gz`, `.pt`/`.pth`/`.ckpt`/`.safetensors`/`.weights`/`.bin`, `.venv/`, `target/`, `results/`, `.pem`/`.key`/`.env` files are tracked.
- Secret scan over tracked text files (`sk-`, `AKIA`, `ghp_`, private key headers): 0 matches.
- Annotated tags strictly predate `f9c72e0`:
  - `prereg-v1` (annotated tag) points to `1ab922838148c355fd3d7e44c127957185c734ed` (`2026-12-19 10:01:04 +0100`); `git merge-base --is-ancestor prereg-v1 f9c72e0` exited `0`.
  - `tolerances-frozen-v1` (annotated tag) points to `40f320d316b618a92ca228551e09ea6df6e08425` (`2026-12-19 10:08:43 +0100`); `git merge-base --is-ancestor tolerances-frozen-v1 f9c72e0` exited `0`.

### 2. Rust build, tests, and safety invariants

- `cargo clippy --workspace --locked --all-targets -- -D warnings`: exit `0`, zero warnings.
- `cargo test --workspace --locked`: exit `0`; 33 tests passed, 0 failed, 0 ignored (unit and integration tests across all 8 workspace crates; 0 doc-tests run across 7 library crates).
  - `medinfer-benchmark`: 1 passed.
  - `medinfer-cli`: 0 tests.
  - `medinfer-core`: 4 passed.
  - `medinfer-io`: 7 passed (`geometry_oracle`: 1, `hostile_inputs`: 2, `roundtrip_and_atomic`: 4).
  - `medinfer-postprocessing`: 4 passed.
  - `medinfer-preprocessing`: 6 passed.
  - `medinfer-runtime`: 8 passed (unit: 3, `tiny_model`: 5).
  - `medinfer-tiling`: 3 passed (unit: 2, `e2_oracle`: 1).
- `#![forbid(unsafe_code)]` confirmed present in all 8 crate roots:
  - `crates/medinfer-benchmark/src/lib.rs`
  - `crates/medinfer-cli/src/main.rs`
  - `crates/medinfer-core/src/lib.rs`
  - `crates/medinfer-io/src/lib.rs`
  - `crates/medinfer-postprocessing/src/lib.rs`
  - `crates/medinfer-preprocessing/src/lib.rs`
  - `crates/medinfer-runtime/src/lib.rs`
  - `crates/medinfer-tiling/src/lib.rs`
- `\bunsafe\b` occurrences across `crates/**/*.rs`: `0`.
- `\.(unwrap|expect)\s*\(` occurrences across `crates/*/src/*.rs`: `0`.

### 3. Python static checks and claim gate

- `.\.venv\Scripts\ruff.exe check --config python_reference/pyproject.toml python_reference scripts`: exit `0` (`All checks passed!`).
- `.\.venv\Scripts\mypy.exe --config-file python_reference/pyproject.toml python_reference/medinfer_ref`: exit `0` (`Success: no issues found in 4 source files`).
- `.\.venv\Scripts\python.exe tools/check_claims.py README.md docs/PARITY_REPORT.md docs/BENCHMARK_REPORT.md docs/ABLATIONS_AND_GENERALITY.md paper/main.md`: exit `0` (`OK: 22 ledger ids loaded; 5 target file(s) checked.`).

### 4. Evidence ledger SHA-256 verification

All 6 v2 entries in `docs/EVIDENCE_LEDGER.jsonl` match the SHA-256 digest of their primary artifact on disk:

| Ledger ID | Primary artifact | Bytes | Disk SHA-256 matches ledger |
| --- | --- | --- | --- |
| `L-PAIR-001` | `artifacts/analysis_summary.json` | 49,292 | Exact match (`793560175a572f55dce0cbc48f84eba5af8c828194cd423ce95f11b42cfb40c8`) |
| `L-E7-002` | `results/raw/e7_scaling.jsonl` | 17,988 | Exact match (`ca59b33f21e71694975721fc7ad86526d7ad646195f6275ddc3ceaf3d8b28159`) |
| `L-E9-001` | `results/raw/e9_graph_opt.jsonl` | 21,073 | Exact match (`d7b60012cd261a633dd2a29f5a0479731bcc0bc4b9c60992378b9721fa715ab8`) |
| `L-S1-001` | `artifacts/s1_generality/s1_generality_report.json` | 812 | Exact match (`5bd88a01fa57947ea576c6225f599cbec55463ba4fdc73548d117c2ebd922c7d`) |
| `L-S2-001` | `artifacts/s2_quantization/s2_quantization_report.json` | 2,230 | Exact match (`07c368e2716c388730727cfb0b5e79f10c08676c57ee486c52b433b4ab080013`) |
| `L-S3-001` | `artifacts/report/index.html` | 356,362 | Exact match (`a7753a04f0f8f3cc27d56463e8839df704a6eedf32ddbe9be558e52380c90cf6`) |

### 5. Offline HTML dashboard audit (`artifacts/report/index.html`)

- File size: 356,362 bytes.
- External `http://` or `https://` references in `<script>`, `<link>`, `<img>`, `<iframe>`, `<source>`, `<object>`, `<embed>`, or CSS `url()`: `0`.
- Only `http(s)` substring anywhere in the document: XML SVG namespace `http://www.w3.org/2000/svg`.
- Inline `<svg>` plots: `5`.
- Embedded `data:image/png;base64,` URIs: `4`.
- Explicit non-diagnostic banner present: `Research use only. Not intended for clinical diagnosis, screening, or treatment. Real clinical cohort (ACDC): NOT RUN. All displayed images are synthetic analytical phantoms.`

### 6. Independent recomputation from raw logs and JSON reports

- `sa_320x280x4.nii.gz` `T_ort` paired ABBA-block ratio (`results/raw/e4_e5_e6_pipeline.jsonl`, 6 blocks keyed by `(session, exec)`):
  - Block `(0, 0)`: RS `[242700, 240686]` us (mean `241693.0`) / PY `[228365, 237022]` us (mean `232693.5`) = `1.038675`
  - Block `(0, 1)`: RS `[245501, 246728]` us (mean `246114.5`) / PY `[243504, 242695]` us (mean `243099.5`) = `1.012402`
  - Block `(0, 2)`: RS `[243720, 251385]` us (mean `247552.5`) / PY `[244042, 245976]` us (mean `245009.0`) = `1.010381`
  - Block `(1, 0)`: RS `[129014, 129440]` us (mean `129227.0`) / PY `[126076, 131276]` us (mean `128676.0`) = `1.004282`
  - Block `(1, 1)`: RS `[132813, 130698]` us (mean `131755.5`) / PY `[125509, 127921]` us (mean `126715.0`) = `1.039778`
  - Block `(1, 2)`: RS `[134202, 140543]` us (mean `137372.5`) / PY `[129156, 129415]` us (mean `129285.5`) = `1.062551`
  - Mean ratio `1.028012`, bootstrap 95% CI (10,000 resamples, `numpy.random.default_rng(20261219)`): `[1.012568, 1.045249]`. Matches `artifacts/analysis_summary.json` (max block ratio diff `2.22e-16`).
- All 5 volumes and E3 paired ratios in `artifacts/analysis_summary.json` match raw logs (`E3`: `0.528058` `[0.519954, 0.533996]`, max block diff `0.00e+00`; `H2 T_ort`: `1.008` to `1.031`, 3/5 upper CIs `<= 1.05`, others `1.0513` and `1.0619`; `H3 non-ORT` using 6-stage sum per `analysis/analyze_results.py`: `0.621` to `0.742`, all 5 upper CIs `<= 0.7593`, max block diff `0.00e+00`; `H4 cold wall`: `0.268` to `0.637`, all 5 upper CIs `<= 0.6576`, max block diff `<= 1.11e-16`; `H5 peak RSS`: `0.579` to `0.602`, all 5 upper CIs `<= 0.6026`, max block diff `0.00e+00`).
- `E7` extended scaling (`results/raw/e7_scaling.jsonl`, 40 rows, 0 failures, 0 excluded):
  - `RS-ORT-B` peak at `w=16, t=4, spin=0`: `55.1486` slices/s (`58.62` MiB peak WS, wall `1,160,501` us). At `spin=1`: `31.7292` slices/s (`58.61` MiB), a `-42.47%` change (reported as `-42.5%`).
  - `PY-ORT` peak at `w=16, t=4, spin=0`: `27.5861` slices/s (`99.39` MiB peak WS, wall `2,320,013` us). At `spin=1`: `14.7173` slices/s (`98.97` MiB), a `-46.65%` change (reported as `-46.6%`; exact unrounded `-46.6494%`).
- `E9` graph optimization (`results/raw/e9_graph_opt.jsonl`, 48 rows, 0 excluded, `n=6` per cell):
  - `RS-ORT-B` ORT medians: `disable=67.902` ms, `basic=65.221` ms, `extended=65.598` ms, `all=63.522` ms (`-6.45%`, reported as `-6.5%`).
  - `PY-ORT` ORT medians: `disable=67.366` ms, `basic=66.333` ms, `extended=67.114` ms, `all=66.953` ms (`-0.61%`).
- `S1` generality report (`artifacts/s1_generality/s1_generality_report.json`): `pass=true`, `1,977,103` bytes, `0/258,048` mismatched voxels, `affine_max_abs_diff=0.0`.
- `S2` dynamic QUInt8 quantization report (`artifacts/s2_quantization/s2_quantization_report.json`): size `6,552,480 -> 2,545,395` bytes (`38.8%`), ORT speedup `0.750x` to `0.781x` vs FP32, flipped voxels `451` / `1,381` / `765`, max logit diff `5.76` to `13.88`, per-class Dice `0.965` to `0.999`.

## Defects or discrepancies

No functional, safety, or numerical defects were found. Three minor observations are noted:

1. **Tracked synthetic ONNX test fixture**: `tests/tiny_model/tiny_conv.onnx` (501 bytes, SHA-256 `72efb0575b738a7ab268bbcd1d79e7ac2c21fad14904620a036c6c15b4c712ae`) is tracked in Git. It is a synthetic unit-test fixture consumed by `crates/medinfer-runtime/tests/tiny_model.rs`, not medical weights.
2. **Recorded `git_commit` field predates `f9c72e0`**: All 6 v2 entries in `docs/EVIDENCE_LEDGER.jsonl`, `artifacts/analysis_summary.json` (`env_metadata.git_commit`), `results/raw/e7_scaling.jsonl`, and `results/raw/e9_graph_opt.jsonl` record `05ac891` (the parent commit when the artifacts were generated prior to committing `f9c72e0`). All SHA-256 digests match the files on disk.
3. **Unaccounted gap inside `PY-ORT` `timings.total_us`**: On `sa_320x280x4.nii.gz` in `results/raw/e4_e5_e6_pipeline.jsonl`, `total_us` minus the sum of the 7 reported stage timers is median `134.47` ms (range `100.71` to `167.05` ms) for `PY-ORT` versus `1.15` ms (`0.86` to `1.40` ms) for `RS-ORT-B`. `analysis/analyze_results.py` avoids distorting `H3` by summing the 6 explicit non-ORT stage timers directly.

## Remaining honest gaps

- **Real clinical cohort (ACDC)**: `NOT RUN` (no external dataset provided under `data/`). All reported parity, latency, quantization, and dashboard slice-overlay results use synthetic analytical phantoms or seeded random weights (`S1`).
- **H2 non-inferiority margin**: Under paired ABBA-block bootstrap, 2 of 5 volumes slightly exceed the `1.05` upper-CI threshold (`1.0513` on `sa_cine_256x256x4x12.nii.gz` and `1.0619` on `sa_256x256x4.nii.gz`) under Windows Balanced power-plan throttling.
- **Unaccounted `PY-ORT` `total_us` interval**: The `100.71` to `167.05` ms difference between `PY-ORT`'s `total_us` and its 7 stage timers is not broken out as its own named stage timer in the raw JSONL schema (consistent with uninstrumented Python ORT session initialization inside the pipeline timer).
- **Host power-plan drift**: Runs occurred under the Windows Balanced power scheme with Microsoft Defender real-time protection enabled (`defender_rtp: "True"`), which explains session-to-session raw latency shifts (for example, `sa_320x280x4.nii.gz` `T_ort` dropping from ~240 ms in session 0 to ~130 ms in session 1) and motivates relying on paired ABBA ratios rather than unpaired medians.
- **Single-platform verification**: All checks ran on the local Windows x86_64 host with CPU-only ONNX Runtime; Linux/macOS and GPU execution providers were not tested.
