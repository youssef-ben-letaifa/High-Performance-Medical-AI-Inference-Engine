# Independent verification report

Date: 2026-12-19.
Target commit: `5695c24f2295b7698c12c3457b1a8955f91bf7fd` (`HEAD` on `main`).
Scope: Phase 9 read-only independent audit (`V`) with verification checks executed directly against the repository, raw artifacts, and binaries. No source files, fixtures, logs, docs, or git history were modified. Only this report was written.

## Overall verdict

**Conditional pass (with 1 failing lint gate and release blockers for external publication).** Core Rust builds, unit/oracle/runtime tests, type checks, Python tests, parity claims, benchmark summaries, safety invariants, and repository hygiene checks pass. One automated gate fails (`ruff` reports 5 `E501` line-too-long errors in `scripts/run_parity_campaign.py`), which also causes `scripts/repro.ps1 -Quick` to stop at step `[2/6]` on this commit. Real clinical cohort evaluation (`ACDC`), external security/coverage/mutation tooling, and fresh-clone reproduction remain incomplete.

## Verified items

### 1. Repository hygiene and tag chronology

- `git status --short --branch` reported a clean working tree (`## main`, zero modified or untracked files before writing this report).
- `git ls-files` returned `79` tracked files.
- Tracked files under `models/`, `data/`, `.venv/`, `target/`, and `results/`: `0` files.
- No medical weights (`model.pt`, `model.ts`, `ventricular_short_axis_3label.onnx`), no `.nii` or `.nii.gz` files, and no patient data are tracked.
- Only one `.onnx` file is tracked: `tests/tiny_model/tiny_conv.onnx` (`501` bytes, SHA-256 `72efb0575b738a7ab268bbcd1d79e7ac2c21fad14904620a036c6c15b4c712ae`), which is a synthetic 1-conv+ReLU fixture with no medical weights.
- Secret regex scan across tracked text files (`AKIA...`, `ghp_...`, `sk-...`, PEM private keys, `hf_...`): `0` hits.
- Tag ancestry and timestamps confirm both freeze tags predate implementation commit `5695c24` (`2026-12-19T10:27:13+01:00`):
  - `prereg-v1` (tag object `73be159`, `2026-12-19T10:01:04+01:00`, target commit `1ab922838148c355fd3d7e44c127957185c734ed`), `git merge-base --is-ancestor prereg-v1 5695c24` exited `0`.
  - `tolerances-frozen-v1` (tag object `28e0765`, `2026-12-19T10:08:43+01:00`, target commit `40f320d316b618a92ca228551e09ea6df6e08425`), `git merge-base --is-ancestor tolerances-frozen-v1 5695c24` exited `0`.

### 2. Rust safety audit

- All 8 crate roots contain `#![forbid(unsafe_code)]`:
  - `crates/medinfer-benchmark/src/lib.rs`
  - `crates/medinfer-cli/src/main.rs`
  - `crates/medinfer-core/src/lib.rs`
  - `crates/medinfer-io/src/lib.rs`
  - `crates/medinfer-postprocessing/src/lib.rs`
  - `crates/medinfer-preprocessing/src/lib.rs`
  - `crates/medinfer-runtime/src/lib.rs`
  - `crates/medinfer-tiling/src/lib.rs`
- Word-bounded `unsafe` search across all `.rs` files in `crates/`: `0` matches.
- `.unwrap(` and `.expect(` search across all `.rs` files under `crates/*/src/`: `0` matches.
- `panic!`, `todo!`, `unimplemented!`, and `unreachable!` search under `crates/*/src/`: `11` `panic!` matches total, all located strictly inside `#[cfg(test)] mod tests` (`medinfer-postprocessing/src/lib.rs` after line 90, `medinfer-preprocessing/src/lib.rs` after line 93, `medinfer-tiling/src/lib.rs` after line 228). Zero matches in non-test library or binary paths.

### 3. Passing automated gates

| Command | Exit code | Result |
|---|---:|---|
| `cargo test --workspace --locked` | `0` | 33 tests passed, 0 failed, 0 ignored (unit, geometry oracle, hostile inputs, roundtrip/atomic, tiny model + optional smoke test, E2 tiling oracle; 0 doc-tests) |
| `cargo clippy --workspace --locked --all-targets` | `0` | Passed with 6 manifest warnings (unused dependencies/fields; listed under minor findings) |
| `.\.venv\Scripts\mypy.exe --config-file python_reference/pyproject.toml python_reference/medinfer_ref` | `0` | `Success: no issues found in 4 source files` |
| `.\.venv\Scripts\pytest.exe -c python_reference/pyproject.toml python_reference/tests` | `0` | `19 passed in 8.39s` |
| `.\.venv\Scripts\python.exe tools/check_claims.py README.md docs/PARITY_REPORT.md docs/BENCHMARK_REPORT.md paper/main.md` | `0` | `OK: 15 ledger ids loaded; 4 target file(s) checked.` |

### 4. Artifact hashes, raw JSONL cross-check, and CLI parity check

- SHA-256 verification of `artifacts/parity_results.json`: `62c616e77ddadc1c6ee1f1b466b831d4774495cc3e8cb93937f374747e4efb4f`. Matches both `docs/PARITY_REPORT.md` line 4 and `docs/EVIDENCE_LEDGER.jsonl` (`L-PARITY-001`, `L-E8-001`).
- SHA-256 verification of `models/ventricular_short_axis_3label.onnx` (`6,552,480` bytes): `8a66a4a8a05a4d8596eeb5958ea1e7728379709348539dc98e6b3f4f7880ec70`. Matches `L-ONNX-001` and `docs/BENCHMARK_PROTOCOL.md`.
- Raw JSONL row counts and consistency against `artifacts/analysis_summary.json`:
  - `results/raw/e3_binding.jsonl`: `24` rows (`12` `RS-ORT-B`, `12` `PY-ORT`). Recomputed medians of `mean_us_per_call` match `analysis_summary.json` exactly (`8.85315` vs `16.72889` us/call; ratio `0.5279`, 95% CI `[0.5105, 0.5449]`).
  - `results/raw/e4_e5_e6_pipeline.jsonl`: `126` rows (`12` each for `RS-ORT-B` and `PY-ORT` across all 5 volumes = `120`, plus `2` each for `PY-TORCH` across 3D volumes = `6`; `0` excluded rows; `63` rows in session 0 and `63` in session 1). All 13 recomputed `(volume, arm)` medians for cold wall time and peak RSS match `analysis_summary.json` within `< 1e-6`.
  - `results/raw/e7_scaling.jsonl`: `28` rows (`14` `RS-ORT-B`, `14` `PY-ORT`; `0` failures). Best cells match `analysis_summary.json` and `docs/BENCHMARK_REPORT.md`: `RS-ORT-B` `(w=8, t=2, spin=1)` at `44.4818 slices/s` (`719,396` us), `PY-ORT` `(w=8, t=2, spin=0)` at `22.4722 slices/s` (`1,423,981` us).
- Reported hypothesis verdicts in `docs/BENCHMARK_REPORT.md` and `README.md` match `artifacts/analysis_summary.json`:
  - H2 (`T_ort` non-inferiority): point ratios `1.0060` to `1.0276`, 95% CIs spanning `[0.5513, 1.9129]` (properly marked inconclusive).
  - H3 (`T_non_ort` speedup): point ratios `0.6266` to `0.7431`; CI upper bound `< 1.00` only on `sa_192x224x6` (`[0.4147, 0.9307]`), and `1.0390` to `1.1048` on the other 4 volumes (properly marked partially supported).
  - H4 (cold start): `PY-TORCH` 3D medians `5282.3` to `5547.6` ms; `RS-ORT-B` `193.9` to `354.3` ms vs `PY-ORT` `724.4` to `893.7` ms on 3D (`2.5x` to `3.7x`); all 5 upper CI bounds `< 0.95` (`0.4100` to `0.9483`).
  - H5 (peak RSS and 4D bound): ratios `0.5788` to `0.6017` (upper CI `<= 0.6026`); `RS-ORT-B` streaming 4D flat at `56.928 MiB` (`T=4`) vs `56.900 MiB` (`T=12`).
  - H6 (concurrency optimum): best throughput per `(w, t)` rises monotonically up to `(w=8, t=2)` (`16` total threads, matching logical processors), never exceeding 16 total threads (properly marked falsified in tested grid).
  - E7 `PY-ORT` trampoline RSS caveat: verified in raw `results/raw/e7_scaling.jsonl` that `PY-ORT` `max_worker_peak_ws_bytes` sits at `4,710,400` to `4,751,360` bytes (`4.49` to `4.53 MiB`), matching the disclosure in `docs/BENCHMARK_PROTOCOL.md` that E7 retains pre-fix venv trampoline stub RSS values and is excluded from memory claims.
- `artifacts/parity_results.json` totals match `docs/PARITY_REPORT.md`: `5,122,048` total voxels across 6 synthetic volumes, `0.0` max abs diff on `S04`/`S05`/`S06`/`S07`/`S08`, `0` mask mismatches, `0.0` mm affine drift, and `15/15` E8 CLI robustness cases passing with `partial_output: false`. Non-degenerate 3D vs `PY-TORCH` max `S07` diffs (`1.0738e-3`, `6.4278e-4`, `2.5368e-4`) and degenerate constant volume (`73.7017`, `0` mask mismatches) match `docs/PARITY_REPORT.md`.
- Direct CLI parity check using `.\target\release\medinfer.exe validate-parity`:
  - `py_ort_mask.nii.gz` vs `rs_ort_mask.nii.gz` on `artifacts/parity/sa_320x280x4/`: exit code `0`, `shape_match: true`, `affine_max_abs_diff: 0.0`, `mismatched_voxels: 0`, `per_class_dice: [1.0, 1.0, 1.0, 1.0]`, `pass: true`.
  - `py_torch_mask.nii.gz` vs `rs_ort_mask.nii.gz` on `artifacts/parity/sa_320x280x4/`: exit code `0`, `shape_match: true`, `affine_max_abs_diff: 0.0`, `mismatched_voxels: 0`, `per_class_dice: [1.0, 1.0, 1.0, 1.0]`, `pass: true`.

### 5. License, provenance, and honesty audit

- `LICENSE` (MIT, Copyright 2026 MedInfer-RS Contributors), `MODEL_CARD.md`, `DATA_CARD.md`, `THIRD_PARTY_NOTICES.md`, `docs/PRIOR_WORK_DELTA.md`, and `docs/ARTIFACT_CHECKLIST.md` were reviewed directly.
- Regex check across docs for fabricated badge or clinical-approval wording (`badge awarded`, `FDA`, `CE mark`, `HIPAA`, `clinically validated`, `clinical use approved`): `0` hits.
- `docs/ARTIFACT_CHECKLIST.md` explicitly states no badge has been awarded and marks `Artifacts Available` and `Results Reproduced` as not yet met.
- `docs/PRIOR_WORK_DELTA.md` explicitly states CardioQuant-RS was **not inspected** and labels the CardioQuant-RS column as reported by specification only.
- Real clinical cohort (`ACDC`) is consistently labeled `NOT RUN` across `README.md`, `DATA_CARD.md`, `docs/PARITY_REPORT.md`, `docs/BENCHMARK_REPORT.md`, and `paper/main.md`. (`MODEL_CARD.md` warns not to claim overlap/non-overlap with ACDC, and `docs/PRIOR_WORK_DELTA.md` mentions ACDC only when summarizing CardioQuant-RS's specification.)

## Failed items / defects found

1. **`ruff` lint gate fails (exit code `1`).** Running `.\.venv\Scripts\ruff.exe check --config python_reference/pyproject.toml python_reference scripts` reported 5 `E501` (line > 100 chars) errors in `scripts/run_parity_campaign.py` at lines `55`, `160`, `207`, `211`, and `255`.
2. **`scripts/repro.ps1 -Quick` claim is stale on `HEAD`.** `docs/ARTIFACT_CHECKLIST.md` marks the one-command entry point `scripts/repro.ps1 -Quick` as verified, but step `[2/6]` in `scripts/repro.ps1` invokes `ruff check` on `python_reference scripts` with `if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }`, so it will abort at step `[2/6]` until the 5 `E501` errors above are fixed.
3. **Corrupted/truncated license SHA-256 in `MODEL_CARD.md`.** `MODEL_CARD.md` line 8 lists `models/ventricular_short_axis_3label/LICENSE` SHA-256 as `01ea14cc901750b4c6e766293d64c88c4b3448e5ba31634dda` (50 hex chars). The actual SHA-256 (matching both `Get-FileHash` and `models/ventricular_short_axis_3label/SHA256SUMS.txt`) is `01ea14cc901750b4c6e766293d64c86698917653a3688c4b3448e5ba31634dda` (64 hex chars; 14 middle hex chars `6698917653a368` are missing).

## Minor findings / technical debt

1. **Placeholder `sha256` and `git_commit` strings in `docs/EVIDENCE_LEDGER.jsonl`.** Seven entries use non-hex placeholder strings in `sha256`: `L-ENV-001` (`pending-phase1-commit`), `L-E0-001` (`see-artifacts-e0-noise-floor`), `L-TIERB-001` (`see-artifacts-onnx-validation`), and `L-E3-001`/`L-E4-001`/`L-E5-001`/`L-E6-001`/`L-E7-001` (`see-artifacts-analysis-summary`). `L-ENV-001` and `L-BUNDLE-001` also retain `uncommitted-phase0` / `uncommitted-phase1` in `git_commit`. Observed artifact hashes for reference:
   - `artifacts/e0_noise_floor.json`: `2ff97a948207f3ed5ae274fe9d6929a36655b7cec7e74bc0aa7ddb5f918f2148`
   - `artifacts/onnx_validation_report.json`: `14c3a758d4ed94d0d01df3d4006804feceb82c993e7afca18d6d890493fa88ca`
   - `artifacts/analysis_summary.json`: `229122d6ac226b2067354fbc26d529ef71d45fcf0e5c05e22fbba87c171a6065`
2. **Wording ambiguity in `docs/BENCHMARK_REPORT.md` H4 row.** Line 16 reads `Upper CI bound < 0.95 on all 5 volumes (0.270 to 0.640, L-E5-001)`. The range `0.270` to `0.640` is the **point ratio** range (`0.2699` to `0.6397`); the **upper CI bounds** range from `0.410` to `0.948`.
3. **Six Cargo manifest warnings in `cargo clippy` / `cargo test`.**
   - `Cargo.toml`: unused workspace dependencies `criterion` and `half`, unused `workspace.package.publish`.
   - `crates/medinfer-cli/Cargo.toml`: unused direct dependencies `rayon` and `tracing-subscriber`.
   - `crates/medinfer-io/Cargo.toml`: unused direct dependency `nifti`.
4. **Missing `git_commit` field on rows of `results/raw/e4_e5_e6_pipeline.jsonl`.** Unlike `e3_binding.jsonl` (`env_git_commit`) and `e7_scaling.jsonl` (`git_commit`), rows in `e4_e5_e6_pipeline.jsonl` omit the commit SHA per row (it appears only in `results/raw/env_metadata.json`).
5. **Uninstalled external Rust quality tools.** Checked directly via `cargo <tool> --version` (all exited `101`, not installed): `cargo-audit`, `cargo-deny`, `cargo-mutants`, and `cargo-llvm-cov`. Dependency vulnerability scanning, license policy linting, mutation testing, and code coverage reports were not executed.
6. **Fresh-clone end-to-end reproduction not executed.** `scripts/repro.ps1` was inspected statically but not run end-to-end from a clean clone into a fresh `.venv` and `target/`.
7. **Benchmark methodology limits already disclosed.** `Balanced` power plan widened H2/H3 session CIs; sessions 0 and 1 were separated by 6 seconds on the same day rather than separate days; `RS-ORT-A` and `E9` were not run; `PY-TORCH` 4D cine parity was not run.
8. **Shared model family between verifier and implementers.** This Phase 9 verification pass ran in the same model family as implementation, reducing independence compared to an external human or cross-vendor audit.

## Honest release blockers

1. **Fix the 5 `ruff` `E501` errors** in `scripts/run_parity_campaign.py` so `ruff` and `scripts/repro.ps1 -Quick` exit `0` on `HEAD`.
2. **Real clinical cohort evaluation (`ACDC`) is `NOT RUN`.** Any claim beyond synthetic phantoms and software conformance requires running the frozen pipeline on licensed clinical MRI data placed in git-ignored `data/` and reporting real-cohort Tier B/C and segmentation metrics.
3. **Fresh-clone reproduction and remote archival are incomplete.** Before external release or artifact-evaluation submission, run `scripts/repro.ps1 -Quick` end-to-end from a fresh clone, fix the `MODEL_CARD.md` `LICENSE` SHA-256 and `EVIDENCE_LEDGER.jsonl` placeholders, and obtain explicit approval before pushing to a remote or minting a DOI archive.
4. **Install and run external Rust supply-chain/quality tools** (`cargo-audit`, `cargo-deny`, `cargo-llvm-cov`, and optionally `cargo-mutants`) if aiming for `Artifacts Evaluated - Reusable` under ACM v1.1.
5. **Fix H2/H3 power-plan variance** (re-run E4 on a locked high-performance power plan with multi-day session separation) if stronger statistical conclusions on `T_ort` and `T_non_ort` are required for publication.
