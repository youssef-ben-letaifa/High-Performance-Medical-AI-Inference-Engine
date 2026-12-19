# MedInfer-RS execution plan

Status: Phase 0 complete. Waiting for user approval (`go`) before starting Phase 1.
Date: 2026-12-19.

## Goal and scope

Build MedInfer-RS as a modular CPU-only Rust runtime, conformance suite, and pre-registered benchmark harness for the MONAI `ventricular_short_axis_3label` 2D cardiac MRI segmentation bundle, comparing Rust and Python/MONAI across identical ONNX graphs and ONNX Runtime binaries.

Non-goals remain unchanged: no training, no clinical claims, no GPU evaluation, no PACS/DICOM server, no commits/pushes without approval, and no fabricated results or citations.

## Phase dependency graph

```text
P0 Audit & plan (done; C only)
  -> [User replies "go"]
  -> P1 Research, contracts, preregistration (W-Research + C)
       -> P2 Reference, ONNX export, E0 noise floor (W-Ref)
       -> P3 Oracle & synthetic fixtures (W-Oracle, parallel with P2, never reads Rust)
            -> P4 Rust core crates (W-IO + W-Pipe in parallel after P1 contracts + P3 fixtures)
            -> P5 Runtime & CLI (W-RT, needs P1 contracts + P2 tiny/exported graph)
                 -> P6 Parity campaign (C + W-Pipe + W-RT; synthetic mandatory, real data if provided)
                      -> P7 Benchmark campaign E3-E7 (W-Bench, under frozen P1 preregistration)
                           -> P8 Hardening, docs, repro.ps1 (C + W-Bench)
                                -> P9 Independent verification (V, read-only except VERIFICATION_REPORT.md)
```

Stretch items S1 (second model via `ModelSpec`), S2 (int8 quantization ablation), and S3 (static HTML report) stay out of scope until P9 passes and you approve them.

## Swarm topology and file ownership

No two workers edit the same file. Coordinator `C` owns `SPEC.md`, `docs/CONTRACTS.md`, `docs/EVIDENCE_LEDGER.jsonl`, root `Cargo.toml`, merges, and phase reports.

| Worker | Dispatch mode | Owned write paths | Must not touch |
|---|---|---|---|
| `C` (Coordinator) | Main session | `SPEC.md`, `docs/CONTRACTS.md`, `docs/EVIDENCE_LEDGER.jsonl`, `Cargo.toml`, `Cargo.lock`, `.gitignore`, phase reports | Worker crates during parallel runs |
| `W-Research` | `invoke_subagent` (`TypeName: "self"`) | `docs/research/**`, `docs/UPSTREAM_VERSION_MATRIX.md`, `docs/RELATED_WORK_MATRIX.md`, `docs/RESEARCH_AND_SOURCE_REVIEW.md`, `paper/related_work*` | `crates/**`, `python_reference/**`, `tests/**` |
| `W-Ref` | `invoke_subagent` (`TypeName: "self"`) | `python_reference/**`, `scripts/export*`, `scripts/validate_onnx*` | `crates/**`, `tests/oracle/**` |
| `W-Oracle` | `invoke_subagent` (`TypeName: "self"`) | `tests/oracle/**`, `tests/fixtures/**` | `crates/**` (must not read Rust source) |
| `W-IO` | `invoke_subagent` (`TypeName: "self"`) | `crates/medinfer-core/**`, `crates/medinfer-io/**` | `crates/medinfer-runtime/**`, `tests/oracle/**` |
| `W-Pipe` | `invoke_subagent` (`TypeName: "self"`) | `crates/medinfer-preprocessing/**`, `crates/medinfer-tiling/**`, `crates/medinfer-postprocessing/**` | `crates/medinfer-io/**`, `tests/oracle/**` |
| `W-RT` | `invoke_subagent` (`TypeName: "self"`) | `crates/medinfer-runtime/**`, `crates/medinfer-cli/**` | `crates/medinfer-tiling/**`, `tests/oracle/**` |
| `W-Bench` | `invoke_subagent` (`TypeName: "self"`) | `crates/medinfer-benchmark/**`, `benchmarks/**`, `analysis/**` | `crates/medinfer-io/**`, `crates/medinfer-tiling/**`, `docs/CONTRACTS.md` |
| `V` (Verifier) | `invoke_subagent` (`TypeName: "self"`, read-only except report) | `docs/VERIFICATION_REPORT.md` | All source, docs, fixtures, and raw results |

## Phase checklists and exit gates

### Phase 1: Research, contracts, and preregistration

- [ ] Confirm saving `SPEC.md` verbatim to workspace root and initialize `git init` with `.gitignore` (excluding `artifacts/`, `data/`, `models/`, `results/`, `.venv/`, `target/`).
- [ ] Resolve CardioQuant-RS path decision with user; if given, inspect read-only and draft `docs/PRIOR_WORK_DELTA.md`.
- [ ] Run `W-Research`: verify Appendix A sources (1-13), inspect `ort` `2.0.0-rc.15` vs `2.0.0-rc.13` and 1.x, verify Python `onnxruntime` wheel availability for Python 3.11 on Windows, verify Kerfoot et al. DOI `10.1007/978-3-030-12029-0_40`, read Kalibera & Jones ISMM 2013 and arXiv 2007.10899, and run systematic prior-art search.
- [ ] Write `docs/RESEARCH_AND_SOURCE_REVIEW.md`, `docs/UPSTREAM_VERSION_MATRIX.md`, `docs/RELATED_WORK_MATRIX.md`.
- [ ] Freeze `docs/CONTRACTS.md` (traits, layouts, JSON schemas, error taxonomy, Traps A-D resolved from pinned upstream source, ORT knobs, DLL SHA-256 verification policy, initial tolerance placeholders awaiting E0).
- [ ] Write `docs/PREREGISTRATION.md` (hypotheses H1-H6, E0-E8 matrix, dimensioning plan, ABBA interleaving, hierarchical bootstrap, exclusion rules) and tag before any benchmark data exists.

Verification gate: every contract line cites a source or measured fact; preregistration tag exists in git with zero benchmark data.

### Phase 2: Reference pipeline, ONNX export, and E0 noise floor

- [ ] Create project-local `.venv` via `python -m venv .venv` (no Conda) and pin Python dependencies.
- [ ] Acquire `ventricular_short_axis_3label` bundle into git-ignored `models/`, record exact version, license files, and SHA-256 hashes.
- [ ] Re-verify bundle `inference.json` and Traps A-D against the acquired files.
- [ ] Build `python_reference/` reproducing all 10 stages and save stage artifacts under `artifacts/`.
- [ ] Export ONNX graph, run ONNX checker and shape inference, compare PyTorch vs ORT logits/labels (Tier B calibration).
- [ ] Run E0 noise floor (`PY-ORT` vs `PY-ORT`, repeats and thread counts).
- [ ] Test early whether `ort` `load-dynamic` accepts the Python wheel's `onnxruntime.dll` (arm `RS-ORT-B`) with explicit `ORT_DYLIB_PATH` and SHA-256 check, avoiding `System32\onnxruntime.dll`.
- [ ] Update and freeze the tolerance table in `docs/CONTRACTS.md` and record hashes in `docs/EVIDENCE_LEDGER.jsonl`.

Verification gate: reference hashes in ledger; ONNX validation report with max/mean abs error and label agreement; `RS-ORT-B` feasibility confirmed or documented as dropped.

### Phase 3: Independent oracle and fixtures (parallel with Phase 2)

- [ ] `W-Oracle` generates synthetic 2D/3D/4D NIfTI volumes and randomized geometry header cases via `nibabel`/MONAI without reading Rust code.
- [ ] `W-Oracle` generates expected outputs for tiling boundary cases (below/at/above/non-multiples of 256, overlaps, odd shapes) and hostile inputs for E8.
- [ ] Save generation scripts under `tests/oracle/` and outputs under `tests/fixtures/` with SHA-256 manifest.

Verification gate: fixtures regenerate deterministically from script; zero Rust source read by `W-Oracle`.

### Phase 4: Rust core crates

- [ ] `W-IO` implements `medinfer-core` (typed `thiserror` taxonomy, `#![forbid(unsafe_code)]`, provenance, tolerance table) and `medinfer-io` (NIfTI-1 read/write, explicit sform/qform/spacing/units/slope/inter handling, reject NIfTI-2 and exotic headers).
- [ ] `W-Pipe` implements `medinfer-preprocessing`, `medinfer-tiling` (exact MONAI `SliceInferer`/`SlidingWindowInferer` equivalence), and `medinfer-postprocessing`.
- [ ] Verify geometry property tests against `W-Oracle`, E2 tiling equivalence, and stage parity 1-5 against `W-Ref`.

Verification gate: `cargo test --locked` passes geometry property tests, E2 tiling equivalence, and stage parity 1-5; zero `unsafe` in core/io/pipe crates.

### Phase 5: Runtime and CLI

- [ ] `W-RT` implements `medinfer-runtime` (pinned `ort`, explicit ORT knobs, active EP reporting, explicit `ORT_DYLIB_PATH` + DLL SHA-256 guard, shape/dtype validation, documented `unsafe` justifications if any).
- [ ] `W-RT` implements `medinfer-cli` (`info`, `inspect-image`, `infer`, `validate-parity`, `benchmark`) with atomic output (temp file, verify, rename) and streaming bounded-memory 4D cine mode.
- [ ] Ship an in-repo tiny-graph ONNX test that does not require medical weights.
- [ ] Run end-to-end `infer` on a fixture and run the E8 robustness suite.

Verification gate: tiny-graph test passes; fixture `infer` meets Tier A/B/C tolerances; E8 exits nonzero with no partial output files.

### Phase 6: Parity campaign

- [ ] Run all 10 stages across all synthetic fixtures and any user-provided real NIfTI volumes.
- [ ] Analyze voxel-wise label disagreements against logit margins and report per-class Dice between predictions (plus ground-truth Dice difference where labels exist).
- [ ] Generate `docs/PARITY_REPORT.md` from script output and log ledger entries.

Verification gate: `docs/PARITY_REPORT.md` exists from real run data; every failure is fixed or explained.

### Phase 7: Benchmarks (playbook `perf-issue`)

- [ ] Run Kalibera & Jones dimensioning study first and lock repetition counts, warm-up count, and session count in `docs/BENCHMARK_PROTOCOL.md`.
- [ ] Execute E3 (tiny-graph binding overhead), E4 (stage latency decomposition + Amdahl upper bound), E5 (cold vs warm), E6 (out-of-process peak RSS + 4D streaming boundedness), and E7 (size and workers x threads x spinning grid) with ABBA interleaving.
- [ ] Log hardware, OS, power plan, Defender state, DLL SHA-256, ORT knobs, graph hash, input manifest hash, and git commit on every run.
- [ ] Save all raw samples to `results/raw/`; compute medians/IQR and 10,000-resample hierarchical bootstrap ratio-of-means CIs via scripts in `analysis/`.

Verification gate: raw data saved; plots/tables regenerated by script; deviations from preregistration listed; H1-H6 evaluated honestly.

### Phase 8: Hardening, docs, and reproducibility

- [ ] Request approval before installing missing cargo tools (`cargo-audit`, `cargo-deny`, `cargo-mutants`, `cargo-llvm-cov`, `cargo-cyclonedx`).
- [ ] Run supply-chain audit, CycloneDX SBOM, mutation tests and coverage on `medinfer-io` and `medinfer-tiling`, and Python checks (`ruff`, `mypy`, `pytest`).
- [ ] Write `README.md`, `MODEL_CARD.md`, `DATA_CARD.md`, `THIRD_PARTY_NOTICES.md`, `REPRODUCIBILITY.md`, `CITATION.cff`, `docs/ARTIFACT_CHECKLIST.md`, `tools/check_claims.py`, and CI workflow file (not pushed without approval).
- [ ] Write and run `scripts/repro.ps1 -Quick` (synthetic-only, target under 10 min) and verify clean `--locked` build.
- [ ] Draft `paper/` scaffold using only ledger-backed numbers and verified citations.

Verification gate: fresh-clone `--locked` build and `-Quick` repro succeed on this machine, or exact gap is documented.

### Phase 9: Independent verification

- [ ] Dispatch Verifier `V` (never authored any code/fixture/analysis it audits).
- [ ] `V` independently re-runs parity, geometry, E8, claim checker, license audit, and raw-to-table benchmark script checks, writing `docs/VERIFICATION_REPORT.md`.
- [ ] Coordinator resolves blockers or records them explicitly and presents the final report and stop condition.

Verification gate: `docs/VERIFICATION_REPORT.md` exists with verified, failed, and blocker lists.

## Decisions needed before Phase 1

1. Reply `go` to begin Phase 1.
2. Confirm whether to save the prompt specification verbatim as `./SPEC.md` and run `git init`.
3. Provide the path to **CardioQuant-RS** (or confirm none should be inspected) so Phase 1/2 prior-work delta disclosure can run cleanly.
4. Confirm whether you want to permit reading `~/.gemini/config/pstack-models.md` for pstack role-model routing (versus explicitly assigning `Model` per `invoke_subagent` call).
5. Optional: tell us whether you have real cardiac MRI volumes (such as ACDC) ready for Phase 6/7, or if the first run should be synthetic-only.
6. Optional: confirm whether benchmarks in Phase 7 should keep Windows power plan `Balanced` and Defender defaults as-is (both will be disclosed).

## What remains unproven after Phase 0

- Exact contents, license files, and version of `ventricular_short_axis_3label` currently downloadable.
- Whether `ort` `2.0.0-rc.15` (or another pinned version) matches a Windows Python 3.11 `onnxruntime` wheel and succeeds in `RS-ORT-B` `load-dynamic` mode.
- Exact MONAI `SliceInferer` / `SlidingWindowInferer` / `ScaleIntensityd` source lines for Traps A-D.
- Whether `nifti` 0.17.0 writing preserves qform/sform/spacing/units faithfully against `nibabel`.
- Whether `LongPathsEnabled = 0` or MinGW64 `cmake`/`ninja` on `PATH` causes any actual build issue on this machine.
