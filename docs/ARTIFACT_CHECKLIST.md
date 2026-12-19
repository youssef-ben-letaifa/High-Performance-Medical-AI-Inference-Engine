# Artifact evaluation self-assessment checklist

Reference vocabulary: ACM Artifact Review and Badging v1.1 (August 24, 2020).
Notice: **No badge has been awarded.** Each row is an honest self-assessment against criteria as understood on 2026-12-19.

| Badge / criterion | Status | Evidence line |
|---|---|---|
| **Artifacts Available** | Does not yet meet | Repository is local only; no remote release or DOI-issuing archive has been published (requires explicit user approval). |
| **Artifacts Evaluated - Functional** | Meets criteria as understood | Documented `--locked` Rust build, pinned `.venv`, deterministic `tests/oracle/generate_fixtures.py`, `scripts/repro.ps1 -Quick`, passing workspace tests, tiny-graph ORT test, 10-stage parity report, and E8 robustness suite. |
| **Artifacts Evaluated - Reusable** | Partially meets | Modular 8-crate workspace, `#![forbid(unsafe_code)]`, typed error taxonomy, `MODEL_CARD.md`, `DATA_CARD.md`, `THIRD_PARTY_NOTICES.md`, and `tools/check_claims.py`. Missing: external `cargo-audit`/`cargo-deny`/`cargo-mutants`/`cargo-llvm-cov` runs (tools not installed) and real clinical cohort testing. |
| **Results Reproduced** | Does not yet meet (external) | Synthetic parity and benchmark scripts rerun locally, and raw JSONL logs are retained; external third-party reproduction has not occurred. |

## Systems-conference checklist items

- Exact environment documented (Windows 11 Build 26300, Ryzen 9 270, 31.26 GiB RAM, `rustc 1.100.0`, `Python 3.11.9`, `onnxruntime 1.31.0`, `ort =2.0.0-rc.15`, Defender/power plan disclosed): **Yes** (`docs/ENVIRONMENT_AUDIT.md`, `results/raw/env_metadata.json`).
- One-command synthetic entry point (`scripts/repro.ps1 -Quick`): **Created and syntax-checked** (individual stages executed separately; clean fresh-clone end-to-end `-Quick` run has not yet been executed).
- Hard-coded machine-specific paths avoided: **Yes** (all scripts resolve relative to `ROOT = Path(__file__).resolve().parent.parent`).
- Specific versions/commits recorded: **Yes** (`Cargo.lock`, `python_reference/requirements.txt`, `prereg-v1`, `tolerances-frozen-v1`).
- Long-term archive / DOI deposit: **No** (blocked pending user approval to publish).
