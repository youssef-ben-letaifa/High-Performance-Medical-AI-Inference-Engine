# Initial blockers and risks

Audit date: 2026-12-19.
Items are grouped into blockers that stop a later phase until resolved, environment hazards requiring mitigation, and minor discrepancies found during Phase 0.

## Blockers before Phase 1 or Phase 2

1. **`SPEC.md` is not saved in the workspace root.** The prompt instructions expect `./SPEC.md` on disk so workers and verification steps reference one file. Phase 0 left the workspace untouched outside `docs/`. Action required: confirm whether Phase 1 should save the prompt text verbatim as `SPEC.md`.
2. **Workspace is not yet a git repository.** The project requires commit hashes, signed/tagged preregistration, and diff checks in `docs/EVIDENCE_LEDGER.jsonl`. Action required: initialize `git init` at the start of Phase 1 (after approval) and configure `.gitignore` before downloading any bundle or creating a Python venv.
3. **Prior work path (CardioQuant-RS) is unknown.** Before Phase 2, the spec requires asking for the CardioQuant-RS path (or explicit confirmation to proceed without it) so `docs/PRIOR_WORK_DELTA.md` can be written from a read-only inspection. Two sibling folders in `C:\Users\Andrey\Desktop\Sousse Research` (`Intelligent Cardiac MRI Analysis System`, `RSnU-Net`) exist by name only and were not inspected. Action required: provide the CardioQuant-RS path or say there is none.
4. **Real cardiac MRI data (ACDC or equivalent) is not present.** Synthetic fixtures can cover Phases 1 through 5, E2, E3, E8, and `-Quick` repro. Phase 6 (real-volume parity) and real-data runs in Phase 7 require user-supplied data in git-ignored `data/` under its license terms.

## Environment hazards requiring mitigation

1. **Stale `C:\WINDOWS\system32\onnxruntime.dll` (1.17) on `PATH`.** `ORT_DYLIB_PATH` is unset. Any `ort` `load-dynamic` run that falls back to `PATH` will load ORT 1.17 (`SHA-256: 2FE8A8564895A73D3B13A99CD206065DDCC11831A52E57CE3C19B839BE72F975`). Mitigation: always pass an absolute `ORT_DYLIB_PATH` or `ort::init_from(abs_path)` inside the harness and fail startup if the loaded DLL SHA-256 does not match the pinned binary. Never touch `System32`.
2. **Windows `LongPathsEnabled` is `0` and workspace path is 84 characters with spaces.** Deep Python venv packages (PyTorch, MONAI), Cargo target directories, or CMake builds can hit the 260-character limit or quoting bugs. Mitigation: keep venv path short (for example `.venv`) and test builds early; if a build hits `MAX_PATH`, consider requesting approval to use a shorter `CARGO_TARGET_DIR` (for example per-session env var, never altering global PATH/env without approval) or enabling long paths.
3. **WinLibs MinGW64 `cmake.exe` and `ninja.exe` are on `PATH` while Rust targets `msvc`.** Any native C/C++ build script invoked by Cargo or pip could pick up MinGW64 tools instead of Visual Studio Community 2026 (`18.12.1`, MSVC `14.52.37025`). Mitigation: verify `ort` builds cleanly without source compilation (prebuilt binaries / `load-dynamic`), and if CMake is ever invoked, pass the MSVC generator explicitly.
4. **Microsoft Defender real-time protection is active.** This affects cold-start timings (E5) and disk I/O benchmarks (E4). Mitigation: disclose Defender state in benchmark metadata; do not modify security settings without explicit approval.
5. **Power plan is `Balanced`.** CPU frequency scaling can add variance to E3 through E7. Mitigation: disclose power plan in benchmark metadata; confirm before Phase 7 whether you want to keep `Balanced` or switch power plans for the measurement sessions.
6. **`ort` crate is still release-candidate only (`2.0.0-rc.15` on crates.io).** The spec cited `2.0.0-rc.13` as a lead; `crates.io` now reports `max_version=2.0.0-rc.15` and no stable 2.x version. Action: `W-Research` checks `2.0.0-rc.15` vs `2.0.0-rc.13` and 1.x stability in Phase 1, and pins exact ORT runtime version aligned with Python `onnxruntime`.

## Non-blocking gaps and spec discrepancies

1. **Playbook name mismatch.** `orchestrate` does not exist in `poteto-mode/playbooks/`; `perf` is named `perf-issue.md`. Use `multi-phase-plan.md` for orchestration, `feature.md` for crates, `perf-issue.md` for benchmarks, `bug-fix.md` for parity defects, and `refactoring.md` for cleanup.
2. **Rust install check resolved.** Rust `1.100.0` and MSVC `14.52.37025` are already installed; no install permission is needed for Rust itself.
3. **Optional cargo verification tools missing.** `cargo-audit`, `cargo-deny`, `cargo-mutants`, `cargo-llvm-cov`, and `cargo-cyclonedx` are not installed. Ask before installing them ahead of Phase 8.
4. **`gh` CLI is missing.** Use `git` locally. Remote operations are out of scope unless approved.
5. **Cross-family verifier limitation.** `invoke_subagent` exposes `inherit`, `flash_lite`, `flash`, and `pro` (same provider family). Cross-vendor model independence for `V` and `W-Oracle` is unavailable inside this tool schema; mitigate by strict workspace/read isolation (`W-Oracle` never reads Rust source; `V` writes only `docs/VERIFICATION_REPORT.md` and independently re-runs checks).
6. **Global config rule overlap.** `cad/rules/AGENTS.md` forbids reading `~/.gemini/config/*` directly, while `pstack/references/agy-tools.md` asks to read `~/.gemini/config/pstack-models.md`. Phase 0 obeyed the stricter restriction and did not read `pstack-models.md`. Resolve before spawning role-mapped subagents in Phase 1 (either confirm reading `pstack-models.md` is permitted for pstack, or pass `Model` explicitly per dispatch).
7. **Unmounted MCP servers.** `chrome-devtools` MCP is not mounted in `<mcp_servers>`, though the `browser` subagent is available if stretch S3 (static HTML report) is ever built.
