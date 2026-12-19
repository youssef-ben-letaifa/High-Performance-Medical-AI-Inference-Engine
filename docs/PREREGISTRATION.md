# Pre-registration of hypotheses and benchmark protocol

Status: Draft in Phase 1 (tagged in git before any benchmark data is collected).
Date: 2026-12-19.

## Central research question

For a fixed ONNX graph and a fixed ONNX Runtime binary, does a Rust pipeline reproduce the MONAI `ventricular_short_axis_3label` reference's numerics and geometry within tolerances calibrated from the measured noise floor, and which pipeline stages (I/O, preprocessing, tiling, binding, postprocessing, process start-up, memory, concurrency) show a statistically supported difference versus Python?

Non-inferiority on the ONNX Runtime stage plus any measured difference on non-network stages is a valid result. Negative results will be reported unchanged.

## Hypotheses and decision rules

| ID | Statement | Primary metric | Decision rule | Falsification outcome |
|---|---|---|---|---|
| H1 | Stage-wise outputs of Rust and reference agree within calibrated tolerances (Tier A/B/C) | Max/mean absolute diff per stage; voxel-wise agreement and Dice between predictions | All 10 stages pass frozen tolerances in `docs/CONTRACTS.md` | Any unexplained Tier A exceedance or persistent geometry mismatch |
| H2 | Rust-ORT warm per-slice network time is non-inferior to Python-ORT on the same graph, binary, and thread settings | Ratio of means `T_ort(RS-ORT-B) / T_ort(PY-ORT)` with 95% hierarchical bootstrap CI | Upper CI bound <= 1.05 (+5% pre-declared margin) | Upper CI bound > 1.05 |
| H3 | Rust reduces combined non-network stage time versus Python | Ratio of means `T_non_ort(RS) / T_non_ort(PY)` with 95% CI, plus per-stage breakdown | Upper CI bound < 1.00 | CI includes or lies above 1.00 |
| H4 | Cold process launch to first prediction is lower for Rust than Python + MONAI and Python + ORT | Cold wall-clock seconds from spawn to first mask written | Upper CI bound < 1.00 vs both Python arms | CI includes or lies above 1.00 |
| H5 | Peak working set per process is lower for Rust, and bounded across 4D cine frame count in streaming mode | Out-of-process peak working set (MiB); slope vs `T` frames | Rust peak < Python peak (CI < 1.00); streaming slope near flat across frame sweep | Rust peak >= Python peak or monotonic growth proportional to `T` |
| H6 | For parallel cases on 8 physical cores / 16 logical processors, throughput peaks at an interior `(workers, intra_op_threads)` pair and drops under oversubscription | Slices per second across `(workers, threads, allow_spinning)` grid | Peak observed below maximum oversubscribed cell; report optimum per language | Monotonic scaling up to full oversubscription |

## Controlled arms

- `PY-TORCH`: MONAI reference anchor (correctness only, not in ORT speed claims).
- `PY-ORT`: Python 3.11 + pinned `onnxruntime==1.31.0`.
- `RS-ORT-A`: Rust `ort = "=2.0.0-rc.15"` using its distributed ONNX Runtime binary (if downloaded/matched).
- `RS-ORT-B`: Rust `ort = "=2.0.0-rc.15"` in `load-dynamic` mode pointing via explicit `ORT_DYLIB_PATH` to the exact `onnxruntime.dll` inside `.venv` (`onnxruntime==1.31.0`), verified SHA-256 identical.

Direct comparisons are valid only between arms sharing identical ONNX graph SHA-256, ORT version, CPU execution provider, fp32 precision, graph-optimization level, thread settings, and input manifest SHA-256.

## ONNX Runtime knobs (set explicitly and logged)

Every run sets and logs:
- `intra_op_num_threads` (default comparison value: `4` and `1`; never `0`)
- `inter_op_num_threads` (`1`) and `execution_mode` (`sequential`)
- `graph_optimization_level` (`ORT_ENABLE_ALL`, plus ablation in E9 if run)
- `enable_cpu_mem_arena` (`true`)
- `enable_mem_pattern` (`true`)
- `session.intra_op.allow_spinning` (`0` and `1` swept in E7; logged explicitly in all runs)
- `session.inter_op.allow_spinning` (`0`)

## Experiment matrix

| ID | Question | Notes |
|---|---|---|
| E0 | Noise floor | `PY-ORT` vs `PY-ORT`, repeats x thread counts (1, 4, 8) |
| E1 | Stage parity | All 10 stages, synthetic fixtures and any real volumes |
| E2 | Tiling equivalence | Rust tiler vs MONAI `SlidingWindowInferer` across sizes below/at/above/non-multiples of 256, overlaps, odd shapes |
| E3 | Binding overhead | Tiny-graph ONNX call loop (10^5 calls, or dimensioning-calibrated count if cost dictates; any deviation documented) |
| E4 | Stage latency decomposition | `T = T_read + T_decode + T_pre + T_tile + T_ort + T_post + T_write` plus Amdahl upper bound |
| E5 | Cold vs warm | Fresh subprocess per run via one language-neutral harness |
| E6 | Memory | Out-of-process peak working set (Windows `PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize` / `Get-Process` PeakWorkingSet64) sampled by harness, plus 4D streaming frame-count sweep |
| E7 | Scaling | Synthetic size sweep + workers x threads x spinning grid |
| E8 | Robustness | Hostile/malformed inputs: nonzero exit, specific error, no partial output |
| E9 | Stretch ablation | ORT graph-optimization level ablation |

## Multi-level repetition and statistics (Kalibera & Jones)

Reference: Kalibera & Jones, ISMM 2013 (DOI `10.1145/2464157.2464160`) and arXiv `2007.10899`. Exact bibliographic verification is tracked in `docs/RESEARCH_AND_SOURCE_REVIEW.md`.

Levels:
1. Iteration level: per-volume or per-slice iterations inside a process.
2. Execution level: fresh process launches.
3. Session level: at least two trial sessions separated in time.

Procedure:
1. Execute a dimensioning run before freezing final repetition counts and warm-up count in `docs/BENCHMARK_PROTOCOL.md`.
2. Interleave arms using ABBA ordering to cancel thermal and background drift.
3. Save every raw sample to `results/raw/` (CSV/JSONL) with metadata (`cpu`, `ram`, `os_build`, `power_plan`, `ac_state`, `defender_rtp`, `dll_path`, `dll_sha256`, `graph_sha256`, `manifest_sha256`, `git_commit`, `ort_knobs`).
4. Summarize descriptively with median and IQR.
5. Compute inferential ratio-of-means 95% confidence intervals using hierarchical bootstrap (10,000 resamples) across the measurement levels in `analysis/`.
6. Exclusion rule (pre-declared): exclude a run only if the process exits nonzero, fails DLL/graph SHA-256 verification, or records an explicit harness instrumentation error. All excluded runs remain in the raw log with a `excluded_reason` field. Outliers without harness failure are retained and reported.

## Missing-data policy

If real cardiac MRI data (for example ACDC) is not supplied, E1/E4/E5/E6/E7 run on reproducible synthetic NIfTI fixtures, and real-cohort table cells read `NOT RUN` (never estimated).
