# Benchmark protocol (executed)

Date: 2026-12-19.
Pre-registration tag: `prereg-v1` (commit `1ab9228`).
Harness: `benchmarks/run_benchmarks.py`; analyzer: `analysis/analyze_results.py`.

## Environment recorded in `results/raw/env_metadata.json`

- OS: Windows 11 Home Single Language (Build `26300`, 64-bit)
- CPU: AMD Ryzen 9 270 (8 physical cores, 16 logical processors)
- RAM: 31.26 GiB total
- Power plan: `Balanced` (`381b4222-f694-41f0-9685-ff5bb260df2e`), AC plugged in
- Microsoft Defender real-time protection: `True` (left unmodified per policy)
- ONNX Runtime DLL: `.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll` (`1.31.0`, SHA-256 `7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952`)
- ONNX graph: `models\ventricular_short_axis_3label.onnx` (SHA-256 `8a66a4a8a05a4d8596eeb5958ea1e7728379709348539dc98e6b3f4f7880ec70`)
- Tiny graph: `tests\tiny_model\tiny_conv.onnx` (SHA-256 `72efb0575b738a7ab268bbcd1d79e7ac2c21fad14904620a036c6c15b4c712ae`)

## Design and repetition counts

- Method: Kalibera & Jones multi-level design (ISMM 2013, DOI `10.1145/2464157.2464160`; arXiv `2007.10899`).
- Ordering: ABBA blocks (`RS-ORT-B`, `PY-ORT`, `PY-ORT`, `RS-ORT-B`).
- E3: `100,000` calls per process (`100` warm-up), `3` executions per session, `2` sessions (`12` total launches per arm).
- E4/E5/E6: `3` executions per session, `2` sessions separated by a `6` s cooldown (`12` total launches per arm per volume); `PY-TORCH` measured once per session on 3D volumes (`2` launches).
- E7: `8` concurrent cases (`32` slices total) across `(workers, intra_threads) in {(1,1), (1,4), (1,8), (2,4), (4,2), (4,4), (8,2)}` and `allow_spinning in {0, 1}`.
- Statistics: median and IQR descriptive summaries; 10,000-resample hierarchical bootstrap 95% confidence interval for ratio of means (`RS-ORT-B / PY-ORT`).

## Deviations from pre-registration disclosed

1. **Windows venv trampoline stub bug caught and fixed (`E6`):** The initial run launched `.venv\Scripts\python.exe`, which on Windows is a 4.5 MiB stub launcher spawning the real `python.exe`. `GetProcessMemoryInfo` measured the stub instead of Python. `benchmarks/run_benchmarks.py` was updated to launch `sys._base_executable` directly with `PYTHONPATH` containing `python_reference` and `.venv\Lib\site-packages`, and `E4/E5/E6` was re-run cleanly. The E7 `max_worker_peak_ws_bytes` column for `PY-ORT` in `results/raw/e7_scaling.jsonl` retains the pre-fix stub values and is **not** used for memory claims.
2. **Same-day session separation:** Sessions 0 and 1 ran on the same day separated by 6 seconds rather than across separate days; long-term drift is not exposed.
3. **Streaming `write_us` accounting in Rust 4D:** In `medinfer-cli` `--streaming` mode, frame inference executes inside the streaming writer callback, so `StageTimings.write_us` reports `0.0` ms while gzip write work is captured in `total_us` and external `wall_us`.
4. **Arms not executed:** `RS-ORT-A` (default `download-binaries` ORT build) and `E9` (graph-optimization ablation) were not run.
5. **Real clinical cohort:** `NOT RUN` (no dataset supplied in `data/`).
6. **Power-plan variance:** Keeping `Balanced` allowed a CPU frequency shift between session 0 and session 1, widening unpaired session-level bootstrap CIs for `T_ort` and `T_non_ort`.
