# Upstream version matrix

Access date 2026-12-19. All Rust versions were retrieved from the crates.io REST API (`https://crates.io/api/v1/crates/<name>`) and upstream GitHub tags. All Python versions were retrieved from the PyPI JSON API (`https://pypi.org/pypi/<name>/json`). Bundle metadata was retrieved from Hugging Face and GitHub `Project-MONAI/model-zoo`.

## Recommended pin set

| Layer | Package | Recommended pin | Latest observed | Reason for pin or caveat |
|---|---|---|---|---|
| Rust ONNX wrapper | `ort` | `=2.0.0-rc.15` | `2.0.0-rc.15` (pre-release) | No non-yanked `1.x` exists on crates.io. `rc.15` fixes 30+ UB/memory-safety issues over `rc.14` and wraps ONNX Runtime `1.31` (`api-31`). Requires `rustc >= 1.92`; local toolchain is `1.100.0`. |
| Rust ONNX sys bindings | `ort-sys` | `=2.0.0-rc.15` | `2.0.0-rc.15` (pre-release) | Locked to `ort` via `=2.0.0-rc.15`. Default feature set enables only `api-17`; `ort` enables `api-31` in its own default features. |
| Python ONNX Runtime | `onnxruntime` | `1.31.0` (or `1.31.1`) | `1.32.0` | Matches `ort 2.0.0-rc.15` minor version `1.31` on Windows x86_64 (`cp311-cp311-win_amd64.whl`). `1.32.0` is one minor ahead of `api-31`. |
| Rust NIfTI I/O | `nifti` | `0.18.0` | `0.18.0` | Depends on `ndarray = "0.17"`, matching `ort 2.0.0-rc.15` and avoiding duplicate `ndarray` major versions. `nifti 0.17.0` uses `ndarray = "0.16"`. |
| Rust arrays | `ndarray` | `0.17.2` | `0.17.2` | Matches both `ort 2.0.0-rc.15` and `nifti 0.18.0`. |
| Rust parallelism | `rayon` | `1.12.0` | `1.12.0` | Stable release from 2026-04-14. |
| Rust CLI | `clap` | `4.6.10` | `4.6.10` | Stable release from 2026-11-24. |
| Rust serialization | `serde` | `1.0.230` | `1.0.230` | Stable release from 2026-12-08. |
| Rust JSON | `serde_json` | `1.0.157` | `1.0.157` | Stable release from 2026-12-07. |
| Rust errors | `thiserror` | `2.0.21` | `2.0.21` | Stable release from 2026-09-23. |
| Rust logging | `tracing` | `0.1.45` | `0.1.45` | Stable release from 2026-12-14. |
| Rust log subscriber | `tracing-subscriber` | `0.3.24` | `0.3.24` | Stable release from 2026-12-14. |
| Rust benchmarks | `criterion` | `0.8.2` | `0.8.2` | Stable release from 2026-02-04. |
| Rust hashing | `sha2` | `0.11.3` | `0.11.3` | Stable release from 2026-11-30. |
| Python MONAI | `monai` | Verify in Phase 2 (`1.6.2` latest) | `1.6.2` (`requires_python >= 3.10`) | Bundle `metadata.json` records original `monai 1.3.0`, `pytorch 1.13.0`, `numpy 1.21.2`, `nibabel 3.2.1`. Pin exact version used for reference execution and inspect `SliceInferer` source at that pin. |
| Python NumPy | `numpy` | `<=2.4.6` | `2.5.5` (`requires_python >= 3.12`) | `numpy 2.5.5` drops Python 3.11. Latest `cp311-cp311-win_amd64` wheel observed is `2.4.6` (2026-05-18). |
| Python SciPy | `scipy` | `<=1.17.1` | `1.18.1` (`requires_python >= 3.12`) | `scipy 1.18.1` drops Python 3.11. Latest `cp311-cp311-win_amd64` wheel observed is `1.17.1` (2026-02-23). |
| Python NIfTI | `nibabel` | `5.5.0` | `5.5.0` (`requires_python >= 3.11`) | Compatible with Python 3.11.9. |
| Python PyTorch | `torch` | `2.16.0` (or lower if MONAI requires) | `2.16.0` (`requires_python >= 3.11`) | Compatible with Python 3.11.9. |
| Python ONNX | `onnx` | `1.24.0` | `1.24.0` (`requires_python >= 3.11`) | Compatible with Python 3.11.9. |
| Python ONNX Script | `onnxscript` | `0.7.2` | `0.7.2` (`requires_python >= 3.9`) | Required by newer PyTorch ONNX exporters. |
| MONAI bundle | `MONAI/ventricular_short_axis_3label` | `0.3.5` (commit `eefc17c8e002cc8a567bbfce8f02d7d3116408f4`) | `0.3.5` on Hugging Face | GitHub `model-zoo` `hosting_storage_v1` stops at `v0.3.2.zip`. Hugging Face hosts tags `0.3.4` and `0.3.5`. |

## `ort` release-candidate comparison

All `ort 1.x` releases on crates.io are yanked (`0` non-yanked `1.x` versions observed on 2026-12-19, with `1.16.3` through `1.15.5` all reporting `yanked=True`). There is no stable `2.x` release yet.

| `ort` version | Created (UTC) | MSRV | Max `api-*` feature | Target ONNX Runtime | Notable changes |
|---|---|---|---|---|---|
| `2.0.0-rc.15` | 2026-10-19 | `1.92` | `api-31` | `1.31` | Fixes 30+ UB and memory-safety issues, no new features. Breaking changes include `run_async` requiring owned inputs, `ValueRefMut` and `InMemorySession` dropping `DerefMut`, `Kernel` requiring `Send`, and `ThreadManager` requiring `Send + Sync`. |
| `2.0.0-rc.14` | 2026-10-12 | `1.92` | `api-31` | `1.31.0` | Updates to ONNX Runtime `v1.31.0` (`ort-web` `v1.30.0`) and adds `ort::util::probe` under `load-dynamic`. |
| `2.0.0-rc.13` | 2026-07-28 | `1.88` | `api-28` | `1.28` | Jumps four ORT minor versions to `v1.28`, ships CUDA 13 only, and fixes deadlock when `load-dynamic` fails (related to issue `#583`). |
| `2.0.0-rc.12` | 2026-03-05 | `1.88` | `api-24` | `1.24` | Introduces `api-*` multiversioning across ORT `1.17` to `1.24`. |

## `ort 2.0.0-rc.15` verified API behavior

Inspected directly from `https://github.com/pykeio/ort` tag `v2.0.0-rc.15` (`Cargo.toml`, `ort-sys/Cargo.toml`, `ort-sys/src/version.rs`, `src/lib.rs`, `src/util/mod.rs`, `src/session/mod.rs`, `src/session/builder/impl_options.rs`, `src/session/builder/impl_config_keys.rs`, `src/ep/cpu.rs`).

### Feature flags and `api-*` pitfall

- `default` enables `["std", "ndarray", "tracing", "download-binaries", "tls-native", "copy-dylibs", "api-31"]`.
- `load-dynamic` enables `["std", "preload-dylibs", "ort-sys/disable-linking"]`.
- `ort-sys/src/version.rs` calculates `ORT_API_VERSION` starting at `17` and adding one for each enabled `api-18` through `api-31` flag.
- If `default-features = false` is used for `load-dynamic` (`RS-ORT-B`) without explicitly adding `api-31`, `ort` compiles against `ORT_API_VERSION = 17` instead of `31`.

### `load-dynamic` and `ORT_DYLIB_PATH`

- `src/lib.rs` checks `ORT_DYLIB_PATH` only if `init_from` has not already populated `G_ORT_LIB`.
- If `ORT_DYLIB_PATH` is unset or empty, `ort` falls back to loading `"onnxruntime.dll"` via the OS DLL search path. On this Windows host, that resolves to `C:\WINDOWS\system32\onnxruntime.dll` (`1.17.260914`), which reproduces the stale system DLL failure mode documented in closed issue `pykeio/ort#583` (`https://github.com/pykeio/ort/issues/583`, opened and closed 2026-05-21).
- `ort::util::probe(path)` (added in `rc.14`) loads a candidate library, reads `GetVersionString`, and returns `Option<u32>` for the minor version when the major version is `1`.
- Runtime version checking compares only the minor version component (`version_string.split('.').nth(1)`) against `ort_sys::ORT_API_VERSION` and warns when mismatched.
- Testing `RS-ORT-B` against the Python `onnxruntime` wheel's `onnxruntime.dll` remains a Phase 2 empirical gate.

### Session options, config keys, and thread safety

- `with_intra_threads(n)` calls `SetIntraOpNumThreads`.
- `with_inter_threads(n)` calls `SetInterOpNumThreads`.
- `with_parallel_execution(bool)` selects `ORT_PARALLEL` or `ORT_SEQUENTIAL` (default disabled, sequential).
- `with_optimization_level(GraphOptimizationLevel)` calls `SetSessionGraphOptimizationLevel` (default `Level3`, all optimizations enabled).
- `with_memory_pattern(bool)` calls `EnableMemPattern` or `DisableMemPattern`.
- `with_deterministic_compute(bool)` calls `SetDeterministicCompute`.
- `with_intra_op_spinning(bool)` sets `"session.intra_op.allow_spinning"` to `"1"` or `"0"`.
- `with_inter_op_spinning(bool)` sets `"session.inter_op.allow_spinning"` to `"1"` or `"0"`.
- `with_flush_to_zero()` sets `"session.set_denormal_as_zero"` to `"1"`.
- CPU memory arena is configured via `ep::CPU::default().with_arena_allocator(bool)` (`EnableCpuMemArena` / `DisableCpuMemArena`).
- `Session` implements `Send` and `Sync`, yet `run_*` methods require `&mut self` because ONNX Runtime internals (including certain EP allocators and statistics trackers) are not thread safe. The upstream docstring recommends one session per worker thread or batching requests for concurrent inference.

## `onnxruntime` Windows x86_64 Python 3.11 wheels

Observed on PyPI on 2026-12-19. Every version below publishes a `cp311-cp311-win_amd64.whl` artifact.

| Version | Wheel filename | Upload time (UTC) | Alignment with `ort` |
|---|---|---|---|
| `1.32.0` | `onnxruntime-1.32.0-cp311-cp311-win_amd64.whl` | 2026-11-13 | One minor ahead of `ort 2.0.0-rc.15` (`api-31`) |
| `1.31.1` | `onnxruntime-1.31.1-cp311-cp311-win_amd64.whl` | 2026-10-26 | Minor matches `ort 2.0.0-rc.15` (`api-31`) |
| `1.31.0` | `onnxruntime-1.31.0-cp311-cp311-win_amd64.whl` | 2026-10-09 | Exact match to `ort 2.0.0-rc.15` / `rc.14` (`api-31`) |
| `1.30.0` | `onnxruntime-1.30.0-cp311-cp311-win_amd64.whl` | 2026-09-10 | One minor behind `api-31` |
| `1.29.0` | `onnxruntime-1.29.0-cp311-cp311-win_amd64.whl` | 2026-08-17 | Two minors behind `api-31` |
| `1.28.0` | `onnxruntime-1.28.0-cp311-cp311-win_amd64.whl` | 2026-07-25 | Exact match to `ort 2.0.0-rc.13` (`api-28`) |

## `nifti` crate comparison

Inspected from `https://github.com/Enet4/nifti-rs` tags `v0.17.0` and `v0.18.0`.

| Field | `nifti 0.17.0` | `nifti 0.18.0` |
|---|---|---|
| Published (UTC) | 2025-06-19 | 2026-09-11 |
| Rust edition | 2021 | 2024 |
| Format scope | NIfTI-1.1 only | NIfTI-1.1 only |
| Optional features | `ndarray_volumes`, `nalgebra_affine` (both in `default`) | `ndarray_volumes`, `nalgebra_affine` (both in `default`) |
| `writer` module | Gated behind `#[cfg(feature = "ndarray_volumes")]` | Gated behind `#[cfg(feature = "ndarray_volumes")]` (no separate `writer` feature) |
| `ndarray` dep | `0.16` | `0.17` |
| `nalgebra` dep | `0.33` | `0.35` |
| `simba` dep | `0.9` | `0.10` |
| `num-derive` dep | `0.4` | `0.5` |
| Writer header note | `[UNVERIFIED on v0.17.0]` | `src/writer.rs` doc states `dim`, `datatype`, and `bitpix` are derived solely from the passed data, ignoring `header_reference`'s datatype and resetting `scl_slope` to `1.0` and `scl_inter` to `0.0`. |

## MONAI bundle versions

| Source | Versions / tags observed | Latest metadata | Notes |
|---|---|---|---|
| Hugging Face `MONAI/ventricular_short_axis_3label` | Tags `0.3.4` (`4ca85a82`), `0.3.5` (`ac6972fc`); `main` at `eefc17c8e002cc8a567bbfce8f02d7d3116408f4` (2025-06-30) | `version: "0.3.5"`, `monai_version: "1.3.0"`, `pytorch_version: "1.13.0"`, `numpy_version: "1.21.2"`, `nibabel: "3.2.1"`, `license: "See license.txt"` | `LICENSE` file in repo is MIT License, Copyright (c) 2022 Eric Kerfoot. `configs/inference.json` uses `SliceInferer` with `roi_size: [256, 256]`, `spatial_dim: 2`, and no overrides for `overlap`, `mode`, `padding_mode`, or `cval`. Postprocessing is `Activationsd(softmax=true) -> Invertd(nearest_interp=false, to_tensor=true) -> AsDiscreted(argmax=true) -> SaveImaged`. |
| GitHub `Project-MONAI/model-zoo` `dev` branch | `configs/metadata.json` reports `0.3.5` | Matches Hugging Face `0.3.5` | `hosting_storage_v1` release assets only reach `ventricular_short_axis_3label_v0.3.2.zip` (2023-02-15, 12,393,433 bytes). Older zips `v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.3.1` are also present. |
| `monai-deploy-app-sdk` (PyPI) | Latest `4.0.0` | `requires_python: <3.14,>=3.10` | Python clinical deployment framework, not a Rust runtime. |
