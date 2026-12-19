# MedInfer-RS frozen interface contracts

Status: Frozen v1.0 (Phase 1, 2026-12-19). Tolerance numeric entries marked `PENDING_E0` are filled and re-tagged in Phase 2 immediately after E0 noise-floor calibration and before any evaluation or benchmark run.
Any contract change requires Coordinator approval, a ledger entry, and re-verification of dependent crates.

## 1. Crate architecture and safety boundary

Eight workspace crates under `crates/`:

| Crate | Responsibility | Unsafe policy | Error policy |
|---|---|---|---|
| `medinfer-core` | Core domain types, `PipelineConfig`, `OrtConfig`, `ToleranceTable`, `Provenance`, `MedInferError` | `#![forbid(unsafe_code)]` | `thiserror` |
| `medinfer-io` | NIfTI-1.1 read/write, explicit affine/qform/sform policy, header validation, `scl_slope`/`scl_inter`, atomic file write | `#![forbid(unsafe_code)]` | `thiserror` |
| `medinfer-preprocessing` | `ScaleIntensity` (global volume, float32), layout/axis slicing | `#![forbid(unsafe_code)]` | `thiserror` |
| `medinfer-tiling` | 2D `SlidingWindowInferer` / `SliceInferer` equivalence engine (pad, scan, blend, unpad) | `#![forbid(unsafe_code)]` | `thiserror` |
| `medinfer-postprocessing` | Channel-wise `softmax`, `argmax`, class map metadata, output volume assembly | `#![forbid(unsafe_code)]` | `thiserror` |
| `medinfer-runtime` | `ort =2.0.0-rc.15` (`api-31`) session management, explicit `ORT_DYLIB_PATH` + DLL SHA-256 verification, active EP reporting, shape/dtype checks | Minimal documented `unsafe` only if FFI requires it | `thiserror` |
| `medinfer-benchmark` | In-process monotonic stage timers (`StageTimings`), JSONL record serialization, hardware/env metadata capture | `#![forbid(unsafe_code)]` | `thiserror` |
| `medinfer-cli` | Commands: `info`, `inspect-image`, `infer`, `validate-parity`, `benchmark` | `#![forbid(unsafe_code)]` | `anyhow` |

Library crates must never call `.unwrap()` or `.expect()` on input-reachable paths (`clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`).

## 2. Ten canonical pipeline stages

All parity checks (E1) and stage timers (E4) align on these 10 stage identifiers:

1. `S01_header`: Parse NIfTI-1.1 header (`dim`, `pixdim`, `datatype`, `scl_slope`, `scl_inter`, `qform_code`, `sform_code`, `xyzt_units`, affine).
2. `S02_decode`: Read/gunzip voxel payload, apply `scl_slope`/`scl_inter` when `scl_slope != 0.0`, convert to `float32` array `(I, J, K)` or `(I, J, K, T)`.
3. `S03_channel_first`: Insert leading channel axis yielding `(1, I, J, K)` (or per-frame `(1, I, J, K)` for 4D cine).
4. `S04_scale_intensity`: Global `ScaleIntensity(minv=0.0, maxv=1.0, channel_wise=false, dtype=float32)` (MONAI `transforms/intensity/array.py:444`, `transforms/utils.py:233`).
5. `S05_slice_extract`: Extract 2D slice `k in 0..K` along spatial axis 2 (`SliceInferer(spatial_dim=2)`, MONAI `inferers/inferer.py:745`).
6. `S06_pad_and_tile`: Pad to `max(size, roi_size=256)` using `pad_before = diff // 2`, `pad_after = diff - pad_before`, `constant` `cval = 0.0`; enumerate windows via `_get_scan_interval` and `dense_patch_slices` (`overlap = 0.25`, interval = `192` when `size != 256`, `256` when `size == 256`; border-clamped final window). Tensor shape `(1, 1, 256, 256)` `float32`.
7. `S07_ort_logits`: Execute ONNX graph on CPU EP. Output shape `(1, 4, 256, 256)` `float32`.
8. `S08_stitch_unpad`: Accumulate weighted logits (`mode="constant"`, weight `1.0`) and `count_map`, divide `output / count_map` in `float32`, crop `[pad_before .. pad_before + orig_size]`.
9. `S09_softmax_argmax`: Numerically stable `softmax` along channel axis `0` (4 channels: `0=background`, `1=lv_pool`, `2=myocardium`, `3=rv_pool`), followed by `argmax` along channel axis `0` (`uint8` labels `0..=3`, lowest index wins exact ties, matching NumPy/PyTorch `argmax`).
10. `S10_output_nifti`: Assemble `(I, J, K)` (or `(I, J, K, T)`) `uint8` mask preserving input NIfTI-1.1 geometry (`qform`, `sform`, `pixdim`, `xyzt_units`, `datatype=DT_UINT8`, `scl_slope=1.0`, `scl_inter=0.0`), written atomically via temp file, verification readback, and rename.

## 3. Resolution of upstream Traps A-D (verified from installed source)

- **Trap A (Tiling):** Source `monai 1.6.2` `inferers/utils.py:42-358`, `399-420`, `data/utils.py:163-203`, `inferers/inferer.py:447-520`. Defaults `sw_batch_size=1`, `overlap=0.25`, `mode="constant"`, `sigma_scale=0.125`, `padding_mode="constant"`, `cval=0.0`. Bundle `configs/inference.json` commit `eefc17c8e002cc8a567bbfce8f02d7d3116408f4` supplies no overrides.
- **Trap B (Intensity scaling):** Source `monai 1.6.2` `transforms/intensity/array.py:444-496`, `transforms/utils.py:233-261`. Global min/max over entire loaded array after converting to `float32`. When `mina == maxa`, return `arr * 0.0`.
- **Trap C (Slice axis and orientation):** Source `monai 1.6.2` `inferers/inferer.py:745-850` and bundle `configs/inference.json`. No `Orientationd` or `Spacingd`. `spatial_dim=2` slices axis `K` (`dim[3]`), passing `(H=I, W=J)` as `(N=1, C=1, H=I, W=J)`.
- **Trap D (Post-activation and class order):** Source bundle `configs/inference.json` and `configs/metadata.json` (`0.3.5`). `Activationsd(softmax=true) -> Invertd(nearest_interp=false, to_tensor=true) -> AsDiscreted(argmax=true) -> SaveImaged`. No spatial preprocessing transforms exist, so `Invertd` is a spatial identity. Class map: `0=background`, `1=lv_pool`, `2=myocardium`, `3=rv_pool`.

## 4. NIfTI-1.1 policy

- Accept `.nii` and `.nii.gz` NIfTI-1.1 files (`sizeof_hdr == 348`, magic `"n+1\0"` or `"ni1\0"` rejected with explicit message because single-file `.nii` is required).
- Reject NIfTI-2 (`sizeof_hdr == 540`) with actionable error `UnsupportedNiftiVersion`.
- Reject non-finite values (`NaN`, `Inf`) in voxel data unless explicitly handled by test mode; reject zero/negative `pixdim[1..=3]`, singular active affine (`|det| < 1e-12`), empty dimensions (`dim[i] <= 0`), or `ndim` outside `3..=4`.
- Supported input datatypes: `uint8`, `int16`, `int32`, `float32`, `float64`, `uint16`, `int8`. Reject others (such as complex/RGB) with `UnsupportedDatatype`.
- Writing policy: `nifti 0.18.0`'s writer ignores `header_reference` datatype and resets `scl_slope`/`scl_inter` (per `W-Research` source audit). Therefore `medinfer-io` writes NIfTI-1.1 headers directly using explicit field copying (`pixdim`, `qform_code`, `sform_code`, `quatern_b/c/d`, `qoffset_x/y/z`, `srow_x/y/z`, `xyzt_units`, `magic="n+1\0"`, `vox_offset=352.0`, `datatype=DT_UINT8`, `bitpix=8`, `scl_slope=1.0`, `scl_inter=0.0`) so output geometry matches the `nibabel` oracle bit-for-bit.
- Output writes are atomic: write to sibling temp file `<out>.medinfer.tmp.<pid>`, verify header/byte length, and rename onto final path. Remove temp file on any error.

## 5. ONNX Runtime and DLL policy

- Pin `ort = "=2.0.0-rc.15"` with `default-features = false` and explicit `features = ["std", "api-31", "ndarray", "load-dynamic"]`.
- Never allow `ort` to fall back to `PATH` (because `C:\WINDOWS\system32\onnxruntime.dll` 1.17 exists on this machine).
- Require explicit DLL path via config or `ORT_DYLIB_PATH`; call `ort::init_from(abs_path)` after verifying `expected_sha256` against the file's actual SHA-256. Refuse to run on hash mismatch.
- Log resolved DLL path, DLL SHA-256, `ort::util::probe` minor version, active execution provider (`CPU`), and all explicit ORT knobs on every run.
- Because `Session::run_*` takes `&mut self`, allocate one `Session` per worker thread in concurrent benchmarks (E7).
- Explicit ORT knobs required in every arm: `intra_op_num_threads`, `inter_op_num_threads`, `execution_mode`, `graph_optimization_level`, `enable_cpu_mem_arena`, `enable_mem_pattern`, `session.intra_op.allow_spinning`, `session.inter_op.allow_spinning`.

## 6. JSON schemas (provenance and benchmark records)

`StageTimings` (microseconds, monotonic clock, serialized to JSON):
```json
{
  "read_us": 0,
  "decode_us": 0,
  "pre_us": 0,
  "tile_us": 0,
  "ort_us": 0,
  "post_us": 0,
  "write_us": 0,
  "total_us": 0,
  "num_slices": 0,
  "num_windows": 0,
  "num_frames": 1
}
```

`ProvenanceRecord` (emitted by `infer` and `benchmark`):
```json
{
  "schema_version": "1.0",
  "arm": "RS-ORT-B",
  "git_commit": "...",
  "model_path": "...",
  "model_sha256": "...",
  "ort_dll_path": "...",
  "ort_dll_sha256": "...",
  "ort_api_minor": 31,
  "execution_provider": "CPUExecutionProvider",
  "ort_knobs": {
    "intra_op_num_threads": 4,
    "inter_op_num_threads": 1,
    "execution_mode": "sequential",
    "graph_optimization_level": "all",
    "enable_cpu_mem_arena": true,
    "enable_mem_pattern": true,
    "intra_op_allow_spinning": false,
    "inter_op_allow_spinning": false
  },
  "input_sha256": "..."
}
```

## 7. Tolerance table

Calibrated from E0 noise floor (`artifacts/e0_noise_floor.json`, ledger `L-E0-001`) and PyTorch-vs-ORT export validation (`artifacts/onnx_validation_report.json`, ledger `L-TIERB-001`) on 2026-12-19, tagged `tolerances-frozen-v1` before Phase 6 evaluation:

| Tier | Comparison | Metric | Calibrated limit (frozen) |
|---|---|---|---|
| Tier A | Same graph, same ORT binary, same tensor (`RS-ORT-B` vs `PY-ORT`) | max abs diff on logits | `<= 1.0e-5` (from `max(1e-5, 10 * E0_max)` where `E0_max = 0.0` across 9,437,184 voxels) |
| Tier B (non-degenerate) | PyTorch vs ORT logits on 7 non-degenerate calibration tensors | max abs diff | `<= 0.0191783905` (2x observed max `0.0095891953` on `step_edge_blocks`; mean `6.99e-5`; 100.0% argmax agreement) |
| Tier B (degenerate `constant_zero`) | PyTorch vs ORT logits on constant all-zero input | max abs diff | Documented exception (observed `73.70172882`, `1629` flips): 17 stacked `InstanceNormalization(eps=1e-5, track_running_stats=False)` amplify sub-ULP Conv rounding differences. Rust vs ORT (`RS-ORT-B` vs `PY-ORT`) MUST still satisfy Tier A `<= 1.0e-5`. |
| Tier C | End-to-end Rust vs MONAI labels | voxel agreement, per-class Dice, margin-explained flips | `100%` agreement on non-degenerate voxels with finite logit margin `> 1e-4`; any flip reported with logit margin |
| Geometry | Output NIfTI header vs input / nibabel oracle | `dim`, `pixdim`, `qform`, `sform`, `xyzt_units`, world coords | Exact integer match; affine/world coords `<= 1e-5` mm |
| Stage 04 (`ScaleIntensity`) | Rust vs MONAI `float32` | max abs diff | `<= 1e-6` |
| Stage 06/08 (Tiling) | Rust vs MONAI `SlidingWindowInferer` with identity/linear predictor | max abs diff | `<= 1e-6` |
| Stage 09 (`softmax`) | Rust vs NumPy/PyTorch `float32` | max abs diff | `<= 1e-6` |
