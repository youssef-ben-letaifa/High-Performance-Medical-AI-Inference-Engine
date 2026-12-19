# Model card: `ventricular_short_axis_3label`

**Intended use:** Research use only. Not intended for clinical diagnosis, screening, or treatment.

## Source and provenance

- Bundle: `MONAI/ventricular_short_axis_3label`, version `0.3.5` (Hugging Face commit `eefc17c8e002cc8a567bbfce8f02d7d3116408f4`, last modified `2025-06-30`).
- Bundle license: MIT License, Copyright (c) 2022 Eric Kerfoot (`models/ventricular_short_axis_3label/LICENSE`, SHA-256 `01ea14cc901750b4c6e766293d64c86698917653a3688c4b3448e5ba31634dda` — see `models/ventricular_short_axis_3label/SHA256SUMS.txt` for full manifest).
- Weights are **not** committed to this repository (`models/` is git-ignored).
- Primary reference: Kerfoot E., Clough J., Oksuz I., Lee J., King A.P., Schnabel J.A. (2019). *Left-Ventricle Quantification Using Residual U-Net*. STACOM 2018, Springer, pp. 371-380. DOI `10.1007/978-3-030-12029-0_40` (LNCS vol 11395 cited in bundle README).

## Architecture and I/O contract

- Network: MONAI 2D `UNet`, `in_channels=1`, `out_channels=4`, `channels=[16, 32, 64, 128, 256]`, `strides=[2, 2, 2, 2]`, `num_res_units=2`.
- ONNX export (`scripts/export_onnx.py`): opset `17`, fp32, static input `"input"` shape `(1, 1, 256, 256)`, output `"logits"` shape `(1, 4, 256, 256)`, 104 nodes (`L-ONNX-001`).
- Class channels: `0 = background`, `1 = lv_pool`, `2 = myocardium`, `3 = rv_pool`.
- Preprocessing: global per-3D-volume `ScaleIntensity(minv=0.0, maxv=1.0, dtype=float32)`.
- Tiling: `SliceInferer(roi_size=[256, 256], spatial_dim=2)` inheriting `SlidingWindowInferer` defaults (`overlap=0.25`, `mode="constant"`, `padding_mode="constant"`, `cval=0.0`, `sw_batch_size=1`).

## Known limitations and numerical behavior

- Training data: unreleased King's College London dataset `(9095, 256, 256)` per bundle README. Do not claim overlap or non-overlap with ACDC or Sunnybrook without evidence.
- Degenerate constant inputs: 17 `InstanceNormalization(eps=1e-5, track_running_stats=False)` layers amplify sub-ULP PyTorch-vs-ORT Conv rounding differences (`L-TIERB-001`). Rust vs Python over the identical ORT binary remains bit-for-bit identical (`L-PARITY-001`).
- Evaluated on CPU only; GPU execution providers were not evaluated.
- Real clinical cohort accuracy was not evaluated in this repository (`NOT RUN`).
