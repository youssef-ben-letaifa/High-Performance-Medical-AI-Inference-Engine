# Ablations and runtime generality (S1, S2, S3)

Date: 2026-12-19.
All runs executed CPU-only on Windows 11 Build 26300 (Ryzen 9 270) over the identical `onnxruntime 1.31.0` DLL (`L-ORT-001`).

## S1: Second architecture via declarative `ModelSpec`

To confirm MedInfer-RS is not hard-coded to `ventricular_short_axis_3label`, we added `ModelSpec` (`medinfer-core`), `z_score` and `none` normalization (`medinfer-preprocessing`), and `--model-spec` (`medinfer-cli`). We exported a distinct MONAI `BasicUNet` 2D graph with seeded random weights (runtime generality only, not clinically trained) specified in `configs/models/synthetic_basicunet_128_zscore_5cls.json`:

- Architecture: `BasicUNet` 2D, `features=(8,16,32,64,128,8)`, `1,977,103` bytes (`L-S1-001`).
- Differences from primary bundle: `z_score` normalization, `roi_size=[128, 128]`, `5` output classes, and tensor names `"image"` -> `"segmentation_logits"`.
- Result on `sa_192x224x6.nii.gz` (triggers both padding and tiling): `0 / 258,048` mismatched voxels (`100.0%` agreement) and `0.0` mm affine drift against Python ORT (`L-S1-001`).

## S2: Dynamic `QUInt8` quantization ablation (negative speed finding)

We applied `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)` to `ventricular_short_axis_3label.onnx` (`scripts/quantize_int8.py`) and timed both graphs through `medinfer.exe infer` (`5` runs per volume, `4` threads, `spin=0`, `L-S2-001`):

- Disk footprint: `6,552,480` bytes (FP32) to `2,545,395` bytes (`38.8%` of FP32, `L-S2-001`).
- `T_ort` speedup (`FP32 / INT8`): `0.78x` (`sa_192x224x6`), `0.75x` (`sa_256x256x4`), `0.76x` (`sa_320x280x4`). Dynamic INT8 ran **slower** than FP32 on this CPU (`L-S2-001`).
- Numerical and label delta vs FP32: `max_abs_diff` `5.76` to `13.88`, `451` to `1,381` flipped voxels per volume, per-class Dice `0.965` to `0.999` (`L-S2-001`).

Engineering interpretation: dynamic weight-only quantization introduces runtime float-to-uint8 activation quantization and dequantization overhead around `ConvInteger` nodes that dominates this small 2D UNet on CPU without pre-calibrated static QDQ scales.

## S3: Self-contained static HTML dashboard

`scripts/build_html_report.py` generated `artifacts/report/index.html` (`356,362` bytes, zero external CDNs, `L-S3-001`) embedding all 5 SVG charts, parity/generality/ablation tables, and pure-Python PNG data-URI overlays of synthetic short-axis phantoms, `RS-ORT-B` masks, dynamic INT8 flip maps, and the `S1` 5-class `BasicUNet` output. Includes an explicit **Research use only** banner and `ACDC: NOT RUN` disclosure.
