# NIfTI geometry and axis mapping

Status: Draft in Phase 1. Exact MONAI `LoadImaged`, `EnsureChannelFirstd`, and `SliceInferer` behavior will be locked with line numbers from the installed `.venv` MONAI source in Phase 2.

## Reference axes

NIfTI-1 defines voxel indices `(i, j, k)` for 3D arrays (and `(i, j, k, t)` for 4D cine volumes) with right-anterior-superior (RAS+) world coordinates `(x, y, z)` via the active transform (`sform` when `sform_code > 0`, otherwise `qform` when `qform_code > 0`, otherwise the fallback diagonal from `pixdim[1..=3]`).

The `ventricular_short_axis_3label` `inference.json` pipeline contains no `Orientationd` and no `Spacingd`. Therefore:

- `LoadImaged` loads the NIfTI array in native `(i, j, k)` order (or `(i, j, k, t)` for 4D cine) without reorienting or resampling.
- `EnsureChannelFirstd` inserts a leading channel dimension `C=1`, yielding `(1, i, j, k)` for a 3D volume.
- `SliceInferer(roi_size=[256, 256], spatial_dim=2)` slices along spatial axis `2` (`k`, the 0-indexed third spatial dimension of `(i, j, k)`), producing 2D slices of shape `(1, i, j)` for each `k in 0..K`.
- Each 2D tile passed to the ONNX graph has layout `NCHW` = `(1, 1, H, W)` where `H = 256` corresponds to index `i` (first spatial axis) and `W = 256` corresponds to index `j` (second spatial axis).

## Worked example

Consider a synthetic 3D NIfTI volume with `dim = [3, 192, 224, 10, 1, 1, 1, 1]`, anisotropic `pixdim = [1.0, 1.25, 1.25, 8.0, ...]`, and `sform_code = 1`:

1. NIfTI voxel array shape on disk (Fortran order, `i` fastest): `(192, 224, 10)`.
2. After `EnsureChannelFirstd`: `(1, 192, 224, 10)`.
3. For slice index `k = 3`, `SliceInferer` extracts 2D array `(1, 192, 224)`.
4. Because `192 < 256` and `224 < 256`, `SlidingWindowInferer` pads axis `i` by 64 pixels and axis `j` by 32 pixels (exact symmetric vs one-sided split confirmed from installed MONAI source in Phase 1/2 `docs/CONTRACTS.md`).
5. Model input tensor shape: `(1, 1, 256, 256)` (`float32`).
6. Model output logits tensor shape: `(1, 4, 256, 256)` (`float32`).
7. Crop out padding, normalize by overlap count map, accumulate into `(4, 192, 224)` for slice `k = 3`.
8. Apply `softmax` along channel axis `0`, apply `argmax` along channel axis `0`, yielding `(192, 224)` integer label mask.
9. Reassemble all 10 slices to `(192, 224, 10)` and write NIfTI-1 preserving original `qform_code`, `sform_code`, quaternion / `srow_x,y,z`, `pixdim`, `xyzt_units`, and affine.

## 4D cine handling

The bundle's `README.md` notes `inference.json` targets 3D volumes, and 4D cine volumes `(i, j, k, t)` are processed frame by frame along `t`. In streaming mode, MedInfer-RS reads one frame `(i, j, k)` at a time (or decodes and releases frame buffers per frame) so peak memory does not scale linearly with `T`.
