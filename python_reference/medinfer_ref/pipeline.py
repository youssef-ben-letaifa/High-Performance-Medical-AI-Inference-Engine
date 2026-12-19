"""Exact 10-stage MONAI-equivalent reference pipeline (PY-TORCH and PY-ORT)."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import numpy.typing as npt

from medinfer_ref.config import (
    CLASS_NAMES,
    DEFAULT_MODEL_CONFIG_PATH,
    OrtKnobs,
    PipelineConfig,
    get_git_commit,
    sha256_file,
    verify_ort_dll,
)

Float32Array = npt.NDArray[np.float32]
UInt8Array = npt.NDArray[np.uint8]

STAGE_NAMES: tuple[str, ...] = (
    "S01_header",
    "S02_decode",
    "S03_channel_first",
    "S04_scale_intensity",
    "S05_slice_extract",
    "S06_pad_and_tile",
    "S07_ort_logits",
    "S08_stitch_unpad",
    "S09_softmax_argmax",
    "S10_output_nifti",
)

SUPPORTED_DTYPES: frozenset[str] = frozenset(
    {"uint8", "int16", "int32", "float32", "float64", "uint16", "int8"}
)

_NIFTI1_DT_UINT8 = 2


class PipelineValidationError(ValueError):
    """Raised on invalid NIfTI inputs or violated contract invariants."""


@dataclass(frozen=True)
class StageTimings:
    """In-process monotonic stage timings matching docs/CONTRACTS.md §6."""

    read_us: int
    decode_us: int
    pre_us: int
    tile_us: int
    ort_us: int
    post_us: int
    write_us: int
    total_us: int
    num_slices: int
    num_windows: int
    num_frames: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class ProvenanceRecord:
    """Run provenance metadata matching docs/CONTRACTS.md §6."""

    schema_version: str
    arm: str
    git_commit: str
    model_path: str
    model_sha256: str
    ort_dll_path: str
    ort_dll_sha256: str
    ort_api_minor: int
    execution_provider: str
    ort_knobs: dict[str, Any]
    input_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HeaderSummary:
    """Validated NIfTI-1.1 header summary for S01_header."""

    sizeof_hdr: int
    magic: str
    ndim: int
    shape: tuple[int, ...]
    pixdim: tuple[float, ...]
    datatype_name: str
    scl_slope: float
    scl_inter: float
    qform_code: int
    sform_code: int
    xyzt_units: int
    affine: list[list[float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunResult:
    """Outputs of a single pipeline execution."""

    labels: UInt8Array
    header: HeaderSummary
    timings: StageTimings
    provenance: ProvenanceRecord
    output_path: Path | None = None


def _now_ns() -> int:
    return time.perf_counter_ns()


def _ns_to_us(delta_ns: int) -> int:
    return max(0, delta_ns // 1000)


def _decode_magic(raw: Any) -> str:
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).split(b"\x00", 1)[0].decode("ascii", errors="replace")
    if isinstance(raw, np.ndarray):
        return raw.tobytes().split(b"\x00", 1)[0].decode("ascii", errors="replace")
    return str(raw)


def _compute_active_affine(hdr: Any) -> npt.NDArray[np.float64]:
    sform_code = int(hdr["sform_code"])
    qform_code = int(hdr["qform_code"])
    if sform_code > 0:
        return np.asarray(hdr.get_sform(), dtype=np.float64)
    if qform_code > 0:
        return np.asarray(hdr.get_qform(), dtype=np.float64)
    pixdim = np.asarray(hdr["pixdim"][1:4], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = pixdim[0]
    affine[1, 1] = pixdim[1]
    affine[2, 2] = pixdim[2]
    return affine


def validate_nifti1_header(img: Any) -> HeaderSummary:
    """Validate NIfTI-1.1 header constraints per docs/CONTRACTS.md §4 (S01_header)."""
    hdr: Any = img.header
    if not isinstance(hdr, nib.nifti1.Nifti1Header):
        sizeof_hdr = int(hdr["sizeof_hdr"]) if "sizeof_hdr" in hdr else -1
        if sizeof_hdr == 540:
            raise PipelineValidationError(
                "UnsupportedNiftiVersion: NIfTI-2 (sizeof_hdr=540) is rejected; "
                "NIfTI-1.1 (sizeof_hdr=348) is required."
            )
        raise PipelineValidationError(
            f"UnsupportedNiftiVersion: expected NIfTI-1.1 (sizeof_hdr=348), got {sizeof_hdr}."
        )

    sizeof_hdr = int(hdr["sizeof_hdr"])
    if sizeof_hdr == 540:
        raise PipelineValidationError(
            "UnsupportedNiftiVersion: NIfTI-2 (sizeof_hdr=540) is rejected."
        )
    if sizeof_hdr != 348:
        raise PipelineValidationError(
            f"Invalid NIfTI-1.1 sizeof_hdr: expected 348, got {sizeof_hdr}."
        )

    magic = _decode_magic(hdr["magic"])
    if magic != "n+1":
        raise PipelineValidationError(
            f"Unsupported NIfTI magic '{magic}': single-file NIfTI-1.1 ('n+1') is required."
        )

    ndim = int(hdr["dim"][0])
    if ndim not in (3, 4):
        raise PipelineValidationError(f"Unsupported ndim {ndim}: expected 3 or 4.")

    shape = tuple(int(hdr["dim"][i]) for i in range(1, ndim + 1))
    if any(dim <= 0 for dim in shape):
        raise PipelineValidationError(f"Invalid empty/non-positive dimensions: {shape}.")

    pixdim = tuple(float(hdr["pixdim"][i]) for i in range(1, 4))
    if any(not math.isfinite(p) or p <= 0.0 for p in pixdim):
        raise PipelineValidationError(f"Invalid non-positive/non-finite pixdim[1..3]: {pixdim}.")

    dtype_name = np.dtype(cast(Any, hdr).get_data_dtype()).name
    if dtype_name not in SUPPORTED_DTYPES:
        raise PipelineValidationError(
            f"UnsupportedDatatype: '{dtype_name}' is not in {sorted(SUPPORTED_DTYPES)}."
        )

    affine = _compute_active_affine(hdr)
    if not np.all(np.isfinite(affine)):
        raise PipelineValidationError("Active NIfTI affine contains non-finite values.")
    det = float(np.linalg.det(affine[:3, :3]))
    if abs(det) < 1e-12:
        raise PipelineValidationError(f"Singular active affine (|det|={abs(det):.3e} < 1e-12).")

    dataobj = getattr(img, "dataobj", None)
    raw_slope = getattr(dataobj, "slope", None)
    raw_inter = getattr(dataobj, "inter", None)
    scl_slope = float(hdr["scl_slope"]) if raw_slope is None else float(raw_slope)
    scl_inter = float(hdr["scl_inter"]) if raw_inter is None else float(raw_inter)
    if math.isnan(scl_slope):
        scl_slope = 0.0
    if math.isnan(scl_inter):
        scl_inter = 0.0

    return HeaderSummary(
        sizeof_hdr=sizeof_hdr,
        magic=magic,
        ndim=ndim,
        shape=shape,
        pixdim=pixdim,
        datatype_name=dtype_name,
        scl_slope=scl_slope,
        scl_inter=scl_inter,
        qform_code=int(hdr["qform_code"]),
        sform_code=int(hdr["sform_code"]),
        xyzt_units=int(hdr["xyzt_units"]),
        affine=[[float(v) for v in row] for row in affine.tolist()],
    )


def _decode_array_scaled(raw_data: Any) -> Float32Array:
    """Convert nibabel dataobj slice (already scl_slope/scl_inter scaled) to float32 (S02)."""
    arr = np.asarray(raw_data, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise PipelineValidationError("Input voxel payload contains non-finite values (NaN/Inf).")
    return arr


def scale_intensity(arr: npt.NDArray[Any], minv: float = 0.0, maxv: float = 1.0) -> Float32Array:
    """Exact MONAI ScaleIntensity(minv=0.0, maxv=1.0, channel_wise=False, dtype=float32)."""
    f32 = np.asarray(arr, dtype=np.float32)
    mina = np.float32(f32.min())
    maxa = np.float32(f32.max())
    if mina == maxa:
        return np.asarray(f32 * np.float32(minv), dtype=np.float32)
    span = np.float32(maxa - mina)
    norm = np.asarray((f32 - mina) / span, dtype=np.float32)
    if minv == 0.0 and maxv == 1.0:
        return norm
    return np.asarray(
        norm * np.float32(maxv - minv) + np.float32(minv),
        dtype=np.float32,
    )


def compute_scan_interval(
    padded_size: tuple[int, int],
    roi_size: tuple[int, int],
    overlap: float,
) -> tuple[int, int]:
    """Exact MONAI _get_scan_interval for 2D sliding window."""
    intervals: list[int] = []
    for dim_size, roi in zip(padded_size, roi_size, strict=True):
        if roi == dim_size:
            intervals.append(int(roi))
        else:
            interval = int(roi * (1.0 - overlap))
            intervals.append(interval if interval > 0 else 1)
    return (intervals[0], intervals[1])


def dense_patch_slices_2d(
    padded_size: tuple[int, int],
    roi_size: tuple[int, int],
    scan_interval: tuple[int, int],
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Exact MONAI dense_patch_slices for 2D patches with border-clamped final window."""
    starts: list[list[int]] = []
    for dim in range(2):
        img_s = padded_size[dim]
        patch_s = min(img_s, roi_size[dim])
        interval = scan_interval[dim]
        if interval == 0:
            scan_num = 1
        else:
            num = int(math.ceil(float(img_s) / interval))
            scan_dim = next(
                (d for d in range(num) if d * interval + patch_s >= img_s),
                None,
            )
            scan_num = scan_dim + 1 if scan_dim is not None else 1
        dim_starts: list[int] = []
        for idx in range(scan_num):
            start_idx = idx * interval
            start_idx -= max(start_idx + patch_s - img_s, 0)
            dim_starts.append(start_idx)
        starts.append(dim_starts)

    windows: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for h_start in starts[0]:
        for w_start in starts[1]:
            windows.append(((h_start, h_start + roi_size[0]), (w_start, w_start + roi_size[1])))
    return windows


def pad_and_tile_slice(
    slice_hw: Float32Array,
    roi_size: tuple[int, int] = (256, 256),
    overlap: float = 0.25,
    cval: float = 0.0,
) -> tuple[
    Float32Array,
    tuple[tuple[int, int], tuple[int, int]],
    list[tuple[tuple[int, int], tuple[int, int]]],
]:
    """Pad 2D slice (H, W) with constant cval and enumerate border-clamped windows (S06)."""
    if slice_hw.ndim != 2:
        raise PipelineValidationError(f"Expected 2D slice (H, W), got shape {slice_hw.shape}.")
    orig_h, orig_w = int(slice_hw.shape[0]), int(slice_hw.shape[1])
    diff_h = max(roi_size[0] - orig_h, 0)
    diff_w = max(roi_size[1] - orig_w, 0)
    pad_h = (diff_h // 2, diff_h - diff_h // 2)
    pad_w = (diff_w // 2, diff_w - diff_w // 2)

    if diff_h > 0 or diff_w > 0:
        padded = np.asarray(
            np.pad(
                slice_hw,
                pad_width=(pad_h, pad_w),
                mode="constant",
                constant_values=np.float32(cval),
            ),
            dtype=np.float32,
        )
    else:
        padded = np.asarray(slice_hw, dtype=np.float32)

    padded_size = (int(padded.shape[0]), int(padded.shape[1]))
    scan_interval = compute_scan_interval(padded_size, roi_size, overlap)
    windows = dense_patch_slices_2d(padded_size, roi_size, scan_interval)
    return padded, (pad_h, pad_w), windows


def stitch_and_unpad(
    window_logits: list[tuple[tuple[tuple[int, int], tuple[int, int]], Float32Array]],
    padded_size: tuple[int, int],
    pads: tuple[tuple[int, int], tuple[int, int]],
    orig_size: tuple[int, int],
    num_channels: int = 4,
) -> Float32Array:
    """Blend constant-weight overlapping window logits and crop back to orig_size (S08)."""
    padded_h, padded_w = padded_size
    out = np.zeros((num_channels, padded_h, padded_w), dtype=np.float32)
    count_map = np.zeros((1, padded_h, padded_w), dtype=np.float32)
    for ((h0, h1), (w0, w1)), logits in window_logits:
        if logits.ndim == 4:
            logits_chw = logits[0]
        elif logits.ndim == 3:
            logits_chw = logits
        else:
            raise PipelineValidationError(
                f"Expected logits shape (1,C,H,W) or (C,H,W), got {logits.shape}."
            )
        out[:, h0:h1, w0:w1] += logits_chw.astype(np.float32, copy=False)
        count_map[:, h0:h1, w0:w1] += np.float32(1.0)

    if np.any(count_map == 0.0):
        raise PipelineValidationError("Tiling count_map contains zero-coverage pixels.")
    out = np.asarray(out / count_map, dtype=np.float32)
    pad_h_before = pads[0][0]
    pad_w_before = pads[1][0]
    h_end = pad_h_before + orig_size[0]
    w_end = pad_w_before + orig_size[1]
    return np.asarray(
        out[:, pad_h_before:h_end, pad_w_before:w_end],
        dtype=np.float32,
    )


def softmax_and_argmax(logits_chw: Float32Array) -> tuple[Float32Array, UInt8Array]:
    """Numerically stable channel-wise softmax and lowest-index-wins argmax (S09)."""
    if logits_chw.ndim != 3:
        raise PipelineValidationError(
            f"Expected logits shape (C, H, W), got {logits_chw.shape}."
        )
    shifted = logits_chw - np.max(logits_chw, axis=0, keepdims=True)
    exp_vals = np.exp(shifted).astype(np.float32, copy=False)
    denom = np.sum(exp_vals, axis=0, keepdims=True, dtype=np.float32)
    probs = np.asarray(exp_vals / denom, dtype=np.float32)
    labels = np.asarray(np.argmax(probs, axis=0), dtype=np.uint8)
    return probs, labels


def build_output_header(src_hdr: Any) -> Any:
    """Copy exact NIfTI-1.1 geometry with DT_UINT8 and scl_slope=1, scl_inter=0 (S10)."""
    out_hdr = src_hdr.copy()
    out_hdr.set_data_dtype(np.uint8)
    out_hdr["datatype"] = np.int16(_NIFTI1_DT_UINT8)
    out_hdr["bitpix"] = np.int16(8)
    out_hdr["scl_slope"] = np.float32(1.0)
    out_hdr["scl_inter"] = np.float32(0.0)
    out_hdr["vox_offset"] = np.float32(352.0)
    out_hdr["magic"] = b"n+1\x00"
    out_hdr["qform_code"] = src_hdr["qform_code"]
    out_hdr["sform_code"] = src_hdr["sform_code"]
    out_hdr["quatern_b"] = src_hdr["quatern_b"]
    out_hdr["quatern_c"] = src_hdr["quatern_c"]
    out_hdr["quatern_d"] = src_hdr["quatern_d"]
    out_hdr["qoffset_x"] = src_hdr["qoffset_x"]
    out_hdr["qoffset_y"] = src_hdr["qoffset_y"]
    out_hdr["qoffset_z"] = src_hdr["qoffset_z"]
    out_hdr["srow_x"] = src_hdr["srow_x"]
    out_hdr["srow_y"] = src_hdr["srow_y"]
    out_hdr["srow_z"] = src_hdr["srow_z"]
    out_hdr["pixdim"] = src_hdr["pixdim"]
    out_hdr["xyzt_units"] = src_hdr["xyzt_units"]
    return out_hdr


def write_nifti_atomic(labels: UInt8Array, src_hdr: Any, output_path: Path) -> None:
    """Write NIfTI-1.1 uint8 mask atomically with verification readback (S10_output_nifti)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    name = output_path.name
    if name.endswith(".nii.gz"):
        tmp_path = output_path.with_name(f"{name}.medinfer.tmp.{os.getpid()}.nii.gz")
    elif name.endswith(".nii"):
        tmp_path = output_path.with_name(f"{name}.medinfer.tmp.{os.getpid()}.nii")
    else:
        tmp_path = output_path.with_name(f"{name}.medinfer.tmp.{os.getpid()}.nii")

    out_hdr = build_output_header(src_hdr)
    nifti_cls = cast(Any, nib.nifti1.Nifti1Image)
    out_img = nifti_cls(labels, affine=None, header=out_hdr)
    try:
        nib.save(out_img, str(tmp_path))
        check_img = cast(Any, nib.load(str(tmp_path)))
        check_shape = tuple(int(d) for d in check_img.shape)
        if check_shape != tuple(int(d) for d in labels.shape):
            raise PipelineValidationError(
                f"Atomic readback shape mismatch: expected {labels.shape}, got {check_shape}."
            )
        check_dtype = np.dtype(check_img.header.get_data_dtype())
        if check_dtype != np.dtype(np.uint8):
            raise PipelineValidationError(
                f"Atomic readback dtype mismatch: expected uint8, got {check_dtype}."
            )
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_unet_from_bundle(
    checkpoint_path: Path,
    config_path: Path = DEFAULT_MODEL_CONFIG_PATH,
) -> Any:
    """Instantiate MONAI UNet from bundle inference.json and strictly load model.pt."""
    import torch
    from monai.networks.nets import UNet  # type: ignore[attr-defined]

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    net_cfg = cfg["network_def"]
    model = UNet(
        spatial_dims=int(net_cfg["spatial_dims"]),
        in_channels=int(net_cfg["in_channels"]),
        out_channels=int(net_cfg["out_channels"]),
        channels=tuple(int(c) for c in net_cfg["channels"]),
        strides=tuple(int(s) for s in net_cfg["strides"]),
        num_res_units=int(net_cfg["num_res_units"]),
    )
    raw_state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(raw_state, dict):
        raise PipelineValidationError(
            f"Expected dict checkpoint state_dict, got {type(raw_state)}."
        )
    expected_keys = set(model.state_dict().keys())
    if set(raw_state.keys()) == expected_keys:
        state_dict = raw_state
    elif all(isinstance(k, str) and k.startswith("model.") for k in raw_state) and {
        k[len("model.") :] for k in raw_state
    } == expected_keys:
        state_dict = {k[len("model.") :]: v for k, v in raw_state.items()}
    else:
        missing = sorted(expected_keys - set(raw_state.keys()))
        unexpected = sorted(set(raw_state.keys()) - expected_keys)
        raise PipelineValidationError(
            f"Checkpoint keys do not match UNet state_dict: missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}"
        )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _build_ort_options(knobs: OrtKnobs) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = knobs.intra_op_num_threads
    opts.inter_op_num_threads = knobs.inter_op_num_threads
    opts.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
        if knobs.execution_mode == "sequential"
        else ort.ExecutionMode.ORT_PARALLEL
    )
    opt_map = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    opts.graph_optimization_level = opt_map[knobs.graph_optimization_level]
    opts.enable_cpu_mem_arena = knobs.enable_cpu_mem_arena
    opts.enable_mem_pattern = knobs.enable_mem_pattern
    opts.add_session_config_entry(
        "session.intra_op.allow_spinning", "1" if knobs.intra_op_allow_spinning else "0"
    )
    opts.add_session_config_entry(
        "session.inter_op.allow_spinning", "1" if knobs.inter_op_allow_spinning else "0"
    )
    return opts


class OrtPredictor:
    """Wrapper holding an explicit-knob ONNX Runtime CPU session and DLL provenance."""

    def __init__(
        self,
        model_path: Path,
        knobs: OrtKnobs,
        dll_path: Path | None = None,
        expected_dll_sha256: str | None = None,
        input_name: str = "input",
        output_name: str = "logits",
    ) -> None:
        verified_dll, actual_dll_sha = verify_ort_dll(dll_path, expected_dll_sha256)
        import onnxruntime as ort

        loaded_dll = (Path(ort.__file__).resolve().parent / "capi" / "onnxruntime.dll").resolve()
        if loaded_dll != verified_dll:
            raise PipelineValidationError(
                f"ORT loaded DLL ({loaded_dll}) differs from verified DLL ({verified_dll})."
            )

        self.dll_path = verified_dll
        self.dll_sha256 = actual_dll_sha
        version_parts = str(ort.__version__).split(".")
        self.ort_api_minor = int(version_parts[1]) if len(version_parts) > 1 else 0
        self.input_name = input_name
        self.output_name = output_name
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=_build_ort_options(knobs),
            providers=["CPUExecutionProvider"],
        )
        providers = list(self.session.get_providers())
        self.execution_provider = providers[0] if providers else "unknown"
        if self.execution_provider != "CPUExecutionProvider":
            raise PipelineValidationError(
                f"Expected CPUExecutionProvider, got {providers}."
            )

    def predict(self, tensor_nchw: Float32Array) -> Float32Array:
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: np.ascontiguousarray(tensor_nchw, dtype=np.float32)},
        )
        return np.asarray(outputs[0], dtype=np.float32)


class TorchPredictor:
    """Wrapper holding the MONAI PyTorch reference UNet (CPU)."""

    def __init__(
        self,
        checkpoint_path: Path,
        config_path: Path = DEFAULT_MODEL_CONFIG_PATH,
    ) -> None:
        import torch

        self._torch = torch
        self.model = load_unet_from_bundle(checkpoint_path, config_path)
        self.execution_provider = "PyTorchCPU"

    def predict(self, tensor_nchw: Float32Array) -> Float32Array:
        with self._torch.no_grad():
            inp = self._torch.from_numpy(np.ascontiguousarray(tensor_nchw, dtype=np.float32))
            out = self.model(inp)
            return np.asarray(out.cpu().numpy(), dtype=np.float32)


def _save_stage_array(save_dir: Path, name: str, arr: npt.NDArray[Any]) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / f"{name}.npy", arr)


def _infer_single_volume_3d(
    vol_ijk: Float32Array,
    predictor_fn: Callable[[Float32Array], Float32Array],
    config: PipelineConfig,
    save_stages_dir: Path | None,
    frame_index: int,
) -> tuple[UInt8Array, int, int, int, int, int, int]:
    """Run S03..S09 on a single 3D volume (I, J, K). Returns (labels, timings..., counts)."""
    orig_h = int(vol_ijk.shape[0])
    orig_w = int(vol_ijk.shape[1])
    num_slices = int(vol_ijk.shape[2])

    t_pre0 = _now_ns()
    # S03_channel_first -> (1, I, J, K)
    vol_cijk = vol_ijk[np.newaxis, ...]
    # S04_scale_intensity (global volume float32)
    scaled_cijk = scale_intensity(vol_cijk, minv=0.0, maxv=1.0)
    scaled_ijk = scaled_cijk[0]
    t_pre_ns = _now_ns() - t_pre0

    if save_stages_dir is not None and frame_index == 0:
        _save_stage_array(save_stages_dir, "S04_scale_intensity", scaled_ijk)

    labels_ijk = np.zeros((orig_h, orig_w, num_slices), dtype=np.uint8)
    tile_ns = 0
    ort_ns = 0
    post_ns = 0
    num_windows = 0

    for k in range(num_slices):
        # S05_slice_extract
        t0 = _now_ns()
        slice_hw = np.asarray(scaled_ijk[:, :, k], dtype=np.float32)
        if save_stages_dir is not None and frame_index == 0 and k == 0:
            _save_stage_array(save_stages_dir, "S05_slice_0", slice_hw)
        # S06_pad_and_tile
        padded_hw, pads, windows = pad_and_tile_slice(
            slice_hw, roi_size=config.roi_size, overlap=config.overlap, cval=config.cval
        )
        tile_ns += _now_ns() - t0
        num_windows += len(windows)

        window_outputs: list[tuple[tuple[tuple[int, int], tuple[int, int]], Float32Array]] = []
        for win_idx, ((h0, h1), (w0, w1)) in enumerate(windows):
            t_t0 = _now_ns()
            tile_nchw = np.ascontiguousarray(padded_hw[h0:h1, w0:w1][np.newaxis, np.newaxis, :, :])
            tile_ns += _now_ns() - t_t0
            if save_stages_dir is not None and frame_index == 0 and k == 0 and win_idx == 0:
                _save_stage_array(save_stages_dir, "S06_tile_0", tile_nchw)

            # S07_ort_logits
            t_o0 = _now_ns()
            logits = predictor_fn(tile_nchw)
            ort_ns += _now_ns() - t_o0
            if save_stages_dir is not None and frame_index == 0 and k == 0 and win_idx == 0:
                _save_stage_array(save_stages_dir, "S07_logits_0", logits)

            window_outputs.append((((h0, h1), (w0, w1)), logits))

        # S08_stitch_unpad
        t_s0 = _now_ns()
        stitched_chw = stitch_and_unpad(
            window_outputs,
            padded_size=(int(padded_hw.shape[0]), int(padded_hw.shape[1])),
            pads=pads,
            orig_size=(orig_h, orig_w),
            num_channels=len(CLASS_NAMES),
        )
        tile_ns += _now_ns() - t_s0
        if save_stages_dir is not None and frame_index == 0 and k == 0:
            _save_stage_array(save_stages_dir, "S08_stitched_logits_0", stitched_chw)

        # S09_softmax_argmax
        t_p0 = _now_ns()
        probs_chw, slice_labels = softmax_and_argmax(stitched_chw)
        post_ns += _now_ns() - t_p0
        if save_stages_dir is not None and frame_index == 0 and k == 0:
            _save_stage_array(save_stages_dir, "S09_softmax_0", probs_chw)
            _save_stage_array(save_stages_dir, "S09_labels_0", slice_labels)

        labels_ijk[:, :, k] = slice_labels

    return labels_ijk, t_pre_ns, tile_ns, ort_ns, post_ns, num_slices, num_windows


def create_predictor(config: PipelineConfig) -> OrtPredictor | TorchPredictor:
    """Create the configured predictor session (ORT or PyTorch)."""
    if config.arm == "py-ort":
        return OrtPredictor(
            model_path=config.model_path,
            knobs=config.ort_knobs,
            dll_path=config.ort_dll_path,
            expected_dll_sha256=config.expected_ort_dll_sha256,
            input_name=config.input_name,
            output_name=config.output_name,
        )
    return TorchPredictor(
        checkpoint_path=config.model_path,
        config_path=config.model_config_path,
    )


def run_pipeline(
    input_path: Path,
    config: PipelineConfig,
    output_path: Path | None = None,
    save_stages_dir: Path | None = None,
    predictor: OrtPredictor | TorchPredictor | None = None,
) -> RunResult:
    """Execute the full 10-stage pipeline on a 3D or 4D NIfTI-1.1 input."""
    t_total0 = _now_ns()
    active_predictor = predictor if predictor is not None else create_predictor(config)

    # S01_header
    t_read0 = _now_ns()
    img = cast(Any, nib.load(str(input_path)))
    header = validate_nifti1_header(img)
    read_ns = _now_ns() - t_read0

    if save_stages_dir is not None:
        save_stages_dir.mkdir(parents=True, exist_ok=True)
        with (save_stages_dir / "S01_header.json").open("w", encoding="utf-8") as handle:
            json.dump(header.to_dict(), handle, indent=2)

    decode_ns = 0
    pre_ns = 0
    tile_ns = 0
    ort_ns = 0
    post_ns = 0
    total_slices = 0
    total_windows = 0

    if header.ndim == 3:
        t_dec0 = _now_ns()
        vol_ijk = _decode_array_scaled(img.dataobj[:])
        decode_ns += _now_ns() - t_dec0
        if save_stages_dir is not None:
            _save_stage_array(save_stages_dir, "S02_decode", vol_ijk)
        labels, f_pre, f_tile, f_ort, f_post, f_slices, f_wins = _infer_single_volume_3d(
            vol_ijk, active_predictor.predict, config, save_stages_dir, frame_index=0
        )
        pre_ns += f_pre
        tile_ns += f_tile
        ort_ns += f_ort
        post_ns += f_post
        total_slices += f_slices
        total_windows += f_wins
        num_frames = 1
    else:
        num_frames = header.shape[3]
        labels = np.zeros(header.shape, dtype=np.uint8)
        if config.streaming:
            for t in range(num_frames):
                t_dec0 = _now_ns()
                frame_ijk = _decode_array_scaled(img.dataobj[..., t])
                decode_ns += _now_ns() - t_dec0
                if save_stages_dir is not None and t == 0:
                    _save_stage_array(save_stages_dir, "S02_decode", frame_ijk)
                frame_labels, f_pre, f_tile, f_ort, f_post, f_slices, f_wins = (
                    _infer_single_volume_3d(
                        frame_ijk, active_predictor.predict, config, save_stages_dir, frame_index=t
                    )
                )
                labels[..., t] = frame_labels
                pre_ns += f_pre
                tile_ns += f_tile
                ort_ns += f_ort
                post_ns += f_post
                total_slices += f_slices
                total_windows += f_wins
        else:
            t_dec0 = _now_ns()
            vol_ijkt = _decode_array_scaled(img.dataobj[:])
            decode_ns += _now_ns() - t_dec0
            if save_stages_dir is not None:
                _save_stage_array(save_stages_dir, "S02_decode", vol_ijkt[..., 0])
            for t in range(num_frames):
                frame_labels, f_pre, f_tile, f_ort, f_post, f_slices, f_wins = (
                    _infer_single_volume_3d(
                        vol_ijkt[..., t],
                        active_predictor.predict,
                        config,
                        save_stages_dir,
                        frame_index=t,
                    )
                )
                labels[..., t] = frame_labels
                pre_ns += f_pre
                tile_ns += f_tile
                ort_ns += f_ort
                post_ns += f_post
                total_slices += f_slices
                total_windows += f_wins

    if save_stages_dir is not None:
        _save_stage_array(save_stages_dir, "S09_labels", labels)

    # S10_output_nifti
    write_ns = 0
    if output_path is not None:
        t_w0 = _now_ns()
        write_nifti_atomic(labels, img.header, output_path)
        write_ns = _now_ns() - t_w0

    total_ns = _now_ns() - t_total0
    timings = StageTimings(
        read_us=_ns_to_us(read_ns),
        decode_us=_ns_to_us(decode_ns),
        pre_us=_ns_to_us(pre_ns),
        tile_us=_ns_to_us(tile_ns),
        ort_us=_ns_to_us(ort_ns),
        post_us=_ns_to_us(post_ns),
        write_us=_ns_to_us(write_ns),
        total_us=_ns_to_us(total_ns),
        num_slices=total_slices,
        num_windows=total_windows,
        num_frames=num_frames,
    )

    if isinstance(active_predictor, OrtPredictor):
        ort_dll_path = str(active_predictor.dll_path)
        ort_dll_sha256 = active_predictor.dll_sha256
        ort_api_minor = active_predictor.ort_api_minor
        exec_provider = active_predictor.execution_provider
    else:
        ort_dll_path = ""
        ort_dll_sha256 = ""
        ort_api_minor = 0
        exec_provider = active_predictor.execution_provider

    provenance = ProvenanceRecord(
        schema_version="1.0",
        arm="PY-ORT" if config.arm == "py-ort" else "PY-TORCH",
        git_commit=get_git_commit(),
        model_path=str(config.model_path.resolve()),
        model_sha256=sha256_file(config.model_path),
        ort_dll_path=ort_dll_path,
        ort_dll_sha256=ort_dll_sha256,
        ort_api_minor=ort_api_minor,
        execution_provider=exec_provider,
        ort_knobs=config.ort_knobs.to_dict(),
        input_sha256=sha256_file(input_path),
    )

    return RunResult(
        labels=labels,
        header=header,
        timings=timings,
        provenance=provenance,
        output_path=output_path,
    )
