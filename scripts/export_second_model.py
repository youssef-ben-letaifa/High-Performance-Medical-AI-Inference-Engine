"""Stretch S1: Export and validate a second 2D segmentation architecture via declarative ModelSpec.

Uses MONAI BasicUNet 2D with seeded random weights (runtime generality proof only, not clinically
trained), Z-score normalization, roi_size=[128, 128], 5 output classes, and non-default tensor
names ("image" -> "segmentation_logits").
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import onnx
import onnxruntime as ort
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import BasicUNet

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "configs" / "models" / "synthetic_basicunet_128_zscore_5cls.json"
OUT_ONNX = ROOT / "models" / "synthetic_basicunet_128_zscore_5cls.onnx"
MEDINFER_EXE = ROOT / "target" / "release" / "medinfer.exe"
ORT_DLL = ROOT / ".venv" / "Lib" / "site-packages" / "onnxruntime" / "capi" / "onnxruntime.dll"
EXPECTED_DLL_SHA256 = "7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def zscore_3d(arr: np.ndarray) -> np.ndarray:
    f64 = arr.astype(np.float64)
    mean = float(np.mean(f64))
    std = float(np.std(f64, ddof=0))
    if std == 0.0 or not np.isfinite(std):
        return (arr * np.float32(0.0)).astype(np.float32)
    return ((f64 - mean) / std).astype(np.float32)


def main() -> int:
    OUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261219)
    model = BasicUNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=5,
        features=(8, 16, 32, 64, 128, 8),
    )
    model.eval()

    dummy = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(OUT_ONNX),
        input_names=["image"],
        output_names=["segmentation_logits"],
        opset_version=17,
        dynamo=False,
    )
    onnx_model = onnx.load(str(OUT_ONNX))
    onnx.checker.check_model(onnx_model)
    onnx.shape_inference.infer_shapes(onnx_model)
    onnx_sha = sha256_file(OUT_ONNX)

    # Run Python ORT reference on sa_192x224x6.nii.gz (triggers both padding and tiling for 128 ROI)
    in_path = ROOT / "tests" / "fixtures" / "synthetic" / "sa_192x224x6.nii.gz"
    out_dir = ROOT / "artifacts" / "s1_generality"
    out_dir.mkdir(parents=True, exist_ok=True)
    py_mask_path = out_dir / "py_basicunet_mask.nii.gz"
    rs_mask_path = out_dir / "rs_basicunet_mask.nii.gz"

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(OUT_ONNX), sess_options=so, providers=["CPUExecutionProvider"])

    img = nib.load(str(in_path))
    vol = np.asarray(img.dataobj, dtype=np.float32)
    normed = zscore_3d(vol)
    py_labels = np.zeros(vol.shape, dtype=np.uint8)

    def predict(patch: torch.Tensor) -> torch.Tensor:
        out = sess.run(
            ["segmentation_logits"],
            {"image": np.ascontiguousarray(patch.numpy(), dtype=np.float32)},
        )[0]
        return torch.from_numpy(np.asarray(out, dtype=np.float32))

    for k in range(vol.shape[2]):
        sl = torch.from_numpy(normed[:, :, k][np.newaxis, np.newaxis, :, :])
        logits = sliding_window_inference(
            sl,
            roi_size=(128, 128),
            sw_batch_size=1,
            predictor=predict,
            overlap=0.25,
            mode="constant",
            padding_mode="constant",
            cval=0.0,
        )[0].numpy()
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex, axis=0, keepdims=True)
        py_labels[:, :, k] = np.argmax(probs, axis=0).astype(np.uint8)

    nib.save(nib.Nifti1Image(py_labels, img.affine, img.header.copy()), str(py_mask_path))

    # Run Rust CLI strictly via --model-spec
    res = subprocess.run(
        [
            str(MEDINFER_EXE),
            "infer",
            "--model",
            str(OUT_ONNX),
            "--model-spec",
            str(SPEC_PATH),
            "--ort-dll",
            str(ORT_DLL),
            "--expected-dll-sha256",
            EXPECTED_DLL_SHA256,
            "--input",
            str(in_path),
            "--output",
            str(rs_mask_path),
            "--intra-threads",
            "4",
            "--spinning",
            "0",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        print("RS BasicUNet failed:", res.stderr, file=sys.stderr)
        return 1

    rs_img = nib.load(str(rs_mask_path))
    rs_labels = np.asarray(rs_img.dataobj, dtype=np.uint8)
    mismatched = int(np.sum(py_labels != rs_labels))
    affine_diff = float(np.max(np.abs(np.asarray(img.affine) - np.asarray(rs_img.affine))))
    class_counts = {str(c): int(np.sum(rs_labels == c)) for c in range(5)}

    report = {
        "model": "synthetic_basicunet_128_zscore_5cls",
        "architecture": "MONAI BasicUNet 2D (features=(8,16,32,64,128,8), seeded random weights)",
        "model_bytes": OUT_ONNX.stat().st_size,
        "model_sha256": onnx_sha,
        "spec_path": str(SPEC_PATH.relative_to(ROOT)),
        "input_volume": "sa_192x224x6.nii.gz",
        "normalization": "z_score",
        "roi_size": [128, 128],
        "out_channels": 5,
        "tensor_names": {"input": "image", "output": "segmentation_logits"},
        "total_voxels": int(py_labels.size),
        "mismatched_voxels": mismatched,
        "agreement_fraction": float((py_labels.size - mismatched) / py_labels.size),
        "affine_max_abs_diff": affine_diff,
        "rust_class_counts": class_counts,
        "pass": bool(mismatched == 0 and affine_diff <= 1e-5),
    }
    report_path = out_dir / "s1_generality_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
