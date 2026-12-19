"""Stretch S2: INT8 dynamic quantization ablation for ventricular_short_axis_3label.

Quantizes models/ventricular_short_axis_3label.onnx using onnxruntime.quantization.quantize_dynamic
(weights QInt8 / QUInt8), measures file size reduction, latency via medinfer.exe, and exact
voxel/logit/Dice delta against the FP32 model on synthetic cardiac-like phantoms.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
FP32_MODEL = ROOT / "models" / "ventricular_short_axis_3label.onnx"
INT8_MODEL = ROOT / "models" / "ventricular_short_axis_3label_int8_dyn.onnx"
MEDINFER_EXE = ROOT / "target" / "release" / "medinfer.exe"
ORT_DLL = ROOT / ".venv" / "Lib" / "site-packages" / "onnxruntime" / "capi" / "onnxruntime.dll"
EXPECTED_DLL_SHA256 = "7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_rust_timed(
    model: Path, in_path: Path, out_mask: Path, stages_dir: Path, reps: int = 5
) -> tuple[float, dict[str, float]]:
    wall_ms: list[float] = []
    ort_ms: list[float] = []
    for r in range(reps):
        tjson = stages_dir / f"timing_{r}.json"
        cmd = [
            str(MEDINFER_EXE),
            "infer",
            "--model",
            str(model),
            "--ort-dll",
            str(ORT_DLL),
            "--expected-dll-sha256",
            EXPECTED_DLL_SHA256,
            "--input",
            str(in_path),
            "--output",
            str(out_mask),
            "--intra-threads",
            "4",
            "--spinning",
            "0",
            "--timing-json",
            str(tjson),
        ]
        if r == 0:
            cmd.extend(["--save-stages-dir", str(stages_dir)])
        t0 = time.perf_counter_ns()
        res = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        if res.returncode != 0:
            raise RuntimeError(f"medinfer failed on {model.name}: {res.stderr}")
        wall_ms.append(elapsed_ms)
        ort_ms.append(json.loads(tjson.read_text())["ort_us"] / 1000.0)
    return float(np.median(wall_ms)), {"ort_ms_median": float(np.median(ort_ms))}


def per_class_dice(ref: np.ndarray, cand: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for c in range(4):
        r = ref == c
        k = cand == c
        denom = int(r.sum() + k.sum())
        out[str(c)] = None if denom == 0 else float(2.0 * np.logical_and(r, k).sum() / denom)
    return out


def main() -> int:
    out_dir = ROOT / "artifacts" / "s2_quantization"
    out_dir.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(FP32_MODEL),
        model_output=str(INT8_MODEL),
        weight_type=QuantType.QUInt8,
    )
    fp32_bytes = FP32_MODEL.stat().st_size
    int8_bytes = INT8_MODEL.stat().st_size
    size_ratio = int8_bytes / fp32_bytes

    cases = []
    for fname in ["sa_192x224x6.nii.gz", "sa_256x256x4.nii.gz", "sa_320x280x4.nii.gz"]:
        in_path = ROOT / "tests" / "fixtures" / "synthetic" / fname
        cdir = out_dir / fname.replace(".nii.gz", "")
        fp_dir = cdir / "fp32"
        q8_dir = cdir / "int8"
        fp_dir.mkdir(parents=True, exist_ok=True)
        q8_dir.mkdir(parents=True, exist_ok=True)
        fp_mask = fp_dir / "mask.nii.gz"
        q8_mask = q8_dir / "mask.nii.gz"

        fp_wall, fp_ort = run_rust_timed(FP32_MODEL, in_path, fp_mask, fp_dir, reps=5)
        q8_wall, q8_ort = run_rust_timed(INT8_MODEL, in_path, q8_mask, q8_dir, reps=5)

        fp_lbl = np.asarray(nib.load(str(fp_mask)).dataobj, dtype=np.uint8)
        q8_lbl = np.asarray(nib.load(str(q8_mask)).dataobj, dtype=np.uint8)
        fp_log = np.fromfile(fp_dir / "S07_logits_0.f32", dtype="<f4")
        q8_log = np.fromfile(q8_dir / "S07_logits_0.f32", dtype="<f4")
        diff = np.abs(fp_log - q8_log)
        mismatched = int(np.sum(fp_lbl != q8_lbl))

        cases.append(
            {
                "volume": fname,
                "fp32_wall_ms_median": fp_wall,
                "int8_wall_ms_median": q8_wall,
                "fp32_ort_ms_median": fp_ort["ort_ms_median"],
                "int8_ort_ms_median": q8_ort["ort_ms_median"],
                "ort_speedup_fp32_over_int8": (
                    fp_ort["ort_ms_median"] / max(q8_ort["ort_ms_median"], 1e-6)
                ),
                "s07_max_abs_diff": float(np.max(diff)),
                "s07_mean_abs_diff": float(np.mean(diff)),
                "mismatched_voxels": mismatched,
                "total_voxels": int(fp_lbl.size),
                "agreement_fraction": float((fp_lbl.size - mismatched) / fp_lbl.size),
                "per_class_dice": per_class_dice(fp_lbl, q8_lbl),
            }
        )

    report = {
        "method": "onnxruntime.quantization.quantize_dynamic (QuantType.QUInt8)",
        "fp32_bytes": fp32_bytes,
        "int8_bytes": int8_bytes,
        "size_ratio_int8_over_fp32": size_ratio,
        "int8_sha256": sha256_file(INT8_MODEL),
        "cases": cases,
    }
    rpath = out_dir / "s2_quantization_report.json"
    rpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
