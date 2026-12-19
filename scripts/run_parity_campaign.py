"""Phase 6 parity campaign: all 10 stages (RS-ORT-B vs PY-ORT vs PY-TORCH) + E8 CLI robustness."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
MEDINFER_EXE = ROOT / "target" / "release" / "medinfer.exe"
ORT_DLL = ROOT / ".venv" / "Lib" / "site-packages" / "onnxruntime" / "capi" / "onnxruntime.dll"
ORT_DLL_SHA256 = "7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952"
ONNX_MODEL = ROOT / "models" / "ventricular_short_axis_3label.onnx"
PT_MODEL = ROOT / "models" / "ventricular_short_axis_3label" / "models" / "model.pt"

SYNTH_VOLUMES = [
    ("sa_192x224x6.nii.gz", False, False),
    ("sa_256x256x4.nii.gz", False, False),
    ("sa_320x280x4.nii.gz", False, False),
    ("sa_constant_128x128x3.nii.gz", True, False),
    ("sa_cine_256x256x4x4.nii.gz", False, True),
    ("sa_cine_256x256x4x12.nii.gz", False, True),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)


def compare_arrays(py_arr: np.ndarray, rs_raw_f32: Path) -> dict[str, float]:
    rs_arr = np.fromfile(rs_raw_f32, dtype="<f4").reshape(py_arr.shape)
    diff = np.abs(py_arr.astype(np.float32) - rs_arr)
    return {
        "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
        "mean_abs_diff": float(np.mean(diff)) if diff.size else 0.0,
    }


def per_class_dice(
    ref: np.ndarray, cand: np.ndarray, num_classes: int = 4
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for c in range(num_classes):
        r = ref == c
        k = cand == c
        denom = int(r.sum() + k.sum())
        if denom == 0:
            out[str(c)] = None
        else:
            out[str(c)] = float(2.0 * np.logical_and(r, k).sum() / denom)
    return out


def main() -> int:
    if not MEDINFER_EXE.exists():
        print(f"ERROR: missing {MEDINFER_EXE}", file=sys.stderr)
        return 1

    out_root = ROOT / "artifacts" / "parity"
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    tier_a_limit = 1.0e-5
    tier_b_limit = 0.0191783905
    stage_tol = 1.0e-6
    geom_tol = 1.0e-5

    for fname, is_degenerate, is_4d in SYNTH_VOLUMES:
        in_path = ROOT / "tests" / "fixtures" / "synthetic" / fname
        case_dir = out_root / fname.replace(".nii.gz", "")
        py_stages = case_dir / "py_ort_stages"
        rs_stages = case_dir / "rs_ort_stages"
        py_mask = case_dir / "py_ort_mask.nii.gz"
        rs_mask = case_dir / "rs_ort_mask.nii.gz"
        py_stages.mkdir(parents=True, exist_ok=True)
        rs_stages.mkdir(parents=True, exist_ok=True)

        # Run PY-ORT
        py_cmd = [
            str(VENV_PY),
            "-m",
            "medinfer_ref.cli",
            "infer",
            "--arm",
            "py-ort",
            "--model",
            str(ONNX_MODEL),
            "--ort-dll",
            str(ORT_DLL),
            "--expected-ort-dll-sha256",
            ORT_DLL_SHA256,
            "--input",
            str(in_path),
            "--output",
            str(py_mask),
            "--intra-threads",
            "4",
            "--spinning",
            "0",
            "--save-stages-dir",
            str(py_stages),
        ]
        if is_4d:
            py_cmd.append("--streaming")
        env = {"PYTHONPATH": str(ROOT / "python_reference")}
        import os

        full_env = {**os.environ, **env}
        py_res = subprocess.run(py_cmd, cwd=ROOT, text=True, capture_output=True, env=full_env)
        if py_res.returncode != 0:
            print(f"PY-ORT failed on {fname}: {py_res.stderr}", file=sys.stderr)
            return 1

        # Run RS-ORT-B
        rs_cmd = [
            str(MEDINFER_EXE),
            "infer",
            "--arm",
            "RS-ORT-B",
            "--model",
            str(ONNX_MODEL),
            "--ort-dll",
            str(ORT_DLL),
            "--expected-dll-sha256",
            ORT_DLL_SHA256,
            "--input",
            str(in_path),
            "--output",
            str(rs_mask),
            "--intra-threads",
            "4",
            "--spinning",
            "0",
            "--save-stages-dir",
            str(rs_stages),
        ]
        if is_4d:
            rs_cmd.append("--streaming")
        rs_res = run_cmd(rs_cmd)
        if rs_res.returncode != 0:
            print(f"RS-ORT-B failed on {fname}: {rs_res.stderr}", file=sys.stderr)
            return 1

        # Stage-wise numeric comparisons
        stage_checks: dict[str, dict[str, float]] = {}
        for sname in [
            "S04_scale_intensity",
            "S05_slice_0",
            "S06_tile_0",
            "S07_logits_0",
            "S08_stitched_logits_0",
        ]:
            py_npy = py_stages / f"{sname}.npy"
            rs_f32 = rs_stages / f"{sname}.f32"
            stage_checks[sname] = compare_arrays(np.load(py_npy), rs_f32)

        # S10 mask & geometry comparison
        in_img = nib.load(str(in_path))
        py_img = nib.load(str(py_mask))
        rs_img = nib.load(str(rs_mask))
        py_lbl = np.asarray(py_img.dataobj, dtype=np.uint8)
        rs_lbl = np.asarray(rs_img.dataobj, dtype=np.uint8)
        total_vox = int(py_lbl.size)
        mismatched = int(np.sum(py_lbl != rs_lbl))
        affine_diff = float(np.max(np.abs(np.asarray(in_img.affine) - np.asarray(rs_img.affine))))
        hdr_match = bool(
            int(py_img.header["qform_code"]) == int(rs_img.header["qform_code"])
            and int(py_img.header["sform_code"]) == int(rs_img.header["sform_code"])
            and int(py_img.header["xyzt_units"]) == int(rs_img.header["xyzt_units"])
            and np.allclose(py_img.header["pixdim"][1:4], rs_img.header["pixdim"][1:4], atol=1e-6)
            and tuple(py_img.shape) == tuple(rs_img.shape) == tuple(in_img.shape)
        )

        # Optional PY-TORCH comparison on 3D volumes
        torch_cmp: dict[str, Any] | None = None
        if not is_4d:
            pt_stages = case_dir / "py_torch_stages"
            pt_mask = case_dir / "py_torch_mask.nii.gz"
            pt_stages.mkdir(parents=True, exist_ok=True)
            pt_cmd = [
                str(VENV_PY),
                "-m",
                "medinfer_ref.cli",
                "infer",
                "--arm",
                "py-torch",
                "--model",
                str(PT_MODEL),
                "--input",
                str(in_path),
                "--output",
                str(pt_mask),
                "--save-stages-dir",
                str(pt_stages),
            ]
            pt_res = subprocess.run(pt_cmd, cwd=ROOT, text=True, capture_output=True, env=full_env)
            if pt_res.returncode == 0:
                pt_logits = np.load(pt_stages / "S07_logits_0.npy")
                rs_logits = np.fromfile(
                    rs_stages / "S07_logits_0.f32", dtype="<f4"
                ).reshape(pt_logits.shape)
                pt_lbl = np.asarray(nib.load(str(pt_mask)).dataobj, dtype=np.uint8)
                pt_mismatch = int(np.sum(pt_lbl != rs_lbl))
                # Logit margin on first slice for any flips
                s08_shape = np.load(py_stages / "S08_stitched_logits_0.npy").shape
                stitched_rs = np.fromfile(
                    rs_stages / "S08_stitched_logits_0.f32", dtype="<f4"
                ).reshape(s08_shape)
                torch_cmp = {
                    "s07_max_abs_diff": float(np.max(np.abs(pt_logits - rs_logits))),
                    "s07_mean_abs_diff": float(np.mean(np.abs(pt_logits - rs_logits))),
                    "mask_mismatched_voxels": pt_mismatch,
                    "mask_agreement": float((total_vox - pt_mismatch) / total_vox),
                    "dice_vs_torch": per_class_dice(pt_lbl, rs_lbl),
                    "min_logit_margin_slice0": float(
                        np.min(np.sort(stitched_rs, axis=0)[-1] - np.sort(stitched_rs, axis=0)[-2])
                    ),
                }

        s04_ok = stage_checks["S04_scale_intensity"]["max_abs_diff"] <= stage_tol
        s06_ok = stage_checks["S06_tile_0"]["max_abs_diff"] <= stage_tol
        s07_ok = stage_checks["S07_logits_0"]["max_abs_diff"] <= tier_a_limit
        s08_ok = stage_checks["S08_stitched_logits_0"]["max_abs_diff"] <= tier_a_limit
        s10_ok = hdr_match and affine_diff <= geom_tol and mismatched == 0

        results.append(
            {
                "volume": fname,
                "is_4d": is_4d,
                "is_degenerate": is_degenerate,
                "total_voxels": total_vox,
                "ort_mask_mismatched": mismatched,
                "ort_mask_agreement": float((total_vox - mismatched) / total_vox),
                "ort_dice": per_class_dice(py_lbl, rs_lbl),
                "hdr_match": hdr_match,
                "affine_max_abs_diff": affine_diff,
                "stages": stage_checks,
                "vs_torch": torch_cmp,
                "pass_tier_a": bool(s04_ok and s06_ok and s07_ok and s08_ok and s10_ok),
            }
        )
        print(
            f"[PARITY] {fname}: S04={stage_checks['S04_scale_intensity']['max_abs_diff']:.2e} "
            f"S07={stage_checks['S07_logits_0']['max_abs_diff']:.2e} "
            f"S08={stage_checks['S08_stitched_logits_0']['max_abs_diff']:.2e} "
            f"mismatched={mismatched}/{total_vox} hdr={hdr_match} pass={results[-1]['pass_tier_a']}"
        )

    # E8 CLI robustness on all 13 hostile fixtures
    hostile_path = ROOT / "tests" / "fixtures" / "hostile" / "hostile_manifest.json"
    hostile_manifest = json.loads(hostile_path.read_text())
    e8_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for entry in hostile_manifest["files"]:
            fname_h = entry["file"]
            bad_in = ROOT / "tests" / "fixtures" / "hostile" / fname_h
            bad_out = tmp_path / f"out_{fname_h}.nii.gz"
            res = run_cmd(
                [
                    str(MEDINFER_EXE),
                    "infer",
                    "--model",
                    str(ONNX_MODEL),
                    "--ort-dll",
                    str(ORT_DLL),
                    "--expected-dll-sha256",
                    ORT_DLL_SHA256,
                    "--input",
                    str(bad_in),
                    "--output",
                    str(bad_out),
                ]
            )
            partial_exists = bad_out.exists() or any(tmp_path.glob(".medinfer.tmp.*"))
            ok = (res.returncode != 0) and (not partial_exists)
            e8_results.append(
                {
                    "filename": fname_h,
                    "returncode": res.returncode,
                    "partial_output": partial_exists,
                    "stderr_first_line": (res.stderr.strip().splitlines() or [""])[0][:140],
                    "pass": ok,
                }
            )
    # Also test missing input path and wrong DLL SHA-256
    with tempfile.TemporaryDirectory() as tmp:
        bad_out = Path(tmp) / "missing_out.nii.gz"
        r_miss = run_cmd(
            [
                str(MEDINFER_EXE),
                "infer",
                "--model",
                str(ONNX_MODEL),
                "--ort-dll",
                str(ORT_DLL),
                "--expected-dll-sha256",
                ORT_DLL_SHA256,
                "--input",
                str(Path(tmp) / "does_not_exist.nii.gz"),
                "--output",
                str(bad_out),
            ]
        )
        e8_results.append(
            {
                "filename": "<missing_file>",
                "returncode": r_miss.returncode,
                "partial_output": bad_out.exists(),
                "stderr_first_line": (r_miss.stderr.strip().splitlines() or [""])[0][:140],
                "pass": r_miss.returncode != 0 and not bad_out.exists(),
            }
        )
        r_dll = run_cmd(
            [
                str(MEDINFER_EXE),
                "infer",
                "--model",
                str(ONNX_MODEL),
                "--ort-dll",
                str(ORT_DLL),
                "--expected-dll-sha256",
                "0" * 64,
                "--input",
                str(ROOT / "tests" / "fixtures" / "synthetic" / "sa_256x256x4.nii.gz"),
                "--output",
                str(bad_out),
            ]
        )
        e8_results.append(
            {
                "filename": "<wrong_dll_sha256>",
                "returncode": r_dll.returncode,
                "partial_output": bad_out.exists(),
                "stderr_first_line": (r_dll.stderr.strip().splitlines() or [""])[0][:140],
                "pass": r_dll.returncode != 0 and not bad_out.exists(),
            }
        )

    all_parity_pass = all(r["pass_tier_a"] for r in results)
    all_e8_pass = all(r["pass"] for r in e8_results)
    payload = {
        "tolerances": {
            "tier_a_max_abs_diff": tier_a_limit,
            "tier_b_non_degenerate_max_abs_diff": tier_b_limit,
            "stage_tol": stage_tol,
            "geom_tol": geom_tol,
        },
        "parity_volumes": results,
        "e8_cli_robustness": e8_results,
        "real_cohort_acdc": "NOT RUN (no external dataset provided in data/)",
        "all_parity_pass": all_parity_pass,
        "all_e8_pass": all_e8_pass,
    }
    report_json = ROOT / "artifacts" / "parity_results.json"
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_json} (sha256={sha256_file(report_json)})")
    print(f"all_parity_pass={all_parity_pass}, all_e8_pass={all_e8_pass}")
    return 0 if (all_parity_pass and all_e8_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
