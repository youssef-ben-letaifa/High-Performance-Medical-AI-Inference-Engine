#!/usr/bin/env python3
"""Deterministic oracle fixture generator for MedInfer-RS (Phase 3 W-Oracle).

Generates:
  - tests/fixtures/geometry/   : 12 NIfTI-1.1 geometry/dtype/scaling volumes + geometry_expected.json
  - tests/fixtures/synthetic/  : 6 short-axis cardiac-like phantom volumes (3D + 4D cine) + synthetic_meta.json
  - tests/fixtures/tiling/     : E2 sliding-window equivalence oracle from MONAI 1.6.2 + tiling_expected.json
  - tests/fixtures/hostile/    : 13 malformed/hostile NIfTI inputs + hostile_manifest.json
  - tests/fixtures/manifest.json : SHA-256 and byte sizes of every generated fixture file

Contract sources ONLY:
  - docs/CONTRACTS.md
  - docs/NIFTI_GEOMETRY.md

Reproducible from one command:
  .\\.venv\\Scripts\\python.exe tests/oracle/generate_fixtures.py
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from monai.data.utils import dense_patch_slices
from monai.inferers import sliding_window_inference
from monai.inferers.utils import _get_scan_interval
from monai.transforms import ScaleIntensity

SEED = 20261219
REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_ROOT = REPO_ROOT / "tests" / "fixtures"
GEOMETRY_DIR = FIXTURES_ROOT / "geometry"
SYNTHETIC_DIR = FIXTURES_ROOT / "synthetic"
TILING_DIR = FIXTURES_ROOT / "tiling"
HOSTILE_DIR = FIXTURES_ROOT / "hostile"

ROI_SIZE = (256, 256)
SW_BATCH_SIZE = 1
TILING_MODE = "constant"
PADDING_MODE = "constant"
PADDING_CVAL = 0.0

# Exact algebraic 2D predictor coefficients documented in tiling_expected.json.
# Input:  x of shape (B, 1, H=256, W=256) float32
# Local coords:
#   y = u / float32(H - 1), u in 0..H-1 (row / axis 0 / spatial dim I)
#   z = v / float32(W - 1), v in 0..W-1 (col / axis 1 / spatial dim J)
# Output: out of shape (B, 4, H, W) float32
#   c0 =  0.75 * x + 0.30 * y - 0.15 * z + 0.10
#   c1 = -0.50 * x + 0.25 * (1.0 - y) + 0.40 * z - 0.05
#   c2 =  1.20 * x + 0.50 * (y - 0.5) * (z - 0.5) + 0.20
#   c3 =  0.25 * x - 0.35 * y + 0.60 * (z * z) - 0.12
PREDICTOR_SPEC: dict[str, Any] = {
    "name": "linear_spatial_poly_4ch_v1",
    "input_shape": [1, 1, 256, 256],
    "output_shape": [1, 4, 256, 256],
    "dtype": "float32",
    "coordinates": {
        "y": "u / float32(H - 1) for row index u in 0..H-1 (axis 2 of NCHW)",
        "z": "v / float32(W - 1) for col index v in 0..W-1 (axis 3 of NCHW)",
    },
    "channels": [
        "0.75 * x + 0.30 * y - 0.15 * z + 0.10",
        "-0.50 * x + 0.25 * (1.0 - y) + 0.40 * z - 0.05",
        "1.20 * x + 0.50 * (y - 0.5) * (z - 0.5) + 0.20",
        "0.25 * x - 0.35 * y + 0.60 * (z * z) - 0.12",
    ],
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json_deterministic(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=False) + "\n"
    write_bytes_atomic(path, text.encode("utf-8"))


def gzip_deterministic(raw: bytes, level: int = 6) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=level) as gz:
        gz.write(raw)
    return buf.getvalue()


def header_from_bytes(raw: bytes) -> nib.Nifti1Header:
    return nib.Nifti1Header.from_fileobj(io.BytesIO(raw[:348]))


def read_raw_nifti_bytes(path: Path) -> bytes:
    if path.name.endswith(".nii.gz"):
        return gzip.decompress(path.read_bytes())
    return path.read_bytes()


def serialize_nifti_raw(header: nib.Nifti1Header, raw_data: np.ndarray) -> bytes:
    """Serialize NIfTI-1.1 header + Fortran-order raw voxel bytes without auto-rescaling."""
    hdr = header.copy()
    hdr.set_data_dtype(raw_data.dtype)
    hdr.set_data_shape(raw_data.shape)
    hdr["sizeof_hdr"] = 348
    hdr["vox_offset"] = 352.0
    hdr["magic"] = b"n+1"
    hdr["descrip"] = b""
    hdr["aux_file"] = b""
    hdr["db_name"] = b""
    hdr["intent_name"] = b""

    buf = io.BytesIO()
    hdr.write_to(buf)
    header_bytes = buf.getvalue()
    assert len(header_bytes) == 352, f"expected 352-byte NIfTI-1.1 header+ext, got {len(header_bytes)}"

    # Ensure exact little-endian Fortran order matching NIfTI-1.1 disk layout.
    le_dtype = raw_data.dtype.newbyteorder("<")
    payload = np.asfortranarray(raw_data, dtype=le_dtype).tobytes(order="F")
    return header_bytes + payload


def save_nifti_deterministic(header: nib.Nifti1Header, raw_data: np.ndarray, path: Path) -> None:
    raw = serialize_nifti_raw(header, raw_data)
    if path.name.endswith(".nii.gz"):
        out = gzip_deterministic(raw)
    elif path.name.endswith(".nii"):
        out = raw
    else:
        raise ValueError(f"Unsupported NIfTI extension: {path}")
    write_bytes_atomic(path, out)


def make_header(
    shape: tuple[int, ...],
    dtype: np.dtype[Any] | type[Any],
    zooms: tuple[float, ...],
    *,
    qform_affine: np.ndarray | None = None,
    qform_code: int = 0,
    sform_affine: np.ndarray | None = None,
    sform_code: int = 0,
    xyzt_units: int = 2,  # NIFTI_UNITS_MM
    scl_slope: float = 1.0,
    scl_inter: float = 0.0,
) -> nib.Nifti1Header:
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(np.dtype(dtype))
    hdr.set_data_shape(shape)
    hdr.set_zooms(zooms)
    hdr["xyzt_units"] = np.uint8(xyzt_units)
    hdr["scl_slope"] = np.float32(scl_slope)
    hdr["scl_inter"] = np.float32(scl_inter)
    hdr["pixdim"][0] = 1.0

    if qform_code > 0:
        assert qform_affine is not None
        hdr.set_qform(qform_affine, code=qform_code)
    else:
        hdr.set_qform(None, code=0)
        hdr["quatern_b"] = 0.0
        hdr["quatern_c"] = 0.0
        hdr["quatern_d"] = 0.0
        hdr["qoffset_x"] = 0.0
        hdr["qoffset_y"] = 0.0
        hdr["qoffset_z"] = 0.0

    if sform_code > 0:
        assert sform_affine is not None
        hdr.set_sform(sform_affine, code=sform_code)
    else:
        hdr.set_sform(None, code=0)
        hdr["srow_x"] = [0.0, 0.0, 0.0, 0.0]
        hdr["srow_y"] = [0.0, 0.0, 0.0, 0.0]
        hdr["srow_z"] = [0.0, 0.0, 0.0, 0.0]

    # Ensure pixdim[1..=ndim] exactly matches zooms after set_qform/set_sform.
    for idx, z in enumerate(zooms, start=1):
        hdr["pixdim"][idx] = np.float32(z)

    return hdr


def rodrigues_rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    K = np.array(
        [
            [0.0, -u[2], u[1]],
            [u[2], 0.0, -u[0]],
            [-u[1], u[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def build_affine(rot: np.ndarray, spacing: tuple[float, float, float], offset: tuple[float, float, float]) -> np.ndarray:
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = rot @ np.diag(np.asarray(spacing, dtype=np.float64))
    aff[:3, 3] = np.asarray(offset, dtype=np.float64)
    return aff


def sampled_indices_3d(shape: tuple[int, int, int]) -> list[list[int]]:
    nx, ny, nz = shape
    return [
        [0, 0, 0],
        [nx // 2, ny // 2, nz // 2],
        [nx - 1, 0, 0],
        [0, ny - 1, nz - 1],
        [nx - 1, ny - 1, nz - 1],
    ]


def generate_geometry_fixtures() -> None:
    GEOMETRY_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 100)

    rot30_z = rodrigues_rotation(np.array([0.0, 0.0, 1.0]), 30.0)
    rot30_oblique = rodrigues_rotation(np.array([1.0, 2.0, 3.0]), 30.0)
    rot45_xy = rodrigues_rotation(np.array([1.0, 1.0, 0.0]), 45.0)

    aff_identity = np.eye(4, dtype=np.float64)
    aff_aniso = build_affine(np.eye(3), (1.25, 1.5, 8.0), (-10.0, 15.0, -4.0))
    aff_neg_flips = build_affine(np.diag([-1.0, -1.0, -1.0]), (1.0, 1.5, 2.0), (20.0, 30.0, 12.0))
    aff_oblique = build_affine(rot30_oblique, (1.2, 1.5, 4.0), (12.5, -8.25, 6.0))
    aff_qonly = build_affine(rot30_z, (1.0, 2.0, 3.0), (5.0, -6.0, 7.0))
    aff_sonly = build_affine(rot30_z, (1.1, 1.3, 5.0), (10.5, -20.25, 30.75))
    aff_both_q = build_affine(np.eye(3), (2.0, 2.0, 2.0), (100.0, 200.0, 300.0))
    aff_both_s = build_affine(rot30_z, (1.5, 1.75, 4.5), (-5.0, 8.0, 11.0))
    aff_odd = build_affine(np.eye(3), (0.9, 1.1, 6.0), (1.0, 2.0, 3.0))
    aff_int16 = build_affine(np.eye(3), (1.25, 1.25, 8.0), (-25.0, -30.0, 10.0))
    aff_uint16 = build_affine(np.eye(3), (1.5, 1.5, 5.0), (0.0, 10.0, -20.0))
    aff_int32 = build_affine(np.eye(3), (0.8, 1.2, 4.0), (3.5, -4.5, 5.5))
    aff_float64 = build_affine(rot45_xy, (0.75, 1.25, 3.5), (-12.0, 7.5, 19.25))

    specs: list[dict[str, Any]] = [
        {
            "filename": "geo_01_iso_identity.nii.gz",
            "shape": (16, 16, 8),
            "dtype": np.float32,
            "data": rng.uniform(-5.0, 25.0, (16, 16, 8)).astype(np.float32),
            "zooms": (1.0, 1.0, 1.0),
            "qform_affine": aff_identity,
            "qform_code": 1,
            "sform_affine": aff_identity,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "Isotropic identity affine, float32, compressed",
        },
        {
            "filename": "geo_02_aniso.nii.gz",
            "shape": (16, 20, 6),
            "dtype": np.float32,
            "data": rng.uniform(0.0, 100.0, (16, 20, 6)).astype(np.float32),
            "zooms": (1.25, 1.5, 8.0),
            "qform_affine": aff_aniso,
            "qform_code": 1,
            "sform_affine": aff_aniso,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "Anisotropic spacing 1.25 x 1.5 x 8.0 mm, float32",
        },
        {
            "filename": "geo_03_neg_flips.nii.gz",
            "shape": (12, 14, 6),
            "dtype": np.float32,
            "data": rng.normal(50.0, 15.0, (12, 14, 6)).astype(np.float32),
            "zooms": (1.0, 1.5, 2.0),
            "qform_affine": aff_neg_flips,
            "qform_code": 1,
            "sform_affine": aff_neg_flips,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "Negative X/Y/Z axis flips (det < 0, qfac = -1)",
        },
        {
            "filename": "geo_04_oblique_rot30.nii.gz",
            "shape": (14, 16, 8),
            "dtype": np.float32,
            "data": rng.uniform(-10.0, 90.0, (14, 16, 8)).astype(np.float32),
            "zooms": (1.2, 1.5, 4.0),
            "qform_affine": aff_oblique,
            "qform_code": 1,
            "sform_affine": aff_oblique,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "Oblique 30-degree orthonormal rotation around [1,2,3], shear-free",
        },
        {
            "filename": "geo_05_qform_only.nii.gz",
            "shape": (12, 14, 6),
            "dtype": np.float32,
            "data": rng.uniform(0.0, 50.0, (12, 14, 6)).astype(np.float32),
            "zooms": (1.0, 2.0, 3.0),
            "qform_affine": aff_qonly,
            "qform_code": 1,
            "sform_affine": None,
            "sform_code": 0,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "qform_code=1, sform_code=0 (qform-only)",
        },
        {
            "filename": "geo_06_sform_only.nii.gz",
            "shape": (12, 14, 6),
            "dtype": np.float32,
            "data": rng.uniform(-20.0, 40.0, (12, 14, 6)).astype(np.float32),
            "zooms": (1.1, 1.3, 5.0),
            "qform_affine": None,
            "qform_code": 0,
            "sform_affine": aff_sonly,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "qform_code=0, sform_code=1 (sform-only)",
        },
        {
            "filename": "geo_07_both_sform_wins.nii.gz",
            "shape": (12, 14, 6),
            "dtype": np.float32,
            "data": rng.uniform(1.0, 255.0, (12, 14, 6)).astype(np.float32),
            "zooms": (1.5, 1.75, 4.5),
            "qform_affine": aff_both_q,
            "qform_code": 2,
            "sform_affine": aff_both_s,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "Both qform_code=2 and sform_code=1 present with distinct affines; sform wins",
        },
        {
            "filename": "geo_08_odd_dims_uint8.nii.gz",
            "shape": (17, 23, 5),
            "dtype": np.uint8,
            "data": rng.integers(0, 256, size=(17, 23, 5), dtype=np.uint8),
            "zooms": (0.9, 1.1, 6.0),
            "qform_affine": aff_odd,
            "qform_code": 1,
            "sform_affine": aff_odd,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "Odd dimensions (17, 23, 5), uint8",
        },
        {
            "filename": "geo_09_int16_scaled.nii.gz",
            "shape": (12, 14, 6),
            "dtype": np.int16,
            "data": rng.integers(-400, 1201, size=(12, 14, 6), dtype=np.int16),
            "zooms": (1.25, 1.25, 8.0),
            "qform_affine": aff_int16,
            "qform_code": 1,
            "sform_affine": aff_int16,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 2.5,
            "scl_inter": -100.0,
            "description": "int16 with non-trivial scl_slope=2.5, scl_inter=-100.0",
        },
        {
            "filename": "geo_10_uint16.nii.gz",
            "shape": (10, 12, 5),
            "dtype": np.uint16,
            "data": rng.integers(0, 4096, size=(10, 12, 5), dtype=np.uint16),
            "zooms": (1.5, 1.5, 5.0),
            "qform_affine": aff_uint16,
            "qform_code": 1,
            "sform_affine": aff_uint16,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "uint16 datatype, compressed",
        },
        {
            "filename": "geo_11_int32_uncompressed.nii",
            "shape": (11, 13, 5),
            "dtype": np.int32,
            "data": rng.integers(-50000, 50001, size=(11, 13, 5), dtype=np.int32),
            "zooms": (0.8, 1.2, 4.0),
            "qform_affine": aff_int32,
            "qform_code": 1,
            "sform_affine": aff_int32,
            "sform_code": 1,
            "xyzt_units": 2,
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "int32 datatype, uncompressed .nii",
        },
        {
            "filename": "geo_12_float64_uncompressed.nii",
            "shape": (10, 12, 4),
            "dtype": np.float64,
            "data": rng.uniform(-123.456, 789.012, size=(10, 12, 4)).astype(np.float64),
            "zooms": (0.75, 1.25, 3.5),
            "qform_affine": None,
            "qform_code": 0,
            "sform_affine": aff_float64,
            "sform_code": 2,
            "xyzt_units": 10,  # mm (2) + sec (8)
            "scl_slope": 1.0,
            "scl_inter": 0.0,
            "description": "float64 datatype, sform_code=2, oblique 45 deg, uncompressed .nii, xyzt_units=10",
        },
    ]

    expected: dict[str, Any] = {
        "schema_version": "1.0",
        "scaled_sha256_order": "C",
        "scaled_sha256_dtype": "<f4",
        "scaled_sha256_f_order": "F",
        "volumes": [],
    }

    for spec in specs:
        hdr = make_header(
            shape=spec["shape"],
            dtype=spec["dtype"],
            zooms=spec["zooms"],
            qform_affine=spec["qform_affine"],
            qform_code=spec["qform_code"],
            sform_affine=spec["sform_affine"],
            sform_code=spec["sform_code"],
            xyzt_units=spec["xyzt_units"],
            scl_slope=spec["scl_slope"],
            scl_inter=spec["scl_inter"],
        )
        out_path = GEOMETRY_DIR / spec["filename"]
        save_nifti_deterministic(hdr, spec["data"], out_path)

        # Readback verification via raw on-disk header AND nibabel oracle.
        raw_hdr = header_from_bytes(read_raw_nifti_bytes(out_path))
        loaded = nib.load(str(out_path))
        lh = loaded.header
        assert int(lh["sizeof_hdr"]) == 348
        assert int(lh["qform_code"]) == spec["qform_code"]
        assert int(lh["sform_code"]) == spec["sform_code"]
        assert loaded.get_data_dtype() == np.dtype(spec["dtype"]).newbyteorder("<")

        slope_val = float(raw_hdr["scl_slope"])
        inter_val = float(raw_hdr["scl_inter"])
        assert math.isclose(slope_val, spec["scl_slope"], rel_tol=0.0, abs_tol=1e-6), (
            f"{spec['filename']}: raw scl_slope mismatch {slope_val} vs {spec['scl_slope']}"
        )
        assert math.isclose(inter_val, spec["scl_inter"], rel_tol=0.0, abs_tol=1e-6), (
            f"{spec['filename']}: raw scl_inter mismatch {inter_val} vs {spec['scl_inter']}"
        )
        assert math.isclose(float(loaded.dataobj.slope), spec["scl_slope"], rel_tol=0.0, abs_tol=1e-6)
        assert math.isclose(float(loaded.dataobj.inter), spec["scl_inter"], rel_tol=0.0, abs_tol=1e-6)

        # Verify scaled readback cast to float32 matches explicit formula.
        scaled_f64 = np.asarray(loaded.get_fdata(dtype=np.float64), dtype=np.float64)
        scaled_f32 = scaled_f64.astype(np.float32)
        manual_scaled = (spec["data"].astype(np.float64) * spec["scl_slope"] + spec["scl_inter"]).astype(np.float32)
        np.testing.assert_allclose(scaled_f32, manual_scaled, rtol=1e-6, atol=1e-5)

        if spec["filename"] == "geo_07_both_sform_wins.nii.gz":
            assert not np.allclose(lh.get_qform(), lh.get_sform())
            np.testing.assert_allclose(loaded.affine, lh.get_sform(), atol=1e-6)

        affine = np.asarray(loaded.affine, dtype=np.float64)
        indices = sampled_indices_3d(spec["shape"])
        world_coords = []
        for idx in indices:
            wc = affine @ np.array([idx[0], idx[1], idx[2], 1.0], dtype=np.float64)
            world_coords.append({"ijk": idx, "xyz": [float(wc[0]), float(wc[1]), float(wc[2])]})

        bytes_c = np.ascontiguousarray(scaled_f32, dtype="<f4").tobytes(order="C")
        bytes_f = np.asfortranarray(scaled_f32, dtype="<f4").tobytes(order="F")

        expected["volumes"].append(
            {
                "file": spec["filename"],
                "description": spec["description"],
                "dtype": str(np.dtype(spec["dtype"]).name),
                "sizeof_hdr": int(lh["sizeof_hdr"]),
                "magic": bytes(lh["magic"]).rstrip(b"\x00").decode("ascii", errors="replace"),
                "vox_offset": float(lh["vox_offset"]),
                "shape": list(spec["shape"]),
                "dim": [int(v) for v in lh["dim"].tolist()],
                "pixdim": [float(v) for v in lh["pixdim"].tolist()],
                "qform_code": int(lh["qform_code"]),
                "sform_code": int(lh["sform_code"]),
                "xyzt_units": int(lh["xyzt_units"]),
                "scl_slope": slope_val,
                "scl_inter": inter_val,
                "quatern_b": float(lh["quatern_b"]),
                "quatern_c": float(lh["quatern_c"]),
                "quatern_d": float(lh["quatern_d"]),
                "qoffset_x": float(lh["qoffset_x"]),
                "qoffset_y": float(lh["qoffset_y"]),
                "qoffset_z": float(lh["qoffset_z"]),
                "srow_x": [float(v) for v in lh["srow_x"].tolist()],
                "srow_y": [float(v) for v in lh["srow_y"].tolist()],
                "srow_z": [float(v) for v in lh["srow_z"].tolist()],
                "affine": [[float(x) for x in row] for row in affine.tolist()],
                "world_coords": world_coords,
                "scaled_min": float(np.min(scaled_f32)),
                "scaled_max": float(np.max(scaled_f32)),
                "scaled_mean": float(np.mean(scaled_f32, dtype=np.float64)),
                "scaled_sha256": sha256_bytes(bytes_c),
                "scaled_sha256_f": sha256_bytes(bytes_f),
            }
        )

    write_json_deterministic(GEOMETRY_DIR / "geometry_expected.json", expected)


def make_cardiac_slice(
    h: int,
    w: int,
    slice_frac: float,
    phase_rad: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a realistic synthetic short-axis cardiac MRI slice (float32)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy = np.float32(h * 0.50)
    cx = np.float32(w * 0.48)
    base_r = np.float32(min(h, w) * 0.14)

    # Subtle contraction over cardiac phase and tapering from base to apex.
    contract = np.float32(1.0 - 0.18 * (0.5 - 0.5 * math.cos(phase_rad)))
    taper = np.float32(1.0 - 0.25 * slice_frac)
    r_lv_in = base_r * contract * taper
    r_lv_out = r_lv_in + np.float32(min(h, w) * 0.055)

    img = np.full((h, w), 10.0, dtype=np.float32)

    # Faint surrounding torso ellipse.
    torso = ((yy - cy) / (h * 0.36)) ** 2 + ((xx - cx) / (w * 0.40)) ** 2 <= 1.0
    img[torso] = 48.0

    # Darker myocardial ring around LV blood pool.
    dist_lv = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    myo_mask = (dist_lv <= r_lv_out) & (dist_lv > r_lv_in)
    img[myo_mask] = 92.0 + np.float32(8.0 * slice_frac)

    # Bright LV blood pool.
    lv_mask = dist_lv <= r_lv_in
    img[lv_mask] = 240.0 + np.float32(10.0 * math.sin(phase_rad))

    # Bright crescent-shaped RV blood pool adjacent to septum.
    rv_cy = cy + r_lv_out * np.float32(0.15)
    rv_cx = cx + r_lv_out * np.float32(0.95)
    rv_r = r_lv_out * np.float32(0.85)
    dist_rv = np.sqrt((yy - rv_cy) ** 2 + (xx - rv_cx) ** 2)
    rv_mask = (dist_rv <= rv_r) & (dist_lv > r_lv_out * np.float32(0.98))
    img[rv_mask] = 205.0

    noise = rng.normal(0.0, 2.0, size=(h, w)).astype(np.float32)
    img = np.clip(img + noise, 0.0, None).astype(np.float32)
    return img


def make_cardiac_volume_3d(shape: tuple[int, int, int], rng: np.random.Generator, phase_rad: float = 0.0) -> np.ndarray:
    h, w, d = shape
    vol = np.empty((h, w, d), dtype=np.float32)
    for k in range(d):
        frac = k / max(d - 1, 1)
        vol[:, :, k] = make_cardiac_slice(h, w, frac, phase_rad, rng)
    return vol


def generate_synthetic_fixtures() -> None:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 200)
    scaler = ScaleIntensity(minv=0.0, maxv=1.0, channel_wise=False, dtype=np.float32)

    specs: list[dict[str, Any]] = [
        {
            "filename": "sa_192x224x6.nii.gz",
            "shape": (192, 224, 6),
            "zooms": (1.25, 1.25, 8.0),
            "xyzt_units": 2,
            "kind": "cardiac_3d",
            "affine": build_affine(np.eye(3), (1.25, 1.25, 8.0), (-120.0, -140.0, -24.0)),
        },
        {
            "filename": "sa_256x256x4.nii.gz",
            "shape": (256, 256, 4),
            "zooms": (1.25, 1.25, 8.0),
            "xyzt_units": 2,
            "kind": "cardiac_3d",
            "affine": build_affine(np.eye(3), (1.25, 1.25, 8.0), (-160.0, -160.0, -16.0)),
        },
        {
            "filename": "sa_320x280x4.nii.gz",
            "shape": (320, 280, 4),
            "zooms": (1.1, 1.1, 8.0),
            "xyzt_units": 2,
            "kind": "cardiac_3d",
            "affine": build_affine(np.eye(3), (1.1, 1.1, 8.0), (-176.0, -154.0, -16.0)),
        },
        {
            "filename": "sa_constant_128x128x3.nii.gz",
            "shape": (128, 128, 3),
            "zooms": (1.5, 1.5, 8.0),
            "xyzt_units": 2,
            "kind": "constant",
            "affine": build_affine(np.eye(3), (1.5, 1.5, 8.0), (-96.0, -96.0, -12.0)),
        },
        {
            "filename": "sa_cine_256x256x4x4.nii.gz",
            "shape": (256, 256, 4, 4),
            "zooms": (1.25, 1.25, 8.0, 0.04),
            "xyzt_units": 10,  # mm + sec
            "kind": "cardiac_4d",
            "affine": build_affine(np.eye(3), (1.25, 1.25, 8.0), (-160.0, -160.0, -16.0)),
        },
        {
            "filename": "sa_cine_256x256x4x12.nii.gz",
            "shape": (256, 256, 4, 12),
            "zooms": (1.25, 1.25, 8.0, 0.04),
            "xyzt_units": 10,  # mm + sec
            "kind": "cardiac_4d",
            "affine": build_affine(np.eye(3), (1.25, 1.25, 8.0), (-160.0, -160.0, -16.0)),
        },
    ]

    meta: dict[str, Any] = {
        "schema_version": "1.0",
        "scale_intensity_transform": {
            "class": "monai.transforms.ScaleIntensity",
            "minv": 0.0,
            "maxv": 1.0,
            "channel_wise": False,
            "dtype": "float32",
            "note": "Applied globally over (1, I, J, K); for 4D cine applied per frame t along axis 3.",
        },
        "scaled_sha256_order": "C",
        "scaled_sha256_dtype": "<f4",
        "volumes": [],
    }

    for spec in specs:
        shape = spec["shape"]
        if spec["kind"] == "cardiac_3d":
            data = make_cardiac_volume_3d(shape, rng, phase_rad=0.0)
        elif spec["kind"] == "constant":
            data = np.full(shape, 42.0, dtype=np.float32)
        elif spec["kind"] == "cardiac_4d":
            h, w, d, t_len = shape
            data = np.empty(shape, dtype=np.float32)
            for t in range(t_len):
                phase = 2.0 * math.pi * t / t_len
                data[:, :, :, t] = make_cardiac_volume_3d((h, w, d), rng, phase_rad=phase)
        else:
            raise ValueError(f"Unknown synthetic kind: {spec['kind']}")

        hdr = make_header(
            shape=shape,
            dtype=np.float32,
            zooms=spec["zooms"],
            qform_affine=spec["affine"],
            qform_code=1,
            sform_affine=spec["affine"],
            sform_code=1,
            xyzt_units=spec["xyzt_units"],
            scl_slope=1.0,
            scl_inter=0.0,
        )
        out_path = SYNTHETIC_DIR / spec["filename"]
        save_nifti_deterministic(hdr, data, out_path)

        # Verify readback via nibabel.
        loaded = nib.load(str(out_path))
        arr = np.asarray(loaded.get_fdata(dtype=np.float64), dtype=np.float32)
        assert arr.shape == shape
        assert np.all(np.isfinite(arr))

        entry: dict[str, Any] = {
            "file": spec["filename"],
            "kind": spec["kind"],
            "shape": list(shape),
            "dtype": "float32",
            "pixdim": [float(v) for v in loaded.header["pixdim"].tolist()],
            "xyzt_units": int(loaded.header["xyzt_units"]),
            "affine": [[float(x) for x in row] for row in loaded.affine.tolist()],
            "raw_min": float(np.min(arr)),
            "raw_max": float(np.max(arr)),
            "raw_mean": float(np.mean(arr, dtype=np.float64)),
        }

        if len(shape) == 3:
            ch_first = arr[np.newaxis, ...]  # (1, I, J, K)
            scaled = np.asarray(scaler(ch_first), dtype=np.float32)
            assert scaled.shape == ch_first.shape
            if spec["kind"] == "constant":
                assert float(np.min(scaled)) == 0.0 and float(np.max(scaled)) == 0.0
            scaled_3d = scaled[0]
            h, w, d = shape
            coords = [
                [0, 0, 0],
                [h // 2, w // 2, d // 2],
                [h // 2, w // 2, 0],
                [h // 4, w // 3, d - 1],
                [h - 1, w - 1, d - 1],
            ]
            entry["scale_intensity"] = {
                "min": float(np.min(scaled_3d)),
                "max": float(np.max(scaled_3d)),
                "mean": float(np.mean(scaled_3d, dtype=np.float64)),
                "scaled_sha256": sha256_bytes(np.ascontiguousarray(scaled_3d, dtype="<f4").tobytes(order="C")),
                "samples": [
                    {
                        "ijk": c,
                        "raw": float(arr[c[0], c[1], c[2]]),
                        "scaled": float(scaled_3d[c[0], c[1], c[2]]),
                    }
                    for c in coords
                ],
            }
        else:
            h, w, d, t_len = shape
            per_frame = []
            for t in range(t_len):
                frame = arr[:, :, :, t]
                ch_first = frame[np.newaxis, ...]
                scaled_f = np.asarray(scaler(ch_first), dtype=np.float32)[0]
                per_frame.append(
                    {
                        "frame": t,
                        "raw_min": float(np.min(frame)),
                        "raw_max": float(np.max(frame)),
                        "scaled_min": float(np.min(scaled_f)),
                        "scaled_max": float(np.max(scaled_f)),
                        "scaled_mean": float(np.mean(scaled_f, dtype=np.float64)),
                        "scaled_sha256": sha256_bytes(np.ascontiguousarray(scaled_f, dtype="<f4").tobytes(order="C")),
                        "center_raw": float(frame[h // 2, w // 2, d // 2]),
                        "center_scaled": float(scaled_f[h // 2, w // 2, d // 2]),
                    }
                )
            entry["scale_intensity_per_frame"] = per_frame

        meta["volumes"].append(entry)

    write_json_deterministic(SYNTHETIC_DIR / "synthetic_meta.json", meta)


def linear_spatial_predictor(x: torch.Tensor) -> torch.Tensor:
    """Non-trivial linear + spatially varying 2D predictor returning 4 channels."""
    assert x.ndim == 4 and x.shape[1] == 1, f"unexpected shape {tuple(x.shape)}"
    _, _, h, w = x.shape
    u = torch.arange(h, dtype=torch.float32, device=x.device) / float(h - 1)
    v = torch.arange(w, dtype=torch.float32, device=x.device) / float(w - 1)
    y = u.view(1, h, 1)
    z = v.view(1, 1, w)
    inp = x[:, 0, :, :]

    c0 = 0.75 * inp + 0.30 * y - 0.15 * z + 0.10
    c1 = -0.50 * inp + 0.25 * (1.0 - y) + 0.40 * z - 0.05
    c2 = 1.20 * inp + 0.50 * (y - 0.5) * (z - 0.5) + 0.20
    c3 = 0.25 * inp - 0.35 * y + 0.60 * (z * z) - 0.12
    return torch.stack((c0, c1, c2, c3), dim=1).to(torch.float32)


def generate_tiling_fixtures() -> None:
    TILING_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 300)

    # Focused matrix: 16 cases across all 8 required shapes and overlaps {0.0, 0.25, 0.5}.
    cases: list[tuple[tuple[int, int], float]] = [
        ((64, 64), 0.25),
        ((192, 224), 0.0),
        ((192, 224), 0.25),
        ((255, 257), 0.25),
        ((255, 257), 0.5),
        ((256, 256), 0.0),
        ((256, 256), 0.25),
        ((256, 256), 0.5),
        ((257, 256), 0.0),
        ((257, 256), 0.25),
        ((320, 280), 0.0),
        ((320, 280), 0.25),
        ((320, 280), 0.5),
        ((301, 419), 0.25),
        ((301, 419), 0.5),
        ((512, 512), 0.25),
        ((512, 512), 0.5),
    ]

    # Generate one deterministic input tensor per unique shape and save once.
    inputs_by_shape: dict[tuple[int, int], tuple[np.ndarray, str, str]] = {}
    for shape, _ in cases:
        if shape not in inputs_by_shape:
            h, w = shape
            arr = rng.random((1, 1, h, w), dtype=np.float32)
            in_name = f"in_{h}x{w}.f32"
            in_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes(order="C")
            write_bytes_atomic(TILING_DIR / in_name, in_bytes)
            inputs_by_shape[shape] = (arr, in_name, sha256_bytes(in_bytes))

    expected: dict[str, Any] = {
        "schema_version": "1.0",
        "oracle": "monai.inferers.sliding_window_inference",
        "roi_size": list(ROI_SIZE),
        "sw_batch_size": SW_BATCH_SIZE,
        "mode": TILING_MODE,
        "padding_mode": PADDING_MODE,
        "cval": PADDING_CVAL,
        "binary_format": "C-order little-endian float32 (<f4)",
        "predictor": PREDICTOR_SPEC,
        "cases": [],
    }

    for shape, overlap in cases:
        h, w = shape
        arr, in_name, in_sha = inputs_by_shape[shape]
        inp_t = torch.from_numpy(arr)

        with torch.no_grad():
            out_t = sliding_window_inference(
                inputs=inp_t,
                roi_size=ROI_SIZE,
                sw_batch_size=SW_BATCH_SIZE,
                predictor=linear_spatial_predictor,
                overlap=overlap,
                mode=TILING_MODE,
                padding_mode=PADDING_MODE,
                cval=PADDING_CVAL,
            )

        out_np = out_t.detach().cpu().numpy().astype(np.float32, copy=False)
        assert out_np.shape == (1, 4, h, w), f"unexpected output shape {out_np.shape}"
        assert np.all(np.isfinite(out_np))

        # Compute exact MONAI padding & scan metadata for audit/debugging.
        pad_before = [max(ROI_SIZE[i] - shape[i], 0) // 2 for i in range(2)]
        pad_after = [max(ROI_SIZE[i] - shape[i], 0) - pad_before[i] for i in range(2)]
        padded_shape = (shape[0] + pad_before[0] + pad_after[0], shape[1] + pad_before[1] + pad_after[1])
        scan_interval = _get_scan_interval(padded_shape, ROI_SIZE, num_spatial_dims=2, overlap=(overlap, overlap))
        slices = dense_patch_slices(padded_shape, ROI_SIZE, scan_interval)

        ov_tag = f"{int(round(overlap * 100)):02d}"
        out_name = f"out_{h}x{w}_ov{ov_tag}.f32"
        out_bytes = np.ascontiguousarray(out_np, dtype="<f4").tobytes(order="C")
        write_bytes_atomic(TILING_DIR / out_name, out_bytes)

        expected["cases"].append(
            {
                "id": f"{h}x{w}_ov{ov_tag}",
                "input_file": in_name,
                "output_file": out_name,
                "input_shape": [1, 1, h, w],
                "output_shape": [1, 4, h, w],
                "overlap": overlap,
                "pad_before": pad_before,
                "pad_after": pad_after,
                "padded_shape": list(padded_shape),
                "scan_interval": [int(v) for v in scan_interval],
                "num_windows": len(slices),
                "input_sha256": in_sha,
                "output_sha256": sha256_bytes(out_bytes),
                "output_min": float(np.min(out_np)),
                "output_max": float(np.max(out_np)),
                "output_mean": float(np.mean(out_np, dtype=np.float64)),
            }
        )

    write_json_deterministic(TILING_DIR / "tiling_expected.json", expected)


def make_base_valid_nifti_bytes(shape: tuple[int, int, int] = (4, 4, 2)) -> bytearray:
    rng = np.random.default_rng(SEED + 400)
    data = rng.uniform(0.0, 10.0, size=shape).astype(np.float32)
    aff = np.eye(4, dtype=np.float64)
    hdr = make_header(
        shape=shape,
        dtype=np.float32,
        zooms=(1.0, 1.0, 1.0),
        qform_affine=aff,
        qform_code=1,
        sform_affine=aff,
        sform_code=1,
    )
    return bytearray(serialize_nifti_raw(hdr, data))


def generate_hostile_fixtures() -> None:
    HOSTILE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 401)
    base = make_base_valid_nifti_bytes((4, 4, 2))
    manifest_entries: list[dict[str, str]] = []

    def add_case(filename: str, payload: bytes, failure_condition: str) -> None:
        write_bytes_atomic(HOSTILE_DIR / filename, payload)
        manifest_entries.append({"file": filename, "expected_failure": failure_condition})

    # 1. corrupt.nii.gz — invalid gzip bytes
    corrupt_bytes = b"\x1f\x8b\x08\x00" + rng.integers(0, 256, size=252, dtype=np.uint8).tobytes()
    add_case("corrupt.nii.gz", corrupt_bytes, "Invalid gzip stream / decompression failure")

    # 2. truncated.nii — 100 bytes
    add_case("truncated.nii", bytes(base[:100]), "Truncated NIfTI-1.1 header (100 < 348 bytes)")

    # 3. nifti2.nii — sizeof_hdr = 540
    nifti2_buf = bytearray(544)
    struct.pack_into("<i", nifti2_buf, 0, 540)
    nifti2_buf[4:12] = b"n+2\x00\r\n\x1a\n"
    add_case("nifti2.nii", bytes(nifti2_buf), "UnsupportedNiftiVersion (NIfTI-2, sizeof_hdr=540)")

    # 4. two_file_magic.nii — magic = b"ni1\x00"
    b4 = bytearray(base)
    b4[344:348] = b"ni1\x00"
    assert bytes(header_from_bytes(bytes(b4))["magic"]) == b"ni1\x00"
    add_case("two_file_magic.nii", bytes(b4), "Unsupported two-file NIfTI magic 'ni1\\0' (single-file 'n+1\\0' required)")

    # 5. unsupported_complex64.nii — datatype = 32 (DT_COMPLEX64)
    b5 = bytearray(base[:352])
    struct.pack_into("<h", b5, 70, 32)  # datatype = DT_COMPLEX64
    struct.pack_into("<h", b5, 72, 64)  # bitpix = 64
    complex_payload = np.zeros((4, 4, 2), dtype="<c8").tobytes(order="F")
    add_case("unsupported_complex64.nii", bytes(b5) + complex_payload, "UnsupportedDatatype (datatype=32, complex64)")

    # 6. has_nan.nii — contains NaN
    nan_arr = np.ones((4, 4, 2), dtype="<f4")
    nan_arr[1, 2, 0] = np.float32("nan")
    add_case("has_nan.nii", bytes(base[:352]) + nan_arr.tobytes(order="F"), "Non-finite voxel value (NaN)")

    # 7. has_inf.nii — contains +Inf
    inf_arr = np.ones((4, 4, 2), dtype="<f4")
    inf_arr[2, 1, 1] = np.float32("inf")
    add_case("has_inf.nii", bytes(base[:352]) + inf_arr.tobytes(order="F"), "Non-finite voxel value (+Inf)")

    # 8. zero_pixdim.nii — pixdim[1] = 0.0
    b8 = bytearray(base)
    struct.pack_into("<f", b8, 80, 0.0)  # pixdim[1] at offset 76 + 4 = 80
    assert struct.unpack_from("<f", b8, 80)[0] == 0.0
    add_case("zero_pixdim.nii", bytes(b8), "Invalid pixdim[1] = 0.0 (must be > 0)")

    # 9. neg_pixdim.nii — pixdim[2] = -1.5
    b9 = bytearray(base)
    struct.pack_into("<f", b9, 84, -1.5)  # pixdim[2] at offset 76 + 8 = 84
    assert struct.unpack_from("<f", b9, 84)[0] == -1.5
    add_case("neg_pixdim.nii", bytes(b9), "Invalid pixdim[2] = -1.5 (must be > 0)")

    # 10. singular_affine.nii — sform_code = 1, rank-deficient matrix
    b10 = bytearray(base)
    struct.pack_into("<h", b10, 252, 0)  # qform_code = 0
    struct.pack_into("<h", b10, 254, 1)  # sform_code = 1
    struct.pack_into("<4f", b10, 280, 1.0, 2.0, 3.0, 0.0)   # srow_x
    struct.pack_into("<4f", b10, 296, 2.0, 4.0, 6.0, 1.0)   # srow_y = 2 * srow_x (singular!)
    struct.pack_into("<4f", b10, 312, 0.0, 0.0, 1.0, 2.0)   # srow_z
    lh10 = header_from_bytes(bytes(b10))
    assert int(lh10["sform_code"]) == 1 and abs(np.linalg.det(lh10.get_sform())) < 1e-12
    add_case("singular_affine.nii", bytes(b10), "Singular active sform affine (|det| < 1e-12)")

    # 11. empty_dim.nii — dim[3] = 0
    b11 = bytearray(base)
    struct.pack_into("<8h", b11, 40, 3, 4, 4, 0, 1, 1, 1, 1)
    assert int(header_from_bytes(bytes(b11))["dim"][3]) == 0
    add_case("empty_dim.nii", bytes(b11), "Empty spatial dimension (dim[3] == 0)")

    # 12. dim_2d.nii — dim[0] = 2
    b12 = bytearray(base[:352])
    struct.pack_into("<8h", b12, 40, 2, 8, 8, 1, 1, 1, 1, 1)
    payload_2d = np.zeros((8, 8), dtype="<f4").tobytes(order="F")
    assert int(header_from_bytes(bytes(b12))["dim"][0]) == 2
    add_case("dim_2d.nii", bytes(b12) + payload_2d, "Unsupported dimensionality (dim[0] == 2, must be 3..=4)")

    # 13. dim_5d.nii — dim[0] = 5
    b13 = bytearray(base[:352])
    struct.pack_into("<8h", b13, 40, 5, 2, 2, 2, 2, 2, 1, 1)
    payload_5d = np.zeros((2, 2, 2, 2, 2), dtype="<f4").tobytes(order="F")
    assert int(header_from_bytes(bytes(b13))["dim"][0]) == 5
    add_case("dim_5d.nii", bytes(b13) + payload_5d, "Unsupported dimensionality (dim[0] == 5, must be 3..=4)")

    manifest = {
        "schema_version": "1.0",
        "files": manifest_entries,
    }
    write_json_deterministic(HOSTILE_DIR / "hostile_manifest.json", manifest)


def write_global_manifest() -> dict[str, Any]:
    import monai

    files = []
    total_bytes = 0
    for path in sorted(FIXTURES_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path == FIXTURES_ROOT / "manifest.json":
            continue
        rel = path.relative_to(FIXTURES_ROOT).as_posix()
        size = path.stat().st_size
        total_bytes += size
        files.append(
            {
                "path": rel,
                "bytes": size,
                "sha256": sha256_file(path),
            }
        )

    manifest = {
        "schema_version": "1.0",
        "seed": SEED,
        "generator": "tests/oracle/generate_fixtures.py",
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "nibabel": nib.__version__,
            "monai": monai.__version__,
            "torch": torch.__version__,
        },
        "total_files": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }
    write_json_deterministic(FIXTURES_ROOT / "manifest.json", manifest)
    return manifest


def main() -> int:
    torch.manual_seed(SEED)
    generate_geometry_fixtures()
    generate_synthetic_fixtures()
    generate_tiling_fixtures()
    generate_hostile_fixtures()
    manifest = write_global_manifest()

    counts = {}
    for entry in manifest["files"]:
        bucket = entry["path"].split("/", 1)[0]
        counts[bucket] = counts.get(bucket, 0) + 1

    print(
        f"Generated {manifest['total_files']} fixture files ({manifest['total_bytes']} bytes): {counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
