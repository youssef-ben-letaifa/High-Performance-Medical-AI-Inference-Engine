"""Unit tests for the 10-stage MONAI-equivalent reference pipeline and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from medinfer_ref.config import OrtKnobs, PipelineConfig
from medinfer_ref.pipeline import (
    OrtPredictor,
    PipelineValidationError,
    pad_and_tile_slice,
    run_pipeline,
    scale_intensity,
    softmax_and_argmax,
    stitch_and_unpad,
    validate_nifti1_header,
    write_nifti_atomic,
)
from monai.inferers import SlidingWindowInferer
from monai.transforms import ScaleIntensity

REPO_ROOT = Path(__file__).resolve().parents[2]
TINY_MODEL = REPO_ROOT / "tests" / "tiny_model" / "tiny_conv.onnx"
TINY_GOLDEN = REPO_ROOT / "tests" / "tiny_model" / "tiny_conv_golden.json"


def _make_nifti(
    path: Path,
    data: np.ndarray,
    affine: np.ndarray | None = None,
    qform_code: int = 1,
    sform_code: int = 1,
    xyzt_units: int = 10,
    slope: float | None = None,
    inter: float | None = None,
) -> Path:
    aff = np.diag([1.25, 1.5, 8.0, 1.0]) if affine is None else affine
    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(data.dtype)
    hdr["qform_code"] = qform_code
    hdr["sform_code"] = sform_code
    hdr["xyzt_units"] = xyzt_units
    img = nib.Nifti1Image(data, aff, hdr)
    img.set_qform(aff, code=qform_code)
    img.set_sform(aff, code=sform_code)
    if slope is not None and inter is not None:
        img.header["scl_slope"] = np.float32(slope)
        img.header["scl_inter"] = np.float32(inter)
    nib.save(img, str(path))
    return path


def test_scale_intensity_matches_monai() -> None:
    rng = np.random.default_rng(7)
    monai_t = ScaleIntensity(minv=0.0, maxv=1.0, channel_wise=False, dtype=np.float32)

    for arr in (
        rng.uniform(-50.0, 300.0, size=(1, 16, 20, 4)).astype(np.float32),
        np.zeros((1, 8, 8, 2), dtype=np.float32),
        np.full((1, 8, 8, 2), 42.5, dtype=np.float32),
        rng.integers(0, 4096, size=(1, 12, 10, 3), dtype=np.int16),
    ):
        expected = np.asarray(monai_t(arr), dtype=np.float32)
        actual = scale_intensity(arr)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize(
    "shape,overlap",
    [
        ((128, 128), 0.25),
        ((192, 224), 0.25),
        ((256, 256), 0.25),
        ((257, 193), 0.25),
        ((300, 512), 0.25),
        ((300, 300), 0.5),
    ],
)
def test_tiling_matches_monai_sliding_window_identity(
    shape: tuple[int, int], overlap: float
) -> None:
    rng = np.random.default_rng(99)
    sl = rng.normal(size=shape).astype(np.float32)

    # Reference MONAI SlidingWindowInferer with identity predictor
    inferer = SlidingWindowInferer(
        roi_size=(256, 256),
        sw_batch_size=1,
        overlap=overlap,
        mode="constant",
        padding_mode="constant",
        cval=0.0,
    )
    with torch.no_grad():
        inp_t = torch.from_numpy(sl[np.newaxis, np.newaxis, :, :])
        monai_out = inferer(inp_t, lambda x: x.repeat(1, 4, 1, 1))[0].numpy()

    padded, pads, windows = pad_and_tile_slice(sl, roi_size=(256, 256), overlap=overlap, cval=0.0)
    win_outs = []
    for (h0, h1), (w0, w1) in windows:
        patch = padded[h0:h1, w0:w1]
        logits = np.repeat(patch[np.newaxis, np.newaxis, :, :], repeats=4, axis=1)
        win_outs.append((((h0, h1), (w0, w1)), logits))
    actual = stitch_and_unpad(
        win_outs,
        padded_size=(int(padded.shape[0]), int(padded.shape[1])),
        pads=pads,
        orig_size=shape,
        num_channels=4,
    )
    assert actual.shape == monai_out.shape
    np.testing.assert_allclose(actual, monai_out, atol=1e-6, rtol=0.0)


def test_softmax_and_argmax_stability_and_ties() -> None:
    logits = np.array(
        [
            [[1000.0, 5.0], [1.0, 0.0]],
            [[1000.0, 5.0], [2.0, 0.0]],
            [[999.0, 4.0], [3.0, 0.0]],
            [[998.0, 3.0], [4.0, 0.0]],
        ],
        dtype=np.float32,
    )
    probs, labels = softmax_and_argmax(logits)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=0), np.ones((2, 2), dtype=np.float32), atol=1e-6)
    # Exact tie at (0,0), (0,1), (1,1) -> lowest index (0) wins; (1,0) -> channel 3
    assert int(labels[0, 0]) == 0
    assert int(labels[0, 1]) == 0
    assert int(labels[1, 0]) == 3
    assert int(labels[1, 1]) == 0


def test_header_validation_rejects_invalid_inputs(tmp_path: Path) -> None:
    # NIfTI-2 rejected
    n2_path = tmp_path / "nifti2.nii"
    nib.save(nib.Nifti2Image(np.zeros((4, 4, 4), dtype=np.float32), np.eye(4)), str(n2_path))
    with pytest.raises(PipelineValidationError, match="UnsupportedNiftiVersion"):
        validate_nifti1_header(nib.load(str(n2_path)))

    # ndim=2 rejected
    d2_path = tmp_path / "dim2.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 4), dtype=np.float32), np.eye(4)), str(d2_path))
    with pytest.raises(PipelineValidationError, match="ndim"):
        validate_nifti1_header(nib.load(str(d2_path)))

    # Singular affine rejected (write sform fields directly since set_qform rejects singular)
    sing_path = tmp_path / "sing.nii"
    sing_hdr = nib.Nifti1Header()
    sing_hdr.set_data_dtype(np.float32)
    sing_hdr["sform_code"] = 1
    sing_hdr["qform_code"] = 0
    sing_hdr["srow_x"] = [1.0, 0.0, 0.0, 0.0]
    sing_hdr["srow_y"] = [0.0, 0.0, 0.0, 0.0]
    sing_hdr["srow_z"] = [0.0, 0.0, 1.0, 0.0]
    sing_hdr["pixdim"][1:4] = [1.0, 1.0, 1.0]
    nib.save(
        nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), affine=None, header=sing_hdr),
        str(sing_path),
    )
    with pytest.raises(PipelineValidationError, match="Singular"):
        validate_nifti1_header(nib.load(str(sing_path)))

    # Unsupported datatype (complex64) rejected
    cplx_path = _make_nifti(tmp_path / "cplx.nii", np.zeros((4, 4, 4), dtype=np.complex64))
    with pytest.raises(PipelineValidationError, match="UnsupportedDatatype"):
        validate_nifti1_header(nib.load(str(cplx_path)))


def test_write_nifti_atomic_preserves_geometry_and_dtype(tmp_path: Path) -> None:
    aff = np.array(
        [
            [1.25, 0.0, 0.0, -10.5],
            [0.0, 1.5, 0.0, 22.0],
            [0.0, 0.0, 8.0, -3.25],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    in_path = _make_nifti(
        tmp_path / "in.nii.gz",
        np.arange(4 * 5 * 3, dtype=np.int16).reshape((4, 5, 3)),
        affine=aff,
        qform_code=1,
        sform_code=2,
        xyzt_units=10,
        slope=2.0,
        inter=5.0,
    )
    src_img = nib.load(str(in_path))
    labels = np.ones((4, 5, 3), dtype=np.uint8)
    out_path = tmp_path / "out.nii.gz"
    write_nifti_atomic(labels, src_img.header, out_path)

    assert not list(tmp_path.glob("*.medinfer.tmp.*"))
    reloaded = nib.load(str(out_path))
    assert tuple(reloaded.shape) == (4, 5, 3)
    assert np.dtype(reloaded.header.get_data_dtype()) == np.dtype(np.uint8)
    assert int(reloaded.header["qform_code"]) == 1
    assert int(reloaded.header["sform_code"]) == 2
    assert int(reloaded.header["xyzt_units"]) == 10
    np.testing.assert_allclose(reloaded.header["pixdim"][1:4], [1.25, 1.5, 8.0], atol=1e-6)
    np.testing.assert_allclose(reloaded.header.get_sform(), aff, atol=1e-5)
    np.testing.assert_allclose(reloaded.header.get_qform(), aff, atol=1e-5)
    assert float(reloaded.dataobj.slope) == 1.0
    assert float(reloaded.dataobj.inter) == 0.0


def test_tiny_model_matches_golden_json() -> None:
    assert TINY_MODEL.is_file()
    assert TINY_GOLDEN.is_file()
    golden = json.loads(TINY_GOLDEN.read_text(encoding="utf-8"))
    inp = np.asarray(golden["input"], dtype=np.float32)
    expected = np.asarray(golden["expected_output"], dtype=np.float32)
    assert TINY_MODEL.stat().st_size < 10_000

    pred = OrtPredictor(model_path=TINY_MODEL, knobs=OrtKnobs(intra_op_num_threads=1))
    actual = pred.predict(inp)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_end_to_end_pipeline_3d_4d_streaming_and_slope(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # 3D with slope/inter (verify no double-scaling vs direct scaled input)
    raw_int = rng.integers(0, 100, size=(10, 12, 3), dtype=np.int16)
    scaled_path = _make_nifti(
        tmp_path / "scaled.nii",
        raw_int,
        slope=2.0,
        inter=10.0,
    )
    direct_path = _make_nifti(
        tmp_path / "direct.nii",
        (raw_int.astype(np.float32) * 2.0 + 10.0).astype(np.float32),
    )
    cfg = PipelineConfig(
        arm="py-ort",
        model_path=TINY_MODEL,
        roi_size=(8, 8),
        overlap=0.25,
        ort_knobs=OrtKnobs(intra_op_num_threads=1),
    )
    stage_dir = tmp_path / "stages"
    res_scaled = run_pipeline(
        scaled_path, cfg, output_path=tmp_path / "out_scaled.nii.gz", save_stages_dir=stage_dir
    )
    res_direct = run_pipeline(direct_path, cfg)

    s02_scaled = np.load(stage_dir / "S02_decode.npy")
    np.testing.assert_allclose(
        s02_scaled, raw_int.astype(np.float32) * 2.0 + 10.0, atol=1e-5, rtol=0.0
    )
    np.testing.assert_array_equal(res_scaled.labels, res_direct.labels)
    assert res_scaled.timings.num_slices == 3
    assert res_scaled.timings.num_frames == 1
    assert res_scaled.timings.num_windows > 0
    assert (stage_dir / "S01_header.json").is_file()
    assert (stage_dir / "S09_labels.npy").is_file()

    # Check frozen provenance schema keys
    prov_keys = set(res_scaled.provenance.to_dict().keys())
    assert prov_keys == {
        "schema_version",
        "arm",
        "git_commit",
        "model_path",
        "model_sha256",
        "ort_dll_path",
        "ort_dll_sha256",
        "ort_api_minor",
        "execution_provider",
        "ort_knobs",
        "input_sha256",
    }

    # 4D streaming vs non-streaming exact equality
    vol4d = rng.uniform(0.0, 100.0, size=(8, 8, 2, 3)).astype(np.float32)
    p4d = _make_nifti(tmp_path / "cine4d.nii", vol4d)
    cfg_stream = PipelineConfig(
        arm="py-ort",
        model_path=TINY_MODEL,
        roi_size=(8, 8),
        overlap=0.25,
        streaming=True,
        ort_knobs=OrtKnobs(intra_op_num_threads=1),
    )
    res_full = run_pipeline(p4d, cfg)
    res_stream = run_pipeline(p4d, cfg_stream)
    np.testing.assert_array_equal(res_full.labels, res_stream.labels)
    assert res_stream.timings.num_frames == 3
    assert res_stream.timings.num_slices == 6


def test_cli_infer_and_benchmark_smoke(tmp_path: Path) -> None:
    in_path = _make_nifti(
        tmp_path / "cli_in.nii",
        np.random.default_rng(1).uniform(0.0, 1.0, size=(8, 8, 2)).astype(np.float32),
    )
    # Run via module invocation with tiny model? Use python_reference on PYTHONPATH via subprocess
    timing_json = tmp_path / "timings.json"
    prov_json = tmp_path / "prov.json"
    out_path = tmp_path / "cli_out.nii.gz"
    cmd_infer = [
        sys.executable,
        "-m",
        "medinfer_ref.cli",
        "infer",
        "--arm",
        "py-ort",
        "--model",
        str(TINY_MODEL),
        "--input",
        str(in_path),
        "--output",
        str(out_path),
        "--timing-json",
        str(timing_json),
        "--provenance-json",
        str(prov_json),
        "--intra-threads",
        "1",
        "--spinning",
        "0",
    ]
    # Note: tiny_conv has static 8x8; run_pipeline uses roi_size=(256,256) by default in CLI,
    # so CLI rejects shape mismatch unless we test with main ONNX model when present.
    main_onnx = REPO_ROOT / "models" / "ventricular_short_axis_3label.onnx"
    if not main_onnx.is_file():
        pytest.skip("Main ONNX model not exported")

    cmd_infer[cmd_infer.index(str(TINY_MODEL))] = str(main_onnx)
    proc = subprocess.run(
        cmd_infer,
        cwd=str(REPO_ROOT / "python_reference"),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert out_path.is_file()
    timings = json.loads(timing_json.read_text(encoding="utf-8"))
    prov = json.loads(prov_json.read_text(encoding="utf-8"))
    assert timings["num_slices"] == 2
    assert prov["arm"] == "PY-ORT"
    assert prov["ort_knobs"]["intra_op_num_threads"] == 1
    assert prov["ort_knobs"]["intra_op_allow_spinning"] is False

    bench_json = tmp_path / "bench.json"
    cmd_bench = [
        sys.executable,
        "-m",
        "medinfer_ref.cli",
        "benchmark",
        "--arm",
        "py-ort",
        "--model",
        str(main_onnx),
        "--input",
        str(in_path),
        "--timing-json",
        str(bench_json),
        "--intra-threads",
        "1",
        "--spinning",
        "0",
        "--warmup",
        "1",
        "--iters",
        "2",
    ]
    subprocess.run(
        cmd_bench,
        cwd=str(REPO_ROOT / "python_reference"),
        check=True,
        capture_output=True,
        text=True,
    )
    bench = json.loads(bench_json.read_text(encoding="utf-8"))
    assert bench["warmup"] == 1
    assert bench["iters"] == 2
    assert len(bench["samples"]) == 2
