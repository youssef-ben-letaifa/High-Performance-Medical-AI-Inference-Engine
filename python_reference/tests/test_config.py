"""Unit tests for medinfer_ref.config."""

from __future__ import annotations

from pathlib import Path

import pytest
from medinfer_ref.config import (
    DEFAULT_ORT_DLL_PATH,
    DEFAULT_ORT_DLL_SHA256,
    DllVerificationError,
    OrtKnobs,
    PipelineConfig,
    verify_ort_dll,
)


def test_default_ort_dll_verifies() -> None:
    resolved, digest = verify_ort_dll(DEFAULT_ORT_DLL_PATH, DEFAULT_ORT_DLL_SHA256)
    assert resolved.is_file()
    assert digest == DEFAULT_ORT_DLL_SHA256


def test_verify_ort_dll_rejects_system32() -> None:
    with pytest.raises(DllVerificationError, match="System"):
        verify_ort_dll(Path(r"C:\Windows\System32\onnxruntime.dll"), expected_sha256=None)


def test_verify_ort_dll_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(DllVerificationError, match="not found"):
        verify_ort_dll(tmp_path / "does_not_exist.dll", expected_sha256=None)


def test_verify_ort_dll_rejects_sha_mismatch() -> None:
    with pytest.raises(DllVerificationError, match="SHA-256 mismatch"):
        verify_ort_dll(DEFAULT_ORT_DLL_PATH, expected_sha256="0" * 64)


def test_ort_knobs_rejects_zero_threads() -> None:
    with pytest.raises(ValueError, match="never 0"):
        OrtKnobs(intra_op_num_threads=0)
    with pytest.raises(ValueError, match=">= 1"):
        OrtKnobs(inter_op_num_threads=0)


def test_pipeline_config_validates_roi_and_overlap() -> None:
    with pytest.raises(ValueError, match="positive"):
        PipelineConfig(roi_size=(0, 256))
    with pytest.raises(ValueError, match="overlap"):
        PipelineConfig(overlap=1.0)
    with pytest.raises(ValueError, match="overlap"):
        PipelineConfig(overlap=-0.1)
