"""Configuration, provenance hashing, and ORT DLL verification."""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

ExecutionMode = Literal["sequential", "parallel"]
GraphOptLevel = Literal["disable", "basic", "extended", "all"]
ArmName = Literal["py-ort", "py-torch"]

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_ORT_DLL_PATH: Path = (
    REPO_ROOT / ".venv" / "Lib" / "site-packages" / "onnxruntime" / "capi" / "onnxruntime.dll"
)
DEFAULT_ORT_DLL_SHA256: str = "7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952"
DEFAULT_MODEL_CONFIG_PATH: Path = (
    REPO_ROOT / "models" / "ventricular_short_axis_3label" / "configs" / "inference.json"
)
DEFAULT_MODEL_PT_PATH: Path = (
    REPO_ROOT / "models" / "ventricular_short_axis_3label" / "models" / "model.pt"
)
DEFAULT_ONNX_MODEL_PATH: Path = REPO_ROOT / "models" / "ventricular_short_axis_3label.onnx"

CLASS_NAMES: dict[int, str] = {
    0: "background",
    1: "lv_pool",
    2: "myocardium",
    3: "rv_pool",
}


class DllVerificationError(RuntimeError):
    """Raised when the resolved ONNX Runtime DLL fails path or SHA-256 checks."""


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_system32_path(path: Path) -> bool:
    """Return True if path resolves inside Windows System32/SysWOW64."""
    resolved = str(path.resolve(strict=False)).lower().replace("/", "\\")
    windir = os.environ.get("WINDIR", r"C:\Windows").lower().replace("/", "\\")
    prefixes = (
        f"{windir}\\system32\\",
        f"{windir}\\syswow64\\",
        r"c:\windows\system32\\",
        r"c:\windows\syswow64\\",
    )
    return any(resolved.startswith(prefix) for prefix in prefixes)


def verify_ort_dll(
    dll_path: Path | None = None,
    expected_sha256: str | None = DEFAULT_ORT_DLL_SHA256,
) -> tuple[Path, str]:
    """Verify the ORT DLL exists, is not in System32, and matches expected SHA-256."""
    candidate = (dll_path or DEFAULT_ORT_DLL_PATH).resolve(strict=False)
    if is_system32_path(candidate):
        raise DllVerificationError(
            f"Refusing to load ONNX Runtime DLL from Windows System directory: {candidate}"
        )
    if not candidate.is_file():
        raise DllVerificationError(f"ONNX Runtime DLL not found at explicit path: {candidate}")
    actual_sha256 = sha256_file(candidate)
    if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
        raise DllVerificationError(
            f"ONNX Runtime DLL SHA-256 mismatch for {candidate}: "
            f"expected {expected_sha256.lower()}, got {actual_sha256.lower()}"
        )
    return candidate, actual_sha256


def get_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return current HEAD commit SHA, or 'unknown' if git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass(frozen=True)
class OrtKnobs:
    """Explicit ONNX Runtime session configuration matching docs/CONTRACTS.md §5-6."""

    intra_op_num_threads: int = 4
    inter_op_num_threads: int = 1
    execution_mode: ExecutionMode = "sequential"
    graph_optimization_level: GraphOptLevel = "all"
    enable_cpu_mem_arena: bool = True
    enable_mem_pattern: bool = True
    intra_op_allow_spinning: bool = False
    inter_op_allow_spinning: bool = False

    def __post_init__(self) -> None:
        if self.intra_op_num_threads <= 0:
            raise ValueError(
                f"intra_op_num_threads must be >= 1 (never 0), got {self.intra_op_num_threads}"
            )
        if self.inter_op_num_threads <= 0:
            raise ValueError(
                f"inter_op_num_threads must be >= 1, got {self.inter_op_num_threads}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the 10-stage MONAI-equivalent reference pipeline."""

    arm: ArmName = "py-ort"
    model_path: Path = DEFAULT_ONNX_MODEL_PATH
    model_config_path: Path = DEFAULT_MODEL_CONFIG_PATH
    roi_size: tuple[int, int] = (256, 256)
    overlap: float = 0.25
    padding_mode: str = "constant"
    cval: float = 0.0
    streaming: bool = False
    ort_dll_path: Path = DEFAULT_ORT_DLL_PATH
    expected_ort_dll_sha256: str | None = DEFAULT_ORT_DLL_SHA256
    ort_knobs: OrtKnobs = field(default_factory=OrtKnobs)
    input_name: str = "input"
    output_name: str = "logits"

    def __post_init__(self) -> None:
        if self.roi_size[0] <= 0 or self.roi_size[1] <= 0:
            raise ValueError(f"roi_size dimensions must be positive, got {self.roi_size}")
        if not (0.0 <= self.overlap < 1.0):
            raise ValueError(f"overlap must be in [0.0, 1.0), got {self.overlap}")
