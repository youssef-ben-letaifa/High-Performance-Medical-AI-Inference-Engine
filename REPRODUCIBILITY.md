# Reproducibility guide

Target platform: Windows 11 x86_64 (CPU-only), `rustc 1.100.0` (MSVC), `Python 3.11.9` (`venv` + `pip` only, no Conda).

## Environment setup

1. Confirm `rustup`, `rustc`, `cargo`, and Visual Studio C++ build tools are installed.
2. Create the project-local virtual environment and install pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r python_reference\requirements.txt
```

3. Generate deterministic synthetic fixtures (no medical weights needed):

```powershell
.\.venv\Scripts\python.exe tests\oracle\generate_fixtures.py
```

4. Build and test the Rust workspace with `--locked`:

```powershell
cargo build --release --locked --bin medinfer
cargo test --workspace --locked
```

## Model acquisition (optional for full parity and benchmarks)

Weights are git-ignored and never distributed in this repository. Download `MONAI/ventricular_short_axis_3label` commit `eefc17c8e002cc8a567bbfce8f02d7d3116408f4` (MIT License) into `models\ventricular_short_axis_3label\`, then run:

```powershell
.\.venv\Scripts\python.exe scripts\export_onnx.py --opset 17
.\.venv\Scripts\python.exe scripts\validate_onnx.py
```

## One-command reproduction

- Quick synthetic verification: `.\scripts\repro.ps1 -Quick`
- Full E3-E7 suite: `.\scripts\repro.ps1 -Full`
- Claim-evidence checker: `.\.venv\Scripts\python.exe tools\check_claims.py`

Note that `C:\WINDOWS\system32\onnxruntime.dll` (`1.17`) exists on some Windows 11 systems. Always pass `--ort-dll` pointing to `.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll` and `--expected-dll-sha256` (Rust) or `--expected-ort-dll-sha256` (Python).
