# Third-party notices

MedInfer-RS original code is licensed under the MIT License (`LICENSE`). Third-party packages, runtimes, and model bundles remain under their respective upstream licenses and are not relicensed.

## Model bundle (downloaded separately into git-ignored `models/`)

- `MONAI/ventricular_short_axis_3label` v0.3.5 (`eefc17c8e002cc8a567bbfce8f02d7d3116408f4`): MIT License, Copyright (c) 2022 Eric Kerfoot.

## Rust crates (`Cargo.lock`)

Key direct dependencies (see `Cargo.lock` for the complete transitive graph):
- `ort =2.0.0-rc.15` / `ort-sys =2.0.0-rc.15`: MIT OR Apache-2.0
- `ndarray 0.17.2`: MIT OR Apache-2.0
- `nifti 0.18.0`: MIT OR Apache-2.0
- `rayon 1.12.0`: MIT OR Apache-2.0
- `clap 4.6.10`: MIT OR Apache-2.0
- `serde 1.0.230`, `serde_json 1.0.157`: MIT OR Apache-2.0
- `thiserror 2.0.21`, `anyhow 1.0.105`: MIT OR Apache-2.0
- `tracing 0.1.45`, `tracing-subscriber 0.3.24`: MIT
- `sha2 0.11.3`: MIT OR Apache-2.0
- `flate2 1.1.11`: MIT OR Apache-2.0
- `byteorder 1.5.1`: Unlicense OR MIT
- `tempfile 3.27.0`: MIT OR Apache-2.0
- `proptest 1.12.0`: MIT OR Apache-2.0

## Python environment (`.venv`, `python_reference/requirements.txt`)

- `torch 2.11.0+cpu`: BSD-3-Clause
- `monai 1.6.2`: Apache-2.0
- `nibabel 5.5.0`: MIT
- `onnxruntime 1.31.0`: MIT (Microsoft Corporation)
- `onnx 1.24.0`: Apache-2.0
- `onnxscript 0.7.2`: MIT
- `numpy 2.4.6`, `scipy 1.17.1`: BSD-3-Clause
- `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`: MIT / Apache-2.0
