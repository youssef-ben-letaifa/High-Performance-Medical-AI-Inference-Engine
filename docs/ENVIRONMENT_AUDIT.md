# Environment audit

Audit date: 2026-12-19.
Mode: read-only PowerShell 5.1 queries. No packages, toolchains, PATH entries, or security settings were modified.

## Hardware and operating system

| Item | Observed value |
|---|---|
| OS | Microsoft Windows 11 Home Single Language |
| OS version and build | 10.0.26300, build 26300, 64-bit |
| CPU | AMD Ryzen 9 270 w/ Radeon 780M Graphics |
| Cores and logical processors | 8 physical cores, 16 logical processors |
| Max clock speed | 4001 MHz |
| Total RAM | 31.26 GiB |
| Free RAM at audit time | 16.82 GiB |
| Drive `C:\` | 308.55 GiB used, 644.16 GiB free |
| Power plan | Balanced (`381b4222-f694-41f0-9685-ff5bb260df2e`) |
| AC and battery state | Plugged in (`BatteryStatus: 2`), 91% charge |
| GPU (informational only) | AMD Radeon 780M Graphics, driver 32.0.22024.3004 (CPU-only project; GPU not evaluated) |
| Antivirus real-time scanning | Microsoft Defender `AMRunningMode: Normal`, `AntivirusEnabled: True`, `RealTimeProtectionEnabled: True` |
| Windows `LongPathsEnabled` | `0` (disabled) |

## Toolchains and CLI tools

| Tool | Status | Version or path |
|---|---|---|
| Git | Installed | `git version 2.56.1.windows.1` at `C:\Program Files\Git\cmd\git.exe` |
| GitHub CLI (`gh`) | Missing | Not on `PATH` |
| Python | Installed | `Python 3.11.9` at `C:\Users\Andrey\AppData\Local\Programs\Python\Python311\python.exe` |
| Python `pip` | Installed | `pip 24.0` |
| Python `venv` | Working | `import venv` succeeded on Python 3.11.9 |
| WindowsApps Python stubs | Present after real Python | `C:\Users\Andrey\AppData\Local\Microsoft\WindowsApps\python.exe` and `python3.exe` |
| Python launcher (`py`) | Missing | Not on `PATH` |
| Conda | Absent | Not on `PATH` (matches project rule: use `venv` + `pip` only) |
| `uv` | Installed | `C:\Users\Andrey\AppData\Local\Microsoft\WinGet\Links\uv.exe` |
| `rustup` | Installed | `1.29.3 (edbc831ce 2026-11-02)` at `C:\Users\Andrey\.cargo\bin\rustup.exe` |
| `rustc` | Installed | `1.100.0 (0ef1bc386 2026-11-09)` |
| `cargo` | Installed | `1.100.0 (3acc79c0c 2026-11-05)` |
| Rust toolchains | Two installed | `stable-x86_64-pc-windows-msvc` (active, default), `stable-x86_64-pc-windows-gnu` |
| Installed MSVC components | Installed | `cargo`, `clippy`, `rust-docs`, `rust-std`, `rustc`, `rustfmt` (all `x86_64-pc-windows-msvc`), plus `rust-std-x86_64-pc-windows-gnu` |
| Visual Studio C++ | Installed | Visual Studio Community 2026 (`18.12.1+12412.261`) at `C:\Program Files\Microsoft Visual Studio\18\Community` |
| MSVC toolset | Installed | `14.52.37025`; `link.exe` verified at `VC\Tools\MSVC\14.52.37025\bin\Hostx64\x64\link.exe` (3,592,544 bytes) |
| Windows SDK | Installed | `10.0.26100.0` |
| `cmake` and `ninja` on `PATH` | Installed (MinGW64) | WinLibs POSIX MSVCRT package via WinGet (`...\mingw64\bin\cmake.exe` and `ninja.exe`) |
| `node` and `npm` | Installed | `C:\Program Files\nodejs\node.exe` and `npm.ps1` |
| `RUSTUP_HOME` / `CARGO_HOME` env vars | Unset (defaults in use) | Cargo binaries reside under `C:\Users\Andrey\.cargo\bin` |

No Rust install is required. Both `rustc 1.100.0` and MSVC `14.52.37025` are already present.

## Cargo utilities present and missing

Present in `C:\Users\Andrey\.cargo\bin`: `cargo`, `cargo-clippy`, `cargo-expand`, `cargo-fmt`, `cargo-miri`, `clippy-driver`, `flutter_rust_bridge_codegen`, `rls`, `rust-analyzer`, `rust-gdb`, `rust-gdbgui`, `rust-lldb`, `rustc`, `rustdoc`, `rustfmt`, `rustup`.

Missing (needed only in Phase 8 hardening or optional checks): `cargo-audit`, `cargo-deny`, `cargo-mutants`, `cargo-llvm-cov`, `cargo-cyclonedx`. Installing any of these will wait for explicit approval in the appropriate phase.

## Windows ONNX Runtime DLL hazard check

A stale system DLL is present on `PATH`:

| Field | Observed value |
|---|---|
| Path | `C:\WINDOWS\system32\onnxruntime.dll` |
| Size | 10,675,544 bytes |
| FileVersion | `1.17.260914-0959.1.os-germanium.2f9444f` |
| ProductVersion | `1.17.260914-0959.1.os-germanium.2f9444f` |
| CompanyName | Microsoft Corporation |
| SHA-256 | `2FE8A8564895A73D3B13A99CD206065DDCC11831A52E57CE3C19B839BE72F975` |
| `ORT_DYLIB_PATH` env var | Unset |

This matches the exact failure mode described in the spec: if `ort` uses `load-dynamic` without an explicit `ORT_DYLIB_PATH` or `ort::init_from(abs_path)`, Windows loader resolution can bind `onnxruntime.dll` 1.17 from `System32` and fail. Never modify `System32`. Mitigate inside the harness and runtime by setting `ORT_DYLIB_PATH` explicitly to an absolute path and verifying the loaded DLL SHA-256 at startup.

## Workspace inspection

- Path: `C:\Users\Andrey\Desktop\Sousse Research\High-Performance Medical AI Inference Engine` (84 characters, contains spaces).
- Contents: only `desktop.ini` (137 bytes, modified 2026-12-15). No `SPEC.md`, no source files, no `data/`, no `models/`.
- Git status: not a git repository (`fatal: not a git repository (or any of the parent directories): .git`).
- Parent folder sibling directories (names listed only; none opened or inspected): `High-Performance Medical AI Inference Engine`, `Intelligent Cardiac MRI Analysis System`, `Motion2Mechanics`, `NeuroSignal`, `RSnU-Net`, `Website Portfolio`.

## Network reachability

Read-only HTTP checks run on 2026-12-19:

| Endpoint | Method | Result |
|---|---|---|
| `https://crates.io/api/v1/crates/ort` | GET | HTTP 200 (`max_version=2.0.0-rc.15`, `max_stable_version=` empty) |
| `https://crates.io` | HEAD | HTTP 404 (expected for SPA root HEAD; API GET returned 200) |
| `https://pypi.org` | HEAD | HTTP 200 |
| `https://huggingface.co` | HEAD | HTTP 200 |
| `https://github.com` | HEAD | HTTP 200 |
| `https://docs.rs` | HEAD | HTTP 200 |
| `https://api.crossref.org` | HEAD | HTTP 200 |

## Notes on reproducibility of this audit

Key commands run:

- `Get-CimInstance Win32_OperatingSystem`, `Win32_Processor`, `Win32_ComputerSystem`, `Win32_Battery`, `Win32_VideoController`
- `Get-PSDrive -PSProvider FileSystem`
- `powercfg /getactivescheme`
- `Get-MpComputerStatus`
- `git --version`, `python --version`, `python -m pip --version`, `rustup toolchain list`, `rustup component list --installed`, `rustc --version`, `cargo --version`
- `vswhere.exe -all -products * -format json` and `-requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64`
- `Get-Item C:\WINDOWS\system32\onnxruntime.dll` and `Get-FileHash -Algorithm SHA256`
- `Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled`
