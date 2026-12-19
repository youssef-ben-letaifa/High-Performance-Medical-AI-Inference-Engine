param(
    [switch]$Quick,
    [switch]$Full
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not $Quick -and -not $Full) {
    $Quick = $true
}

$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Missing .venv at $VenvPy. Run python -m venv .venv and install python_reference/requirements.txt first."
}

Write-Host "[1/6] Generating deterministic synthetic fixtures..."
& $VenvPy "tests\oracle\generate_fixtures.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/6] Running Python checks (ruff, mypy, pytest)..."
& (Join-Path $Root ".venv\Scripts\ruff.exe") check --config "python_reference\pyproject.toml" python_reference scripts
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& (Join-Path $Root ".venv\Scripts\mypy.exe") --config-file "python_reference\pyproject.toml" "python_reference\medinfer_ref"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& (Join-Path $Root ".venv\Scripts\pytest.exe") -c "python_reference\pyproject.toml" "python_reference\tests"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/6] Building release binary and running Rust tests + clippy (--locked)..."
cargo build --release --locked --bin medinfer
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cargo test --workspace --locked
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cargo clippy --workspace --locked --all-targets
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$OnnxModel = Join-Path $Root "models\ventricular_short_axis_3label.onnx"
if (Test-Path $OnnxModel) {
    Write-Host "[4/6] Running parity campaign and E8 hostile CLI suite..."
    & $VenvPy "scripts\run_parity_campaign.py"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($Quick) {
        Write-Host "[5/6] Running quick benchmark pass (synthetic)..."
        & $VenvPy "benchmarks\run_benchmarks.py" --quick --skip-e7
    } else {
        Write-Host "[5/6] Running full benchmark suite E3-E7..."
        & $VenvPy "benchmarks\run_benchmarks.py"
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[6/6] Running statistical analysis..."
    & $VenvPy "analysis\analyze_results.py"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[4-6/6] Skipping model parity/benchmarks (models/ventricular_short_axis_3label.onnx not present)."
}

& $VenvPy "tools\check_claims.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "MedInfer-RS reproduction complete."
