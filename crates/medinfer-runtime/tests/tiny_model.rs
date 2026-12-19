#![forbid(unsafe_code)]
//! Integration tests for `medinfer-runtime`, including the `RS-ORT-B` dynamic DLL feasibility gate.

use std::path::{Path, PathBuf};
use std::time::Instant;

use medinfer_core::{MedInferError, OrtKnobs};
use medinfer_runtime::{CPU_EXECUTION_PROVIDER, OrtSession, init_ort_verified, resolve_dll_path};
use ndarray::{Array4, ShapeBuilder};
use serde_json::Value;

const PINNED_ORT_DLL_REL: &str = r".venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll";
const PINNED_ORT_DLL_SHA256: &str =
    "7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952";
const TIER_A_TOL: f32 = 1.0e-5;

struct GoldenFixture {
    model_file: String,
    model_sha256: String,
    ort_dll_sha256: String,
    input_shape: [usize; 4],
    output_shape: [usize; 4],
    input: Array4<f32>,
    expected_output: Array4<f32>,
}

fn json_str<'a>(val: &'a Value, key: &str) -> Result<&'a str, Box<dyn std::error::Error>> {
    val.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing or non-string JSON field '{key}'").into())
}

fn json_shape4(val: &Value, key: &str) -> Result<[usize; 4], Box<dyn std::error::Error>> {
    let arr = val
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing or non-array JSON field '{key}'"))?;
    if arr.len() != 4 {
        return Err(format!("expected 4-element shape for '{key}', got {}", arr.len()).into());
    }
    let mut shape = [0usize; 4];
    for (dst, elem) in shape.iter_mut().zip(arr.iter()) {
        *dst = elem
            .as_u64()
            .ok_or_else(|| format!("non-integer shape entry in '{key}'"))? as usize;
    }
    Ok(shape)
}

fn json_tensor4(val: &Value, key: &str, shape: [usize; 4]) -> Result<Array4<f32>, Box<dyn std::error::Error>> {
    let mut flat = Vec::with_capacity(shape[0] * shape[1] * shape[2] * shape[3]);
    let d0 = val
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing or non-array JSON field '{key}'"))?;
    for n in d0 {
        for c in n.as_array().ok_or("expected array at dim 1")? {
            for h in c.as_array().ok_or("expected array at dim 2")? {
                for w in h.as_array().ok_or("expected array at dim 3")? {
                    flat.push(w.as_f64().ok_or("expected numeric tensor element")? as f32);
                }
            }
        }
    }
    Ok(Array4::from_shape_vec(shape, flat)?)
}

fn parse_golden(text: &str) -> Result<GoldenFixture, Box<dyn std::error::Error>> {
    let val: Value = serde_json::from_str(text)?;
    let input_shape = json_shape4(&val, "input_shape")?;
    let output_shape = json_shape4(&val, "output_shape")?;
    Ok(GoldenFixture {
        model_file: json_str(&val, "model_file")?.to_string(),
        model_sha256: json_str(&val, "model_sha256")?.to_string(),
        ort_dll_sha256: json_str(&val, "ort_dll_sha256")?.to_string(),
        input_shape,
        output_shape,
        input: json_tensor4(&val, "input", input_shape)?,
        expected_output: json_tensor4(&val, "expected_output", output_shape)?,
    })
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn max_abs_diff(a: &Array4<f32>, b: &Array4<f32>) -> Result<f32, Box<dyn std::error::Error>> {
    if a.shape() != b.shape() {
        return Err(format!("shape mismatch: {:?} vs {:?}", a.shape(), b.shape()).into());
    }
    let mut max_diff = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = (x - y).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    Ok(max_diff)
}

#[test]
fn resolve_dll_path_without_explicit_or_env_fails() {
    if std::env::var_os("ORT_DYLIB_PATH").is_some_and(|v| !v.is_empty()) {
        eprintln!("skipping unset ORT_DYLIB_PATH check because ORT_DYLIB_PATH is set externally");
        return;
    }
    let err = resolve_dll_path(None);
    assert!(
        matches!(err, Err(MedInferError::DllNotSpecified)),
        "expected DllNotSpecified, got {err:?}"
    );
}

#[test]
fn resolve_dll_path_rejects_system32() {
    for bad in [
        r"C:\WINDOWS\system32\onnxruntime.dll",
        r"C:\Windows\SysWOW64\onnxruntime.dll",
    ] {
        let err = resolve_dll_path(Some(Path::new(bad)));
        assert!(
            matches!(err, Err(MedInferError::InvalidPath { .. })),
            "expected InvalidPath for {bad}, got {err:?}"
        );
    }
}

#[test]
fn wrong_dll_sha256_returns_hash_mismatch() {
    let dll_path = repo_root().join(PINNED_ORT_DLL_REL);
    let wrong_hash = "0000000000000000000000000000000000000000000000000000000000000000";
    let err = init_ort_verified(&dll_path, Some(wrong_hash));
    assert!(
        matches!(err, Err(MedInferError::DllHashMismatch { .. })),
        "expected DllHashMismatch, got {err:?}"
    );
}

#[test]
fn rs_ort_b_tiny_conv_matches_golden_fixture() -> Result<(), Box<dyn std::error::Error>> {
    let root = repo_root();
    let fixture_path = root.join("tests/tiny_model/tiny_conv_golden.json");
    let fixture_text = std::fs::read_to_string(&fixture_path)?;
    let fixture = parse_golden(&fixture_text)?;

    assert_eq!(fixture.ort_dll_sha256, PINNED_ORT_DLL_SHA256);

    let model_path = root.join("tests/tiny_model").join(&fixture.model_file);
    let dll_path = root.join(PINNED_ORT_DLL_REL);
    let knobs = OrtKnobs::default();

    let mut session = OrtSession::load(
        &model_path,
        Some(&dll_path),
        Some(PINNED_ORT_DLL_SHA256),
        &knobs,
        "RS-ORT-B",
    )?;

    assert_eq!(session.arm(), "RS-ORT-B");
    assert_eq!(session.model_sha256(), fixture.model_sha256);
    assert_eq!(session.ort_dll_sha256(), PINNED_ORT_DLL_SHA256);
    assert!(
        session.ort_api_minor() >= 31,
        "expected ORT api minor >= 31, got {}",
        session.ort_api_minor()
    );
    assert_eq!(session.execution_provider(), CPU_EXECUTION_PROVIDER);
    assert_eq!(session.knobs(), &knobs);

    let input = &fixture.input;
    let expected = &fixture.expected_output;

    let actual = session.run_f32(input)?;
    assert_eq!(actual.shape(), &fixture.output_shape);

    let diff = max_abs_diff(&actual, expected)?;
    println!(
        "RS-ORT-B tiny_conv: api_minor={} ep={} max_abs_diff={diff:.9e} (limit={TIER_A_TOL:.1e})",
        session.ort_api_minor(),
        session.execution_provider()
    );
    assert!(
        diff <= TIER_A_TOL,
        "max abs diff {diff} exceeded Tier A limit {TIER_A_TOL}"
    );

    // Non-contiguous (Fortran-order) input layout must also succeed and produce identical output.
    let mut non_contig = Array4::<f32>::zeros(fixture.input_shape.f());
    non_contig.assign(input);
    assert!(!non_contig.is_standard_layout());
    let actual_nc = session.run_f32(&non_contig)?;
    let diff_nc = max_abs_diff(&actual_nc, expected)?;
    assert!(diff_nc <= TIER_A_TOL);

    let prov = session.provenance_record("deadbeef", "test-commit");
    assert_eq!(prov.schema_version, "1.0");
    assert_eq!(prov.arm, "RS-ORT-B");
    assert_eq!(prov.execution_provider, CPU_EXECUTION_PROVIDER);
    assert_eq!(prov.ort_dll_sha256, PINNED_ORT_DLL_SHA256);
    assert_eq!(prov.ort_api_minor, session.ort_api_minor());
    assert_eq!(prov.model_sha256, fixture.model_sha256);
    assert_eq!(prov.input_sha256, "deadbeef");
    assert_eq!(prov.git_commit, "test-commit");

    // Re-init with a different file path in the same process must fail with InvalidConfig.
    let other_path = fixture_path;
    let switch_err = init_ort_verified(&other_path, None);
    assert!(
        matches!(switch_err, Err(MedInferError::InvalidConfig(_))),
        "expected InvalidConfig when switching DLL path in-process, got {switch_err:?}"
    );

    Ok(())
}

#[test]
fn smoke_ventricular_short_axis_if_present() -> Result<(), Box<dyn std::error::Error>> {
    let root = repo_root();
    let model_path = root.join("models/ventricular_short_axis_3label.onnx");
    if !model_path.exists() {
        eprintln!(
            "skipping ventricular_short_axis_3label smoke test (model absent at {})",
            model_path.display()
        );
        return Ok(());
    }

    let dll_path = root.join(PINNED_ORT_DLL_REL);
    let knobs = OrtKnobs::default();
    let mut session = OrtSession::load(
        &model_path,
        Some(&dll_path),
        Some(PINNED_ORT_DLL_SHA256),
        &knobs,
        "RS-ORT-B",
    )?;

    let mut input = Array4::<f32>::zeros((1, 1, 256, 256));
    for h in 0..256 {
        for w in 0..256 {
            input[[0, 0, h, w]] = ((h * 256 + w) as f32) / 65_535.0;
        }
    }

    let t0 = Instant::now();
    let out = session.run_f32(&input)?;
    let elapsed = t0.elapsed();

    println!(
        "smoke ventricular_short_axis_3label: shape={:?} elapsed_ms={:.2} api_minor={} ep={}",
        out.shape(),
        elapsed.as_secs_f64() * 1000.0,
        session.ort_api_minor(),
        session.execution_provider()
    );
    assert_eq!(out.shape(), &[1, 4, 256, 256]);
    assert!(
        out.iter().all(|v| v.is_finite()),
        "expected all smoke output logits to be finite"
    );

    Ok(())
}
