//! Integration tests verifying `medinfer-tiling` against MONAI E2 oracle fixtures.

use std::fs;
use std::path::PathBuf;

use medinfer_tiling::{plan_sliding_window_2d, run_sliding_window_2d};
use ndarray::{Array2, Array4};
use serde_json::Value;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("tiling")
}

fn read_f32_le(path: &PathBuf) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(format!("byte length {} not divisible by 4", bytes.len()));
    }
    Ok(chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

fn parse_usize_pair(v: &Value, field: &str) -> Result<[usize; 2], String> {
    let arr = v
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array field {field}"))?;
    if arr.len() != 2 {
        return Err(format!("field {field} expected len 2"));
    }
    let a = arr[0]
        .as_u64()
        .ok_or_else(|| format!("{field}[0] not u64"))? as usize;
    let b = arr[1]
        .as_u64()
        .ok_or_else(|| format!("{field}[1] not u64"))? as usize;
    Ok([a, b])
}

fn parse_shape_4(v: &Value, field: &str) -> Result<[usize; 4], String> {
    let arr = v
        .get(field)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array field {field}"))?;
    if arr.len() != 4 {
        return Err(format!("field {field} expected len 4"));
    }
    Ok([
        arr[0].as_u64().ok_or("shape[0]")? as usize,
        arr[1].as_u64().ok_or("shape[1]")? as usize,
        arr[2].as_u64().ok_or("shape[2]")? as usize,
        arr[3].as_u64().ok_or("shape[3]")? as usize,
    ])
}

/// Exact reproduction of `linear_spatial_poly_4ch_v1` from
/// `tests/fixtures/tiling/tiling_expected.json`.
fn linear_spatial_poly_4ch_v1(tile: &Array4<f32>) -> Array4<f32> {
    let (_, _, h, w) = tile.dim();
    let h_denom = (h - 1) as f32;
    let w_denom = (w - 1) as f32;
    let mut out = Array4::<f32>::zeros((1, 4, h, w));
    for u in 0..h {
        let y = (u as f32) / h_denom;
        for v in 0..w {
            let z = (v as f32) / w_denom;
            let x = tile[[0, 0, u, v]];
            out[[0, 0, u, v]] = 0.75 * x + 0.30 * y - 0.15 * z + 0.10;
            out[[0, 1, u, v]] = -0.50 * x + 0.25 * (1.0 - y) + 0.40 * z - 0.05;
            out[[0, 2, u, v]] = 1.20 * x + 0.50 * (y - 0.5) * (z - 0.5) + 0.20;
            out[[0, 3, u, v]] = 0.25 * x - 0.35 * y + 0.60 * (z * z) - 0.12;
        }
    }
    out
}

#[test]
fn e2_tiling_matches_monai_oracle_all_cases() -> Result<(), String> {
    let dir = fixtures_dir();
    let json_path = dir.join("tiling_expected.json");
    let raw = fs::read_to_string(&json_path)
        .map_err(|e| format!("failed reading {}: {e}", json_path.display()))?;
    let spec: Value =
        serde_json::from_str(&raw).map_err(|e| format!("failed parsing JSON: {e}"))?;

    let roi_size = parse_usize_pair(&spec, "roi_size")?;
    let cval = spec
        .get("cval")
        .and_then(Value::as_f64)
        .ok_or("missing cval")? as f32;
    let cases = spec
        .get("cases")
        .and_then(Value::as_array)
        .ok_or("missing cases array")?;
    assert!(!cases.is_empty(), "expected non-empty oracle cases");

    let mut global_max_diff = 0.0_f32;
    for case in cases {
        let id = case
            .get("id")
            .and_then(Value::as_str)
            .ok_or("missing case id")?;
        let input_shape = parse_shape_4(case, "input_shape")?;
        let output_shape = parse_shape_4(case, "output_shape")?;
        let overlap = case
            .get("overlap")
            .and_then(Value::as_f64)
            .ok_or("missing overlap")?;
        let expected_pad_before = parse_usize_pair(case, "pad_before")?;
        let expected_pad_after = parse_usize_pair(case, "pad_after")?;
        let expected_padded_shape = parse_usize_pair(case, "padded_shape")?;
        let expected_scan_interval = parse_usize_pair(case, "scan_interval")?;
        let expected_num_windows = case
            .get("num_windows")
            .and_then(Value::as_u64)
            .ok_or("missing num_windows")? as usize;
        let input_file = case
            .get("input_file")
            .and_then(Value::as_str)
            .ok_or("missing input_file")?;
        let output_file = case
            .get("output_file")
            .and_then(Value::as_str)
            .ok_or("missing output_file")?;

        let h = input_shape[2];
        let w = input_shape[3];
        let out_c = output_shape[1];

        let plan = plan_sliding_window_2d([h, w], roi_size, overlap)
            .map_err(|e| format!("{id}: plan failed: {e}"))?;
        assert_eq!(plan.pad_before, expected_pad_before, "{id}: pad_before");
        assert_eq!(plan.pad_after, expected_pad_after, "{id}: pad_after");
        assert_eq!(
            plan.padded_shape, expected_padded_shape,
            "{id}: padded_shape"
        );
        assert_eq!(
            plan.scan_interval, expected_scan_interval,
            "{id}: scan_interval"
        );
        assert_eq!(
            plan.windows.len(),
            expected_num_windows,
            "{id}: num_windows"
        );

        let in_data = read_f32_le(&dir.join(input_file))?;
        let slice = Array2::from_shape_vec((h, w), in_data)
            .map_err(|e| format!("{id}: input shape error: {e}"))?;
        let expected_out = read_f32_le(&dir.join(output_file))?;

        let (actual, num_windows) =
            run_sliding_window_2d(&slice, roi_size, overlap, cval, out_c, |tile| {
                Ok(linear_spatial_poly_4ch_v1(tile))
            })
            .map_err(|e| format!("{id}: run failed: {e}"))?;

        assert_eq!(num_windows, expected_num_windows, "{id}: num_windows");
        assert_eq!(actual.dim(), (out_c, h, w), "{id}: output dim");

        let mut case_max_diff = 0.0_f32;
        for ch in 0..out_c {
            for r in 0..h {
                for c in 0..w {
                    let flat_idx = (ch * h + r) * w + c;
                    let diff = (actual[[ch, r, c]] - expected_out[flat_idx]).abs();
                    if diff > case_max_diff {
                        case_max_diff = diff;
                    }
                }
            }
        }
        if case_max_diff > global_max_diff {
            global_max_diff = case_max_diff;
        }
        assert!(
            case_max_diff <= 1.0e-6,
            "{id}: max abs diff {case_max_diff} exceeded 1.0e-6"
        );
    }

    eprintln!(
        "E2 oracle passed {} cases, global_max_abs_diff={global_max_diff:.3e}",
        cases.len()
    );
    Ok(())
}
