#![forbid(unsafe_code)]
//! MONAI-equivalent 2D sliding-window tiling engine.

use medinfer_core::MedInferError;
use ndarray::{Array2, Array3, Array4};

/// A single 2D sliding window region inside the padded image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileWindow {
    /// Starting row index in the padded 2D array.
    pub row_start: usize,
    /// Starting column index in the padded 2D array.
    pub col_start: usize,
    /// Window height in pixels (equals `roi_size[0]`).
    pub height: usize,
    /// Window width in pixels (equals `roi_size[1]`).
    pub width: usize,
}

/// Complete padding and window-enumeration plan for a 2D slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilingPlan {
    /// Original unpadded slice shape `[height, width]`.
    pub orig_shape: [usize; 2],
    /// Shape after padding smaller dimensions up to `roi_size`.
    pub padded_shape: [usize; 2],
    /// Leading padding applied before each axis `[row_before, col_before]`.
    pub pad_before: [usize; 2],
    /// Trailing padding applied after each axis `[row_after, col_after]`.
    pub pad_after: [usize; 2],
    /// Sliding-window patch size `[roi_h, roi_w]`.
    pub roi_size: [usize; 2],
    /// Computed scan interval per axis (`_get_scan_interval`).
    pub scan_interval: [usize; 2],
    /// Row-major ordered sliding windows covering `padded_shape`.
    pub windows: Vec<TileWindow>,
}

/// Compute padding, scan intervals, and row-major windows matching MONAI 1.6.2
/// `sliding_window_inference` / `_get_scan_interval` / `dense_patch_slices`.
pub fn plan_sliding_window_2d(
    orig_shape: [usize; 2],
    roi_size: [usize; 2],
    overlap: f64,
) -> Result<TilingPlan, MedInferError> {
    if orig_shape[0] == 0 || orig_shape[1] == 0 {
        return Err(MedInferError::InvalidDimension(format!(
            "orig_shape dimensions must be >= 1, got {orig_shape:?}"
        )));
    }
    if roi_size[0] == 0 || roi_size[1] == 0 {
        return Err(MedInferError::InvalidConfig(format!(
            "roi_size dimensions must be >= 1, got {roi_size:?}"
        )));
    }
    if !overlap.is_finite() || !(0.0..1.0).contains(&overlap) {
        return Err(MedInferError::InvalidConfig(format!(
            "overlap must be finite and in [0.0, 1.0), got {overlap}"
        )));
    }

    let mut padded_shape = [0usize; 2];
    let mut pad_before = [0usize; 2];
    let mut pad_after = [0usize; 2];
    let mut scan_interval = [0usize; 2];
    let mut starts: [Vec<usize>; 2] = [Vec::new(), Vec::new()];

    for axis in 0..2 {
        let orig = orig_shape[axis];
        let roi = roi_size[axis];
        if orig < roi {
            let diff = roi - orig;
            let before = diff / 2;
            let after = diff - before;
            pad_before[axis] = before;
            pad_after[axis] = after;
            padded_shape[axis] = roi;
        } else {
            padded_shape[axis] = orig;
        }

        let padded = padded_shape[axis];
        let interval = if roi == padded {
            roi
        } else {
            let raw = (roi as f64 * (1.0 - overlap)) as usize;
            raw.max(1)
        };
        scan_interval[axis] = interval;

        let max_steps = padded.div_ceil(interval);
        let mut scan_num = max_steps;
        for d in 0..max_steps {
            if d.saturating_mul(interval).saturating_add(roi) >= padded {
                scan_num = d + 1;
                break;
            }
        }

        let mut axis_starts = Vec::with_capacity(scan_num);
        for idx in 0..scan_num {
            let raw_start = idx.saturating_mul(interval);
            let overshoot = raw_start.saturating_add(roi).saturating_sub(padded);
            axis_starts.push(raw_start.saturating_sub(overshoot));
        }
        starts[axis] = axis_starts;
    }

    let mut windows = Vec::with_capacity(starts[0].len().saturating_mul(starts[1].len()));
    for &row_start in &starts[0] {
        for &col_start in &starts[1] {
            windows.push(TileWindow {
                row_start,
                col_start,
                height: roi_size[0],
                width: roi_size[1],
            });
        }
    }

    Ok(TilingPlan {
        orig_shape,
        padded_shape,
        pad_before,
        pad_after,
        roi_size,
        scan_interval,
        windows,
    })
}

/// Pad a 2D slice to `plan.padded_shape` with constant value `cval`.
pub fn pad_2d_constant(slice: &Array2<f32>, plan: &TilingPlan, cval: f32) -> Array2<f32> {
    let mut padded = Array2::from_elem((plan.padded_shape[0], plan.padded_shape[1]), cval);
    let r0 = plan.pad_before[0];
    let c0 = plan.pad_before[1];
    for r in 0..plan.orig_shape[0] {
        for c in 0..plan.orig_shape[1] {
            padded[[r0 + r, c0 + c]] = slice[[r, c]];
        }
    }
    padded
}

/// Run MONAI-equivalent 2D sliding-window inference with constant overlap blending.
///
/// Each window is passed to `predictor` as an `Array4<f32>` of shape
/// `(1, 1, roi_size[0], roi_size[1])` and must return `(1, out_channels, roi_size[0], roi_size[1])`.
/// Overlapping predictions are summed with constant weight `1.0`, divided by the per-pixel
/// coverage count in `f32`, and unpadded back to the input slice shape. Returns
/// `(logits, num_windows)`.
pub fn run_sliding_window_2d<F>(
    slice: &Array2<f32>,
    roi_size: [usize; 2],
    overlap: f64,
    cval: f32,
    out_channels: usize,
    mut predictor: F,
) -> Result<(Array3<f32>, usize), MedInferError>
where
    F: FnMut(&Array4<f32>) -> Result<Array4<f32>, MedInferError>,
{
    if out_channels == 0 {
        return Err(MedInferError::InvalidConfig(
            "out_channels must be >= 1".to_string(),
        ));
    }

    let orig_h = slice.nrows();
    let orig_w = slice.ncols();
    let plan = plan_sliding_window_2d([orig_h, orig_w], roi_size, overlap)?;
    let padded = pad_2d_constant(slice, &plan, cval);

    let pad_h = plan.padded_shape[0];
    let pad_w = plan.padded_shape[1];
    let mut output = Array3::<f32>::zeros((out_channels, pad_h, pad_w));
    let mut count_map = Array2::<f32>::zeros((pad_h, pad_w));
    let mut tile_buf = Array4::<f32>::zeros((1, 1, roi_size[0], roi_size[1]));

    let expected_out_shape = (1, out_channels, roi_size[0], roi_size[1]);
    for win in &plan.windows {
        let r0 = win.row_start;
        let c0 = win.col_start;

        for r in 0..win.height {
            for c in 0..win.width {
                tile_buf[[0, 0, r, c]] = padded[[r0 + r, c0 + c]];
            }
        }

        let pred = predictor(&tile_buf)?;
        if pred.dim() != expected_out_shape {
            return Err(MedInferError::ShapeMismatch {
                expected: format!("{expected_out_shape:?}"),
                actual: format!("{:?}", pred.dim()),
            });
        }

        for ch in 0..out_channels {
            for r in 0..win.height {
                for c in 0..win.width {
                    output[[ch, r0 + r, c0 + c]] += pred[[0, ch, r, c]];
                }
            }
        }
        for r in 0..win.height {
            for c in 0..win.width {
                count_map[[r0 + r, c0 + c]] += 1.0_f32;
            }
        }
    }

    let pb_r = plan.pad_before[0];
    let pb_c = plan.pad_before[1];
    let mut result = Array3::<f32>::zeros((out_channels, orig_h, orig_w));
    for ch in 0..out_channels {
        for r in 0..orig_h {
            for c in 0..orig_w {
                let count = count_map[[pb_r + r, pb_c + c]];
                result[[ch, r, c]] = output[[ch, pb_r + r, pb_c + c]] / count;
            }
        }
    }

    Ok((result, plan.windows.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_inputs() {
        assert!(plan_sliding_window_2d([0, 256], [256, 256], 0.25).is_err());
        assert!(plan_sliding_window_2d([256, 256], [0, 256], 0.25).is_err());
        assert!(plan_sliding_window_2d([256, 256], [256, 256], 1.0).is_err());
        assert!(plan_sliding_window_2d([256, 256], [256, 256], -0.1).is_err());
        assert!(plan_sliding_window_2d([256, 256], [256, 256], f64::NAN).is_err());

        let slice = Array2::zeros((16, 16));
        let err = run_sliding_window_2d(&slice, [16, 16], 0.25, 0.0, 0, |_| {
            Ok(Array4::zeros((1, 0, 16, 16)))
        });
        assert!(err.is_err());

        let bad_shape = run_sliding_window_2d(&slice, [16, 16], 0.25, 0.0, 4, |_| {
            Ok(Array4::zeros((1, 3, 16, 16)))
        });
        assert!(matches!(bad_shape, Err(MedInferError::ShapeMismatch { .. })));
    }

    #[test]
    fn pads_odd_difference_with_floor_before_and_ceil_after() {
        let Ok(plan) = plan_sliding_window_2d([255, 257], [256, 256], 0.25) else {
            panic!("valid plan");
        };
        assert_eq!(plan.pad_before, [0, 0]);
        assert_eq!(plan.pad_after, [1, 0]);
        assert_eq!(plan.padded_shape, [256, 257]);
        assert_eq!(plan.scan_interval, [256, 192]);
        assert_eq!(plan.windows.len(), 2);
        assert_eq!(plan.windows[0].col_start, 0);
        assert_eq!(plan.windows[1].col_start, 1);

        let Ok(odd_plan) = plan_sliding_window_2d([253, 251], [256, 256], 0.25) else {
            panic!("valid plan");
        };
        assert_eq!(odd_plan.pad_before, [1, 2]);
        assert_eq!(odd_plan.pad_after, [2, 3]);
    }
}
