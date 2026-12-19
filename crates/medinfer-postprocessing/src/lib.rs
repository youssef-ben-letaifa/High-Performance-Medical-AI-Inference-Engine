#![forbid(unsafe_code)]
//! Channel-wise softmax, argmax, and output mask assembly.

use medinfer_core::MedInferError;
use ndarray::{Array2, Array3};

/// Compute numerically stable max-subtracted softmax along channel axis `0`.
///
/// Expects shape `(C, H, W)` with `C >= 1`. Returns an array of identical shape
/// where probabilities along axis `0` sum to `1.0` (within `f32` precision) for
/// every finite spatial position.
pub fn softmax_channels_3d(logits: &Array3<f32>) -> Result<Array3<f32>, MedInferError> {
    let (channels, height, width) = logits.dim();
    if channels == 0 {
        return Err(MedInferError::InvalidDimension(
            "softmax requires at least 1 channel (axis 0)".to_string(),
        ));
    }

    let mut out = Array3::<f32>::zeros((channels, height, width));
    for r in 0..height {
        for c in 0..width {
            let mut max_val = logits[[0, r, c]];
            for ch in 1..channels {
                let v = logits[[ch, r, c]];
                if v.is_nan() || v > max_val {
                    max_val = v;
                }
            }

            let mut sum = 0.0_f32;
            for ch in 0..channels {
                let e = (logits[[ch, r, c]] - max_val).exp();
                out[[ch, r, c]] = e;
                sum += e;
            }
            for ch in 0..channels {
                out[[ch, r, c]] /= sum;
            }
        }
    }
    Ok(out)
}

/// Compute `argmax` along channel axis `0` returning `u8` class indices.
///
/// Rejects `C == 0` or `C > 256` (since labels must fit in `u8`). Exact ties
/// select the lowest channel index, matching NumPy and PyTorch `argmax`.
pub fn argmax_channels_3d(probs: &Array3<f32>) -> Result<Array2<u8>, MedInferError> {
    let (channels, height, width) = probs.dim();
    if channels == 0 || channels > 256 {
        return Err(MedInferError::InvalidDimension(format!(
            "argmax channel count must be in 1..=256, got {channels}"
        )));
    }

    let mut mask = Array2::<u8>::zeros((height, width));
    for r in 0..height {
        for c in 0..width {
            let mut best_idx = 0_u8;
            let mut best_val = probs[[0, r, c]];
            for ch in 1..channels {
                let v = probs[[ch, r, c]];
                if v > best_val {
                    best_val = v;
                    best_idx = ch as u8;
                }
            }
            mask[[r, c]] = best_idx;
        }
    }
    Ok(mask)
}

/// Convert raw channel-first logits `(C, H, W)` into a 2D `u8` label mask `(H, W)`
/// via numerically stable `softmax` followed by lowest-index-wins `argmax`.
///
/// Matches `docs/CONTRACTS.md` Stage `S09_softmax_argmax`.
pub fn logits_to_mask_2d(logits: &Array3<f32>) -> Result<Array2<u8>, MedInferError> {
    let channels = logits.shape()[0];
    if channels == 0 || channels > 256 {
        return Err(MedInferError::InvalidDimension(format!(
            "logits channel count must be in 1..=256, got {channels}"
        )));
    }
    let probs = softmax_channels_3d(logits)?;
    argmax_channels_3d(&probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_is_numerically_stable_for_large_positive_and_negative_logits() {
        let mut logits = Array3::<f32>::zeros((4, 1, 2));
        // Large positive logits at (0, 0).
        logits[[0, 0, 0]] = 1000.0;
        logits[[1, 0, 0]] = 1001.0;
        logits[[2, 0, 0]] = 999.0;
        logits[[3, 0, 0]] = 1000.0;
        // Large negative logits at (0, 1).
        logits[[0, 0, 1]] = -1000.0;
        logits[[1, 0, 1]] = -999.0;
        logits[[2, 0, 1]] = -1001.0;
        logits[[3, 0, 1]] = -1000.0;

        let Ok(probs) = softmax_channels_3d(&logits) else {
            panic!("softmax should succeed");
        };
        assert!(probs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        let sum0: f32 = (0..4).map(|ch| probs[[ch, 0, 0]]).sum();
        let sum1: f32 = (0..4).map(|ch| probs[[ch, 0, 1]]).sum();
        assert!((sum0 - 1.0).abs() <= 1.0e-6, "sum0={sum0}");
        assert!((sum1 - 1.0).abs() <= 1.0e-6, "sum1={sum1}");

        // Compare against reference small-magnitude logits [0, 1, -1, 0] and [-1, 0, -2, -1].
        let denom = 1.0_f32 + (-1.0_f32).exp() * 2.0 + (-2.0_f32).exp();
        let expected_peak = 1.0_f32 / denom;
        assert!((probs[[1, 0, 0]] - expected_peak).abs() <= 1.0e-6);
        assert!((probs[[1, 0, 1]] - expected_peak).abs() <= 1.0e-6);
    }

    #[test]
    fn softmax_probabilities_sum_to_one_across_grid() {
        let logits = Array3::from_shape_fn((4, 3, 5), |(ch, r, c)| {
            (ch as f32) * 0.7 - (r as f32) * 0.3 + (c as f32) * 0.2
        });
        let Ok(probs) = softmax_channels_3d(&logits) else {
            panic!("softmax should succeed");
        };
        for r in 0..3 {
            for c in 0..5 {
                let s: f32 = (0..4).map(|ch| probs[[ch, r, c]]).sum();
                assert!((s - 1.0).abs() <= 1.0e-6, "({r},{c}) sum={s}");
            }
        }
    }

    #[test]
    fn argmax_tie_breaking_picks_lowest_index() {
        let mut probs = Array3::<f32>::zeros((4, 2, 2));
        // (0, 0): exact four-way tie -> 0.
        for ch in 0..4 {
            probs[[ch, 0, 0]] = 0.25;
        }
        // (0, 1): tie between 1 and 3 -> 1.
        probs[[0, 0, 1]] = 0.1;
        probs[[1, 0, 1]] = 0.45;
        probs[[2, 0, 1]] = 0.0;
        probs[[3, 0, 1]] = 0.45;
        // (1, 0): tie between 2 and 3 -> 2.
        probs[[0, 1, 0]] = 0.0;
        probs[[1, 1, 0]] = 0.2;
        probs[[2, 1, 0]] = 0.4;
        probs[[3, 1, 0]] = 0.4;
        // (1, 1): unique max at 3 -> 3.
        probs[[3, 1, 1]] = 1.0;

        let Ok(mask) = argmax_channels_3d(&probs) else {
            panic!("argmax should succeed");
        };
        assert_eq!(mask[[0, 0]], 0);
        assert_eq!(mask[[0, 1]], 1);
        assert_eq!(mask[[1, 0]], 2);
        assert_eq!(mask[[1, 1]], 3);
    }

    #[test]
    fn logits_to_mask_end_to_end_and_rejects_invalid_channels() {
        let mut logits = Array3::<f32>::zeros((4, 1, 2));
        logits[[0, 0, 0]] = 1000.0;
        logits[[2, 0, 0]] = 1000.0; // tie between 0 and 2 -> 0
        logits[[3, 0, 1]] = 5.0;
        logits[[1, 0, 1]] = -2.0;

        let Ok(mask) = logits_to_mask_2d(&logits) else {
            panic!("logits_to_mask_2d should succeed");
        };
        assert_eq!(mask[[0, 0]], 0);
        assert_eq!(mask[[0, 1]], 3);

        let empty = Array3::<f32>::zeros((0, 2, 2));
        assert!(softmax_channels_3d(&empty).is_err());
        assert!(argmax_channels_3d(&empty).is_err());
        assert!(logits_to_mask_2d(&empty).is_err());

        let too_many = Array3::<f32>::zeros((257, 1, 1));
        assert!(argmax_channels_3d(&too_many).is_err());
        assert!(logits_to_mask_2d(&too_many).is_err());

        // Exactly 256 channels is allowed (indices 0..=255).
        let mut max_ok = Array3::<f32>::zeros((256, 1, 1));
        max_ok[[255, 0, 0]] = 1.0;
        let Ok(max_mask) = argmax_channels_3d(&max_ok) else {
            panic!("256 channels should succeed");
        };
        assert_eq!(max_mask[[0, 0]], 255);
    }
}
