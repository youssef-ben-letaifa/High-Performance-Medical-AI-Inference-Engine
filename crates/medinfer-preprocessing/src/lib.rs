#![forbid(unsafe_code)]
//! MONAI-equivalent intensity scaling and layout transforms.

use medinfer_core::{MedInferError, NormalizationMode};
use ndarray::{Array, Array2, Array3, Array4, Axis, Dimension};

/// Insert a leading channel axis yielding shape `(1, I, J, K)`.
///
/// Matches MONAI `EnsureChannelFirstd` for single-channel 3D volumes without
/// reordering spatial axes (`docs/CONTRACTS.md` Stage `S03_channel_first`).
pub fn ensure_channel_first_3d(volume: &Array3<f32>) -> Array4<f32> {
    volume.clone().insert_axis(Axis(0))
}

/// Globally scale a 3D `f32` volume to `[0.0, 1.0]`.
///
/// Matches MONAI `ScaleIntensity(minv=0.0, maxv=1.0, channel_wise=false, dtype=float32)`:
/// when `mina == maxa`, returns `v * 0.0` elementwise; otherwise returns
/// `(v - mina) / (maxa - mina)` in `f32`. Any `NaN` value propagates to all
/// outputs, matching NumPy `min`/`max` semantics.
pub fn scale_intensity_3d(volume: &Array3<f32>) -> Array3<f32> {
    scale_intensity_nd(volume)
}

/// Globally scale a 4D `f32` volume to `[0.0, 1.0]` across all elements.
///
/// Matches MONAI `ScaleIntensity(minv=0.0, maxv=1.0, channel_wise=false, dtype=float32)`:
/// when `mina == maxa`, returns `v * 0.0` elementwise; otherwise returns
/// `(v - mina) / (maxa - mina)` in `f32`. Any `NaN` value propagates to all
/// outputs, matching NumPy `min`/`max` semantics.
pub fn scale_intensity_4d(volume: &Array4<f32>) -> Array4<f32> {
    scale_intensity_nd(volume)
}

fn scale_intensity_nd<D: Dimension>(volume: &Array<f32, D>) -> Array<f32, D> {
    let mut iter = volume.iter().copied();
    let Some(first) = iter.next() else {
        return volume.clone();
    };

    let mut mina = first;
    let mut maxa = first;
    for v in iter {
        if v.is_nan() {
            return Array::from_elem(volume.raw_dim(), f32::NAN);
        }
        if mina.is_nan() {
            return Array::from_elem(volume.raw_dim(), f32::NAN);
        }
        if v < mina {
            mina = v;
        }
        if v > maxa {
            maxa = v;
        }
    }

    if mina.is_nan() {
        return Array::from_elem(volume.raw_dim(), f32::NAN);
    }

    if mina == maxa {
        volume.mapv(|v| v * 0.0)
    } else {
        let range = maxa - mina;
        volume.mapv(|v| (v - mina) / range)
    }
}

/// Apply global z-score normalization `(x - mean) / std` over a 3D `f32` volume.
///
/// Uses `f64` accumulation for mean and population variance (`ddof = 0`) and casts back to `f32`.
/// Returns all `0.0` when `std == 0.0`.
pub fn zscore_3d(volume: &Array3<f32>) -> Array3<f32> {
    let n = volume.len();
    if n == 0 {
        return volume.clone();
    }
    let sum: f64 = volume.iter().map(|&v| f64::from(v)).sum();
    let mean = sum / (n as f64);
    let var: f64 = volume
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let std = var.sqrt();
    if std == 0.0 || !std.is_finite() {
        return volume.mapv(|v| v * 0.0);
    }
    volume.mapv(|v| ((f64::from(v) - mean) / std) as f32)
}

/// Dispatch intensity normalization according to declarative [`NormalizationMode`].
pub fn normalize_3d(volume: &Array3<f32>, mode: NormalizationMode) -> Array3<f32> {
    match mode {
        NormalizationMode::MinMax01 => scale_intensity_3d(volume),
        NormalizationMode::ZScore => zscore_3d(volume),
        NormalizationMode::None => volume.clone(),
    }
}

/// Extract a 2D slice at index `idx` along spatial axis `slice_dim` (`0`, `1`, or `2`).
///
/// For `slice_dim == 2` on a volume of shape `(I, J, K)`, returns shape `(I, J)`
/// matching MONAI `SliceInferer(spatial_dim=2)` (`docs/CONTRACTS.md` Stage `S05_slice_extract`).
pub fn extract_slice_2d(
    volume: &Array3<f32>,
    slice_dim: usize,
    idx: usize,
) -> Result<Array2<f32>, MedInferError> {
    if slice_dim > 2 {
        return Err(MedInferError::InvalidConfig(format!(
            "slice_dim must be in 0..=2, got {slice_dim}"
        )));
    }
    let dim_len = volume.shape()[slice_dim];
    if idx >= dim_len {
        return Err(MedInferError::InvalidDimension(format!(
            "slice index {idx} out of bounds for axis {slice_dim} of length {dim_len}"
        )));
    }
    Ok(volume.index_axis(Axis(slice_dim), idx).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_channel_first_inserts_leading_unit_axis() {
        let vol = Array3::from_shape_fn((2, 3, 4), |(i, j, k)| (i * 100 + j * 10 + k) as f32);
        let out = ensure_channel_first_3d(&vol);
        assert_eq!(out.dim(), (1, 2, 3, 4));
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..4 {
                    assert_eq!(out[[0, i, j, k]], vol[[i, j, k]]);
                }
            }
        }
    }

    #[test]
    fn scale_intensity_constant_image_returns_zero() {
        let vol = Array3::from_elem((3, 4, 5), 42.0_f32);
        let out = scale_intensity_3d(&vol);
        assert_eq!(out.dim(), (3, 4, 5));
        assert!(out.iter().all(|&v| v == 0.0_f32 && v.is_sign_positive()));

        let vol4 = Array4::from_elem((1, 2, 3, 4), 42.0_f32);
        let out4 = scale_intensity_4d(&vol4);
        assert_eq!(out4.dim(), (1, 2, 3, 4));
        assert!(out4.iter().all(|&v| v == 0.0_f32 && v.is_sign_positive()));
    }

    #[test]
    fn scale_intensity_negative_and_anisotropic_ranges() {
        let data = vec![-100.0_f32, -25.0, 0.0, 50.0, 100.0, 300.0];
        let vol = Array3::from_shape_vec((1, 2, 3), data)
            .ok()
            .into_iter()
            .next();
        let Some(vol) = vol else {
            panic!("valid shape");
        };
        let out = scale_intensity_3d(&vol);
        let expected = [0.0_f32, 0.1875, 0.25, 0.375, 0.5, 1.0];
        for (a, b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() <= 1.0e-7, "expected {b}, got {a}");
        }

        let vol4 = ensure_channel_first_3d(&vol);
        let out4 = scale_intensity_4d(&vol4);
        assert_eq!(out4.dim(), (1, 1, 2, 3));
        for (a, b) in out4.iter().zip(expected.iter()) {
            assert!((a - b).abs() <= 1.0e-7, "expected {b}, got {a}");
        }
    }

    #[test]
    fn scale_intensity_4d_is_global_not_channel_wise() {
        let mut vol = Array4::zeros((2, 1, 2, 2));
        vol[[0, 0, 0, 0]] = 10.0;
        vol[[0, 0, 1, 1]] = 20.0;
        vol[[1, 0, 0, 0]] = 30.0;
        vol[[1, 0, 1, 1]] = 50.0;
        let out = scale_intensity_4d(&vol);
        assert!((out[[0, 0, 0, 0]] - 0.2).abs() <= 1.0e-6);
        assert!((out[[0, 0, 1, 1]] - 0.4).abs() <= 1.0e-6);
        assert!((out[[1, 0, 0, 0]] - 0.6).abs() <= 1.0e-6);
        assert!((out[[1, 0, 1, 1]] - 1.0).abs() <= 1.0e-6);
    }

    #[test]
    fn scale_intensity_nan_propagates_and_single_constant_zeroes() {
        let mut vol = Array3::from_elem((2, 2, 2), 5.0_f32);
        vol[[1, 0, 1]] = f32::NAN;
        let out = scale_intensity_3d(&vol);
        assert!(out.iter().all(|v| v.is_nan()));

        let mut vol_first_nan = Array3::from_elem((2, 2, 2), 5.0_f32);
        vol_first_nan[[0, 0, 0]] = f32::NAN;
        let out_first = scale_intensity_3d(&vol_first_nan);
        assert!(out_first.iter().all(|v| v.is_nan()));

        let mut vol4 = Array4::from_elem((1, 2, 2, 2), 7.0_f32);
        vol4[[0, 1, 1, 0]] = f32::NAN;
        assert!(scale_intensity_4d(&vol4).iter().all(|v| v.is_nan()));

        let neg_const = Array3::from_elem((2, 2, 2), -42.0_f32);
        let neg_out = scale_intensity_3d(&neg_const);
        assert!(neg_out.iter().all(|&v| v == 0.0_f32));

        let empty = Array3::<f32>::zeros((0, 2, 2));
        assert_eq!(scale_intensity_3d(&empty).dim(), (0, 2, 2));
    }

    #[test]
    fn extract_slice_all_axes_and_bounds_errors() {
        let vol = Array3::from_shape_fn((3, 4, 5), |(i, j, k)| (i * 100 + j * 10 + k) as f32);

        let Ok(s2) = extract_slice_2d(&vol, 2, 3) else {
            panic!("slice dim 2 should succeed");
        };
        assert_eq!(s2.dim(), (3, 4));
        assert_eq!(s2[[2, 1]], 213.0);

        let Ok(s0) = extract_slice_2d(&vol, 0, 1) else {
            panic!("slice dim 0 should succeed");
        };
        assert_eq!(s0.dim(), (4, 5));
        assert_eq!(s0[[3, 4]], 134.0);

        let Ok(s1) = extract_slice_2d(&vol, 1, 2) else {
            panic!("slice dim 1 should succeed");
        };
        assert_eq!(s1.dim(), (3, 5));
        assert_eq!(s1[[2, 4]], 224.0);

        assert!(extract_slice_2d(&vol, 3, 0).is_err());
        assert!(extract_slice_2d(&vol, 2, 5).is_err());
    }
}
