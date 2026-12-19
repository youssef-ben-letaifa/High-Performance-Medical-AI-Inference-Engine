//! Hostile NIfTI-1.1 input rejection (E8) and 4D streaming frame reader integration tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;

use medinfer_core::MedInferError;
use medinfer_io::{
    NiftiVolume, inspect_nifti_header, read_nifti, read_nifti_frame_3d, read_nifti_frame_count,
};
use serde_json::Value;

fn fixtures_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
}

#[test]
fn all_13_hostile_fixtures_fail_with_expected_error_variant() {
    let dir = fixtures_root().join("hostile");
    let manifest_text =
        std::fs::read_to_string(dir.join("hostile_manifest.json")).expect("read manifest");
    let manifest: Value = serde_json::from_str(&manifest_text).expect("parse manifest");
    let files = manifest["files"].as_array().expect("files array");
    assert_eq!(files.len(), 13, "expected 13 hostile fixtures");

    for entry in files {
        let name = entry["file"].as_str().expect("file");
        let path = dir.join(name);
        let err = read_nifti(&path).expect_err(&format!("{name} must fail"));

        match name {
            "corrupt.nii.gz" => {
                assert!(
                    matches!(err, MedInferError::CorruptStream(_)),
                    "{name}: expected CorruptStream, got {err:?}"
                );
                assert!(matches!(
                    inspect_nifti_header(&path),
                    Err(MedInferError::CorruptStream(_))
                ));
            }
            "truncated.nii" => {
                assert!(
                    matches!(err, MedInferError::CorruptStream(_)),
                    "{name}: expected CorruptStream, got {err:?}"
                );
            }
            "nifti2.nii" => {
                assert!(
                    matches!(
                        err,
                        MedInferError::UnsupportedNiftiVersion { sizeof_hdr: 540 }
                    ),
                    "{name}: expected UnsupportedNiftiVersion(540), got {err:?}"
                );
            }
            "two_file_magic.nii" => {
                assert!(
                    matches!(err, MedInferError::UnsupportedMagic { .. }),
                    "{name}: expected UnsupportedMagic, got {err:?}"
                );
            }
            "unsupported_complex64.nii" => {
                assert!(
                    matches!(err, MedInferError::UnsupportedDatatype { code: 32 }),
                    "{name}: expected UnsupportedDatatype(32), got {err:?}"
                );
            }
            "has_nan.nii" => {
                assert!(
                    matches!(err, MedInferError::NonFiniteData { .. }),
                    "{name}: expected NonFiniteData, got {err:?}"
                );
            }
            "has_inf.nii" => {
                assert!(
                    matches!(err, MedInferError::NonFiniteData { .. }),
                    "{name}: expected NonFiniteData, got {err:?}"
                );
            }
            "zero_pixdim.nii" => {
                assert!(
                    matches!(err, MedInferError::InvalidSpacing { axis: 1, .. }),
                    "{name}: expected InvalidSpacing(axis=1), got {err:?}"
                );
            }
            "neg_pixdim.nii" => {
                assert!(
                    matches!(err, MedInferError::InvalidSpacing { axis: 2, .. }),
                    "{name}: expected InvalidSpacing(axis=2), got {err:?}"
                );
            }
            "singular_affine.nii" => {
                assert!(
                    matches!(err, MedInferError::SingularAffine { .. }),
                    "{name}: expected SingularAffine, got {err:?}"
                );
            }
            "empty_dim.nii" => {
                assert!(
                    matches!(err, MedInferError::InvalidDimension(_)),
                    "{name}: expected InvalidDimension, got {err:?}"
                );
            }
            "dim_2d.nii" => {
                assert!(
                    matches!(err, MedInferError::InvalidDimension(_)),
                    "{name}: expected InvalidDimension, got {err:?}"
                );
            }
            "dim_5d.nii" => {
                assert!(
                    matches!(err, MedInferError::InvalidDimension(_)),
                    "{name}: expected InvalidDimension, got {err:?}"
                );
            }
            other => panic!("unexpected hostile fixture in manifest: {other}"),
        }
    }
}

#[test]
fn streaming_4d_frame_reader_matches_full_read_on_sa_cine() {
    let path = fixtures_root()
        .join("synthetic")
        .join("sa_cine_256x256x4x4.nii.gz");

    let (header, frame_count) = read_nifti_frame_count(&path).expect("frame count");
    assert_eq!(header.ndim(), 4);
    assert_eq!(frame_count, 4);
    assert_eq!(header.dim[1..=4], [256, 256, 4, 4]);

    let full = match read_nifti(&path).expect("read full 4D") {
        NiftiVolume::D4(v) => v,
        NiftiVolume::D3(_) => panic!("expected 4D volume"),
    };
    assert_eq!(full.data.shape(), &[256, 256, 4, 4]);

    for t in 0..frame_count {
        let frame = read_nifti_frame_3d(&path, t).expect("read streamed frame");
        assert_eq!(frame.header.ndim(), 3);
        assert_eq!(frame.header.dim[1..=4], [256, 256, 4, 1]);
        assert_eq!(frame.header.affine, full.header.affine);
        assert_eq!(frame.header.pixdim, full.header.pixdim);
        assert_eq!(frame.data.shape(), &[256, 256, 4]);

        let expected = full.data.index_axis(ndarray::Axis(3), t);
        assert_eq!(frame.data.view(), expected, "frame {t} voxel mismatch");
    }

    let oob = read_nifti_frame_3d(&path, frame_count);
    assert!(
        matches!(oob, Err(MedInferError::InvalidDimension(_))),
        "out-of-range frame must fail, got {oob:?}"
    );
}
