//! Geometry oracle integration tests against all 12 nibabel-generated fixtures.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;

use medinfer_io::{NiftiVolume, inspect_nifti_header, read_nifti};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("geometry")
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[test]
fn all_12_geometry_fixtures_match_nibabel_oracle() {
    let dir = fixtures_dir();
    let manifest_text =
        std::fs::read_to_string(dir.join("geometry_expected.json")).expect("read manifest");
    let manifest: Value = serde_json::from_str(&manifest_text).expect("parse manifest");
    let volumes = manifest["volumes"].as_array().expect("volumes array");
    assert_eq!(volumes.len(), 12, "expected 12 geometry fixtures");

    for entry in volumes {
        let filename = entry["file"].as_str().expect("file");
        let path = dir.join(filename);

        let inspected = inspect_nifti_header(&path)
            .unwrap_or_else(|e| panic!("inspect_nifti_header failed for {filename}: {e}"));
        let volume =
            read_nifti(&path).unwrap_or_else(|e| panic!("read_nifti failed for {filename}: {e}"));

        let vol3 = match volume {
            NiftiVolume::D3(v) => v,
            NiftiVolume::D4(_) => panic!("{filename}: expected 3D volume"),
        };

        assert_eq!(inspected, vol3.header, "{filename}: header mismatch");
        let h = &vol3.header;

        let expected_shape: Vec<usize> = entry["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|v| v.as_u64().expect("dim") as usize)
            .collect();
        assert_eq!(
            vol3.data.shape(),
            expected_shape.as_slice(),
            "{filename}: shape mismatch"
        );

        let expected_dim: Vec<i16> = entry["dim"]
            .as_array()
            .expect("dim")
            .iter()
            .map(|v| v.as_i64().expect("d") as i16)
            .collect();
        assert_eq!(h.dim.as_slice(), expected_dim.as_slice(), "{filename}: dim");

        let expected_pixdim: Vec<f32> = entry["pixdim"]
            .as_array()
            .expect("pixdim")
            .iter()
            .map(|v| v.as_f64().expect("p") as f32)
            .collect();
        for (axis, (&got, &exp)) in h.pixdim.iter().zip(expected_pixdim.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "{filename}: pixdim[{axis}] bits mismatch (got {got}, exp {exp})"
            );
        }

        assert_eq!(
            h.qform_code,
            entry["qform_code"].as_i64().expect("qform") as i16,
            "{filename}: qform_code"
        );
        assert_eq!(
            h.sform_code,
            entry["sform_code"].as_i64().expect("sform") as i16,
            "{filename}: sform_code"
        );
        assert_eq!(
            h.xyzt_units,
            entry["xyzt_units"].as_u64().expect("xyzt") as u8,
            "{filename}: xyzt_units"
        );
        assert_eq!(
            h.scl_slope,
            entry["scl_slope"].as_f64().expect("slope") as f32,
            "{filename}: scl_slope"
        );
        assert_eq!(
            h.scl_inter,
            entry["scl_inter"].as_f64().expect("inter") as f32,
            "{filename}: scl_inter"
        );

        assert_eq!(
            h.quatern_b,
            entry["quatern_b"].as_f64().expect("qb") as f32,
            "{filename}: quatern_b"
        );
        assert_eq!(
            h.quatern_c,
            entry["quatern_c"].as_f64().expect("qc") as f32,
            "{filename}: quatern_c"
        );
        assert_eq!(
            h.quatern_d,
            entry["quatern_d"].as_f64().expect("qd") as f32,
            "{filename}: quatern_d"
        );
        assert_eq!(
            h.qoffset_x,
            entry["qoffset_x"].as_f64().expect("qx") as f32,
            "{filename}: qoffset_x"
        );
        assert_eq!(
            h.qoffset_y,
            entry["qoffset_y"].as_f64().expect("qy") as f32,
            "{filename}: qoffset_y"
        );
        assert_eq!(
            h.qoffset_z,
            entry["qoffset_z"].as_f64().expect("qz") as f32,
            "{filename}: qoffset_z"
        );

        for (row_name, got_row) in [
            ("srow_x", h.srow_x),
            ("srow_y", h.srow_y),
            ("srow_z", h.srow_z),
        ] {
            let exp_row = entry[row_name].as_array().expect(row_name);
            for (c, v) in exp_row.iter().enumerate() {
                assert_eq!(
                    got_row[c],
                    v.as_f64().expect("srow") as f32,
                    "{filename}: {row_name}[{c}]"
                );
            }
        }

        let exp_affine = entry["affine"].as_array().expect("affine");
        for r in 0..4 {
            let exp_row = exp_affine[r].as_array().expect("affine row");
            for c in 0..4 {
                let exp_val = exp_row[c].as_f64().expect("affine cell");
                let diff = (h.affine[r][c] - exp_val).abs();
                assert!(
                    diff <= 1.0e-5,
                    "{filename}: affine[{r}][{c}] got {}, exp {exp_val} (diff {diff})",
                    h.affine[r][c]
                );
            }
        }

        let world_coords = entry["world_coords"].as_array().expect("world_coords");
        assert_eq!(world_coords.len(), 5, "{filename}: expected 5 world coords");
        for wc in world_coords {
            let ijk = wc["ijk"].as_array().expect("ijk");
            let exp_xyz = wc["xyz"].as_array().expect("xyz");
            let got = h.voxel_to_world(
                ijk[0].as_f64().expect("i"),
                ijk[1].as_f64().expect("j"),
                ijk[2].as_f64().expect("k"),
            );
            for axis in 0..3 {
                let exp = exp_xyz[axis].as_f64().expect("xyz axis");
                let diff = (got[axis] - exp).abs();
                assert!(
                    diff <= 1.0e-5,
                    "{filename}: world coord axis {axis} for {ijk:?} got {}, exp {exp} (diff {diff})",
                    got[axis]
                );
            }
        }

        // Compute min/max/mean in f64 plus C-order and F-order SHA-256 of little-endian float32.
        let (ni, nj, nk) = vol3.data.dim();
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut hasher_c = Sha256::new();
        for i in 0..ni {
            for j in 0..nj {
                for k in 0..nk {
                    let v = vol3.data[[i, j, k]];
                    let vf = f64::from(v);
                    if vf < min_v {
                        min_v = vf;
                    }
                    if vf > max_v {
                        max_v = vf;
                    }
                    sum += vf;
                    hasher_c.update(v.to_le_bytes());
                }
            }
        }
        let mean_v = sum / (ni * nj * nk) as f64;
        let sha_c = hex_lower(&hasher_c.finalize());

        let mut hasher_f = Sha256::new();
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    hasher_f.update(vol3.data[[i, j, k]].to_le_bytes());
                }
            }
        }
        let sha_f = hex_lower(&hasher_f.finalize());

        let exp_min = entry["scaled_min"].as_f64().expect("scaled_min");
        let exp_max = entry["scaled_max"].as_f64().expect("scaled_max");
        let exp_mean = entry["scaled_mean"].as_f64().expect("scaled_mean");
        assert!(
            (min_v - exp_min).abs() <= 1.0e-5 * exp_min.abs().max(1.0),
            "{filename}: min got {min_v}, exp {exp_min}"
        );
        assert!(
            (max_v - exp_max).abs() <= 1.0e-5 * exp_max.abs().max(1.0),
            "{filename}: max got {max_v}, exp {exp_max}"
        );
        assert!(
            (mean_v - exp_mean).abs() <= 1.0e-5 * exp_mean.abs().max(1.0),
            "{filename}: mean got {mean_v}, exp {exp_mean}"
        );

        let exp_sha_c = entry["scaled_sha256"].as_str().expect("scaled_sha256");
        let exp_sha_f = entry["scaled_sha256_f"].as_str().expect("scaled_sha256_f");
        assert_eq!(sha_c, exp_sha_c, "{filename}: C-order scaled_sha256 mismatch");
        assert_eq!(sha_f, exp_sha_f, "{filename}: F-order scaled_sha256_f mismatch");
    }
}
