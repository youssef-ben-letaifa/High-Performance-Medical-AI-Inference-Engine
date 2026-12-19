//! Round-trip property tests, atomic write failure tests, and edge-case NIfTI-1.1 tests.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_arguments)]

use std::fs::File;
use std::io::Write;

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use flate2::Compression;
use flate2::write::GzEncoder;
use medinfer_core::{MedInferError, NiftiHeaderInfo};
use medinfer_io::{
    DT_FLOAT32, DT_INT16, DT_UINT8, NIFTI1_HEADER_SIZE, NiftiVolume, compute_active_affine,
    inspect_nifti_header, read_nifti, read_nifti_frame_3d, write_mask_nifti_3d_atomic,
    write_mask_nifti_4d_atomic, write_mask_nifti_4d_streaming_atomic,
};
use ndarray::{Array3, Array4};
use proptest::prelude::*;
use tempfile::tempdir;

fn make_header_with_geometry(
    dim: [i16; 8],
    pixdim: [f32; 8],
    qform_code: i16,
    sform_code: i16,
    quatern_b: f32,
    quatern_c: f32,
    quatern_d: f32,
    qoffset: [f32; 3],
    srows: [[f32; 4]; 3],
    xyzt_units: u8,
    descrip: String,
) -> NiftiHeaderInfo {
    let affine = compute_active_affine(
        pixdim, qform_code, sform_code, quatern_b, quatern_c, quatern_d, qoffset[0], qoffset[1],
        qoffset[2], srows[0], srows[1], srows[2],
    )
    .expect("valid affine");

    NiftiHeaderInfo {
        dim,
        pixdim,
        datatype: DT_FLOAT32,
        bitpix: 32,
        scl_slope: 2.5,
        scl_inter: -100.0,
        qform_code,
        sform_code,
        quatern_b,
        quatern_c,
        quatern_d,
        qoffset_x: qoffset[0],
        qoffset_y: qoffset[1],
        qoffset_z: qoffset[2],
        srow_x: srows[0],
        srow_y: srows[1],
        srow_z: srows[2],
        xyzt_units,
        affine,
        descrip,
        little_endian: true,
        vox_offset: 352.0,
    }
}

fn quat_to_srows(
    b: f32,
    c: f32,
    d: f32,
    pixdim: [f32; 8],
    offset: [f32; 3],
    flip_x: bool,
    flip_y: bool,
) -> [[f32; 4]; 3] {
    let bd = f64::from(b);
    let cd = f64::from(c);
    let dd = f64::from(d);
    let a = (1.0 - (bd * bd + cd * cd + dd * dd)).max(0.0).sqrt();
    let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
    let sx = f64::from(pixdim[1]) * if flip_x { -1.0 } else { 1.0 };
    let sy = f64::from(pixdim[2]) * if flip_y { -1.0 } else { 1.0 };
    let sz = f64::from(pixdim[3]) * qfac;

    let r = [
        [
            a * a + bd * bd - cd * cd - dd * dd,
            2.0 * (bd * cd - a * dd),
            2.0 * (bd * dd + a * cd),
        ],
        [
            2.0 * (bd * cd + a * dd),
            a * a + cd * cd - bd * bd - dd * dd,
            2.0 * (cd * dd - a * bd),
        ],
        [
            2.0 * (bd * dd - a * cd),
            2.0 * (cd * dd + a * bd),
            a * a + dd * dd - bd * bd - cd * cd,
        ],
    ];
    [
        [
            (r[0][0] * sx) as f32,
            (r[0][1] * sy) as f32,
            (r[0][2] * sz) as f32,
            offset[0],
        ],
        [
            (r[1][0] * sx) as f32,
            (r[1][1] * sy) as f32,
            (r[1][2] * sz) as f32,
            offset[1],
        ],
        [
            (r[2][0] * sx) as f32,
            (r[2][1] * sy) as f32,
            (r[2][2] * sz) as f32,
            offset[2],
        ],
    ]
}

fn arb_geometry() -> impl Strategy<Value = (NiftiHeaderInfo, bool)> {
    let dims = (1usize..=11, 1usize..=13, 1usize..=7);
    let spacing = (
        prop_oneof![Just(-1.0f32), Just(1.0f32)],
        0.2f32..=10.0,
        0.2f32..=10.0,
        0.2f32..=12.0,
    );
    let rot = (
        -1.0f32..=1.0,
        -1.0f32..=1.0,
        -1.0f32..=1.0,
        0.0f32..=std::f32::consts::PI,
    );
    let offset_flip = (
        -100.0f32..=100.0,
        -100.0f32..=100.0,
        -100.0f32..=100.0,
        any::<bool>(),
        any::<bool>(),
    );
    let codes = (
        prop_oneof![
            Just((1i16, 1i16)),
            Just((1, 0)),
            Just((0, 1)),
            Just((2, 1)),
            Just((0, 0)),
        ],
        prop_oneof![Just(2u8), Just(10u8), Just(18u8)],
        any::<bool>(),
    );
    (dims, spacing, rot, offset_flip, codes).prop_map(
        |(
            (ni, nj, nk),
            (qfac, sx, sy, sz),
            (ax, ay, az, angle),
            (ox, oy, oz, flip_x, flip_y),
            ((qform_code, sform_code), xyzt_units, gzip),
        )| {
            let norm = (ax * ax + ay * ay + az * az).sqrt();
            let (ux, uy, uz) = if norm < 1e-4 {
                (0.0, 0.0, 1.0)
            } else {
                (ax / norm, ay / norm, az / norm)
            };
            let half = (angle * 0.5).sin();
            // Keep quaternion vector norm strictly <= 1.0 after f32 rounding.
            let mut qb = ux * half;
            let mut qc = uy * half;
            let mut qd = uz * half;
            let vec_norm = (qb * qb + qc * qc + qd * qd).sqrt();
            if vec_norm > 0.99 {
                let scale = 0.99 / vec_norm;
                qb *= scale;
                qc *= scale;
                qd *= scale;
            }
            let pixdim = [qfac, sx, sy, sz, 1.0, 1.0, 1.0, 1.0];
            let offset = [ox, oy, oz];
            let srows = quat_to_srows(qb, qc, qd, pixdim, offset, flip_x, flip_y);
            let header = make_header_with_geometry(
                [3, ni as i16, nj as i16, nk as i16, 1, 1, 1, 1],
                pixdim,
                qform_code,
                sform_code,
                qb,
                qc,
                qd,
                offset,
                srows,
                xyzt_units,
                "medinfer roundtrip".to_string(),
            );
            (header, gzip)
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn roundtrip_3d_preserves_voxels_and_exact_geometry(
        (ref_header, gzip) in arb_geometry(),
        seed in any::<u64>(),
    ) {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join(if gzip { "mask.nii.gz" } else { "mask.nii" });
        let ni = ref_header.dim[1] as usize;
        let nj = ref_header.dim[2] as usize;
        let nk = ref_header.dim[3] as usize;

        let mask = Array3::from_shape_fn((ni, nj, nk), |(i, j, k)| {
            ((seed.wrapping_add((i * 131 + j * 17 + k * 7) as u64)) & 0x03) as u8
        });

        write_mask_nifti_3d_atomic(&path, &ref_header, &mask).expect("write 3d");

        let read_back = match read_nifti(&path).expect("read back 3d") {
            NiftiVolume::D3(v) => v,
            NiftiVolume::D4(_) => panic!("expected 3D"),
        };
        let h = &read_back.header;
        prop_assert_eq!(h.dim, ref_header.dim);
        prop_assert_eq!(h.datatype, DT_UINT8);
        prop_assert_eq!(h.bitpix, 8);
        prop_assert_eq!(h.scl_slope, 1.0);
        prop_assert_eq!(h.scl_inter, 0.0);
        prop_assert_eq!(h.vox_offset, 352.0);
        prop_assert_eq!(h.qform_code, ref_header.qform_code);
        prop_assert_eq!(h.sform_code, ref_header.sform_code);
        prop_assert_eq!(h.xyzt_units, ref_header.xyzt_units);
        prop_assert_eq!(h.descrip.as_str(), ref_header.descrip.as_str());
        for axis in 0..8 {
            prop_assert_eq!(h.pixdim[axis].to_bits(), ref_header.pixdim[axis].to_bits());
        }
        prop_assert_eq!(h.quatern_b.to_bits(), ref_header.quatern_b.to_bits());
        prop_assert_eq!(h.quatern_c.to_bits(), ref_header.quatern_c.to_bits());
        prop_assert_eq!(h.quatern_d.to_bits(), ref_header.quatern_d.to_bits());
        prop_assert_eq!(h.qoffset_x.to_bits(), ref_header.qoffset_x.to_bits());
        prop_assert_eq!(h.qoffset_y.to_bits(), ref_header.qoffset_y.to_bits());
        prop_assert_eq!(h.qoffset_z.to_bits(), ref_header.qoffset_z.to_bits());
        for c in 0..4 {
            prop_assert_eq!(h.srow_x[c].to_bits(), ref_header.srow_x[c].to_bits());
            prop_assert_eq!(h.srow_y[c].to_bits(), ref_header.srow_y[c].to_bits());
            prop_assert_eq!(h.srow_z[c].to_bits(), ref_header.srow_z[c].to_bits());
        }
        prop_assert_eq!(h.affine, ref_header.affine);

        for i in 0..ni {
            for j in 0..nj {
                for k in 0..nk {
                    prop_assert_eq!(read_back.data[[i, j, k]], f32::from(mask[[i, j, k]]));
                }
            }
        }
    }
}

#[test]
fn roundtrip_4d_and_streaming_match_exactly() {
    let dir = tempdir().expect("tempdir");
    let path_bulk = dir.path().join("mask4d_bulk.nii.gz");
    let path_stream = dir.path().join("mask4d_stream.nii.gz");

    let pixdim = [-1.0f32, 1.25, 1.5, 8.0, 0.05, 1.0, 1.0, 1.0];
    let srows = [
        [-1.25, 0.0, 0.0, 10.0],
        [0.0, 1.5, 0.0, -20.0],
        [0.0, 0.0, -8.0, 30.0],
    ];
    let ref_header = make_header_with_geometry(
        [4, 7, 9, 3, 4, 1, 1, 1],
        pixdim,
        1,
        2,
        0.0,
        0.0,
        1.0,
        [10.0, -20.0, 30.0],
        srows,
        10,
        "cine 4d".to_string(),
    );
    let mask = Array4::from_shape_fn((7, 9, 3, 4), |(i, j, k, t)| {
        ((i + j * 3 + k * 5 + t * 7) % 4) as u8
    });

    write_mask_nifti_4d_atomic(&path_bulk, &ref_header, &mask).expect("bulk 4d write");
    write_mask_nifti_4d_streaming_atomic(&path_stream, &ref_header, 4, |t| {
        Ok(mask.index_axis(ndarray::Axis(3), t).to_owned())
    })
    .expect("streaming 4d write");

    for path in [&path_bulk, &path_stream] {
        let vol = match read_nifti(path).expect("read 4d") {
            NiftiVolume::D4(v) => v,
            NiftiVolume::D3(_) => panic!("expected 4D"),
        };
        assert_eq!(vol.header.dim, [4, 7, 9, 3, 4, 1, 1, 1]);
        assert_eq!(vol.header.affine, ref_header.affine);
        assert_eq!(vol.header.pixdim, pixdim);
        for t in 0..4 {
            let streamed = read_nifti_frame_3d(path, t).expect("stream frame");
            for i in 0..7 {
                for j in 0..9 {
                    for k in 0..3 {
                        let exp = f32::from(mask[[i, j, k, t]]);
                        assert_eq!(vol.data[[i, j, k, t]], exp);
                        assert_eq!(streamed.data[[i, j, k]], exp);
                    }
                }
            }
        }
    }
}

#[test]
fn atomic_write_failures_leave_no_partial_or_temp_files() {
    let dir = tempdir().expect("tempdir");
    let ref_header = make_header_with_geometry(
        [3, 4, 5, 2, 1, 1, 1, 1],
        [1.0; 8],
        1,
        1,
        0.0,
        0.0,
        0.0,
        [0.0; 3],
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        2,
        "atomic".to_string(),
    );

    // 1. Failing callback mid-stream must leave neither target nor temp file.
    let out_stream = dir.path().join("should_not_exist.nii.gz");
    let res = write_mask_nifti_4d_streaming_atomic(&out_stream, &ref_header, 3, |t| {
        if t == 1 {
            return Err(MedInferError::InvalidConfig("injected failure".to_string()));
        }
        Ok(Array3::zeros((4, 5, 2)))
    });
    assert!(res.is_err());
    assert!(!out_stream.exists());
    assert_eq!(std::fs::read_dir(dir.path()).expect("read_dir").count(), 0);

    // 2. Non-existent parent directory must return AtomicWriteFailed.
    let bad_parent = dir.path().join("missing_subdir").join("out.nii.gz");
    let mask = Array3::zeros((4, 5, 2));
    let res2 = write_mask_nifti_3d_atomic(&bad_parent, &ref_header, &mask);
    assert!(matches!(res2, Err(MedInferError::AtomicWriteFailed { .. })));

    // 3. Shape mismatch must leave zero files.
    let wrong_shape = Array3::zeros((4, 5, 3));
    let out_mismatch = dir.path().join("mismatch.nii");
    let res3 = write_mask_nifti_3d_atomic(&out_mismatch, &ref_header, &wrong_shape);
    assert!(matches!(res3, Err(MedInferError::ShapeMismatch { .. })));
    assert_eq!(std::fs::read_dir(dir.path()).expect("read_dir").count(), 0);

    // 4. Existing target remains untouched when streaming write fails.
    let existing = dir.path().join("existing.nii.gz");
    let sentinel = Array3::from_elem((4, 5, 2), 2u8);
    write_mask_nifti_3d_atomic(&existing, &ref_header, &sentinel).expect("write sentinel");
    let fail_overwrite = write_mask_nifti_4d_streaming_atomic(&existing, &ref_header, 2, |t| {
        if t == 0 {
            return Err(MedInferError::InvalidConfig("boom".to_string()));
        }
        Ok(Array3::zeros((4, 5, 2)))
    });
    assert!(fail_overwrite.is_err());
    let preserved = match read_nifti(&existing).expect("read sentinel") {
        NiftiVolume::D3(v) => v,
        NiftiVolume::D4(_) => panic!("expected 3D"),
    };
    assert!(preserved.data.iter().all(|&v| v == 2.0));
    assert_eq!(std::fs::read_dir(dir.path()).expect("read_dir").count(), 1);
}

#[test]
fn big_endian_int16_and_gzip_magic_without_gz_ext_and_extra_vox_offset() {
    let dir = tempdir().expect("tempdir");

    // Big-endian NIfTI-1.1 int16 with vox_offset = 400.0 and scl_slope = 0.0 (ignore scaling).
    let be_path = dir.path().join("big_endian.nii");
    let mut hdr = [0u8; NIFTI1_HEADER_SIZE];
    BigEndian::write_i32(&mut hdr[0..4], 348);
    for (i, d) in [3i16, 2, 3, 2, 1, 1, 1, 1].iter().enumerate() {
        BigEndian::write_i16(&mut hdr[40 + i * 2..42 + i * 2], *d);
    }
    BigEndian::write_i16(&mut hdr[70..72], DT_INT16);
    BigEndian::write_i16(&mut hdr[72..74], 16);
    for (i, p) in [1.0f32, 1.5, 2.0, 2.5, 1.0, 1.0, 1.0, 1.0].iter().enumerate() {
        BigEndian::write_f32(&mut hdr[76 + i * 4..80 + i * 4], *p);
    }
    BigEndian::write_f32(&mut hdr[108..112], 400.0);
    BigEndian::write_f32(&mut hdr[112..116], 0.0); // spec: slope 0 => do not scale
    BigEndian::write_f32(&mut hdr[116..120], 999.0); // must be ignored when slope == 0
    BigEndian::write_i16(&mut hdr[252..254], 0);
    BigEndian::write_i16(&mut hdr[254..256], 0); // fallback diagonal affine
    hdr[344..348].copy_from_slice(b"n+1\0");

    let mut payload = vec![0u8; (400 - 348) + 12 * 2];
    for idx in 0..12 {
        BigEndian::write_i16(&mut payload[52 + idx * 2..54 + idx * 2], (idx as i16) - 4);
    }

    let mut f = File::create(&be_path).expect("create be");
    f.write_all(&hdr).expect("write hdr");
    f.write_all(&payload).expect("write payload");
    drop(f);

    let be_vol = match read_nifti(&be_path).expect("read be") {
        NiftiVolume::D3(v) => v,
        NiftiVolume::D4(_) => panic!("expected 3D"),
    };
    assert!(!be_vol.header.little_endian);
    assert_eq!(be_vol.header.affine[0][0], 1.5);
    assert_eq!(be_vol.header.affine[1][1], 2.0);
    assert_eq!(be_vol.header.affine[2][2], 2.5);
    assert_eq!(be_vol.data[[0, 0, 0]], -4.0);
    assert_eq!(be_vol.data[[1, 2, 1]], 7.0);

    // Gzip-compressed NIfTI saved with `.nii` extension (magic-byte detection).
    let gz_as_nii = dir.path().join("actually_gzip.nii");
    let mut le_hdr = [0u8; NIFTI1_HEADER_SIZE + 4];
    LittleEndian::write_i32(&mut le_hdr[0..4], 348);
    for (i, d) in [3i16, 2, 2, 2, 1, 1, 1, 1].iter().enumerate() {
        LittleEndian::write_i16(&mut le_hdr[40 + i * 2..42 + i * 2], *d);
    }
    LittleEndian::write_i16(&mut le_hdr[70..72], DT_UINT8);
    LittleEndian::write_i16(&mut le_hdr[72..74], 8);
    for (i, p) in [1.0f32; 8].iter().enumerate() {
        LittleEndian::write_f32(&mut le_hdr[76 + i * 4..80 + i * 4], *p);
    }
    LittleEndian::write_f32(&mut le_hdr[108..112], 352.0);
    le_hdr[344..348].copy_from_slice(b"n+1\0");

    let file = File::create(&gz_as_nii).expect("create gz_as_nii");
    let mut enc = GzEncoder::new(file, Compression::default());
    enc.write_all(&le_hdr).expect("write hdr");
    enc.write_all(&[1, 2, 3, 4, 5, 6, 7, 8]).expect("write voxels");
    enc.finish().expect("finish gz");

    assert!(inspect_nifti_header(&gz_as_nii).is_ok());
    let vol = match read_nifti(&gz_as_nii).expect("read gz_as_nii") {
        NiftiVolume::D3(v) => v,
        NiftiVolume::D4(_) => panic!("expected 3D"),
    };
    assert_eq!(vol.data[[0, 0, 0]], 1.0);
    assert_eq!(vol.data[[1, 1, 1]], 8.0);
}
