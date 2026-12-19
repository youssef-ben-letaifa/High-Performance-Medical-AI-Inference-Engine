//! Raw NIfTI-1.1 348-byte header parser, validator, affine resolver, and serializer.

use std::io::{Read, Write};

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use medinfer_core::{MedInferError, NiftiHeaderInfo};

/// Byte length of the fixed NIfTI-1.1 header.
pub const NIFTI1_HEADER_SIZE: usize = 348;

/// Byte length of the NIfTI-1.1 header plus the mandatory 4-byte extension indicator.
pub const NIFTI1_MIN_VOX_OFFSET: u64 = 352;

/// Expected `sizeof_hdr` value for NIfTI-1.1.
pub const NIFTI1_SIZEOF_HDR: i32 = 348;

/// Expected `sizeof_hdr` value for NIfTI-2 (explicitly rejected).
pub const NIFTI2_SIZEOF_HDR: i32 = 540;

/// Single-file NIfTI-1.1 magic bytes (`"n+1\0"`).
pub const NIFTI1_SINGLE_FILE_MAGIC: [u8; 4] = *b"n+1\0";

/// NIfTI datatype code for unsigned 8-bit integer (`uint8`).
pub const DT_UINT8: i16 = 2;
/// NIfTI datatype code for signed 16-bit integer (`int16`).
pub const DT_INT16: i16 = 4;
/// NIfTI datatype code for signed 32-bit integer (`int32`).
pub const DT_INT32: i16 = 8;
/// NIfTI datatype code for 32-bit IEEE float (`float32`).
pub const DT_FLOAT32: i16 = 16;
/// NIfTI datatype code for 64-bit IEEE float (`float64`).
pub const DT_FLOAT64: i16 = 64;
/// NIfTI datatype code for signed 8-bit integer (`int8`).
pub const DT_INT8: i16 = 256;
/// NIfTI datatype code for unsigned 16-bit integer (`uint16`).
pub const DT_UINT16: i16 = 512;

/// Minimum absolute determinant accepted for the active 3x3 affine linear block.
pub const MIN_AFFINE_DET_ABS: f64 = 1.0e-12;

/// Return byte width per voxel for supported NIfTI datatypes.
pub fn datatype_byte_width(code: i16) -> Result<usize, MedInferError> {
    match code {
        DT_UINT8 | DT_INT8 => Ok(1),
        DT_INT16 | DT_UINT16 => Ok(2),
        DT_INT32 | DT_FLOAT32 => Ok(4),
        DT_FLOAT64 => Ok(8),
        _ => Err(MedInferError::UnsupportedDatatype { code }),
    }
}

/// Read exact 348 header bytes from `reader`, mapping premature EOF to `CorruptStream`.
pub fn read_raw_header_bytes<R: Read>(
    reader: &mut R,
) -> Result<[u8; NIFTI1_HEADER_SIZE], MedInferError> {
    let mut buf = [0u8; NIFTI1_HEADER_SIZE];
    let mut filled = 0usize;
    while filled < NIFTI1_HEADER_SIZE {
        let n = reader
            .read(&mut buf[filled..])
            .map_err(|e| MedInferError::CorruptStream(format!("failed reading header: {e}")))?;
        if n == 0 {
            return Err(MedInferError::CorruptStream(format!(
                "truncated NIfTI-1.1 header ({filled} < {NIFTI1_HEADER_SIZE} bytes)"
            )));
        }
        filled += n;
    }
    Ok(buf)
}

/// Parse and validate a raw 348-byte NIfTI-1.1 header.
pub fn parse_and_validate_header(
    buf: &[u8; NIFTI1_HEADER_SIZE],
) -> Result<NiftiHeaderInfo, MedInferError> {
    let sizeof_le = LittleEndian::read_i32(&buf[0..4]);
    let sizeof_be = BigEndian::read_i32(&buf[0..4]);
    let little_endian = if sizeof_le == NIFTI1_SIZEOF_HDR {
        true
    } else if sizeof_be == NIFTI1_SIZEOF_HDR {
        false
    } else if sizeof_le == NIFTI2_SIZEOF_HDR || sizeof_be == NIFTI2_SIZEOF_HDR {
        return Err(MedInferError::UnsupportedNiftiVersion {
            sizeof_hdr: NIFTI2_SIZEOF_HDR,
        });
    } else {
        return Err(MedInferError::UnsupportedNiftiVersion {
            sizeof_hdr: sizeof_le,
        });
    };

    let magic = &buf[344..348];
    if magic != NIFTI1_SINGLE_FILE_MAGIC {
        return Err(MedInferError::UnsupportedMagic {
            magic: format_magic(magic),
        });
    }

    let dim = read_i16_array::<8>(&buf[40..56], little_endian);
    let ndim = dim[0];
    if !(3..=4).contains(&ndim) {
        return Err(MedInferError::InvalidDimension(format!(
            "unsupported dimensionality (dim[0] == {ndim}, must be 3..=4)"
        )));
    }
    for (axis, &d) in dim.iter().enumerate().take(ndim as usize + 1).skip(1) {
        if d < 1 {
            return Err(MedInferError::InvalidDimension(format!(
                "empty or negative dimension (dim[{axis}] == {d})"
            )));
        }
    }

    let datatype = read_i16(&buf[70..72], little_endian);
    let _ = datatype_byte_width(datatype)?;
    let bitpix = read_i16(&buf[72..74], little_endian);

    let pixdim = read_f32_array::<8>(&buf[76..108], little_endian);
    for (axis, &spacing) in pixdim.iter().enumerate().take(4).skip(1) {
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(MedInferError::InvalidSpacing {
                axis,
                value: spacing,
            });
        }
    }

    let vox_offset = read_f32(&buf[108..112], little_endian);
    let _ = effective_vox_offset(vox_offset)?;

    let scl_slope = read_f32(&buf[112..116], little_endian);
    let scl_inter = read_f32(&buf[116..120], little_endian);
    let xyzt_units = buf[123];

    let descrip = decode_c_string(&buf[148..228]);

    let qform_code = read_i16(&buf[252..254], little_endian);
    let sform_code = read_i16(&buf[254..256], little_endian);
    let quatern_b = read_f32(&buf[256..260], little_endian);
    let quatern_c = read_f32(&buf[260..264], little_endian);
    let quatern_d = read_f32(&buf[264..268], little_endian);
    let qoffset_x = read_f32(&buf[268..272], little_endian);
    let qoffset_y = read_f32(&buf[272..276], little_endian);
    let qoffset_z = read_f32(&buf[276..280], little_endian);

    let srow_x = read_f32_array::<4>(&buf[280..296], little_endian);
    let srow_y = read_f32_array::<4>(&buf[296..312], little_endian);
    let srow_z = read_f32_array::<4>(&buf[312..328], little_endian);

    let affine = compute_active_affine(
        pixdim, qform_code, sform_code, quatern_b, quatern_c, quatern_d, qoffset_x, qoffset_y,
        qoffset_z, srow_x, srow_y, srow_z,
    )?;

    Ok(NiftiHeaderInfo {
        dim,
        pixdim,
        datatype,
        bitpix,
        scl_slope,
        scl_inter,
        qform_code,
        sform_code,
        quatern_b,
        quatern_c,
        quatern_d,
        qoffset_x,
        qoffset_y,
        qoffset_z,
        srow_x,
        srow_y,
        srow_z,
        xyzt_units,
        affine,
        descrip,
        little_endian,
        vox_offset,
    })
}

/// Compute the effective byte offset where voxel data starts in a single-file NIfTI-1.1 stream.
pub fn effective_vox_offset(raw_vox_offset: f32) -> Result<u64, MedInferError> {
    if !raw_vox_offset.is_finite() || raw_vox_offset < 0.0 {
        return Err(MedInferError::CorruptStream(format!(
            "invalid vox_offset {raw_vox_offset}"
        )));
    }
    if raw_vox_offset < NIFTI1_MIN_VOX_OFFSET as f32 {
        return Ok(NIFTI1_MIN_VOX_OFFSET);
    }
    if raw_vox_offset > u32::MAX as f32 {
        return Err(MedInferError::CorruptStream(format!(
            "vox_offset {raw_vox_offset} exceeds maximum supported offset"
        )));
    }
    Ok(raw_vox_offset as u64)
}

/// Compute and validate the active 4x4 voxel-to-world affine matrix.
#[allow(clippy::too_many_arguments)]
pub fn compute_active_affine(
    pixdim: [f32; 8],
    qform_code: i16,
    sform_code: i16,
    quatern_b: f32,
    quatern_c: f32,
    quatern_d: f32,
    qoffset_x: f32,
    qoffset_y: f32,
    qoffset_z: f32,
    srow_x: [f32; 4],
    srow_y: [f32; 4],
    srow_z: [f32; 4],
) -> Result<[[f64; 4]; 4], MedInferError> {
    let affine = if sform_code > 0 {
        [
            [
                f64::from(srow_x[0]),
                f64::from(srow_x[1]),
                f64::from(srow_x[2]),
                f64::from(srow_x[3]),
            ],
            [
                f64::from(srow_y[0]),
                f64::from(srow_y[1]),
                f64::from(srow_y[2]),
                f64::from(srow_y[3]),
            ],
            [
                f64::from(srow_z[0]),
                f64::from(srow_z[1]),
                f64::from(srow_z[2]),
                f64::from(srow_z[3]),
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]
    } else if qform_code > 0 {
        qform_to_affine(
            pixdim, quatern_b, quatern_c, quatern_d, qoffset_x, qoffset_y, qoffset_z,
        )
    } else {
        [
            [f64::from(pixdim[1]), 0.0, 0.0, 0.0],
            [0.0, f64::from(pixdim[2]), 0.0, 0.0],
            [0.0, 0.0, f64::from(pixdim[3]), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    };

    for row in &affine {
        for &val in row {
            if !val.is_finite() {
                return Err(MedInferError::SingularAffine { det: f64::NAN });
            }
        }
    }

    let det = det3x3(&affine);
    if !det.is_finite() || det.abs() < MIN_AFFINE_DET_ABS {
        return Err(MedInferError::SingularAffine { det });
    }

    Ok(affine)
}

/// Convert NIfTI-1.1 quaternion parameters and spacings into a 4x4 affine matrix.
fn qform_to_affine(
    pixdim: [f32; 8],
    quatern_b: f32,
    quatern_c: f32,
    quatern_d: f32,
    qoffset_x: f32,
    qoffset_y: f32,
    qoffset_z: f32,
) -> [[f64; 4]; 4] {
    let b = f64::from(quatern_b);
    let c = f64::from(quatern_c);
    let d = f64::from(quatern_d);
    let a_sq = 1.0 - (b * b + c * c + d * d);
    let a = if a_sq <= 0.0 { 0.0 } else { a_sq.sqrt() };

    let r00 = a * a + b * b - c * c - d * d;
    let r01 = 2.0 * (b * c - a * d);
    let r02 = 2.0 * (b * d + a * c);
    let r10 = 2.0 * (b * c + a * d);
    let r11 = a * a + c * c - b * b - d * d;
    let r12 = 2.0 * (c * d - a * b);
    let r20 = 2.0 * (b * d - a * c);
    let r21 = 2.0 * (c * d + a * b);
    let r22 = a * a + d * d - b * b - c * c;

    let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
    let sx = f64::from(pixdim[1]);
    let sy = f64::from(pixdim[2]);
    let sz = f64::from(pixdim[3]) * qfac;

    [
        [r00 * sx, r01 * sy, r02 * sz, f64::from(qoffset_x)],
        [r10 * sx, r11 * sy, r12 * sz, f64::from(qoffset_y)],
        [r20 * sx, r21 * sy, r22 * sz, f64::from(qoffset_z)],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Compute determinant of the upper-left 3x3 linear submatrix.
pub fn det3x3(m: &[[f64; 4]; 4]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Validate spacing and affine in a reference header before writing a mask output.
pub fn validate_reference_header_geometry(ref_header: &NiftiHeaderInfo) -> Result<(), MedInferError> {
    for axis in 1..=3 {
        let dim_v = ref_header.dim[axis];
        if dim_v < 1 {
            return Err(MedInferError::InvalidDimension(format!(
                "reference header dim[{axis}] == {dim_v} must be >= 1"
            )));
        }
        let spacing = ref_header.pixdim[axis];
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(MedInferError::InvalidSpacing {
                axis,
                value: spacing,
            });
        }
    }
    let _ = compute_active_affine(
        ref_header.pixdim,
        ref_header.qform_code,
        ref_header.sform_code,
        ref_header.quatern_b,
        ref_header.quatern_c,
        ref_header.quatern_d,
        ref_header.qoffset_x,
        ref_header.qoffset_y,
        ref_header.qoffset_z,
        ref_header.srow_x,
        ref_header.srow_y,
        ref_header.srow_z,
    )?;
    Ok(())
}

/// Serialize a little-endian NIfTI-1.1 uint8 mask header (348 bytes) plus 4-byte zero extender.
pub fn write_mask_header_le<W: Write>(
    writer: &mut W,
    ref_header: &NiftiHeaderInfo,
    dim: [i16; 8],
) -> Result<(), MedInferError> {
    let mut buf = [0u8; NIFTI1_HEADER_SIZE + 4];
    LittleEndian::write_i32(&mut buf[0..4], NIFTI1_SIZEOF_HDR);
    buf[38] = b'r';
    write_i16_array(&mut buf[40..56], &dim);
    LittleEndian::write_i16(&mut buf[70..72], DT_UINT8);
    LittleEndian::write_i16(&mut buf[72..74], 8);
    write_f32_array(&mut buf[76..108], &ref_header.pixdim);
    LittleEndian::write_f32(&mut buf[108..112], NIFTI1_MIN_VOX_OFFSET as f32);
    LittleEndian::write_f32(&mut buf[112..116], 1.0);
    LittleEndian::write_f32(&mut buf[116..120], 0.0);
    buf[123] = ref_header.xyzt_units;

    let descrip_bytes = ref_header.descrip.as_bytes();
    let copy_len = descrip_bytes.len().min(80);
    buf[148..148 + copy_len].copy_from_slice(&descrip_bytes[..copy_len]);

    LittleEndian::write_i16(&mut buf[252..254], ref_header.qform_code);
    LittleEndian::write_i16(&mut buf[254..256], ref_header.sform_code);
    LittleEndian::write_f32(&mut buf[256..260], ref_header.quatern_b);
    LittleEndian::write_f32(&mut buf[260..264], ref_header.quatern_c);
    LittleEndian::write_f32(&mut buf[264..268], ref_header.quatern_d);
    LittleEndian::write_f32(&mut buf[268..272], ref_header.qoffset_x);
    LittleEndian::write_f32(&mut buf[272..276], ref_header.qoffset_y);
    LittleEndian::write_f32(&mut buf[276..280], ref_header.qoffset_z);
    write_f32_array(&mut buf[280..296], &ref_header.srow_x);
    write_f32_array(&mut buf[296..312], &ref_header.srow_y);
    write_f32_array(&mut buf[312..328], &ref_header.srow_z);
    buf[344..348].copy_from_slice(&NIFTI1_SINGLE_FILE_MAGIC);
    // Bytes 348..352 remain [0, 0, 0, 0] (no NIfTI extensions).

    writer.write_all(&buf)?;
    Ok(())
}

/// Compute checked voxel count for the active dimensions of `dim`.
pub fn checked_voxel_count(dim: &[i16; 8]) -> Result<usize, MedInferError> {
    let ndim = dim[0];
    if !(3..=4).contains(&ndim) {
        return Err(MedInferError::InvalidDimension(format!(
            "unsupported dimensionality (dim[0] == {ndim}, must be 3..=4)"
        )));
    }
    let mut total: usize = 1;
    for (axis, &dim_val) in dim.iter().enumerate().take(ndim as usize + 1).skip(1) {
        let d = usize::try_from(dim_val).map_err(|_| {
            MedInferError::InvalidDimension(format!(
                "negative dimension dim[{axis}] == {dim_val}"
            ))
        })?;
        if d == 0 {
            return Err(MedInferError::InvalidDimension(format!(
                "empty dimension dim[{axis}] == 0"
            )));
        }
        total = total.checked_mul(d).ok_or_else(|| {
            MedInferError::InvalidDimension("voxel count overflows usize".to_string())
        })?;
    }
    Ok(total)
}

fn read_i16(bytes: &[u8], little_endian: bool) -> i16 {
    if little_endian {
        LittleEndian::read_i16(bytes)
    } else {
        BigEndian::read_i16(bytes)
    }
}

fn read_f32(bytes: &[u8], little_endian: bool) -> f32 {
    if little_endian {
        LittleEndian::read_f32(bytes)
    } else {
        BigEndian::read_f32(bytes)
    }
}

fn read_i16_array<const N: usize>(bytes: &[u8], little_endian: bool) -> [i16; N] {
    let mut out = [0i16; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = read_i16(&bytes[i * 2..i * 2 + 2], little_endian);
    }
    out
}

fn read_f32_array<const N: usize>(bytes: &[u8], little_endian: bool) -> [f32; N] {
    let mut out = [0f32; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = read_f32(&bytes[i * 4..i * 4 + 4], little_endian);
    }
    out
}

fn write_i16_array<const N: usize>(dst: &mut [u8], values: &[i16; N]) {
    for (i, &v) in values.iter().enumerate() {
        LittleEndian::write_i16(&mut dst[i * 2..i * 2 + 2], v);
    }
}

fn write_f32_array<const N: usize>(dst: &mut [u8], values: &[f32; N]) {
    for (i, &v) in values.iter().enumerate() {
        LittleEndian::write_f32(&mut dst[i * 4..i * 4 + 4], v);
    }
}

fn decode_c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn format_magic(bytes: &[u8]) -> String {
    let mut s = String::new();
    for &b in bytes {
        if b == 0 {
            s.push_str("\\0");
        } else if b.is_ascii_graphic() || b == b' ' {
            s.push(b as char);
        } else {
            s.push_str(&format!("\\x{b:02x}"));
        }
    }
    s
}
