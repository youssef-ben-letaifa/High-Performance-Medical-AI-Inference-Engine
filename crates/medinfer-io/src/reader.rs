//! Explicit NIfTI-1.1 reader supporting `.nii` and `.nii.gz`, streaming 4D frame extraction,
//! intensity scaling (`scl_slope`/`scl_inter`), and strict non-finite rejection.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use flate2::read::GzDecoder;
use medinfer_core::{MedInferError, NiftiHeaderInfo};
use ndarray::{Array3, Array4, ShapeBuilder};

use crate::header::{
    DT_FLOAT32, DT_FLOAT64, DT_INT8, DT_INT16, DT_INT32, DT_UINT8, DT_UINT16, NIFTI1_HEADER_SIZE,
    checked_voxel_count, datatype_byte_width, effective_vox_offset, parse_and_validate_header,
    read_raw_header_bytes,
};

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const SKIP_BUF_SIZE: usize = 64 * 1024;
const DECODE_CHUNK_VOXELS: usize = 16 * 1024;

/// Decoded 3D NIfTI-1.1 volume in native Fortran voxel order `(I, J, K)`.
#[derive(Debug, Clone)]
pub struct NiftiVolume3D {
    /// Validated NIfTI-1.1 header metadata.
    pub header: NiftiHeaderInfo,
    /// Scaled `float32` voxel data shaped `(I, J, K)` with Fortran memory layout.
    pub data: Array3<f32>,
}

/// Decoded 4D NIfTI-1.1 cine volume in native Fortran voxel order `(I, J, K, T)`.
#[derive(Debug, Clone)]
pub struct NiftiVolume4D {
    /// Validated NIfTI-1.1 header metadata.
    pub header: NiftiHeaderInfo,
    /// Scaled `float32` voxel data shaped `(I, J, K, T)` with Fortran memory layout.
    pub data: Array4<f32>,
}

/// Decoded 3D or 4D NIfTI-1.1 volume.
#[derive(Debug, Clone)]
pub enum NiftiVolume {
    /// 3D spatial volume `(I, J, K)`.
    D3(NiftiVolume3D),
    /// 4D cine volume `(I, J, K, T)`.
    D4(NiftiVolume4D),
}

/// Read and validate only the NIfTI-1.1 header without decoding voxel payload.
pub fn inspect_nifti_header(path: &Path) -> Result<NiftiHeaderInfo, MedInferError> {
    let mut reader = open_nifti_stream(path)?;
    let raw = read_raw_header_bytes(&mut reader)?;
    parse_and_validate_header(&raw)
}

/// Return the validated header and frame count (`1` for 3D, `dim[4]` for 4D).
pub fn read_nifti_frame_count(path: &Path) -> Result<(NiftiHeaderInfo, usize), MedInferError> {
    let header = inspect_nifti_header(path)?;
    let frames = if header.ndim() == 4 {
        header.dim[4] as usize
    } else {
        1
    };
    Ok((header, frames))
}

/// Read and validate an entire 3D or 4D NIfTI-1.1 volume into `float32` Fortran-order storage.
pub fn read_nifti(path: &Path) -> Result<NiftiVolume, MedInferError> {
    let mut reader = open_nifti_stream(path)?;
    let raw = read_raw_header_bytes(&mut reader)?;
    let header = parse_and_validate_header(&raw)?;
    let vox_offset = effective_vox_offset(header.vox_offset)?;
    skip_bytes(&mut reader, vox_offset - NIFTI1_HEADER_SIZE as u64)?;

    let total_voxels = checked_voxel_count(&header.dim)?;
    let data = decode_voxels(&mut reader, &header, total_voxels, 0)?;

    let ni = header.dim[1] as usize;
    let nj = header.dim[2] as usize;
    let nk = header.dim[3] as usize;
    if header.ndim() == 3 {
        let array = Array3::from_shape_vec((ni, nj, nk).f(), data)
            .map_err(|e| MedInferError::InvalidDimension(format!("ndarray shape error: {e}")))?;
        Ok(NiftiVolume::D3(NiftiVolume3D {
            header,
            data: array,
        }))
    } else {
        let nt = header.dim[4] as usize;
        let array = Array4::from_shape_vec((ni, nj, nk, nt).f(), data)
            .map_err(|e| MedInferError::InvalidDimension(format!("ndarray shape error: {e}")))?;
        Ok(NiftiVolume::D4(NiftiVolume4D {
            header,
            data: array,
        }))
    }
}

/// Stream a single 3D frame from a 3D or 4D NIfTI-1.1 file without buffering earlier frames.
///
/// The returned `header` preserves all spatial geometry with `dim[0] = 3` and `dim[4] = 1`.
pub fn read_nifti_frame_3d(path: &Path, frame: usize) -> Result<NiftiVolume3D, MedInferError> {
    let mut reader = open_nifti_stream(path)?;
    let raw = read_raw_header_bytes(&mut reader)?;
    let header = parse_and_validate_header(&raw)?;
    let frame_count = if header.ndim() == 4 {
        header.dim[4] as usize
    } else {
        1
    };
    if frame >= frame_count {
        return Err(MedInferError::InvalidDimension(format!(
            "frame index {frame} out of range (frame_count = {frame_count})"
        )));
    }

    let ni = header.dim[1] as usize;
    let nj = header.dim[2] as usize;
    let nk = header.dim[3] as usize;
    let frame_voxels = ni
        .checked_mul(nj)
        .and_then(|v| v.checked_mul(nk))
        .ok_or_else(|| MedInferError::InvalidDimension("frame voxel count overflow".to_string()))?;
    let bytes_per_voxel = datatype_byte_width(header.datatype)?;
    let frame_bytes = (frame_voxels as u64)
        .checked_mul(bytes_per_voxel as u64)
        .ok_or_else(|| MedInferError::InvalidDimension("frame byte size overflow".to_string()))?;
    let skip_frame_bytes = (frame as u64)
        .checked_mul(frame_bytes)
        .ok_or_else(|| MedInferError::InvalidDimension("frame offset overflow".to_string()))?;

    let vox_offset = effective_vox_offset(header.vox_offset)?;
    let header_skip = vox_offset - NIFTI1_HEADER_SIZE as u64;
    let total_skip = header_skip
        .checked_add(skip_frame_bytes)
        .ok_or_else(|| MedInferError::InvalidDimension("stream skip offset overflow".to_string()))?;
    skip_bytes(&mut reader, total_skip)?;

    let start_voxel_idx = frame
        .checked_mul(frame_voxels)
        .ok_or_else(|| MedInferError::InvalidDimension("start voxel index overflow".to_string()))?;
    let data = decode_voxels(&mut reader, &header, frame_voxels, start_voxel_idx)?;
    let array = Array3::from_shape_vec((ni, nj, nk).f(), data)
        .map_err(|e| MedInferError::InvalidDimension(format!("ndarray shape error: {e}")))?;

    let mut frame_header = header;
    frame_header.dim[0] = 3;
    frame_header.dim[4] = 1;

    Ok(NiftiVolume3D {
        header: frame_header,
        data: array,
    })
}

/// Open a `.nii` or `.nii.gz` file, detecting gzip by magic bytes (`0x1f 0x8b`) or `.gz` suffix.
pub(crate) fn open_nifti_stream(path: &Path) -> Result<Box<dyn Read>, MedInferError> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic)?;
    file.seek(SeekFrom::Start(0))?;

    let has_gzip_magic = n == 2 && magic == GZIP_MAGIC;
    let has_gz_ext = path_has_gz_suffix(path);

    if has_gzip_magic || has_gz_ext {
        Ok(Box::new(GzDecoder::new(BufReader::new(file))))
    } else {
        Ok(Box::new(BufReader::new(file)))
    }
}

/// Return true if `path` ends in `.gz` (ASCII case-insensitive).
pub(crate) fn path_has_gz_suffix(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"))
}

/// Skip exactly `count` bytes from a sequential reader without buffering the whole range.
pub(crate) fn skip_bytes<R: Read>(reader: &mut R, mut count: u64) -> Result<(), MedInferError> {
    let mut buf = [0u8; SKIP_BUF_SIZE];
    while count > 0 {
        let to_read = (count as usize).min(SKIP_BUF_SIZE);
        let n = reader
            .read(&mut buf[..to_read])
            .map_err(|e| MedInferError::CorruptStream(format!("failed skipping bytes: {e}")))?;
        if n == 0 {
            return Err(MedInferError::CorruptStream(
                "unexpected EOF before voxel payload offset".to_string(),
            ));
        }
        count -= n as u64;
    }
    Ok(())
}

/// Decode `voxel_count` voxels into `Vec<f32>`, applying slope/intercept and rejecting non-finite values.
fn decode_voxels<R: Read>(
    reader: &mut R,
    header: &NiftiHeaderInfo,
    voxel_count: usize,
    start_voxel_idx: usize,
) -> Result<Vec<f32>, MedInferError> {
    let bytes_per_voxel = datatype_byte_width(header.datatype)?;
    let little_endian = header.little_endian;

    let apply_scaling = if header.scl_slope == 0.0 {
        false
    } else if !header.scl_slope.is_finite() || !header.scl_inter.is_finite() {
        return Err(MedInferError::NonFiniteData {
            detail: format!(
                "non-finite scaling header (scl_slope={}, scl_inter={})",
                header.scl_slope, header.scl_inter
            ),
        });
    } else {
        !(header.scl_slope == 1.0 && header.scl_inter == 0.0)
    };
    let slope = f64::from(header.scl_slope);
    let inter = f64::from(header.scl_inter);

    let mut out = Vec::with_capacity(voxel_count);
    let chunk_cap = voxel_count.min(DECODE_CHUNK_VOXELS) * bytes_per_voxel;
    let mut raw_buf = vec![0u8; chunk_cap];
    let mut remaining = voxel_count;
    let mut global_idx = start_voxel_idx;

    while remaining > 0 {
        let count = remaining.min(DECODE_CHUNK_VOXELS);
        let byte_len = count * bytes_per_voxel;
        read_exact_stream(reader, &mut raw_buf[..byte_len])?;

        for chunk in raw_buf[..byte_len].chunks_exact(bytes_per_voxel) {
            let val = if apply_scaling {
                let raw_f64 = decode_one_f64(chunk, header.datatype, little_endian)?;
                if !raw_f64.is_finite() {
                    return Err(MedInferError::NonFiniteData {
                        detail: format!("voxel index {global_idx} raw value is {raw_f64}"),
                    });
                }
                (raw_f64 * slope + inter) as f32
            } else {
                decode_one_f32(chunk, header.datatype, little_endian)?
            };

            if !val.is_finite() {
                return Err(MedInferError::NonFiniteData {
                    detail: format!("voxel index {global_idx} decoded value is {val}"),
                });
            }
            out.push(val);
            global_idx += 1;
        }
        remaining -= count;
    }

    Ok(out)
}

fn read_exact_stream<R: Read>(reader: &mut R, dst: &mut [u8]) -> Result<(), MedInferError> {
    let mut filled = 0usize;
    while filled < dst.len() {
        let n = reader
            .read(&mut dst[filled..])
            .map_err(|e| MedInferError::CorruptStream(format!("failed reading voxel data: {e}")))?;
        if n == 0 {
            return Err(MedInferError::CorruptStream(format!(
                "truncated voxel payload (read {filled} of {} bytes in chunk)",
                dst.len()
            )));
        }
        filled += n;
    }
    Ok(())
}

fn decode_one_f32(bytes: &[u8], datatype: i16, little_endian: bool) -> Result<f32, MedInferError> {
    match datatype {
        DT_UINT8 => Ok(f32::from(bytes[0])),
        DT_INT8 => Ok(f32::from(bytes[0] as i8)),
        DT_INT16 => Ok(f32::from(if little_endian {
            LittleEndian::read_i16(bytes)
        } else {
            BigEndian::read_i16(bytes)
        })),
        DT_UINT16 => Ok(f32::from(if little_endian {
            LittleEndian::read_u16(bytes)
        } else {
            BigEndian::read_u16(bytes)
        })),
        DT_INT32 => Ok((if little_endian {
            LittleEndian::read_i32(bytes)
        } else {
            BigEndian::read_i32(bytes)
        }) as f32),
        DT_FLOAT32 => Ok(if little_endian {
            LittleEndian::read_f32(bytes)
        } else {
            BigEndian::read_f32(bytes)
        }),
        DT_FLOAT64 => Ok((if little_endian {
            LittleEndian::read_f64(bytes)
        } else {
            BigEndian::read_f64(bytes)
        }) as f32),
        code => Err(MedInferError::UnsupportedDatatype { code }),
    }
}

fn decode_one_f64(bytes: &[u8], datatype: i16, little_endian: bool) -> Result<f64, MedInferError> {
    match datatype {
        DT_UINT8 => Ok(f64::from(bytes[0])),
        DT_INT8 => Ok(f64::from(bytes[0] as i8)),
        DT_INT16 => Ok(f64::from(if little_endian {
            LittleEndian::read_i16(bytes)
        } else {
            BigEndian::read_i16(bytes)
        })),
        DT_UINT16 => Ok(f64::from(if little_endian {
            LittleEndian::read_u16(bytes)
        } else {
            BigEndian::read_u16(bytes)
        })),
        DT_INT32 => Ok(f64::from(if little_endian {
            LittleEndian::read_i32(bytes)
        } else {
            BigEndian::read_i32(bytes)
        })),
        DT_FLOAT32 => Ok(f64::from(if little_endian {
            LittleEndian::read_f32(bytes)
        } else {
            BigEndian::read_f32(bytes)
        })),
        DT_FLOAT64 => Ok(if little_endian {
            LittleEndian::read_f64(bytes)
        } else {
            BigEndian::read_f64(bytes)
        }),
        code => Err(MedInferError::UnsupportedDatatype { code }),
    }
}
