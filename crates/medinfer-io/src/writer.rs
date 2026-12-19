//! Atomic NIfTI-1.1 `uint8` mask writer with explicit header preservation and readback checks.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use medinfer_core::{MedInferError, NiftiHeaderInfo};
use ndarray::{Array3, Array4};
use tempfile::Builder;

use crate::header::{
    DT_UINT8, NIFTI1_HEADER_SIZE, NIFTI1_MIN_VOX_OFFSET, checked_voxel_count,
    effective_vox_offset, parse_and_validate_header, read_raw_header_bytes,
    validate_reference_header_geometry, write_mask_header_le,
};
use crate::reader::{path_has_gz_suffix, skip_bytes};

const WRITE_CHUNK_BYTES: usize = 64 * 1024;
const VERIFY_BUF_BYTES: usize = 64 * 1024;

/// Atomically write a 3D `uint8` label mask preserving geometry from `ref_header`.
pub fn write_mask_nifti_3d_atomic(
    path: &Path,
    ref_header: &NiftiHeaderInfo,
    mask: &Array3<u8>,
) -> Result<(), MedInferError> {
    validate_reference_header_geometry(ref_header)?;
    let (ni, nj, nk) = mask.dim();
    let expected = (
        ref_header.dim[1] as usize,
        ref_header.dim[2] as usize,
        ref_header.dim[3] as usize,
    );
    if (ni, nj, nk) != expected {
        return Err(MedInferError::ShapeMismatch {
            expected: format!("{expected:?}"),
            actual: format!("({ni}, {nj}, {nk})"),
        });
    }

    let dim = [
        3i16,
        to_i16_dim(ni, 1)?,
        to_i16_dim(nj, 2)?,
        to_i16_dim(nk, 3)?,
        1,
        1,
        1,
        1,
    ];
    let expected_voxels = checked_voxel_count(&dim)?;

    write_atomic_with_verify(path, ref_header, dim, expected_voxels, |writer| {
        write_array3_fortran(writer, mask)
    })
}

/// Atomically write a 4D `uint8` label mask preserving spatial geometry from `ref_header`.
pub fn write_mask_nifti_4d_atomic(
    path: &Path,
    ref_header: &NiftiHeaderInfo,
    mask: &Array4<u8>,
) -> Result<(), MedInferError> {
    validate_reference_header_geometry(ref_header)?;
    let (ni, nj, nk, nt) = mask.dim();
    let expected = (
        ref_header.dim[1] as usize,
        ref_header.dim[2] as usize,
        ref_header.dim[3] as usize,
    );
    if (ni, nj, nk) != expected {
        return Err(MedInferError::ShapeMismatch {
            expected: format!("({:?}, *)", expected),
            actual: format!("({ni}, {nj}, {nk}, {nt})"),
        });
    }

    let dim = [
        4i16,
        to_i16_dim(ni, 1)?,
        to_i16_dim(nj, 2)?,
        to_i16_dim(nk, 3)?,
        to_i16_dim(nt, 4)?,
        1,
        1,
        1,
    ];
    let expected_voxels = checked_voxel_count(&dim)?;

    write_atomic_with_verify(path, ref_header, dim, expected_voxels, |writer| {
        for t in 0..nt {
            write_array3_fortran_view(writer, mask.index_axis(ndarray::Axis(3), t))?;
        }
        Ok(())
    })
}

/// Atomically write a 4D `uint8` label mask by streaming one 3D frame at a time from `frame_fn`.
pub fn write_mask_nifti_4d_streaming_atomic<F>(
    path: &Path,
    ref_header: &NiftiHeaderInfo,
    num_frames: usize,
    mut frame_fn: F,
) -> Result<(), MedInferError>
where
    F: FnMut(usize) -> Result<Array3<u8>, MedInferError>,
{
    validate_reference_header_geometry(ref_header)?;
    let ni = ref_header.dim[1] as usize;
    let nj = ref_header.dim[2] as usize;
    let nk = ref_header.dim[3] as usize;
    let dim = [
        4i16,
        to_i16_dim(ni, 1)?,
        to_i16_dim(nj, 2)?,
        to_i16_dim(nk, 3)?,
        to_i16_dim(num_frames, 4)?,
        1,
        1,
        1,
    ];
    let expected_voxels = checked_voxel_count(&dim)?;

    write_atomic_with_verify(path, ref_header, dim, expected_voxels, |writer| {
        for frame_idx in 0..num_frames {
            let frame = frame_fn(frame_idx)?;
            if frame.dim() != (ni, nj, nk) {
                return Err(MedInferError::ShapeMismatch {
                    expected: format!("({ni}, {nj}, {nk})"),
                    actual: format!("{:?}", frame.dim()),
                });
            }
            write_array3_fortran(writer, &frame)?;
        }
        Ok(())
    })
}

fn write_atomic_with_verify<F>(
    path: &Path,
    ref_header: &NiftiHeaderInfo,
    dim: [i16; 8],
    expected_voxels: usize,
    write_payload: F,
) -> Result<(), MedInferError>
where
    F: FnOnce(&mut dyn Write) -> Result<(), MedInferError>,
{
    if path.file_name().is_none() {
        return Err(MedInferError::InvalidPath {
            path: path.display().to_string(),
            reason: "output path must include a filename".to_string(),
        });
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let use_gzip = path_has_gz_suffix(path);

    let tmp = Builder::new()
        .prefix(".medinfer.tmp.")
        .tempfile_in(parent)
        .map_err(|e| MedInferError::AtomicWriteFailed {
            path: path.display().to_string(),
            reason: format!("failed creating sibling temp file in '{}': {e}", parent.display()),
        })?;

    let write_res: Result<(), MedInferError> = (|| {
        let file = tmp.as_file().try_clone().map_err(|e| {
            MedInferError::AtomicWriteFailed {
                path: path.display().to_string(),
                reason: format!("failed cloning temp file handle: {e}"),
            }
        })?;

        if use_gzip {
            let mut encoder = GzEncoder::new(BufWriter::new(file), Compression::default());
            write_mask_header_le(&mut encoder, ref_header, dim)?;
            write_payload(&mut encoder)?;
            let mut buf_writer = encoder.finish()?;
            buf_writer.flush()?;
        } else {
            let mut buf_writer = BufWriter::new(file);
            write_mask_header_le(&mut buf_writer, ref_header, dim)?;
            write_payload(&mut buf_writer)?;
            buf_writer.flush()?;
        }

        let mut verify_file = tmp.as_file().try_clone()?;
        verify_file.seek(SeekFrom::Start(0))?;
        verify_written_file(&mut verify_file, use_gzip, dim, expected_voxels)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        // Explicit drop removes the sibling temp file before returning the error.
        drop(tmp);
        return Err(err);
    }

    tmp.persist(path).map_err(|e| {
        let reason = format!("atomic rename failed: {}", e.error);
        drop(e.file);
        MedInferError::AtomicWriteFailed {
            path: path.display().to_string(),
            reason,
        }
    })?;

    Ok(())
}

fn verify_written_file(
    file: &mut File,
    use_gzip: bool,
    expected_dim: [i16; 8],
    expected_voxels: usize,
) -> Result<(), MedInferError> {
    let mut reader: Box<dyn Read> = if use_gzip {
        Box::new(GzDecoder::new(BufReader::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };

    let raw = read_raw_header_bytes(&mut reader)?;
    let header = parse_and_validate_header(&raw)?;
    if header.dim != expected_dim {
        return Err(MedInferError::AtomicWriteFailed {
            path: "<temp>".to_string(),
            reason: format!(
                "readback dim mismatch: expected {expected_dim:?}, got {:?}",
                header.dim
            ),
        });
    }
    if header.datatype != DT_UINT8 || header.bitpix != 8 {
        return Err(MedInferError::AtomicWriteFailed {
            path: "<temp>".to_string(),
            reason: format!(
                "readback datatype mismatch: expected DT_UINT8/8, got {}/{}",
                header.datatype, header.bitpix
            ),
        });
    }
    if header.scl_slope != 1.0 || header.scl_inter != 0.0 {
        return Err(MedInferError::AtomicWriteFailed {
            path: "<temp>".to_string(),
            reason: format!(
                "readback scaling mismatch: slope={}, inter={}",
                header.scl_slope, header.scl_inter
            ),
        });
    }
    let offset = effective_vox_offset(header.vox_offset)?;
    if offset != NIFTI1_MIN_VOX_OFFSET {
        return Err(MedInferError::AtomicWriteFailed {
            path: "<temp>".to_string(),
            reason: format!("readback vox_offset mismatch: expected 352, got {offset}"),
        });
    }
    skip_bytes(&mut reader, offset - NIFTI1_HEADER_SIZE as u64)?;

    let mut counted: u64 = 0;
    let mut buf = [0u8; VERIFY_BUF_BYTES];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        counted = counted.saturating_add(n as u64);
    }

    if counted != expected_voxels as u64 {
        return Err(MedInferError::AtomicWriteFailed {
            path: "<temp>".to_string(),
            reason: format!(
                "readback payload byte length mismatch: expected {expected_voxels}, got {counted}"
            ),
        });
    }
    Ok(())
}

fn write_array3_fortran(writer: &mut dyn Write, arr: &Array3<u8>) -> Result<(), MedInferError> {
    write_array3_fortran_view(writer, arr.view())
}

fn write_array3_fortran_view(
    writer: &mut dyn Write,
    arr: ndarray::ArrayView3<'_, u8>,
) -> Result<(), MedInferError> {
    let (ni, nj, nk) = arr.dim();
    let mut chunk = Vec::with_capacity((ni * nj * nk).min(WRITE_CHUNK_BYTES));
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                chunk.push(arr[[i, j, k]]);
                if chunk.len() == WRITE_CHUNK_BYTES {
                    writer.write_all(&chunk)?;
                    chunk.clear();
                }
            }
        }
    }
    if !chunk.is_empty() {
        writer.write_all(&chunk)?;
    }
    Ok(())
}

fn to_i16_dim(size: usize, axis: usize) -> Result<i16, MedInferError> {
    if size == 0 {
        return Err(MedInferError::InvalidDimension(format!(
            "dimension axis {axis} must be >= 1"
        )));
    }
    i16::try_from(size).map_err(|_| {
        MedInferError::InvalidDimension(format!(
            "dimension axis {axis} value {size} exceeds NIfTI-1.1 i16::MAX ({})",
            i16::MAX
        ))
    })
}
