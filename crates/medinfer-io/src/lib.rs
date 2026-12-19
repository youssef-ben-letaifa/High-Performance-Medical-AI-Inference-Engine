#![forbid(unsafe_code)]
//! Explicit NIfTI-1.1 reader, header validator, streaming 4D frame reader, and atomic mask writer.

mod header;
mod reader;
mod writer;

pub use crate::header::{
    DT_FLOAT32, DT_FLOAT64, DT_INT8, DT_INT16, DT_INT32, DT_UINT8, DT_UINT16, NIFTI1_HEADER_SIZE,
    NIFTI1_MIN_VOX_OFFSET, compute_active_affine, det3x3,
};
pub use crate::reader::{
    NiftiVolume, NiftiVolume3D, NiftiVolume4D, inspect_nifti_header, read_nifti,
    read_nifti_frame_3d, read_nifti_frame_count,
};
pub use crate::writer::{
    write_mask_nifti_3d_atomic, write_mask_nifti_4d_atomic, write_mask_nifti_4d_streaming_atomic,
};
