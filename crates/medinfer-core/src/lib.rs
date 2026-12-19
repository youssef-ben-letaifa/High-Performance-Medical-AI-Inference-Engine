#![forbid(unsafe_code)]
//! Core domain types, error taxonomy, ORT configuration, tolerances, and provenance schemas
//! shared across all MedInfer-RS crates.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Unified error taxonomy for MedInfer-RS library crates.
#[derive(Debug, Error)]
pub enum MedInferError {
    /// Underlying filesystem or stream I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Input or output path validation error.
    #[error("invalid path '{path}': {reason}")]
    InvalidPath {
        /// Path that failed validation.
        path: String,
        /// Actionable explanation.
        reason: String,
    },

    /// Unsupported NIfTI format version (for example NIfTI-2 `sizeof_hdr == 540`).
    #[error("unsupported NIfTI header size {sizeof_hdr} (expected 348 for NIfTI-1.1; NIfTI-2 is not supported)")]
    UnsupportedNiftiVersion {
        /// Header byte size read from offset 0.
        sizeof_hdr: i32,
    },

    /// Unsupported NIfTI magic string (for example two-file `ni1\0`).
    #[error("unsupported NIfTI magic '{magic}' (only single-file NIfTI-1.1 'n+1\\0' is supported)")]
    UnsupportedMagic {
        /// Printable representation of the 4-byte magic field.
        magic: String,
    },

    /// Unsupported NIfTI voxel datatype code.
    #[error("unsupported NIfTI datatype code {code}")]
    UnsupportedDatatype {
        /// Numeric NIfTI datatype code.
        code: i16,
    },

    /// Invalid array rank or dimension size.
    #[error("invalid NIfTI dimensions: {0}")]
    InvalidDimension(String),

    /// Zero, negative, or non-finite voxel spacing.
    #[error("invalid voxel spacing pixdim[{axis}] = {value} (must be finite and > 0)")]
    InvalidSpacing {
        /// 1-based NIfTI pixdim axis index.
        axis: usize,
        /// Observed spacing value.
        value: f32,
    },

    /// Singular or non-finite active affine matrix.
    #[error("singular or non-finite affine matrix (det = {det})")]
    SingularAffine {
        /// Determinant of the upper-left 3x3 linear block.
        det: f64,
    },

    /// Non-finite floating-point value found in voxel data.
    #[error("non-finite voxel data detected ({detail})")]
    NonFiniteData {
        /// Location or count detail.
        detail: String,
    },

    /// Invalid gzip stream or truncated payload.
    #[error("corrupt or truncated NIfTI stream: {0}")]
    CorruptStream(String),

    /// Shape mismatch between tensors or volumes.
    #[error("shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Expected shape description.
        expected: String,
        /// Observed shape description.
        actual: String,
    },

    /// Invalid pipeline or runtime configuration.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Missing explicit ONNX Runtime DLL path.
    #[error("ONNX Runtime DLL path must be set explicitly via --ort-dll or ORT_DYLIB_PATH (PATH fallback is disabled to avoid System32\\onnxruntime.dll)")]
    DllNotSpecified,

    /// Loaded ONNX Runtime DLL SHA-256 mismatch.
    #[error("ONNX Runtime DLL SHA-256 mismatch for '{path}': expected {expected}, got {actual}")]
    DllHashMismatch {
        /// Resolved DLL path.
        path: String,
        /// Expected lowercase hex digest.
        expected: String,
        /// Actual lowercase hex digest.
        actual: String,
    },

    /// ONNX Runtime execution or initialization failure.
    #[error("ONNX Runtime error: {0}")]
    Ort(String),

    /// Atomic file write failure.
    #[error("atomic write failed for '{path}': {reason}")]
    AtomicWriteFailed {
        /// Intended destination path.
        path: String,
        /// Cause of failure.
        reason: String,
    },

    /// JSON serialization or deserialization error.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

/// ONNX Runtime session execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrtExecutionMode {
    /// Execute operators sequentially (`ORT_SEQUENTIAL`).
    Sequential,
    /// Execute independent operators in parallel (`ORT_PARALLEL`).
    Parallel,
}

/// ONNX Runtime graph optimization level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphOptLevel {
    /// No graph optimizations.
    Disable,
    /// Basic optimizations.
    Basic,
    /// Extended optimizations.
    Extended,
    /// All graph optimizations (`ORT_ENABLE_ALL`).
    All,
}

/// Explicit ONNX Runtime session knobs logged on every run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrtKnobs {
    /// Intra-op thread count (explicit positive integer, never 0).
    pub intra_op_num_threads: usize,
    /// Inter-op thread count (explicit positive integer, never 0).
    pub inter_op_num_threads: usize,
    /// Session execution mode.
    pub execution_mode: OrtExecutionMode,
    /// Graph optimization level.
    pub graph_optimization_level: GraphOptLevel,
    /// Whether CPU memory arena is enabled.
    pub enable_cpu_mem_arena: bool,
    /// Whether memory pattern planning is enabled.
    pub enable_mem_pattern: bool,
    /// Whether intra-op threads spin while waiting.
    pub intra_op_allow_spinning: bool,
    /// Whether inter-op threads spin while waiting.
    pub inter_op_allow_spinning: bool,
}

impl Default for OrtKnobs {
    fn default() -> Self {
        Self {
            intra_op_num_threads: 4,
            inter_op_num_threads: 1,
            execution_mode: OrtExecutionMode::Sequential,
            graph_optimization_level: GraphOptLevel::All,
            enable_cpu_mem_arena: true,
            enable_mem_pattern: true,
            intra_op_allow_spinning: false,
            inter_op_allow_spinning: false,
        }
    }
}

impl OrtKnobs {
    /// Validate that thread counts are strictly positive.
    pub fn validate(&self) -> Result<(), MedInferError> {
        if self.intra_op_num_threads == 0 {
            return Err(MedInferError::InvalidConfig(
                "intra_op_num_threads must be >= 1".to_string(),
            ));
        }
        if self.inter_op_num_threads == 0 {
            return Err(MedInferError::InvalidConfig(
                "inter_op_num_threads must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Pipeline configuration matching `ventricular_short_axis_3label` by default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// 2D sliding-window ROI size `[height, width]`.
    pub roi_size: [usize; 2],
    /// Spatial dimension iterated by `SliceInferer` (`2` for axial/short-axis K axis).
    pub slice_dim: usize,
    /// Sliding-window overlap in `[0.0, 1.0)`.
    pub overlap: f64,
    /// Constant padding fill value.
    pub cval: f32,
    /// Input channels expected by the network.
    pub in_channels: usize,
    /// Output classes produced by the network.
    pub out_channels: usize,
    /// Human-readable class names ordered by channel index.
    pub class_names: Vec<String>,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            roi_size: [256, 256],
            slice_dim: 2,
            overlap: 0.25,
            cval: 0.0,
            in_channels: 1,
            out_channels: 4,
            class_names: vec![
                "background".to_string(),
                "lv_pool".to_string(),
                "myocardium".to_string(),
                "rv_pool".to_string(),
            ],
        }
    }
}

impl PipelineConfig {
    /// Validate window sizes, overlap bounds, and channel metadata.
    pub fn validate(&self) -> Result<(), MedInferError> {
        if self.roi_size[0] == 0 || self.roi_size[1] == 0 {
            return Err(MedInferError::InvalidConfig(
                "roi_size entries must be >= 1".to_string(),
            ));
        }
        if !self.overlap.is_finite() || self.overlap < 0.0 || self.overlap >= 1.0 {
            return Err(MedInferError::InvalidConfig(format!(
                "overlap must be in [0.0, 1.0), got {}",
                self.overlap
            )));
        }
        if self.slice_dim > 2 {
            return Err(MedInferError::InvalidConfig(format!(
                "slice_dim must be in 0..=2, got {}",
                self.slice_dim
            )));
        }
        if self.in_channels == 0 || self.out_channels == 0 {
            return Err(MedInferError::InvalidConfig(
                "channel counts must be >= 1".to_string(),
            ));
        }
        if self.class_names.len() != self.out_channels {
            return Err(MedInferError::InvalidConfig(format!(
                "class_names length {} != out_channels {}",
                self.class_names.len(),
                self.out_channels
            )));
        }
        Ok(())
    }
}

/// Intensity normalization policy supported by declarative `ModelSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationMode {
    /// Global volume min-max scaling to `[0.0, 1.0]` (MONAI `ScaleIntensity`).
    MinMax01,
    /// Global volume z-score normalization `(x - mean) / std` (returns `0.0` when `std == 0`).
    ZScore,
    /// No intensity scaling (raw float32 voxels).
    None,
}

/// Declarative, model-agnostic specification loaded from JSON (`--model-spec`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Short model identifier recorded in provenance/logs.
    pub name: String,
    /// Input tensor name in the ONNX graph.
    pub input_name: String,
    /// Output tensor name in the ONNX graph.
    pub output_name: String,
    /// Normalization applied to each 3D volume before slicing.
    pub normalization: NormalizationMode,
    /// Pipeline layout, tiling, and class metadata.
    pub pipeline: PipelineConfig,
    /// Optional non-clinical/research note.
    #[serde(default)]
    pub notes: String,
}

impl ModelSpec {
    /// Load and validate a `ModelSpec` from a JSON file.
    pub fn from_json_file(path: &Path) -> Result<Self, MedInferError> {
        let raw = std::fs::read_to_string(path)?;
        let spec: Self = serde_json::from_str(&raw)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Validate spec identifiers and underlying `PipelineConfig`.
    pub fn validate(&self) -> Result<(), MedInferError> {
        if self.name.trim().is_empty() {
            return Err(MedInferError::InvalidConfig(
                "ModelSpec.name must be non-empty".to_string(),
            ));
        }
        if self.input_name.trim().is_empty() || self.output_name.trim().is_empty() {
            return Err(MedInferError::InvalidConfig(
                "ModelSpec tensor names must be non-empty".to_string(),
            ));
        }
        self.pipeline.validate()
    }
}

/// Frozen calibrated tolerances from `docs/CONTRACTS.md` tag `tolerances-frozen-v1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToleranceTable {
    /// Tier A max absolute logit difference (same graph, same ORT binary).
    pub tier_a_max_abs_diff: f32,
    /// Tier B max absolute logit difference on non-degenerate calibration inputs.
    pub tier_b_non_degenerate_max_abs_diff: f32,
    /// Geometry affine / world-coordinate max absolute difference in mm.
    pub geometry_world_mm_tol: f64,
    /// Stage 04 `ScaleIntensity` max absolute difference in float32.
    pub stage04_scale_max_abs_diff: f32,
    /// Stage 06/08 tiling max absolute difference in float32.
    pub stage06_08_tiling_max_abs_diff: f32,
    /// Stage 09 softmax max absolute difference in float32.
    pub stage09_softmax_max_abs_diff: f32,
}

impl Default for ToleranceTable {
    fn default() -> Self {
        Self {
            tier_a_max_abs_diff: 1.0e-5,
            tier_b_non_degenerate_max_abs_diff: 0.019_178_39,
            geometry_world_mm_tol: 1.0e-5,
            stage04_scale_max_abs_diff: 1.0e-6,
            stage06_08_tiling_max_abs_diff: 1.0e-6,
            stage09_softmax_max_abs_diff: 1.0e-6,
        }
    }
}

/// Raw NIfTI-1.1 header metadata preserved across decode and output write.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NiftiHeaderInfo {
    /// Full 8-entry `dim` array from header.
    pub dim: [i16; 8],
    /// Full 8-entry `pixdim` array from header.
    pub pixdim: [f32; 8],
    /// Numeric NIfTI datatype code.
    pub datatype: i16,
    /// Bits per voxel.
    pub bitpix: i16,
    /// Intensity scaling slope (`0.0` means unset/no scaling).
    pub scl_slope: f32,
    /// Intensity scaling intercept.
    pub scl_inter: f32,
    /// Quaternion form code.
    pub qform_code: i16,
    /// Affine matrix form code.
    pub sform_code: i16,
    /// Quaternion parameter b.
    pub quatern_b: f32,
    /// Quaternion parameter c.
    pub quatern_c: f32,
    /// Quaternion parameter d.
    pub quatern_d: f32,
    /// Quaternion offset x.
    pub qoffset_x: f32,
    /// Quaternion offset y.
    pub qoffset_y: f32,
    /// Quaternion offset z.
    pub qoffset_z: f32,
    /// Sform row 0.
    pub srow_x: [f32; 4],
    /// Sform row 1.
    pub srow_y: [f32; 4],
    /// Sform row 2.
    pub srow_z: [f32; 4],
    /// Spatial and temporal units byte.
    pub xyzt_units: u8,
    /// Active 4x4 voxel-to-world affine matrix.
    pub affine: [[f64; 4]; 4],
    /// Description field preserved verbatim when writing.
    pub descrip: String,
    /// Source file byte order indicator (`true` for little-endian).
    pub little_endian: bool,
    /// Data offset in bytes inside the uncompressed NIfTI-1 stream.
    pub vox_offset: f32,
}

impl NiftiHeaderInfo {
    /// Number of spatial/temporal dimensions (`dim[0]`).
    pub fn ndim(&self) -> usize {
        self.dim[0].max(0) as usize
    }

    /// Map voxel index `(i, j, k)` to world coordinate `(x, y, z)` using the active affine.
    pub fn voxel_to_world(&self, i: f64, j: f64, k: f64) -> [f64; 3] {
        let a = &self.affine;
        [
            a[0][0] * i + a[0][1] * j + a[0][2] * k + a[0][3],
            a[1][0] * i + a[1][1] * j + a[1][2] * k + a[1][3],
            a[2][0] * i + a[2][1] * j + a[2][2] * k + a[2][3],
        ]
    }
}

/// Per-stage monotonic timings in microseconds (`docs/CONTRACTS.md` §6).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageTimings {
    /// File read and open time in microseconds.
    pub read_us: u64,
    /// Decompression, scaling, and float32 decode time in microseconds.
    pub decode_us: u64,
    /// Channel-first and `ScaleIntensity` preprocessing time in microseconds.
    pub pre_us: u64,
    /// Padding, window extraction, and stitching/unpadding time in microseconds.
    pub tile_us: u64,
    /// ONNX Runtime `session.run` time in microseconds.
    pub ort_us: u64,
    /// Softmax, argmax, and output assembly time in microseconds.
    pub post_us: u64,
    /// Atomic NIfTI output write and verification time in microseconds.
    pub write_us: u64,
    /// Total end-to-end wall time in microseconds.
    pub total_us: u64,
    /// Total 2D slices processed across all frames.
    pub num_slices: u64,
    /// Total sliding-window ORT calls executed.
    pub num_windows: u64,
    /// Number of 3D frames processed (`1` for 3D volumes, `T` for 4D cine).
    pub num_frames: u64,
}

/// Provenance metadata emitted on every inference and benchmark run (`docs/CONTRACTS.md` §6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceRecord {
    /// Contract schema version (`"1.0"`).
    pub schema_version: String,
    /// Controlled benchmark arm label (`"RS-ORT-A"` or `"RS-ORT-B"`).
    pub arm: String,
    /// Git commit string when available.
    pub git_commit: String,
    /// Path to the ONNX model file.
    pub model_path: String,
    /// Lowercase SHA-256 hex digest of the ONNX model file.
    pub model_sha256: String,
    /// Resolved absolute path to the loaded ONNX Runtime DLL.
    pub ort_dll_path: String,
    /// Lowercase SHA-256 hex digest of the loaded ONNX Runtime DLL.
    pub ort_dll_sha256: String,
    /// ONNX Runtime minor API version reported by `ort::util::probe` or runtime version check.
    pub ort_api_minor: u32,
    /// Active execution provider name reported by the runtime.
    pub execution_provider: String,
    /// Explicit ORT session knobs used for this run.
    pub ort_knobs: OrtKnobs,
    /// Lowercase SHA-256 hex digest of the input NIfTI file.
    pub input_sha256: String,
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    hex_lower(&digest)
}

/// Compute lowercase hex SHA-256 digest of a file streamed through a buffer.
pub fn sha256_file(path: &Path) -> Result<String, MedInferError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_configs_are_valid() {
        assert!(OrtKnobs::default().validate().is_ok());
        assert!(PipelineConfig::default().validate().is_ok());
    }

    #[test]
    fn zero_threads_rejected() {
        let knobs = OrtKnobs {
            intra_op_num_threads: 0,
            ..OrtKnobs::default()
        };
        assert!(knobs.validate().is_err());
    }

    #[test]
    fn invalid_overlap_rejected() {
        let cfg = PipelineConfig {
            overlap: 1.0,
            ..PipelineConfig::default()
        };
        assert!(cfg.validate().is_err());
        let cfg2 = PipelineConfig {
            overlap: -0.1,
            ..PipelineConfig::default()
        };
        assert!(cfg2.validate().is_err());
    }

    #[test]
    fn sha256_empty_matches_standard_vector() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
