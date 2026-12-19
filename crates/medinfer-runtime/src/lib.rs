#![forbid(unsafe_code)]
//! ONNX Runtime session wrapper with explicit DLL path resolution, SHA-256 verification,
//! API-version probing, and full provenance capture for MedInfer-RS.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use medinfer_core::{
    GraphOptLevel, MedInferError, OrtExecutionMode, OrtKnobs, ProvenanceRecord, sha256_file,
};
use ndarray::{Array4, Ix4};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::TensorRef;

/// Canonical execution provider name for CPU inference.
pub const CPU_EXECUTION_PROVIDER: &str = "CPUExecutionProvider";

/// Minimum required ONNX Runtime API minor version matching `ort =2.0.0-rc.15` (`api-31`).
pub const MIN_ORT_API_MINOR: u32 = 31;

/// Contract schema version written into emitted [`ProvenanceRecord`] values.
const PROVENANCE_SCHEMA_VERSION: &str = "1.0";

/// Process-global initialized ONNX Runtime state.
struct VerifiedOrtState {
    dll_path: PathBuf,
    dll_sha256: String,
    api_minor: u32,
    env: Environment,
}

static VERIFIED_ORT: OnceLock<VerifiedOrtState> = OnceLock::new();
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// Resolve the ONNX Runtime dynamic library path from `explicit` or `ORT_DYLIB_PATH`.
///
/// Rejects absent/empty values with [`MedInferError::DllNotSpecified`], rejects any path
/// targeting `\windows\system32\` or `\windows\syswow64\` (case-insensitive) both before
/// and after canonicalization (to block symlinks/junctions into system directories), and
/// returns the canonical absolute path.
pub fn resolve_dll_path(explicit: Option<&Path>) -> Result<PathBuf, MedInferError> {
    resolve_dll_path_with_env(explicit, std::env::var_os("ORT_DYLIB_PATH"))
}

fn resolve_dll_path_with_env(
    explicit: Option<&Path>,
    env_var: Option<OsString>,
) -> Result<PathBuf, MedInferError> {
    let candidate = match explicit {
        Some(path) if !path.as_os_str().is_empty() => path.to_path_buf(),
        Some(_) => return Err(MedInferError::DllNotSpecified),
        None => match env_var {
            Some(val) if !val.is_empty() => PathBuf::from(val),
            _ => return Err(MedInferError::DllNotSpecified),
        },
    };

    reject_system_dll_path(&candidate)?;

    let canonical = std::fs::canonicalize(&candidate).map_err(|err| MedInferError::InvalidPath {
        path: candidate.display().to_string(),
        reason: format!("failed to resolve canonical DLL path: {err}"),
    })?;
    let normalized = strip_windows_verbatim_prefix(canonical);

    reject_system_dll_path(&normalized)?;

    if !normalized.is_file() {
        return Err(MedInferError::InvalidPath {
            path: normalized.display().to_string(),
            reason: "ONNX Runtime DLL path is not a regular file".to_string(),
        });
    }

    Ok(normalized)
}

fn reject_system_dll_path(path: &Path) -> Result<(), MedInferError> {
    let normalized = path
        .to_string_lossy()
        .replace('/', "\\")
        .to_ascii_lowercase();
    let is_system_dir = normalized.contains("\\windows\\system32\\")
        || normalized.contains("\\windows\\syswow64\\")
        || normalized.ends_with("\\windows\\system32")
        || normalized.ends_with("\\windows\\syswow64");
    if is_system_dir {
        return Err(MedInferError::InvalidPath {
            path: path.display().to_string(),
            reason: "refusing to load ONNX Runtime DLL from Windows System32/SysWOW64 (PATH fallback is disabled)".to_string(),
        });
    }
    Ok(())
}

/// Strip the Windows `\\?\` verbatim prefix from standard drive paths for cleaner logs and comparison.
fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str()
            && let Some(stripped) = s.strip_prefix(r"\\?\")
        {
            let bytes = stripped.as_bytes();
            if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
                return PathBuf::from(stripped);
            }
        }
        path
    }
    #[cfg(not(windows))]
    {
        path
    }
}

fn normalize_path_key(path: &Path) -> String {
    let s = path.to_string_lossy();
    #[cfg(windows)]
    {
        s.replace('/', "\\").to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        s.into_owned()
    }
}

/// Compute the lowercase hex SHA-256 digest of `dll_path` and verify it against `expected` if provided.
pub fn verify_dll_sha256(dll_path: &Path, expected: Option<&str>) -> Result<String, MedInferError> {
    let actual = sha256_file(dll_path)?;
    if let Some(expected_raw) = expected {
        let expected_lower = expected_raw.trim().to_ascii_lowercase();
        if actual != expected_lower {
            return Err(MedInferError::DllHashMismatch {
                path: dll_path.display().to_string(),
                expected: expected_lower,
                actual,
            });
        }
    }
    Ok(actual)
}

/// Verify, probe, and initialize the process-global ONNX Runtime library from an explicit DLL path.
///
/// Subsequent calls in the same process must specify the same canonical DLL path (otherwise
/// [`MedInferError::InvalidConfig`] is returned) and a matching `expected_sha256` if supplied
/// (otherwise [`MedInferError::DllHashMismatch`] is returned).
///
/// Returns `(canonical_dll_path, dll_sha256, api_minor)`.
pub fn init_ort_verified(
    dll_path: &Path,
    expected_sha256: Option<&str>,
) -> Result<(PathBuf, String, u32), MedInferError> {
    let abs_path = resolve_dll_path(Some(dll_path))?;

    if let Some(state) = VERIFIED_ORT.get() {
        return check_existing_state(state, &abs_path, expected_sha256);
    }

    let _guard = INIT_LOCK
        .lock()
        .map_err(|_| MedInferError::Ort("failed to acquire ONNX Runtime initialization lock".to_string()))?;

    // Re-check after acquiring the mutex in case another thread finished initializing.
    if let Some(state) = VERIFIED_ORT.get() {
        return check_existing_state(state, &abs_path, expected_sha256);
    }

    let sha256 = verify_dll_sha256(&abs_path, expected_sha256)?;

    let api_minor = ort::util::probe(&abs_path).ok_or_else(|| {
        MedInferError::Ort(format!(
            "failed to probe ONNX Runtime minor API version from '{}'",
            abs_path.display()
        ))
    })?;

    if api_minor < MIN_ORT_API_MINOR {
        return Err(MedInferError::Ort(format!(
            "ONNX Runtime DLL '{}' reports API minor version {api_minor}, which is older than required minimum {MIN_ORT_API_MINOR}",
            abs_path.display()
        )));
    }

    let env = ort::init_from(&abs_path)
        .map_err(|err| {
            MedInferError::Ort(format!(
                "ort::init_from('{}') failed: {err}",
                abs_path.display()
            ))
        })?
        .with_name("medinfer-rs")
        .with_telemetry(false)
        .build()
        .map_err(|err| MedInferError::Ort(format!("failed to build ONNX Runtime environment: {err}")))?;

    tracing::info!(
        ort_dll_path = %abs_path.display(),
        ort_dll_sha256 = %sha256,
        ort_api_minor = api_minor,
        "initialized verified ONNX Runtime dynamic library"
    );

    let state = VerifiedOrtState {
        dll_path: abs_path.clone(),
        dll_sha256: sha256.clone(),
        api_minor,
        env,
    };

    let _ = VERIFIED_ORT.set(state);
    Ok((abs_path, sha256, api_minor))
}

fn check_existing_state(
    state: &VerifiedOrtState,
    requested_path: &Path,
    expected_sha256: Option<&str>,
) -> Result<(PathBuf, String, u32), MedInferError> {
    if normalize_path_key(&state.dll_path) != normalize_path_key(requested_path) {
        return Err(MedInferError::InvalidConfig(format!(
            "ONNX Runtime is already initialized in this process with '{}', cannot switch to '{}'",
            state.dll_path.display(),
            requested_path.display()
        )));
    }
    if let Some(expected_raw) = expected_sha256 {
        let expected_lower = expected_raw.trim().to_ascii_lowercase();
        if state.dll_sha256 != expected_lower {
            return Err(MedInferError::DllHashMismatch {
                path: state.dll_path.display().to_string(),
                expected: expected_lower,
                actual: state.dll_sha256.clone(),
            });
        }
    }
    Ok((state.dll_path.clone(), state.dll_sha256.clone(), state.api_minor))
}

fn map_opt_level(level: GraphOptLevel) -> GraphOptimizationLevel {
    match level {
        GraphOptLevel::Disable => GraphOptimizationLevel::Disable,
        GraphOptLevel::Basic => GraphOptimizationLevel::Level1,
        GraphOptLevel::Extended => GraphOptimizationLevel::Level2,
        GraphOptLevel::All => GraphOptimizationLevel::All,
    }
}

/// Verified CPU ONNX Runtime inference session with immutable provenance metadata.
pub struct OrtSession {
    session: Session,
    arm: String,
    model_path: PathBuf,
    model_sha256: String,
    ort_dll_path: PathBuf,
    ort_dll_sha256: String,
    ort_api_minor: u32,
    execution_provider: String,
    knobs: OrtKnobs,
    input_name: String,
    output_name: String,
}

impl OrtSession {
    /// Load an ONNX model onto a verified CPU-only ONNX Runtime session.
    ///
    /// Every knob in `knobs` is validated and applied explicitly to the session builder.
    /// The execution provider is explicitly constrained to CPU (`CPUExecutionProvider`).
    pub fn load(
        model_path: &Path,
        dll_path: Option<&Path>,
        expected_dll_sha256: Option<&str>,
        knobs: &OrtKnobs,
        arm: &str,
    ) -> Result<Self, MedInferError> {
        knobs.validate()?;

        let resolved_dll = resolve_dll_path(dll_path)?;
        let (ort_dll_path, ort_dll_sha256, ort_api_minor) =
            init_ort_verified(&resolved_dll, expected_dll_sha256)?;

        let model_sha256 = sha256_file(model_path)?;

        let env = VERIFIED_ORT
            .get()
            .ok_or_else(|| {
                MedInferError::Ort("ONNX Runtime environment missing after initialization".to_string())
            })?
            .env
            .clone();

        let parallel_execution = matches!(knobs.execution_mode, OrtExecutionMode::Parallel);
        let cpu_ep = ep::CPU::default()
            .with_arena_allocator(knobs.enable_cpu_mem_arena)
            .build()
            .error_on_failure();

        let mut builder = Session::builder(&env)
            .map_err(|err| MedInferError::Ort(format!("Session::builder failed: {err}")))?
            .with_intra_threads(knobs.intra_op_num_threads)
            .map_err(|err| MedInferError::Ort(format!("with_intra_threads failed: {err}")))?
            .with_inter_threads(knobs.inter_op_num_threads)
            .map_err(|err| MedInferError::Ort(format!("with_inter_threads failed: {err}")))?
            .with_parallel_execution(parallel_execution)
            .map_err(|err| MedInferError::Ort(format!("with_parallel_execution failed: {err}")))?
            .with_optimization_level(map_opt_level(knobs.graph_optimization_level))
            .map_err(|err| MedInferError::Ort(format!("with_optimization_level failed: {err}")))?
            .with_memory_pattern(knobs.enable_mem_pattern)
            .map_err(|err| MedInferError::Ort(format!("with_memory_pattern failed: {err}")))?
            .with_intra_op_spinning(knobs.intra_op_allow_spinning)
            .map_err(|err| MedInferError::Ort(format!("with_intra_op_spinning failed: {err}")))?
            .with_inter_op_spinning(knobs.inter_op_allow_spinning)
            .map_err(|err| MedInferError::Ort(format!("with_inter_op_spinning failed: {err}")))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|err| MedInferError::Ort(format!("with_auto_device(PreferCPU) failed: {err}")))?
            .with_execution_providers([cpu_ep])
            .map_err(|err| MedInferError::Ort(format!("with_execution_providers([CPU]) failed: {err}")))?;

        let session = builder
            .commit_from_file(model_path)
            .map_err(|err| {
                MedInferError::Ort(format!(
                    "failed to commit ONNX session from '{}': {err}",
                    model_path.display()
                ))
            })?;

        let input_name = session
            .inputs()
            .first()
            .map(|outlet| outlet.name().to_string())
            .ok_or_else(|| {
                MedInferError::Ort(format!(
                    "model '{}' declares zero inputs",
                    model_path.display()
                ))
            })?;

        let output_name = session
            .outputs()
            .iter()
            .find(|outlet| outlet.name() == "logits")
            .or_else(|| session.outputs().first())
            .map(|outlet| outlet.name().to_string())
            .ok_or_else(|| {
                MedInferError::Ort(format!(
                    "model '{}' declares zero outputs",
                    model_path.display()
                ))
            })?;

        let execution_provider = CPU_EXECUTION_PROVIDER.to_string();

        tracing::info!(
            arm = %arm,
            model_path = %model_path.display(),
            model_sha256 = %model_sha256,
            ort_dll_path = %ort_dll_path.display(),
            ort_dll_sha256 = %ort_dll_sha256,
            ort_api_minor = ort_api_minor,
            execution_provider = %execution_provider,
            input_name = %input_name,
            output_name = %output_name,
            intra_op_num_threads = knobs.intra_op_num_threads,
            inter_op_num_threads = knobs.inter_op_num_threads,
            execution_mode = ?knobs.execution_mode,
            graph_optimization_level = ?knobs.graph_optimization_level,
            enable_cpu_mem_arena = knobs.enable_cpu_mem_arena,
            enable_mem_pattern = knobs.enable_mem_pattern,
            intra_op_allow_spinning = knobs.intra_op_allow_spinning,
            inter_op_allow_spinning = knobs.inter_op_allow_spinning,
            "loaded verified ONNX Runtime session"
        );

        Ok(Self {
            session,
            arm: arm.to_string(),
            model_path: model_path.to_path_buf(),
            model_sha256,
            ort_dll_path,
            ort_dll_sha256,
            ort_api_minor,
            execution_provider,
            knobs: knobs.clone(),
            input_name,
            output_name,
        })
    }

    /// Execute one forward pass on a rank-4 `float32` tensor and return logits as `Array4<f32>`.
    ///
    /// Non-contiguous inputs are copied into standard layout before creating the ORT tensor view.
    /// Extracts the `"logits"` output if present, or the first output otherwise, verifying rank 4.
    pub fn run_f32(&mut self, input: &Array4<f32>) -> Result<Array4<f32>, MedInferError> {
        let standard;
        let view = if input.is_standard_layout() {
            input.view()
        } else {
            standard = input.as_standard_layout().into_owned();
            standard.view()
        };

        let tensor = TensorRef::from_array_view(view)
            .map_err(|err| MedInferError::Ort(format!("failed to create input tensor view: {err}")))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|err| MedInferError::Ort(format!("ONNX Runtime inference failed: {err}")))?;

        let output_value = outputs.get(&self.output_name).ok_or_else(|| {
            MedInferError::Ort(format!(
                "expected output '{}' missing from session outputs",
                self.output_name
            ))
        })?;

        let extracted = output_value
            .try_extract_array::<f32>()
            .map_err(|err| {
                MedInferError::Ort(format!(
                    "failed to extract float32 tensor for output '{}': {err}",
                    self.output_name
                ))
            })?;

        if extracted.ndim() != 4 {
            return Err(MedInferError::ShapeMismatch {
                expected: "rank 4 [N, C, H, W]".to_string(),
                actual: format!("rank {} {:?}", extracted.ndim(), extracted.shape()),
            });
        }

        let array4 = extracted.into_dimensionality::<Ix4>().map_err(|err| {
            MedInferError::ShapeMismatch {
                expected: "rank 4 [N, C, H, W]".to_string(),
                actual: err.to_string(),
            }
        })?;

        Ok(array4.to_owned())
    }

    /// Benchmark/runtime arm label.
    pub fn arm(&self) -> &str {
        &self.arm
    }

    /// Path to the loaded ONNX model.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Lowercase SHA-256 hex digest of the loaded ONNX model.
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// Canonical absolute path of the loaded ONNX Runtime DLL.
    pub fn ort_dll_path(&self) -> &Path {
        &self.ort_dll_path
    }

    /// Lowercase SHA-256 hex digest of the loaded ONNX Runtime DLL.
    pub fn ort_dll_sha256(&self) -> &str {
        &self.ort_dll_sha256
    }

    /// ONNX Runtime minor API version reported by `ort::util::probe`.
    pub fn ort_api_minor(&self) -> u32 {
        self.ort_api_minor
    }

    /// Active execution provider name (always `CPUExecutionProvider`).
    pub fn execution_provider(&self) -> &str {
        &self.execution_provider
    }

    /// Explicit ORT session knobs used to configure this session.
    pub fn knobs(&self) -> &OrtKnobs {
        &self.knobs
    }

    /// Selected model input tensor name.
    pub fn input_name(&self) -> &str {
        &self.input_name
    }

    /// Selected model output tensor name (`"logits"` when present, otherwise first output).
    pub fn output_name(&self) -> &str {
        &self.output_name
    }

    /// Build a contract-compliant [`ProvenanceRecord`] for this session.
    pub fn provenance_record(&self, input_sha256: &str, git_commit: &str) -> ProvenanceRecord {
        ProvenanceRecord {
            schema_version: PROVENANCE_SCHEMA_VERSION.to_string(),
            arm: self.arm.clone(),
            git_commit: git_commit.to_string(),
            model_path: self.model_path.display().to_string(),
            model_sha256: self.model_sha256.clone(),
            ort_dll_path: self.ort_dll_path.display().to_string(),
            ort_dll_sha256: self.ort_dll_sha256.clone(),
            ort_api_minor: self.ort_api_minor,
            execution_provider: self.execution_provider.clone(),
            ort_knobs: self.knobs.clone(),
            input_sha256: input_sha256.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_dll_path_missing_or_empty_returns_dll_not_specified() {
        assert!(matches!(
            resolve_dll_path_with_env(None, None),
            Err(MedInferError::DllNotSpecified)
        ));
        assert!(matches!(
            resolve_dll_path_with_env(None, Some(OsString::new())),
            Err(MedInferError::DllNotSpecified)
        ));
        assert!(matches!(
            resolve_dll_path_with_env(Some(Path::new("")), Some(OsString::from("ignored.dll"))),
            Err(MedInferError::DllNotSpecified)
        ));
    }

    #[test]
    fn reject_system32_and_syswow64_case_insensitive() {
        for bad in [
            r"C:\WINDOWS\system32\onnxruntime.dll",
            r"C:\Windows\System32\onnxruntime.dll",
            r"c:/windows/syswow64/onnxruntime.dll",
            r"\\?\C:\WINDOWS\SYSTEM32\onnxruntime.dll",
        ] {
            assert!(
                matches!(
                    resolve_dll_path_with_env(Some(Path::new(bad)), None),
                    Err(MedInferError::InvalidPath { .. })
                ),
                "expected rejection for {bad}"
            );
        }
    }

    #[test]
    fn graph_opt_level_maps_cleanly() {
        let _ = map_opt_level(GraphOptLevel::Disable);
        let _ = map_opt_level(GraphOptLevel::Basic);
        let _ = map_opt_level(GraphOptLevel::Extended);
        let _ = map_opt_level(GraphOptLevel::All);
    }
}
