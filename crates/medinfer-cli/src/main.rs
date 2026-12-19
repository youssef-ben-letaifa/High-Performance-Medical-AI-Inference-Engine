#![forbid(unsafe_code)]
//! MedInfer-RS command-line interface: info, inspect-image, infer, validate-parity, benchmark-tiny.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use medinfer_benchmark::{BenchmarkSample, StageTimer, write_json_pretty};
use medinfer_core::{
    GraphOptLevel, ModelSpec, NormalizationMode, OrtExecutionMode, OrtKnobs, PipelineConfig,
    ToleranceTable, sha256_file,
};
use medinfer_io::{
    NiftiVolume, inspect_nifti_header, read_nifti, read_nifti_frame_3d, read_nifti_frame_count,
    write_mask_nifti_3d_atomic, write_mask_nifti_4d_atomic, write_mask_nifti_4d_streaming_atomic,
};
use medinfer_postprocessing::logits_to_mask_2d;
use medinfer_preprocessing::{extract_slice_2d, normalize_3d};
use medinfer_runtime::OrtSession;
use medinfer_tiling::run_sliding_window_2d;
use ndarray::{Array3, Array4};
use serde::Serialize;

const NON_DIAGNOSTIC_NOTICE: &str =
    "Research use only. Not intended for clinical diagnosis or treatment.";

#[derive(Parser)]
#[command(name = "medinfer", about = "MedInfer-RS medical segmentation inference runtime")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum OptLevelArg {
    Disable,
    Basic,
    Extended,
    All,
}

impl From<OptLevelArg> for GraphOptLevel {
    fn from(value: OptLevelArg) -> Self {
        match value {
            OptLevelArg::Disable => Self::Disable,
            OptLevelArg::Basic => Self::Basic,
            OptLevelArg::Extended => Self::Extended,
            OptLevelArg::All => Self::All,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Print runtime info, tolerances, and non-diagnostic notice.
    Info {
        /// Optional explicit ONNX Runtime DLL path to probe.
        #[arg(long)]
        ort_dll: Option<PathBuf>,
        /// Optional expected SHA-256 hex digest of the DLL.
        #[arg(long)]
        expected_dll_sha256: Option<String>,
    },
    /// Inspect a NIfTI-1.1 image header and active affine.
    InspectImage {
        /// Input NIfTI path (.nii or .nii.gz).
        #[arg(long)]
        input: PathBuf,
        /// Print JSON instead of plain text.
        #[arg(long)]
        json: bool,
    },
    /// Run 10-stage CPU inference on a 3D or 4D NIfTI volume.
    Infer {
        /// Path to exported ONNX model.
        #[arg(long)]
        model: PathBuf,
        /// Input NIfTI-1.1 volume (.nii or .nii.gz).
        #[arg(long)]
        input: PathBuf,
        /// Output segmentation mask NIfTI-1.1 path (.nii or .nii.gz).
        #[arg(long)]
        output: Option<PathBuf>,
        /// Explicit ONNX Runtime DLL path (overrides ORT_DYLIB_PATH; PATH fallback forbidden).
        #[arg(long)]
        ort_dll: Option<PathBuf>,
        /// Optional expected lowercase SHA-256 digest of the ONNX Runtime DLL.
        #[arg(long)]
        expected_dll_sha256: Option<String>,
        /// Optional declarative ModelSpec JSON overriding ROI/overlap/normalization/channels.
        #[arg(long)]
        model_spec: Option<PathBuf>,
        /// Controlled arm label recorded in provenance.
        #[arg(long, default_value = "RS-ORT-B")]
        arm: String,
        /// Intra-op thread count (>= 1).
        #[arg(long, default_value_t = 4)]
        intra_threads: usize,
        /// Inter-op thread count (>= 1).
        #[arg(long, default_value_t = 1)]
        inter_threads: usize,
        /// Intra-op spinning flag (0 or 1).
        #[arg(long, default_value_t = 0)]
        spinning: u8,
        /// Graph optimization level.
        #[arg(long, value_enum, default_value_t = OptLevelArg::All)]
        graph_opt: OptLevelArg,
        /// Enable CPU memory arena.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        arena: bool,
        /// Enable memory pattern planning.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        mem_pattern: bool,
        /// Sliding-window ROI size (square).
        #[arg(long, default_value_t = 256)]
        roi_size: usize,
        /// Sliding-window overlap in [0.0, 1.0).
        #[arg(long, default_value_t = 0.25)]
        overlap: f64,
        /// Stream 4D cine frames one at a time (bounded memory).
        #[arg(long)]
        streaming: bool,
        /// Optional directory to dump stage binary arrays for parity comparison.
        #[arg(long)]
        save_stages_dir: Option<PathBuf>,
        /// Optional path to write StageTimings JSON.
        #[arg(long)]
        timing_json: Option<PathBuf>,
        /// Optional path to write ProvenanceRecord JSON.
        #[arg(long)]
        provenance_json: Option<PathBuf>,
        /// Optional git commit recorded in provenance.
        #[arg(long, default_value = "unknown")]
        git_commit: String,
    },
    /// Compare two segmentation mask NIfTI files for voxel and geometry parity.
    ValidateParity {
        /// Reference NIfTI mask path.
        #[arg(long)]
        reference: PathBuf,
        /// Candidate NIfTI mask path.
        #[arg(long)]
        candidate: PathBuf,
        /// Optional JSON report output path.
        #[arg(long)]
        report_json: Option<PathBuf>,
    },
    /// Micro-benchmark ONNX Runtime call binding overhead on the tiny graph (E3).
    BenchmarkTiny {
        /// Path to tiny ONNX model.
        #[arg(long, default_value = "tests/tiny_model/tiny_conv.onnx")]
        model: PathBuf,
        /// Explicit ONNX Runtime DLL path.
        #[arg(long)]
        ort_dll: Option<PathBuf>,
        /// Optional expected lowercase SHA-256 digest of the DLL.
        #[arg(long)]
        expected_dll_sha256: Option<String>,
        /// Number of warm-up calls.
        #[arg(long, default_value_t = 100)]
        warmup: usize,
        /// Number of measured calls.
        #[arg(long, default_value_t = 100_000)]
        iters: usize,
        /// Intra-op thread count.
        #[arg(long, default_value_t = 1)]
        intra_threads: usize,
        /// Intra-op spinning flag (0 or 1).
        #[arg(long, default_value_t = 0)]
        spinning: u8,
        /// Optional JSON output path.
        #[arg(long)]
        output_json: Option<PathBuf>,
        /// Arm label recorded in JSON.
        #[arg(long, default_value = "RS-ORT-B")]
        arm: String,
    },
}

#[derive(Serialize)]
struct InfoReport {
    name: &'static str,
    version: &'static str,
    os: &'static str,
    arch: &'static str,
    disclaimer: &'static str,
    tolerances: ToleranceTable,
    ort_dll_path: Option<String>,
    ort_dll_sha256: Option<String>,
    ort_api_minor: Option<u32>,
}

#[derive(Serialize)]
struct ParityMaskReport {
    reference: String,
    candidate: String,
    shape_match: bool,
    affine_max_abs_diff: f64,
    total_voxels: usize,
    mismatched_voxels: usize,
    agreement_fraction: f64,
    per_class_dice: Vec<Option<f64>>,
    pass: bool,
}

#[derive(Serialize)]
struct TinyBenchReport {
    arm: String,
    model_path: String,
    model_sha256: String,
    ort_dll_path: String,
    ort_dll_sha256: String,
    ort_api_minor: u32,
    intra_threads: usize,
    spinning: u8,
    warmup: usize,
    iters: usize,
    total_elapsed_us: u64,
    mean_us_per_call: f64,
}

fn build_knobs(
    intra_threads: usize,
    inter_threads: usize,
    spinning: u8,
    graph_opt: OptLevelArg,
    arena: bool,
    mem_pattern: bool,
) -> Result<OrtKnobs> {
    if spinning > 1 {
        bail!("--spinning must be 0 or 1, got {spinning}");
    }
    let knobs = OrtKnobs {
        intra_op_num_threads: intra_threads,
        inter_op_num_threads: inter_threads,
        execution_mode: OrtExecutionMode::Sequential,
        graph_optimization_level: graph_opt.into(),
        enable_cpu_mem_arena: arena,
        enable_mem_pattern: mem_pattern,
        intra_op_allow_spinning: spinning == 1,
        inter_op_allow_spinning: false,
    };
    knobs.validate()?;
    Ok(knobs)
}

fn write_f32_c_order(path: &Path, slice: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = File::create(path)?;
    for &v in slice {
        file.write_all(&v.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn write_u8_bytes(path: &Path, slice: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, slice)?;
    Ok(())
}

fn save_array3_f32(dir: &Path, name: &str, arr: &Array3<f32>) -> Result<()> {
    let std_arr = arr.as_standard_layout();
    let mut buf = Vec::with_capacity(std_arr.len());
    for &v in std_arr.iter() {
        buf.push(v);
    }
    write_f32_c_order(&dir.join(format!("{name}.f32")), &buf)
}

fn save_array4_f32(dir: &Path, name: &str, arr: &Array4<f32>) -> Result<()> {
    let std_arr = arr.as_standard_layout();
    let mut buf = Vec::with_capacity(std_arr.len());
    for &v in std_arr.iter() {
        buf.push(v);
    }
    write_f32_c_order(&dir.join(format!("{name}.f32")), &buf)
}

fn save_array2_f32(dir: &Path, name: &str, arr: &ndarray::Array2<f32>) -> Result<()> {
    let std_arr = arr.as_standard_layout();
    let mut buf = Vec::with_capacity(std_arr.len());
    for &v in std_arr.iter() {
        buf.push(v);
    }
    write_f32_c_order(&dir.join(format!("{name}.f32")), &buf)
}

fn infer_single_frame_3d(
    vol_ijk: &Array3<f32>,
    session: &mut OrtSession,
    cfg: &PipelineConfig,
    norm_mode: NormalizationMode,
    timer: &mut StageTimer,
    save_stages_dir: Option<&Path>,
    frame_index: usize,
) -> Result<Array3<u8>> {
    let shape = vol_ijk.shape();
    let (ni, nj, nk) = (shape[0], shape[1], shape[2]);

    // S03/S04: global intensity normalization for this 3D frame
    let scaled_ijk = timer.time_pre(|| normalize_3d(vol_ijk, norm_mode));
    if let Some(dir) = save_stages_dir
        && frame_index == 0
    {
        save_array3_f32(dir, "S04_scale_intensity", &scaled_ijk)?;
    }

    let mut labels = Array3::<u8>::zeros((ni, nj, nk));
    let mut total_windows: u64 = 0;

    for k in 0..nk {
        let t_slice0 = Instant::now();
        let slice_2d = extract_slice_2d(&scaled_ijk, cfg.slice_dim, k)
            .with_context(|| format!("extracting slice {k}"))?;
        let slice_extract_us = t_slice0.elapsed().as_micros() as u64;
        timer.add_tile_us(slice_extract_us);

        if let Some(dir) = save_stages_dir
            && frame_index == 0
            && k == 0
        {
            save_array2_f32(dir, "S05_slice_0", &slice_2d)?;
        }

        let t_sw0 = Instant::now();
        let mut ort_us_this_slice: u64 = 0;
        let mut win_idx: usize = 0;
        let mut dump_err: Option<anyhow::Error> = None;

        let (stitched, win_count) = run_sliding_window_2d(
            &slice_2d,
            cfg.roi_size,
            cfg.overlap,
            cfg.cval,
            cfg.out_channels,
            |tile| {
                if let Some(dir) = save_stages_dir
                    && frame_index == 0
                    && k == 0
                    && win_idx == 0
                    && let Err(e) = save_array4_f32(dir, "S06_tile_0", tile)
                {
                    dump_err = Some(e);
                }
                let t_ort0 = Instant::now();
                let logits = session.run_f32(tile)?;
                ort_us_this_slice += t_ort0.elapsed().as_micros() as u64;
                if let Some(dir) = save_stages_dir
                    && frame_index == 0
                    && k == 0
                    && win_idx == 0
                    && let Err(e) = save_array4_f32(dir, "S07_logits_0", &logits)
                {
                    dump_err = Some(e);
                }
                win_idx += 1;
                Ok(logits)
            },
        )?;
        if let Some(e) = dump_err {
            return Err(e);
        }

        let sw_total_us = t_sw0.elapsed().as_micros() as u64;
        timer.add_ort_us(ort_us_this_slice);
        timer.add_tile_us(sw_total_us.saturating_sub(ort_us_this_slice));
        total_windows += win_count as u64;

        if let Some(dir) = save_stages_dir
            && frame_index == 0
            && k == 0
        {
            save_array3_f32(dir, "S08_stitched_logits_0", &stitched)?;
        }

        // S09: softmax + argmax
        let mask_2d = timer.time_post(|| logits_to_mask_2d(&stitched))?;
        for i in 0..ni {
            for j in 0..nj {
                labels[[i, j, k]] = mask_2d[[i, j]];
            }
        }
    }

    timer.add_counts(nk as u64, total_windows, 1);
    Ok(labels)
}

fn run_info(ort_dll: Option<PathBuf>, expected_sha: Option<String>) -> Result<()> {
    let (dll_path, dll_sha, api_minor) = if let Some(ref p) = ort_dll {
        let (abs, sha, minor) =
            medinfer_runtime::init_ort_verified(p, expected_sha.as_deref())?;
        (Some(abs.display().to_string()), Some(sha), Some(minor))
    } else {
        (None, None, None)
    };
    let report = InfoReport {
        name: "medinfer-rs",
        version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        disclaimer: NON_DIAGNOSTIC_NOTICE,
        tolerances: ToleranceTable::default(),
        ort_dll_path: dll_path,
        ort_dll_sha256: dll_sha,
        ort_api_minor: api_minor,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn run_inspect(input: &Path, as_json: bool) -> Result<()> {
    let hdr = inspect_nifti_header(input)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&hdr)?);
    } else {
        println!("file: {}", input.display());
        println!("ndim: {} dim: {:?}", hdr.ndim(), &hdr.dim[1..=hdr.ndim()]);
        println!("pixdim[1..4]: {:?}", &hdr.pixdim[1..=3]);
        println!("datatype: {} ({} bits)", hdr.datatype, hdr.bitpix);
        println!("scl_slope: {} scl_inter: {}", hdr.scl_slope, hdr.scl_inter);
        println!("qform_code: {} sform_code: {}", hdr.qform_code, hdr.sform_code);
        println!("xyzt_units: {}", hdr.xyzt_units);
        println!("affine: {:?}", hdr.affine);
        println!("{NON_DIAGNOSTIC_NOTICE}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_infer(
    model: PathBuf,
    input: PathBuf,
    output: Option<PathBuf>,
    ort_dll: Option<PathBuf>,
    expected_dll_sha256: Option<String>,
    model_spec: Option<PathBuf>,
    arm: String,
    intra_threads: usize,
    inter_threads: usize,
    spinning: u8,
    graph_opt: OptLevelArg,
    arena: bool,
    mem_pattern: bool,
    roi_size: usize,
    overlap: f64,
    streaming: bool,
    save_stages_dir: Option<PathBuf>,
    timing_json: Option<PathBuf>,
    provenance_json: Option<PathBuf>,
    git_commit: String,
) -> Result<()> {
    let knobs = build_knobs(
        intra_threads,
        inter_threads,
        spinning,
        graph_opt,
        arena,
        mem_pattern,
    )?;
    let (cfg, norm_mode) = if let Some(spec_path) = &model_spec {
        let spec = ModelSpec::from_json_file(spec_path)?;
        (spec.pipeline, spec.normalization)
    } else {
        let cfg = PipelineConfig {
            roi_size: [roi_size, roi_size],
            overlap,
            ..PipelineConfig::default()
        };
        cfg.validate()?;
        (cfg, NormalizationMode::MinMax01)
    };

    let mut session = OrtSession::load(
        &model,
        ort_dll.as_deref(),
        expected_dll_sha256.as_deref(),
        &knobs,
        &arm,
    )?;

    let input_sha256 = sha256_file(&input)?;
    let mut timer = StageTimer::new();

    if streaming {
        let (hdr, num_frames) = timer.time_read(|| read_nifti_frame_count(&input))?;
        if let Some(out_path) = &output {
            let mut infer_err: Option<anyhow::Error> = None;
            let mut first_labels_dump: Option<Vec<u8>> = None;
            write_mask_nifti_4d_streaming_atomic(out_path, &hdr, num_frames, |t| {
                let frame = match timer.time_decode(|| read_nifti_frame_3d(&input, t)) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                match infer_single_frame_3d(
                    &frame.data,
                    &mut session,
                    &cfg,
                    norm_mode,
                    &mut timer,
                    save_stages_dir.as_deref(),
                    t,
                ) {
                    Ok(lbl) => {
                        if t == 0 && save_stages_dir.is_some() {
                            first_labels_dump = Some(lbl.iter().copied().collect());
                        }
                        Ok(lbl)
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        infer_err = Some(e);
                        Err(medinfer_core::MedInferError::InvalidConfig(msg))
                    }
                }
            })?;
            if let Some(e) = infer_err {
                return Err(e);
            }
            if let (Some(dir), Some(bytes)) = (&save_stages_dir, first_labels_dump) {
                write_u8_bytes(&dir.join("S09_labels_frame0.u8"), &bytes)?;
            }
        } else {
            for t in 0..num_frames {
                let frame = timer.time_decode(|| read_nifti_frame_3d(&input, t))?;
                let _ = infer_single_frame_3d(
                    &frame.data,
                    &mut session,
                    &cfg,
                    norm_mode,
                    &mut timer,
                    save_stages_dir.as_deref(),
                    t,
                )?;
            }
        }
    } else {
        let vol = timer.time_decode(|| read_nifti(&input))?;
        match vol {
            NiftiVolume::D3(v3) => {
                let labels = infer_single_frame_3d(
                    &v3.data,
                    &mut session,
                    &cfg,
                    norm_mode,
                    &mut timer,
                    save_stages_dir.as_deref(),
                    0,
                )?;
                if let Some(dir) = &save_stages_dir {
                    let bytes: Vec<u8> = labels.iter().copied().collect();
                    write_u8_bytes(&dir.join("S09_labels.u8"), &bytes)?;
                }
                if let Some(out_path) = &output {
                    timer.time_write(|| write_mask_nifti_3d_atomic(out_path, &v3.header, &labels))?;
                }
            }
            NiftiVolume::D4(v4) => {
                let s = v4.data.shape();
                let (ni, nj, nk, nt) = (s[0], s[1], s[2], s[3]);
                let mut labels_4d = Array4::<u8>::zeros((ni, nj, nk, nt));
                for t in 0..nt {
                    let mut frame_3d = Array3::<f32>::zeros((ni, nj, nk));
                    for i in 0..ni {
                        for j in 0..nj {
                            for k in 0..nk {
                                frame_3d[[i, j, k]] = v4.data[[i, j, k, t]];
                            }
                        }
                    }
                    let frame_lbl = infer_single_frame_3d(
                        &frame_3d,
                        &mut session,
                        &cfg,
                        norm_mode,
                        &mut timer,
                        save_stages_dir.as_deref(),
                        t,
                    )?;
                    for i in 0..ni {
                        for j in 0..nj {
                            for k in 0..nk {
                                labels_4d[[i, j, k, t]] = frame_lbl[[i, j, k]];
                            }
                        }
                    }
                }
                if let Some(dir) = &save_stages_dir {
                    let bytes: Vec<u8> = labels_4d.iter().copied().collect();
                    write_u8_bytes(&dir.join("S09_labels.u8"), &bytes)?;
                }
                if let Some(out_path) = &output {
                    timer.time_write(|| {
                        write_mask_nifti_4d_atomic(out_path, &v4.header, &labels_4d)
                    })?;
                }
            }
        }
    }

    let timings = timer.finish();
    let provenance = session.provenance_record(&input_sha256, &git_commit);

    if let Some(path) = &timing_json {
        write_json_pretty(path, &timings)?;
    }
    if let Some(path) = &provenance_json {
        write_json_pretty(path, &provenance)?;
    }

    let summary = BenchmarkSample {
        experiment: "infer".to_string(),
        arm,
        iter: 0,
        input_path: input.display().to_string(),
        timings,
        provenance,
    };
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}

fn run_validate_parity(
    reference: PathBuf,
    candidate: PathBuf,
    report_json: Option<PathBuf>,
) -> Result<()> {
    let ref_vol = read_nifti(&reference)?;
    let cand_vol = read_nifti(&candidate)?;

    let (ref_hdr, ref_data): (_, Vec<u8>) = match ref_vol {
        NiftiVolume::D3(v) => (v.header, v.data.iter().map(|&x| x.round() as u8).collect()),
        NiftiVolume::D4(v) => (v.header, v.data.iter().map(|&x| x.round() as u8).collect()),
    };
    let (cand_hdr, cand_data): (_, Vec<u8>) = match cand_vol {
        NiftiVolume::D3(v) => (v.header, v.data.iter().map(|&x| x.round() as u8).collect()),
        NiftiVolume::D4(v) => (v.header, v.data.iter().map(|&x| x.round() as u8).collect()),
    };

    let shape_match = ref_hdr.dim[..=ref_hdr.ndim()] == cand_hdr.dim[..=cand_hdr.ndim()];
    let mut affine_max_abs_diff = 0.0_f64;
    for r in 0..4 {
        for c in 0..4 {
            let d = (ref_hdr.affine[r][c] - cand_hdr.affine[r][c]).abs();
            if d > affine_max_abs_diff {
                affine_max_abs_diff = d;
            }
        }
    }

    let total_voxels = ref_data.len();
    let mut mismatched = 0usize;
    let mut ref_count = [0usize; 4];
    let mut cand_count = [0usize; 4];
    let mut inter_count = [0usize; 4];
    if shape_match && ref_data.len() == cand_data.len() {
        for (&r, &c) in ref_data.iter().zip(cand_data.iter()) {
            if r != c {
                mismatched += 1;
            }
            if (r as usize) < 4 {
                ref_count[r as usize] += 1;
            }
            if (c as usize) < 4 {
                cand_count[c as usize] += 1;
            }
            if r == c && (r as usize) < 4 {
                inter_count[r as usize] += 1;
            }
        }
    } else {
        mismatched = total_voxels;
    }

    let per_class_dice: Vec<Option<f64>> = (0..4)
        .map(|cls| {
            let denom = ref_count[cls] + cand_count[cls];
            if denom == 0 {
                None
            } else {
                Some(2.0 * inter_count[cls] as f64 / denom as f64)
            }
        })
        .collect();
    let agreement = if total_voxels == 0 {
        1.0
    } else {
        (total_voxels - mismatched) as f64 / total_voxels as f64
    };
    let tol = ToleranceTable::default().geometry_world_mm_tol;
    let pass = shape_match && affine_max_abs_diff <= tol && mismatched == 0;

    let report = ParityMaskReport {
        reference: reference.display().to_string(),
        candidate: candidate.display().to_string(),
        shape_match,
        affine_max_abs_diff,
        total_voxels,
        mismatched_voxels: mismatched,
        agreement_fraction: agreement,
        per_class_dice,
        pass,
    };

    if let Some(p) = &report_json {
        write_json_pretty(p, &report)?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !pass {
        bail!("parity check failed: shape_match={shape_match}, mismatched={mismatched}, affine_diff={affine_max_abs_diff}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_benchmark_tiny(
    model: PathBuf,
    ort_dll: Option<PathBuf>,
    expected_dll_sha256: Option<String>,
    warmup: usize,
    iters: usize,
    intra_threads: usize,
    spinning: u8,
    output_json: Option<PathBuf>,
    arm: String,
) -> Result<()> {
    let knobs = build_knobs(intra_threads, 1, spinning, OptLevelArg::All, true, true)?;
    let mut session = OrtSession::load(
        &model,
        ort_dll.as_deref(),
        expected_dll_sha256.as_deref(),
        &knobs,
        &arm,
    )?;
    let input = Array4::<f32>::from_shape_fn((1, 1, 8, 8), |(_, _, r, c)| {
        ((r * 8 + c) as f32) / 63.0
    });
    for _ in 0..warmup {
        let _ = session.run_f32(&input)?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = session.run_f32(&input)?;
    }
    let elapsed_us = t0.elapsed().as_micros() as u64;
    let mean_us = if iters == 0 {
        0.0
    } else {
        elapsed_us as f64 / iters as f64
    };
    let report = TinyBenchReport {
        arm,
        model_path: model.display().to_string(),
        model_sha256: session.model_sha256().to_string(),
        ort_dll_path: session.ort_dll_path().display().to_string(),
        ort_dll_sha256: session.ort_dll_sha256().to_string(),
        ort_api_minor: session.ort_api_minor(),
        intra_threads,
        spinning,
        warmup,
        iters,
        total_elapsed_us: elapsed_us,
        mean_us_per_call: mean_us,
    };
    if let Some(p) = &output_json {
        write_json_pretty(p, &report)?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info {
            ort_dll,
            expected_dll_sha256,
        } => run_info(ort_dll, expected_dll_sha256),
        Commands::InspectImage { input, json } => run_inspect(&input, json),
        Commands::Infer {
            model,
            input,
            output,
            ort_dll,
            expected_dll_sha256,
            model_spec,
            arm,
            intra_threads,
            inter_threads,
            spinning,
            graph_opt,
            arena,
            mem_pattern,
            roi_size,
            overlap,
            streaming,
            save_stages_dir,
            timing_json,
            provenance_json,
            git_commit,
        } => run_infer(
            model,
            input,
            output,
            ort_dll,
            expected_dll_sha256,
            model_spec,
            arm,
            intra_threads,
            inter_threads,
            spinning,
            graph_opt,
            arena,
            mem_pattern,
            roi_size,
            overlap,
            streaming,
            save_stages_dir,
            timing_json,
            provenance_json,
            git_commit,
        ),
        Commands::ValidateParity {
            reference,
            candidate,
            report_json,
        } => run_validate_parity(reference, candidate, report_json),
        Commands::BenchmarkTiny {
            model,
            ort_dll,
            expected_dll_sha256,
            warmup,
            iters,
            intra_threads,
            spinning,
            output_json,
            arm,
        } => run_benchmark_tiny(
            model,
            ort_dll,
            expected_dll_sha256,
            warmup,
            iters,
            intra_threads,
            spinning,
            output_json,
            arm,
        ),
    }
}
