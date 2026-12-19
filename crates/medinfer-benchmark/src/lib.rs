#![forbid(unsafe_code)]
//! In-process monotonic stage timers and benchmark metadata records.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use medinfer_core::{MedInferError, ProvenanceRecord, StageTimings};
use serde::{Deserialize, Serialize};

/// Monotonic accumulator for per-stage pipeline durations.
#[derive(Debug, Clone)]
pub struct StageTimer {
    total_start: Instant,
    timings: StageTimings,
}

impl Default for StageTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl StageTimer {
    /// Start a new stage timer at the current monotonic instant.
    pub fn new() -> Self {
        Self {
            total_start: Instant::now(),
            timings: StageTimings::default(),
        }
    }

    /// Time a closure and add its elapsed microseconds to `read_us`.
    pub fn time_read<T, F: FnOnce() -> T>(&mut self, f: F) -> T {
        let t0 = Instant::now();
        let out = f();
        self.timings.read_us += t0.elapsed().as_micros() as u64;
        out
    }

    /// Time a closure and add its elapsed microseconds to `decode_us`.
    pub fn time_decode<T, F: FnOnce() -> T>(&mut self, f: F) -> T {
        let t0 = Instant::now();
        let out = f();
        self.timings.decode_us += t0.elapsed().as_micros() as u64;
        out
    }

    /// Time a closure and add its elapsed microseconds to `pre_us`.
    pub fn time_pre<T, F: FnOnce() -> T>(&mut self, f: F) -> T {
        let t0 = Instant::now();
        let out = f();
        self.timings.pre_us += t0.elapsed().as_micros() as u64;
        out
    }

    /// Add externally measured tiling microseconds (excluding ORT call time).
    pub fn add_tile_us(&mut self, us: u64) {
        self.timings.tile_us += us;
    }

    /// Add externally measured ORT inference microseconds.
    pub fn add_ort_us(&mut self, us: u64) {
        self.timings.ort_us += us;
    }

    /// Time a closure and add its elapsed microseconds to `post_us`.
    pub fn time_post<T, F: FnOnce() -> T>(&mut self, f: F) -> T {
        let t0 = Instant::now();
        let out = f();
        self.timings.post_us += t0.elapsed().as_micros() as u64;
        out
    }

    /// Time a closure and add its elapsed microseconds to `write_us`.
    pub fn time_write<T, F: FnOnce() -> T>(&mut self, f: F) -> T {
        let t0 = Instant::now();
        let out = f();
        self.timings.write_us += t0.elapsed().as_micros() as u64;
        out
    }

    /// Increment processed counts.
    pub fn add_counts(&mut self, slices: u64, windows: u64, frames: u64) {
        self.timings.num_slices += slices;
        self.timings.num_windows += windows;
        self.timings.num_frames += frames;
    }

    /// Finalize total wall-clock elapsed microseconds and return `StageTimings`.
    pub fn finish(mut self) -> StageTimings {
        self.timings.total_us = self.total_start.elapsed().as_micros() as u64;
        self.timings
    }
}

/// One raw benchmark iteration record serialized to JSONL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSample {
    /// Experiment ID (for example `E3`, `E4`, `E7`).
    pub experiment: String,
    /// Controlled arm label.
    pub arm: String,
    /// Iteration index (0-based after warm-up).
    pub iter: usize,
    /// Input file path.
    pub input_path: String,
    /// Per-stage monotonic timings.
    pub timings: StageTimings,
    /// Provenance metadata for the run.
    pub provenance: ProvenanceRecord,
}

/// Write a serializable value as pretty JSON, creating parent directories if needed.
pub fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), MedInferError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(value)?;
    let mut file = File::create(path)?;
    file.write_all(json.as_bytes())?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}

/// Append one JSONL record to a file, creating parent directories if needed.
pub fn append_jsonl<T: Serialize>(path: &Path, value: &T) -> Result<(), MedInferError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let line = serde_json::to_string(value)?;
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(file, "{line}")?;
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_timer_accumulates_and_counts() {
        let mut timer = StageTimer::new();
        let v = timer.time_read(|| 1 + 2);
        assert_eq!(v, 3);
        timer.add_tile_us(120);
        timer.add_ort_us(500);
        timer.add_counts(4, 16, 1);
        let t = timer.finish();
        assert_eq!(t.tile_us, 120);
        assert_eq!(t.ort_us, 500);
        assert_eq!(t.num_slices, 4);
        assert_eq!(t.num_windows, 16);
        assert_eq!(t.num_frames, 1);
    }
}
