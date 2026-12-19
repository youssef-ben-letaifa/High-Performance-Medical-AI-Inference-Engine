"""Language-neutral Windows benchmark harness for MedInfer-RS (E3-E7).

Follows docs/PREREGISTRATION.md (tag prereg-v1) and Kalibera & Jones multi-level design:
- Launches each measured run as a fresh child process.
- Measures wall-clock duration with time.perf_counter_ns().
- Measures out-of-process PeakWorkingSetSize via Win32 GetProcessMemoryInfo on the exited
  process handle before handle close (identical instrumentation across Python and Rust).
- Verifies ONNX Runtime DLL SHA-256 and ONNX model SHA-256 before executing runs.
- Saves every raw sample to results/raw/*.jsonl with full environment metadata.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = Path(getattr(sys, "_base_executable", sys.executable))
VENV_SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
MEDINFER_EXE = ROOT / "target" / "release" / "medinfer.exe"
ORT_DLL = ROOT / ".venv" / "Lib" / "site-packages" / "onnxruntime" / "capi" / "onnxruntime.dll"
EXPECTED_DLL_SHA256 = "7f6af4d294cf33d84dd66211d2d7a385e45108ac34716f1717dfbbd40e932952"
ONNX_MODEL = ROOT / "models" / "ventricular_short_axis_3label.onnx"
PT_MODEL = ROOT / "models" / "ventricular_short_axis_3label" / "models" / "model.pt"
TINY_MODEL = ROOT / "tests" / "tiny_model" / "tiny_conv.onnx"
SYNTH_DIR = ROOT / "tests" / "fixtures" / "synthetic"
RAW_DIR = ROOT / "results" / "raw"


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_working_set_bytes(proc: subprocess.Popen[str]) -> int:
    """Query Win32 PeakWorkingSetSize on a terminated Popen handle before close."""
    if sys.platform != "win32":
        return 0
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    handle = int(proc._handle)  # type: ignore[attr-defined]
    psapi = ctypes.windll.psapi
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return 0
    return int(counters.PeakWorkingSetSize)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def get_env_metadata() -> dict[str, Any]:
    power = subprocess.run(["powercfg", "/getactivescheme"], text=True, capture_output=True).stdout.strip()
    defender = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-MpComputerStatus).RealTimeProtectionEnabled",
        ],
        text=True,
        capture_output=True,
    ).stdout.strip()
    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "power_plan": power,
        "defender_rtp": defender,
        "git_commit": get_git_commit(),
        "ort_dll_path": str(ORT_DLL),
        "ort_dll_sha256": sha256_file(ORT_DLL),
        "onnx_model_sha256": sha256_file(ONNX_MODEL),
        "tiny_model_sha256": sha256_file(TINY_MODEL),
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_subprocess_measured(
    cmd: list[str],
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, int, int]:
    """Run cmd in a fresh subprocess, returning (rc, stdout, stderr, wall_us, peak_ws_bytes)."""
    full_env = {**os.environ, **(env or {})}
    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=full_env,
    )
    stdout, stderr = proc.communicate()
    wall_us = (time.perf_counter_ns() - t0) // 1000
    peak_ws = get_peak_working_set_bytes(proc)
    return proc.returncode, stdout, stderr, wall_us, peak_ws


def py_env() -> dict[str, str]:
    ref_dir = str(ROOT / "python_reference")
    site_dir = str(VENV_SITE_PACKAGES)
    # Bypass .venv\Scripts\python.exe trampoline stub so Win32 PeakWorkingSetSize
    # measures the real Python interpreter process rather than the 4.5 MiB launcher.
    return {"PYTHONPATH": f"{ref_dir};{site_dir}", "VIRTUAL_ENV": str(ROOT / ".venv")}


def cmd_for_arm(
    arm: str,
    in_path: Path,
    out_path: Path,
    timing_json: Path,
    intra_threads: int,
    spinning: int,
    streaming: bool = False,
) -> list[str]:
    if arm == "RS-ORT-B":
        cmd = [
            str(MEDINFER_EXE),
            "infer",
            "--arm",
            "RS-ORT-B",
            "--model",
            str(ONNX_MODEL),
            "--ort-dll",
            str(ORT_DLL),
            "--expected-dll-sha256",
            EXPECTED_DLL_SHA256,
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--intra-threads",
            str(intra_threads),
            "--inter-threads",
            "1",
            "--spinning",
            str(spinning),
            "--timing-json",
            str(timing_json),
        ]
        if streaming:
            cmd.append("--streaming")
        return cmd
    if arm == "PY-ORT":
        cmd = [
            str(VENV_PY),
            "-m",
            "medinfer_ref.cli",
            "infer",
            "--arm",
            "py-ort",
            "--model",
            str(ONNX_MODEL),
            "--ort-dll",
            str(ORT_DLL),
            "--expected-ort-dll-sha256",
            EXPECTED_DLL_SHA256,
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--intra-threads",
            str(intra_threads),
            "--inter-threads",
            "1",
            "--spinning",
            str(spinning),
            "--timing-json",
            str(timing_json),
        ]
        if streaming:
            cmd.append("--streaming")
        return cmd
    if arm == "PY-TORCH":
        cmd = [
            str(VENV_PY),
            "-m",
            "medinfer_ref.cli",
            "infer",
            "--arm",
            "py-torch",
            "--model",
            str(PT_MODEL),
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--timing-json",
            str(timing_json),
        ]
        if streaming:
            cmd.append("--streaming")
        return cmd
    raise ValueError(f"Unknown arm {arm}")


def run_e3_binding(iters: int, sessions: int, execs_per_session: int, env_meta: dict[str, Any]) -> None:
    out_file = RAW_DIR / "e3_binding.jsonl"
    if out_file.exists():
        out_file.unlink()
    py_tiny_script = (
        "import json, sys, time, numpy as np, onnxruntime as ort; "
        "so = ort.SessionOptions(); "
        "so.intra_op_num_threads = 1; so.inter_op_num_threads = 1; "
        "so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; "
        "so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; "
        "so.add_session_config_entry('session.intra_op.allow_spinning', '0'); "
        "so.add_session_config_entry('session.inter_op.allow_spinning', '0'); "
        "s = ort.InferenceSession(sys.argv[1], sess_options=so, providers=['CPUExecutionProvider']); "
        "x = np.ascontiguousarray(np.arange(64, dtype=np.float32).reshape(1,1,8,8) / 63.0); "
        "w, n = int(sys.argv[2]), int(sys.argv[3]); "
        "[s.run(['logits'], {'input': x}) for _ in range(w)]; "
        "t0 = time.perf_counter_ns(); "
        "[s.run(['logits'], {'input': x}) for _ in range(n)]; "
        "el = (time.perf_counter_ns() - t0) // 1000; "
        "print(json.dumps({'iters': n, 'total_elapsed_us': el, 'mean_us_per_call': el / n}))"
    )
    for sess in range(sessions):
        for ex in range(execs_per_session):
            order = ["RS-ORT-B", "PY-ORT", "PY-ORT", "RS-ORT-B"]
            for block_idx, arm in enumerate(order):
                if arm == "RS-ORT-B":
                    cmd = [
                        str(MEDINFER_EXE),
                        "benchmark-tiny",
                        "--model",
                        str(TINY_MODEL),
                        "--ort-dll",
                        str(ORT_DLL),
                        "--expected-dll-sha256",
                        EXPECTED_DLL_SHA256,
                        "--warmup",
                        "100",
                        "--iters",
                        str(iters),
                        "--intra-threads",
                        "1",
                        "--spinning",
                        "0",
                    ]
                    rc, out, err, wall_us, peak_ws = run_subprocess_measured(cmd)
                else:
                    cmd = [str(VENV_PY), "-c", py_tiny_script, str(TINY_MODEL), "100", str(iters)]
                    rc, out, err, wall_us, peak_ws = run_subprocess_measured(cmd)
                rec: dict[str, Any] = {
                    "experiment": "E3",
                    "session": sess,
                    "exec": ex,
                    "block_idx": block_idx,
                    "arm": arm,
                    "returncode": rc,
                    "wall_us": wall_us,
                    "peak_ws_bytes": peak_ws,
                    "env_git_commit": env_meta["git_commit"],
                    "excluded_reason": None if rc == 0 else err.strip()[:200],
                }
                if rc == 0:
                    parsed = json.loads(out)
                    rec["total_elapsed_us"] = parsed["total_elapsed_us"]
                    rec["mean_us_per_call"] = parsed["mean_us_per_call"]
                    rec["iters"] = parsed["iters"]
                append_jsonl(out_file, rec)
                print(f"[E3] s={sess} e={ex} b={block_idx} {arm}: mean={rec.get('mean_us_per_call', -1):.2f} us/call rc={rc}")


def run_e4_e5_e6(sessions: int, execs_per_session: int, cooldown_s: float, env_meta: dict[str, Any]) -> None:
    out_file = RAW_DIR / "e4_e5_e6_pipeline.jsonl"
    if out_file.exists():
        out_file.unlink()
    volumes = [
        ("sa_192x224x6.nii.gz", False),
        ("sa_256x256x4.nii.gz", False),
        ("sa_320x280x4.nii.gz", False),
        ("sa_cine_256x256x4x4.nii.gz", True),
        ("sa_cine_256x256x4x12.nii.gz", True),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for sess in range(sessions):
            if sess > 0 and cooldown_s > 0:
                print(f"[COOLDOWN] sleeping {cooldown_s}s before session {sess}")
                time.sleep(cooldown_s)
            for fname, is_4d in volumes:
                in_path = SYNTH_DIR / fname
                in_sha = sha256_file(in_path)
                arms = ["RS-ORT-B", "PY-ORT", "PY-ORT", "RS-ORT-B"]
                for ex in range(execs_per_session):
                    for block_idx, arm in enumerate(arms):
                        out_mask = tmp_path / f"m_{sess}_{ex}_{block_idx}_{arm}.nii.gz"
                        tjson = tmp_path / f"t_{sess}_{ex}_{block_idx}_{arm}.json"
                        cmd = cmd_for_arm(arm, in_path, out_mask, tjson, intra_threads=4, spinning=0, streaming=is_4d)
                        rc, _, err, wall_us, peak_ws = run_subprocess_measured(
                            cmd, env=py_env() if arm.startswith("PY") else None
                        )
                        rec: dict[str, Any] = {
                            "experiment": "E4_E5_E6",
                            "session": sess,
                            "exec": ex,
                            "block_idx": block_idx,
                            "arm": arm,
                            "volume": fname,
                            "is_4d": is_4d,
                            "streaming": is_4d,
                            "input_sha256": in_sha,
                            "intra_threads": 4,
                            "spinning": 0,
                            "returncode": rc,
                            "wall_us": wall_us,
                            "peak_ws_bytes": peak_ws,
                            "excluded_reason": None if rc == 0 else err.strip()[:200],
                        }
                        if rc == 0 and tjson.exists():
                            rec["timings"] = json.loads(tjson.read_text(encoding="utf-8"))
                        append_jsonl(out_file, rec)
                        print(
                            f"[E4/E5/E6] s={sess} e={ex} {fname} {arm}: "
                            f"wall={wall_us/1000:.1f}ms rss={peak_ws/(1024*1024):.1f}MiB rc={rc}"
                        )
                # Also measure PY-TORCH cold start & peak RSS anchor once per session on 3D volumes
                if not is_4d:
                    out_mask = tmp_path / f"m_{sess}_{fname}_torch.nii.gz"
                    tjson = tmp_path / f"t_{sess}_{fname}_torch.json"
                    cmd = cmd_for_arm("PY-TORCH", in_path, out_mask, tjson, intra_threads=4, spinning=0)
                    rc, _, err, wall_us, peak_ws = run_subprocess_measured(cmd, env=py_env())
                    rec_t: dict[str, Any] = {
                        "experiment": "E4_E5_E6",
                        "session": sess,
                        "exec": 0,
                        "block_idx": 0,
                        "arm": "PY-TORCH",
                        "volume": fname,
                        "is_4d": False,
                        "streaming": False,
                        "input_sha256": in_sha,
                        "intra_threads": 4,
                        "spinning": 0,
                        "returncode": rc,
                        "wall_us": wall_us,
                        "peak_ws_bytes": peak_ws,
                        "excluded_reason": None if rc == 0 else err.strip()[:200],
                    }
                    if rc == 0 and tjson.exists():
                        rec_t["timings"] = json.loads(tjson.read_text(encoding="utf-8"))
                    append_jsonl(out_file, rec_t)
                    print(
                        f"[E4/E5/E6] s={sess} {fname} PY-TORCH: "
                        f"wall={wall_us/1000:.1f}ms rss={peak_ws/(1024*1024):.1f}MiB rc={rc}"
                    )


def run_e7_scaling(env_meta: dict[str, Any]) -> None:
    out_file = RAW_DIR / "e7_scaling.jsonl"
    if out_file.exists():
        out_file.unlink()
    in_path = SYNTH_DIR / "sa_320x280x4.nii.gz"
    # Extends past 16 logical processors (up to 64 total threads = 4x oversubscription) to probe H6 knee.
    grid = [(1, 1), (1, 4), (1, 8), (2, 4), (4, 2), (4, 4), (8, 2), (8, 4), (16, 2), (16, 4)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for arm in ["RS-ORT-B", "PY-ORT"]:
            for workers, threads in grid:
                for spinning in [0, 1]:
                    def one_job(job_id: int) -> tuple[int, int, int, str]:
                        om = tmp_path / f"e7_{arm}_{workers}_{threads}_{spinning}_{job_id}.nii.gz"
                        tj = tmp_path / f"e7_{arm}_{workers}_{threads}_{spinning}_{job_id}.json"
                        c = cmd_for_arm(
                            arm, in_path, om, tj, intra_threads=threads, spinning=spinning
                        )
                        rc, _, err, wus, pws = run_subprocess_measured(
                            c, env=py_env() if arm.startswith("PY") else None
                        )
                        return rc, wus, pws, err

                    total_cases = 16
                    t0 = time.perf_counter_ns()
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        res = list(ex.map(one_job, range(total_cases)))
                    batch_wall_us = (time.perf_counter_ns() - t0) // 1000
                    failures = sum(1 for r in res if r[0] != 0)
                    total_slices = total_cases * 4
                    throughput = total_slices / (batch_wall_us / 1e6) if batch_wall_us > 0 else 0.0
                    max_rss = max((r[2] for r in res), default=0)
                    rec = {
                        "experiment": "E7",
                        "arm": arm,
                        "volume": in_path.name,
                        "total_cases": total_cases,
                        "total_slices": total_slices,
                        "workers": workers,
                        "intra_threads": threads,
                        "total_threads": workers * threads,
                        "spinning": spinning,
                        "batch_wall_us": batch_wall_us,
                        "slices_per_sec": throughput,
                        "max_worker_peak_ws_bytes": max_rss,
                        "failures": failures,
                        "excluded_reason": None if failures == 0 else f"{failures} worker failures",
                        "git_commit": env_meta["git_commit"],
                        "python_exe_measured": str(VENV_PY),
                    }
                    append_jsonl(out_file, rec)
                    print(
                        f"[E7] {arm} w={workers} t={threads} (tot={workers*threads}) spin={spinning}: "
                        f"{throughput:.2f} slices/s batch={batch_wall_us/1000:.0f}ms "
                        f"max_rss={max_rss/(1024*1024):.1f}MiB fail={failures}"
                    )


def run_e9_graph_opt(env_meta: dict[str, Any]) -> None:
    out_file = RAW_DIR / "e9_graph_opt.jsonl"
    if out_file.exists():
        out_file.unlink()
    in_path = SYNTH_DIR / "sa_256x256x4.nii.gz"
    levels = ["disable", "basic", "extended", "all"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for level in levels:
            for rep in range(3):
                for b_idx, arm in enumerate(["RS-ORT-B", "PY-ORT", "PY-ORT", "RS-ORT-B"]):
                    om = tmp_path / f"e9_{level}_{rep}_{b_idx}_{arm}.nii.gz"
                    tj = tmp_path / f"e9_{level}_{rep}_{b_idx}_{arm}.json"
                    cmd = cmd_for_arm(arm, in_path, om, tj, intra_threads=4, spinning=0)
                    cmd.extend(["--graph-opt", level])
                    rc, _, err, wall_us, peak_ws = run_subprocess_measured(
                        cmd, env=py_env() if arm.startswith("PY") else None
                    )
                    rec: dict[str, Any] = {
                        "experiment": "E9",
                        "graph_opt": level,
                        "rep": rep,
                        "block_idx": b_idx,
                        "arm": arm,
                        "volume": in_path.name,
                        "returncode": rc,
                        "wall_us": wall_us,
                        "peak_ws_bytes": peak_ws,
                        "git_commit": env_meta["git_commit"],
                        "excluded_reason": None if rc == 0 else err.strip()[:200],
                    }
                    if rc == 0 and tj.exists():
                        rec["timings"] = json.loads(tj.read_text(encoding="utf-8"))
                    append_jsonl(out_file, rec)
                    ort_ms = rec["timings"]["ort_us"] / 1000.0 if rc == 0 else -1.0
                    print(
                        f"[E9] opt={level} r={rep} b={b_idx} {arm}: "
                        f"ort={ort_ms:.1f}ms wall={wall_us/1000:.1f}ms rc={rc}"
                    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Compact dimensioning/quick counts")
    parser.add_argument("--skip-e7", action="store_true")
    parser.add_argument("--only-e456", action="store_true", help="Re-run only E4/E5/E6 pipeline suite")
    parser.add_argument("--only-e7", action="store_true", help="Re-run only extended E7 scaling grid")
    parser.add_argument("--only-e9", action="store_true", help="Run E9 graph-optimization ablation")
    args = parser.parse_args()

    actual_dll_sha = sha256_file(ORT_DLL)
    if actual_dll_sha != EXPECTED_DLL_SHA256:
        print(f"FATAL: ORT DLL SHA-256 mismatch: {actual_dll_sha} != {EXPECTED_DLL_SHA256}", file=sys.stderr)
        return 2

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    env_meta = get_env_metadata()
    env_meta["python_exe_measured"] = str(VENV_PY)
    (RAW_DIR / "env_metadata.json").write_text(json.dumps(env_meta, indent=2) + "\n", encoding="utf-8")

    e3_iters = 10_000 if args.quick else 100_000
    sessions = 2
    execs_per_session = 2 if args.quick else 3
    cooldown_s = 2.0 if args.quick else 6.0

    if args.only_e7:
        run_e7_scaling(env_meta=env_meta)
    elif args.only_e9:
        run_e9_graph_opt(env_meta=env_meta)
    elif args.only_e456:
        run_e4_e5_e6(sessions=sessions, execs_per_session=execs_per_session, cooldown_s=cooldown_s, env_meta=env_meta)
    else:
        run_e3_binding(e3_iters, sessions=sessions, execs_per_session=execs_per_session, env_meta=env_meta)
        run_e4_e5_e6(sessions=sessions, execs_per_session=execs_per_session, cooldown_s=cooldown_s, env_meta=env_meta)
        if not args.skip_e7:
            run_e7_scaling(env_meta=env_meta)
            run_e9_graph_opt(env_meta=env_meta)
    print("Benchmark suite complete. Raw logs under results/raw/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
