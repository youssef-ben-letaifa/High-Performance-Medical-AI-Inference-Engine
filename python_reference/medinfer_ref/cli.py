"""CLI entry point for MedInfer-RS Python reference (`python -m medinfer_ref.cli`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medinfer_ref.config import (
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_MODEL_PT_PATH,
    DEFAULT_ONNX_MODEL_PATH,
    DEFAULT_ORT_DLL_PATH,
    DEFAULT_ORT_DLL_SHA256,
    ArmName,
    GraphOptLevel,
    OrtKnobs,
    PipelineConfig,
)
from medinfer_ref.pipeline import create_predictor, run_pipeline


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--arm",
        choices=("py-ort", "py-torch"),
        default="py-ort",
        help="Reference arm to execute.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to ONNX model (py-ort) or model.pt checkpoint (py-torch).",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=DEFAULT_MODEL_CONFIG_PATH,
        help="Path to bundle configs/inference.json (py-torch).",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input NIfTI-1.1 (.nii/.nii.gz).")
    parser.add_argument("--output", type=Path, default=None, help="Output uint8 NIfTI-1.1 path.")
    parser.add_argument(
        "--timing-json",
        type=Path,
        default=None,
        help="Optional path to write StageTimings JSON (or benchmark record JSON).",
    )
    parser.add_argument(
        "--provenance-json",
        type=Path,
        default=None,
        help="Optional path to write ProvenanceRecord JSON.",
    )
    parser.add_argument(
        "--save-stages-dir",
        type=Path,
        default=None,
        help="Optional directory to dump intermediate stage .npy/json arrays.",
    )
    parser.add_argument(
        "--intra-threads", type=int, default=4, help="ORT intra_op_num_threads (>=1)."
    )
    parser.add_argument(
        "--inter-threads", type=int, default=1, help="ORT inter_op_num_threads (>=1)."
    )
    parser.add_argument(
        "--graph-opt",
        choices=("disable", "basic", "extended", "all"),
        default="all",
        help="ORT graph optimization level.",
    )
    parser.add_argument(
        "--spinning",
        choices=("0", "1"),
        default="0",
        help="ORT session.intra_op.allow_spinning (0 or 1).",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Process 4D cine volumes one frame at a time.",
    )
    parser.add_argument(
        "--ort-dll",
        type=Path,
        default=DEFAULT_ORT_DLL_PATH,
        help="Explicit ONNX Runtime DLL path.",
    )
    parser.add_argument(
        "--expected-ort-dll-sha256",
        type=str,
        default=DEFAULT_ORT_DLL_SHA256,
        help="Expected lowercase SHA-256 of the ONNX Runtime DLL.",
    )


def _build_config(args: argparse.Namespace) -> PipelineConfig:
    arm: ArmName = args.arm
    model_path: Path = (
        args.model
        if args.model is not None
        else (DEFAULT_ONNX_MODEL_PATH if arm == "py-ort" else DEFAULT_MODEL_PT_PATH)
    )
    graph_opt: GraphOptLevel = args.graph_opt
    knobs = OrtKnobs(
        intra_op_num_threads=args.intra_threads,
        inter_op_num_threads=args.inter_threads,
        execution_mode="sequential",
        graph_optimization_level=graph_opt,
        enable_cpu_mem_arena=True,
        enable_mem_pattern=True,
        intra_op_allow_spinning=(args.spinning == "1"),
        inter_op_allow_spinning=False,
    )
    return PipelineConfig(
        arm=arm,
        model_path=model_path,
        model_config_path=args.model_config,
        streaming=bool(args.streaming),
        ort_dll_path=args.ort_dll,
        expected_ort_dll_sha256=args.expected_ort_dll_sha256,
        ort_knobs=knobs,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _cmd_infer(args: argparse.Namespace) -> int:
    config = _build_config(args)
    result = run_pipeline(
        input_path=args.input,
        config=config,
        output_path=args.output,
        save_stages_dir=args.save_stages_dir,
    )
    if args.timing_json is not None:
        _write_json(args.timing_json, result.timings.to_dict())
    if args.provenance_json is not None:
        _write_json(args.provenance_json, result.provenance.to_dict())
    print(
        json.dumps(
            {
                "timings": result.timings.to_dict(),
                "provenance": result.provenance.to_dict(),
            }
        )
    )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.iters <= 0:
        raise ValueError(f"--iters must be >= 1, got {args.iters}")

    config = _build_config(args)
    predictor = create_predictor(config)

    for _ in range(args.warmup):
        run_pipeline(
            input_path=args.input,
            config=config,
            output_path=None,
            save_stages_dir=None,
            predictor=predictor,
        )

    samples: list[dict[str, int]] = []
    last_provenance: dict[str, object] = {}
    for i in range(args.iters):
        write_out = args.output if i == args.iters - 1 else None
        dump_dir = args.save_stages_dir if i == args.iters - 1 else None
        result = run_pipeline(
            input_path=args.input,
            config=config,
            output_path=write_out,
            save_stages_dir=dump_dir,
            predictor=predictor,
        )
        samples.append(result.timings.to_dict())
        last_provenance = result.provenance.to_dict()

    payload = {
        "warmup": args.warmup,
        "iters": args.iters,
        "samples": samples,
        "provenance": last_provenance,
    }
    if args.timing_json is not None:
        _write_json(args.timing_json, payload)
    if args.provenance_json is not None:
        _write_json(args.provenance_json, last_provenance)
    print(json.dumps(payload))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medinfer_ref.cli",
        description="MedInfer-RS Python reference CLI (PY-ORT and PY-TORCH).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    infer_p = sub.add_parser("infer", help="Run a single 10-stage inference.")
    _add_common_args(infer_p)
    infer_p.set_defaults(handler=_cmd_infer)

    bench_p = sub.add_parser("benchmark", help="Run warmup + repeated timed iterations.")
    _add_common_args(bench_p)
    bench_p.add_argument("--warmup", type=int, default=2, help="Warmup iterations (default: 2).")
    bench_p.add_argument("--iters", type=int, default=10, help="Measured iterations (default: 10).")
    bench_p.set_defaults(handler=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
