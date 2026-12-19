"""Build a tiny deterministic synthetic 1-conv+relu ONNX graph (no medical weights)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python_reference"))

from medinfer_ref.config import OrtKnobs  # noqa: E402
from medinfer_ref.pipeline import OrtPredictor  # noqa: E402

OUT_DIR = REPO_ROOT / "tests" / "tiny_model"
MODEL_PATH = OUT_DIR / "tiny_conv.onnx"
GOLDEN_PATH = OUT_DIR / "tiny_conv_golden.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_tiny_model(output_path: Path) -> dict[str, object]:
    rng = np.random.default_rng(20261219)
    # Deterministic small Conv2d(1 -> 4, kernel=3x3, pad=1) + ReLU
    weight = rng.uniform(-0.5, 0.5, size=(4, 1, 3, 3)).astype(np.float32)
    bias = np.array([0.05, -0.02, 0.10, -0.08], dtype=np.float32)

    w_init = numpy_helper.from_array(weight, name="conv_weight")
    b_init = numpy_helper.from_array(bias, name="conv_bias")

    conv_node = helper.make_node(
        "Conv",
        inputs=["input", "conv_weight", "conv_bias"],
        outputs=["conv_out"],
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
        strides=[1, 1],
    )
    relu_node = helper.make_node("Relu", inputs=["conv_out"], outputs=["logits"])

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 8, 8])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4, 8, 8])

    graph = helper.make_graph(
        nodes=[conv_node, relu_node],
        name="tiny_conv_relu",
        inputs=[inp],
        outputs=[out],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(
        graph,
        producer_name="medinfer_rs_tiny_generator",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9

    inferred = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(inferred)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(inferred, str(output_path))
    size_bytes = output_path.stat().st_size
    if size_bytes >= 10_000:
        raise RuntimeError(f"Tiny ONNX model exceeded 10 KB limit: {size_bytes} bytes")

    sample_input = rng.uniform(-1.0, 2.0, size=(1, 1, 8, 8)).astype(np.float32)
    knobs = OrtKnobs(
        intra_op_num_threads=1,
        inter_op_num_threads=1,
        execution_mode="sequential",
        graph_optimization_level="all",
        enable_cpu_mem_arena=True,
        enable_mem_pattern=True,
        intra_op_allow_spinning=False,
        inter_op_allow_spinning=False,
    )
    predictor = OrtPredictor(model_path=output_path, knobs=knobs)
    expected_output = predictor.predict(sample_input)
    if expected_output.shape != (1, 4, 8, 8):
        raise RuntimeError(f"Unexpected tiny model output shape: {expected_output.shape}")

    golden: dict[str, object] = {
        "schema_version": "1.0",
        "description": "Synthetic non-medical 1-conv+relu test graph (zero medical weights).",
        "model_file": output_path.name,
        "model_sha256": sha256_file(output_path),
        "model_size_bytes": size_bytes,
        "input_name": "input",
        "input_shape": [1, 1, 8, 8],
        "output_name": "logits",
        "output_shape": [1, 4, 8, 8],
        "dtype": "float32",
        "ort_dll_sha256": predictor.dll_sha256,
        "input": sample_input.tolist(),
        "expected_output": expected_output.tolist(),
    }
    return golden


def main() -> int:
    golden = build_tiny_model(MODEL_PATH)
    with GOLDEN_PATH.open("w", encoding="utf-8") as handle:
        json.dump(golden, handle, indent=2)
    print(
        json.dumps(
            {
                "model_path": str(MODEL_PATH.resolve()),
                "golden_path": str(GOLDEN_PATH.resolve()),
                "model_size_bytes": golden["model_size_bytes"],
                "model_sha256": golden["model_sha256"],
                "input_shape": golden["input_shape"],
                "output_shape": golden["output_shape"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
