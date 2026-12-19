"""Export the MONAI ventricular_short_axis_3label UNet to static fp32 ONNX."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python_reference"))

from medinfer_ref.config import (  # noqa: E402
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_MODEL_PT_PATH,
    DEFAULT_ONNX_MODEL_PATH,
)
from medinfer_ref.pipeline import load_unet_from_bundle  # noqa: E402


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_model(
    config_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    opset: int = 18,
) -> dict[str, object]:
    model = load_unet_from_bundle(checkpoint_path=checkpoint_path, config_path=config_path)
    dummy = torch.zeros((1, 1, 256, 256), dtype=torch.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch_out = model(dummy)
        if tuple(torch_out.shape) != (1, 4, 256, 256):
            raise RuntimeError(
                f"Unexpected PyTorch output shape: expected (1, 4, 256, 256), "
                f"got {tuple(torch_out.shape)}"
            )
        torch.onnx.export(
            model,
            (dummy,),
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamo=False,
        )

    proto = onnx.load(str(output_path))
    inferred = onnx.shape_inference.infer_shapes(proto)
    onnx.checker.check_model(inferred)

    # Confirm static input/output names and shapes
    inp = inferred.graph.input[0]
    out = inferred.graph.output[0]
    inp_shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
    if inp.name != "input" or inp_shape != [1, 1, 256, 256]:
        raise RuntimeError(f"Unexpected ONNX input: name={inp.name}, shape={inp_shape}")
    if out.name != "logits" or out_shape != [1, 4, 256, 256]:
        raise RuntimeError(f"Unexpected ONNX output: name={out.name}, shape={out_shape}")

    digest = sha256_file(output_path)
    size_bytes = output_path.stat().st_size
    opset_imports = {imp.domain or "ai.onnx": int(imp.version) for imp in inferred.opset_import}
    info: dict[str, object] = {
        "model_path": str(output_path.resolve()),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "onnx_sha256": digest,
        "size_bytes": size_bytes,
        "opset": opset,
        "opset_imports": opset_imports,
        "input_name": inp.name,
        "input_shape": inp_shape,
        "output_name": out.name,
        "output_shape": out_shape,
        "num_nodes": len(inferred.graph.node),
    }
    return info


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export ventricular_short_axis_3label UNet to ONNX."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_PT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_ONNX_MODEL_PATH)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    info = export_model(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        opset=args.opset,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
