"""Export a trained BrandGuard ResNet18 checkpoint (.pth) to self-contained ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def export_resnet18_to_onnx(
    weights_path: Path,
    onnx_out: Path,
    opset: int = 14,
) -> dict:
    """Export ResNet18 (2-class head: 0=Fake, 1=Real) with dynamo=False and check parity."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from torchvision import models

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(onnx_out),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset,
            dynamo=False,
        )
        torch_probs = torch.softmax(model(dummy), dim=1).numpy()

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"input": dummy.numpy()})[0]
    shifted = ort_logits - np.max(ort_logits, axis=1, keepdims=True)
    ort_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    max_abs_diff = float(np.max(np.abs(torch_probs - ort_probs)))

    meta = {
        "weights_path": str(weights_path),
        "onnx_path": str(onnx_out),
        "onnx_size_mb": round(onnx_out.stat().st_size / 1e6, 2),
        "opset": opset,
        "max_prob_diff_vs_pytorch": round(max_abs_diff, 8),
        "classes": ["Fake", "Real"],
    }
    onnx_out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BrandGuard ResNet18 to ONNX.")
    parser.add_argument("--weights", type=Path, default=Path("artifacts/logo_resnet18.pth"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/brandguard_resnet18.onnx"))
    parser.add_argument("--opset", type=int, default=14)
    args = parser.parse_args()
    meta = export_resnet18_to_onnx(args.weights, args.out, opset=args.opset)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
