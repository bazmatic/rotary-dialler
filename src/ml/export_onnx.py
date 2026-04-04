import argparse
from pathlib import Path

import torch
import numpy as np

from src.ml.model import RotaryDialCNN


def export_to_onnx(
    model_path: str | Path,
    output_path: str | Path,
    n_mels: int = 128,
    time_frames: int = 126,
) -> None:
    """Export trained model to ONNX format."""
    model = RotaryDialCNN(n_mels=n_mels, num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy_input = torch.randn(1, 1, n_mels, time_frames)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch", 3: "time"},
            "logits": {0: "batch"},
        },
        opset_version=17,
    )
    print(f"ONNX model saved to {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1024:.1f} KB")


def verify_onnx(onnx_path: str | Path, model_path: str | Path, n_mels: int = 128) -> None:
    """Verify ONNX model produces same output as PyTorch model."""
    import onnxruntime as ort

    model = RotaryDialCNN(n_mels=n_mels, num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    test_input = torch.randn(1, 1, n_mels, 126)
    with torch.no_grad():
        pt_output = model(test_input).numpy()

    session = ort.InferenceSession(str(onnx_path))
    ort_output = session.run(None, {"input": test_input.numpy()})[0]

    if np.allclose(pt_output, ort_output, atol=1e-5):
        print("Verification PASSED: ONNX output matches PyTorch output")
    else:
        max_diff = np.max(np.abs(pt_output - ort_output))
        print(f"Verification WARNING: max difference = {max_diff:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained model to ONNX")
    parser.add_argument(
        "--model-path", type=Path, default=Path("models/rotary-cnn/best_model.pt"),
        help="Path to trained PyTorch model",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("models/rotary-cnn/model.onnx"),
        help="Output ONNX file path",
    )
    parser.add_argument("--verify", action="store_true", help="Verify ONNX matches PyTorch")
    args = parser.parse_args()

    export_to_onnx(args.model_path, args.output)

    if args.verify:
        verify_onnx(args.output, args.model_path)


if __name__ == "__main__":
    main()
