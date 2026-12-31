"""Export the MeterReadAI PyTorch CRNN checkpoint (best_model.pth) to lightweight ONNX.

Usage (in an environment with PyTorch installed):
    python scripts/export_crnn_onnx.py \
        --weights path/to/best_model.pth \
        --output models/crnn_digits.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_crnn_model(img_h: int = 32, nc: int = 1, nclass: int = 11, nh: int = 256):
    """Exact CRNN architecture from MeterReadAI (meijieru/crnn.pytorch)."""
    import torch.nn as nn

    class BidirectionalLSTM(nn.Module):
        def __init__(self, n_in: int, n_hidden: int, n_out: int) -> None:
            super().__init__()
            self.rnn = nn.LSTM(n_in, n_hidden, bidirectional=True)
            self.embedding = nn.Linear(n_hidden * 2, n_out)

        def forward(self, x):
            recurrent, _ = self.rnn(x)
            t, b, h = recurrent.size()
            out = self.embedding(recurrent.view(t * b, h))
            return out.view(t, b, -1)

    class CRNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            ks = [3, 3, 3, 3, 3, 3, 2]
            ps = [1, 1, 1, 1, 1, 1, 0]
            ss = [1, 1, 1, 1, 1, 1, 1]
            nm = [64, 128, 256, 256, 512, 512, 512]
            cnn = nn.Sequential()

            def conv_relu(i: int, batch_norm: bool = False) -> None:
                n_in = nc if i == 0 else nm[i - 1]
                n_out = nm[i]
                cnn.add_module(f"conv{i}", nn.Conv2d(n_in, n_out, ks[i], ss[i], ps[i]))
                if batch_norm:
                    cnn.add_module(f"batchnorm{i}", nn.BatchNorm2d(n_out))
                cnn.add_module(f"relu{i}", nn.ReLU(True))

            conv_relu(0)
            cnn.add_module("pooling0", nn.MaxPool2d(2, 2))
            conv_relu(1)
            cnn.add_module("pooling1", nn.MaxPool2d(2, 2))
            conv_relu(2, True)
            conv_relu(3)
            cnn.add_module("pooling2", nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
            conv_relu(4, True)
            conv_relu(5)
            cnn.add_module("pooling3", nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
            conv_relu(6, True)

            self.cnn = cnn
            self.rnn = nn.Sequential(
                BidirectionalLSTM(512, nh, nh),
                BidirectionalLSTM(nh, nh, nclass),
            )

        def forward(self, x):
            conv = self.cnn(x)
            conv = conv.squeeze(2).permute(2, 0, 1)  # [W, B, C]
            return self.rnn(conv)

    return CRNN()


def export_onnx(weights_path: Path, output_path: Path) -> None:
    import torch

    model = build_crnn_model()
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()

    dummy_input = torch.randn(1, 1, 32, 100)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"image": {0: "batch"}, "logits": {1: "batch"}},
    )
    print(f"Exported CRNN ONNX model to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CRNN PyTorch weights to ONNX.")
    parser.add_argument("--weights", required=True, help="Path to best_model.pth")
    parser.add_argument("--output", default="models/crnn_digits.onnx", help="Output ONNX path")
    args = parser.parse_args()
    export_onnx(Path(args.weights), Path(args.output))


if __name__ == "__main__":
    main()
