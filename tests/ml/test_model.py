import numpy as np
import torch
import pytest

from src.ml.model import RotaryDialCNN


class TestRotaryDialCNN:
    def test_output_shape(self):
        model = RotaryDialCNN(n_mels=128, num_classes=10)
        x = torch.randn(4, 1, 128, 126)
        output = model(x)
        assert output.shape == (4, 10)

    def test_different_time_lengths(self):
        model = RotaryDialCNN(n_mels=128, num_classes=10)
        for time_frames in [50, 100, 126, 200]:
            x = torch.randn(2, 1, 128, time_frames)
            output = model(x)
            assert output.shape == (2, 10)

    def test_single_sample(self):
        model = RotaryDialCNN(n_mels=128, num_classes=10)
        x = torch.randn(1, 1, 128, 126)
        output = model(x)
        assert output.shape == (1, 10)

    def test_parameter_count_under_1mb(self):
        model = RotaryDialCNN(n_mels=128, num_classes=10)
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params < 250_000, f"Model has {total_params} params, exceeds 1MB target"

    def test_output_is_logits(self):
        model = RotaryDialCNN(n_mels=128, num_classes=10)
        x = torch.randn(2, 1, 128, 126)
        output = model(x)
        row_sums = output.sum(dim=1)
        assert not torch.allclose(row_sums, torch.ones_like(row_sums))
