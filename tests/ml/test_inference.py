import numpy as np
import torch
import pytest
from pathlib import Path

from src.ml.inference import RotaryDialClassifier
from src.ml.model import RotaryDialCNN


@pytest.fixture
def saved_model(tmp_path):
    """Create and save a model for testing."""
    model = RotaryDialCNN(n_mels=128, num_classes=10)
    model_path = tmp_path / "test_model.pt"
    torch.save(model.state_dict(), model_path)
    return model_path


class TestRotaryDialClassifier:
    def test_loads_model(self, saved_model):
        classifier = RotaryDialClassifier(model_path=saved_model)
        assert classifier.model is not None

    def test_classify_returns_digit(self, saved_model, make_pulse_train):
        classifier = RotaryDialClassifier(model_path=saved_model)
        audio = make_pulse_train(num_pulses=5, amplitude=0.8)
        digit, confidence = classifier.classify(audio)
        assert 0 <= digit <= 9
        assert 0.0 <= confidence <= 1.0

    def test_classify_short_audio(self, saved_model):
        classifier = RotaryDialClassifier(model_path=saved_model)
        audio = np.zeros(1000, dtype=np.float32)
        digit, confidence = classifier.classify(audio)
        assert 0 <= digit <= 9

    def test_classify_long_audio(self, saved_model):
        classifier = RotaryDialClassifier(model_path=saved_model)
        audio = np.random.randn(64000).astype(np.float32)
        digit, confidence = classifier.classify(audio)
        assert 0 <= digit <= 9
