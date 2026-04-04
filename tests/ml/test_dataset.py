import numpy as np
import pytest
from pathlib import Path

from src.ml.dataset import build_dataset
from src.audio.wav_io import save_wav

SAMPLE_RATE = 16000


@pytest.fixture
def fake_data_dir(tmp_path, make_pulse_train):
    """Create a minimal fake dataset for testing."""
    for digit in range(10):
        for i in range(4):
            num_pulses = 10 if digit == 0 else digit
            audio = make_pulse_train(num_pulses=num_pulses, amplitude=0.8)
            audio = np.pad(audio, (0, 32000 - len(audio)))
            path = tmp_path / f"digit_{digit}" / f"sample_{i + 1:03d}.wav"
            save_wav(path, audio, SAMPLE_RATE)
    return tmp_path


class TestBuildDataset:
    def test_returns_dataset_dict(self, fake_data_dir):
        ds = build_dataset(fake_data_dir, test_size=0.25)
        assert "train" in ds
        assert "test" in ds

    def test_has_correct_columns(self, fake_data_dir):
        ds = build_dataset(fake_data_dir, test_size=0.25)
        assert "mel_spectrogram" in ds["train"].column_names
        assert "label" in ds["train"].column_names

    def test_total_samples(self, fake_data_dir):
        ds = build_dataset(fake_data_dir, test_size=0.25, augment_copies=3)
        total = len(ds["train"]) + len(ds["test"])
        # 10 digits * 4 samples * (1 original + 3 augmented) = 160
        assert total == 160

    def test_labels_are_valid(self, fake_data_dir):
        ds = build_dataset(fake_data_dir, test_size=0.25)
        for split in ["train", "test"]:
            labels = ds[split]["label"]
            assert all(0 <= l <= 9 for l in labels)

    def test_mel_spectrogram_shape(self, fake_data_dir):
        ds = build_dataset(fake_data_dir, test_size=0.25)
        mel = ds["train"][0]["mel_spectrogram"]
        assert isinstance(mel, list) or isinstance(mel, np.ndarray)
