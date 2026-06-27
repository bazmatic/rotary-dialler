from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.collector.cli import DataCollector

SAMPLE_RATE = 16000


class TestDataCollector:
    def test_get_next_sample_path_creates_directory(self, tmp_path):
        collector = DataCollector(data_dir=tmp_path, sample_rate=SAMPLE_RATE)
        path = collector.get_next_sample_path(digit=3)
        assert path.parent.exists()
        assert path.parent.name == "digit_3"
        assert path.name == "sample_001.wav"

    def test_get_next_sample_path_increments(self, tmp_path):
        collector = DataCollector(data_dir=tmp_path, sample_rate=SAMPLE_RATE)

        # Create a fake existing sample
        digit_dir = tmp_path / "digit_3"
        digit_dir.mkdir(parents=True)
        (digit_dir / "sample_001.wav").touch()

        path = collector.get_next_sample_path(digit=3)
        assert path.name == "sample_002.wav"

    def test_save_sample(self, tmp_path, make_pulse_train):
        collector = DataCollector(data_dir=tmp_path, sample_rate=SAMPLE_RATE)
        audio = make_pulse_train(num_pulses=5, amplitude=0.8)

        path = collector.save_sample(digit=5, audio=audio)
        assert path.exists()
        assert path.parent.name == "digit_5"

    def test_get_sample_counts(self, tmp_path):
        collector = DataCollector(data_dir=tmp_path, sample_rate=SAMPLE_RATE)

        # Create some fake samples
        for digit in [1, 1, 1, 5, 5]:
            digit_dir = tmp_path / f"digit_{digit}"
            digit_dir.mkdir(parents=True, exist_ok=True)
            count = len(list(digit_dir.glob("*.wav")))
            (digit_dir / f"sample_{count + 1:03d}.wav").touch()

        counts = collector.get_sample_counts()
        assert counts[1] == 3
        assert counts[5] == 2
        assert counts[0] == 0

    def test_guided_sequence(self, tmp_path):
        collector = DataCollector(data_dir=tmp_path, sample_rate=SAMPLE_RATE)
        sequence = collector.guided_sequence(samples_per_digit=2)
        # Should cycle through 0-9 twice: [0, 1, 2, ..., 9, 0, 1, 2, ..., 9]
        assert len(sequence) == 20
        assert sequence == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        for digit in range(10):
            assert sequence.count(digit) == 2
