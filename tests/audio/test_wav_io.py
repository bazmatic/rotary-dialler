import numpy as np
import pytest

from src.audio.wav_io import save_wav, load_wav, auto_trim

SAMPLE_RATE = 16000


class TestSaveAndLoadWav:
    def test_roundtrip(self, tmp_path):
        audio = np.random.default_rng(42).uniform(-1, 1, SAMPLE_RATE).astype(np.float32)
        path = tmp_path / "test.wav"

        save_wav(path, audio, SAMPLE_RATE)
        loaded, sr = load_wav(path)

        assert sr == SAMPLE_RATE
        assert len(loaded) == len(audio)
        np.testing.assert_allclose(loaded, audio, atol=1e-4)

    def test_creates_parent_directories(self, tmp_path):
        audio = np.zeros(1000, dtype=np.float32)
        path = tmp_path / "sub" / "dir" / "test.wav"

        save_wav(path, audio, SAMPLE_RATE)
        assert path.exists()


class TestAutoTrim:
    def test_trims_leading_silence(self):
        silence = np.zeros(8000, dtype=np.float32)
        signal = np.full(1000, 0.5, dtype=np.float32)
        audio = np.concatenate([silence, signal])

        trimmed = auto_trim(audio, threshold=0.01)
        assert len(trimmed) < len(audio)
        assert len(trimmed) >= 1000

    def test_trims_trailing_silence(self):
        signal = np.full(1000, 0.5, dtype=np.float32)
        silence = np.zeros(8000, dtype=np.float32)
        audio = np.concatenate([signal, silence])

        trimmed = auto_trim(audio, threshold=0.01)
        assert len(trimmed) < len(audio)
        assert len(trimmed) >= 1000

    def test_preserves_signal(self, make_pulse_train):
        train = make_pulse_train(num_pulses=5, amplitude=0.8)
        silence = np.zeros(8000, dtype=np.float32)
        audio = np.concatenate([silence, train, silence])

        trimmed = auto_trim(audio, threshold=0.01)
        assert len(trimmed) < len(audio)
        assert np.max(np.abs(trimmed)) > 0.1

    def test_all_silence_returns_empty(self):
        silence = np.zeros(8000, dtype=np.float32)
        trimmed = auto_trim(silence, threshold=0.01)
        assert len(trimmed) == 0

    def test_adds_padding(self, make_pulse_train):
        train = make_pulse_train(num_pulses=3, amplitude=0.8)
        silence = np.zeros(8000, dtype=np.float32)
        audio = np.concatenate([silence, train, silence])

        trimmed = auto_trim(audio, threshold=0.01, pad_samples=800)
        assert trimmed[0] == 0.0  # padding is silence
