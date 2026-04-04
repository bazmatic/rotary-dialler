import numpy as np
import pytest

from src.ml.preprocessing import (
    audio_to_mel_spectrogram,
    augment_audio,
    normalize_audio,
    pad_or_trim_audio,
)

SAMPLE_RATE = 16000


class TestAugmentAudio:
    def test_output_same_length(self, make_pulse_train):
        audio = make_pulse_train(num_pulses=5, amplitude=0.8)
        augmented = augment_audio(audio)
        assert len(augmented) == len(audio)

    def test_output_differs_from_input(self, make_pulse_train):
        audio = make_pulse_train(num_pulses=5, amplitude=0.8)
        augmented = augment_audio(audio, noise_factor=0.1)
        assert not np.array_equal(audio, augmented)

    def test_output_is_finite(self, make_pulse_train):
        audio = make_pulse_train(num_pulses=5, amplitude=0.8)
        augmented = augment_audio(audio)
        assert np.all(np.isfinite(augmented))


class TestNormalizeAudio:
    def test_normalizes_to_unit_peak(self):
        audio = np.array([0.0, 0.5, -0.25], dtype=np.float32)
        result = normalize_audio(audio)
        assert np.isclose(np.max(np.abs(result)), 1.0)

    def test_silence_returns_silence(self):
        audio = np.zeros(1000, dtype=np.float32)
        result = normalize_audio(audio)
        assert np.all(result == 0.0)


class TestPadOrTrimAudio:
    def test_pads_short_audio(self):
        audio = np.ones(8000, dtype=np.float32)
        result = pad_or_trim_audio(audio, target_length=16000)
        assert len(result) == 16000
        assert result[8000] == 0.0

    def test_trims_long_audio(self):
        audio = np.ones(32000, dtype=np.float32)
        result = pad_or_trim_audio(audio, target_length=16000)
        assert len(result) == 16000

    def test_exact_length_unchanged(self):
        audio = np.ones(16000, dtype=np.float32)
        result = pad_or_trim_audio(audio, target_length=16000)
        assert len(result) == 16000
        np.testing.assert_array_equal(result, audio)


class TestAudioToMelSpectrogram:
    def test_output_shape(self, make_pulse_train):
        audio = make_pulse_train(num_pulses=5, amplitude=0.8)
        audio = np.pad(audio, (0, 32000 - len(audio)))
        mel = audio_to_mel_spectrogram(audio, sample_rate=SAMPLE_RATE, n_mels=128)
        assert mel.ndim == 2
        assert mel.shape[0] == 128

    def test_output_is_finite(self, make_pulse_train):
        audio = make_pulse_train(num_pulses=3, amplitude=0.8)
        audio = np.pad(audio, (0, 32000 - len(audio)))
        mel = audio_to_mel_spectrogram(audio, sample_rate=SAMPLE_RATE, n_mels=128)
        assert np.all(np.isfinite(mel))

    def test_silence_differs_from_signal(self, make_pulse_train):
        silence = np.zeros(32000, dtype=np.float32)
        signal = make_pulse_train(num_pulses=5, amplitude=0.8)
        signal = np.pad(signal, (0, 32000 - len(signal)))

        mel_silence = audio_to_mel_spectrogram(silence, sample_rate=SAMPLE_RATE, n_mels=128)
        mel_signal = audio_to_mel_spectrogram(signal, sample_rate=SAMPLE_RATE, n_mels=128)

        assert np.mean(mel_signal) > np.mean(mel_silence)
