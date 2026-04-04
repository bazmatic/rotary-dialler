import numpy as np

from src.signal.envelope import compute_rms_envelope

SAMPLE_RATE = 16000


class TestComputeRmsEnvelope:
    def test_silence_returns_near_zero(self):
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        envelope = compute_rms_envelope(silence, window_size=160, hop_size=80)
        assert np.all(envelope < 1e-6)

    def test_constant_signal_returns_constant_envelope(self):
        signal = np.full(SAMPLE_RATE, 0.5, dtype=np.float32)
        envelope = compute_rms_envelope(signal, window_size=160, hop_size=80)
        # RMS of constant 0.5 is 0.5
        assert np.allclose(envelope, 0.5, atol=0.01)

    def test_output_length(self):
        signal = np.zeros(1600, dtype=np.float32)
        envelope = compute_rms_envelope(signal, window_size=160, hop_size=80)
        expected_length = (1600 - 160) // 80 + 1
        assert len(envelope) == expected_length

    def test_click_produces_peak(self, make_pulse_train):
        train = make_pulse_train(num_pulses=1, amplitude=0.8)
        envelope = compute_rms_envelope(train, window_size=160, hop_size=80)
        # The peak of the envelope should be significantly above the mean
        assert np.max(envelope) > 0.1
        assert np.mean(envelope) < np.max(envelope) / 2
