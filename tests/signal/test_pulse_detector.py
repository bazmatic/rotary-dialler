import numpy as np

from src.signal.envelope import compute_rms_envelope
from src.signal.pulse_detector import detect_pulses

SAMPLE_RATE = 16000


class TestDetectPulses:
    def test_silence_produces_no_pulses(self):
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        envelope = compute_rms_envelope(silence)
        pulses = detect_pulses(envelope, threshold=0.1, min_gap_frames=6)
        assert len(pulses) == 0

    def test_single_click(self, make_pulse_train):
        train = make_pulse_train(num_pulses=1, amplitude=0.8)
        envelope = compute_rms_envelope(train)
        pulses = detect_pulses(envelope, threshold=0.05, min_gap_frames=6)
        assert len(pulses) == 1

    def test_five_pulses(self, make_pulse_train):
        train = make_pulse_train(num_pulses=5, amplitude=0.8)
        envelope = compute_rms_envelope(train)
        pulses = detect_pulses(envelope, threshold=0.05, min_gap_frames=6)
        assert len(pulses) == 5

    def test_ten_pulses(self, make_pulse_train):
        train = make_pulse_train(num_pulses=10, amplitude=0.8)
        envelope = compute_rms_envelope(train)
        pulses = detect_pulses(envelope, threshold=0.05, min_gap_frames=6)
        assert len(pulses) == 10

    def test_low_amplitude_below_threshold_ignored(self, make_pulse_train):
        train = make_pulse_train(num_pulses=3, amplitude=0.01)
        envelope = compute_rms_envelope(train)
        pulses = detect_pulses(envelope, threshold=0.1, min_gap_frames=6)
        assert len(pulses) == 0

    def test_pulses_are_sorted(self, make_pulse_train):
        train = make_pulse_train(num_pulses=5, amplitude=0.8)
        envelope = compute_rms_envelope(train)
        pulses = detect_pulses(envelope, threshold=0.05, min_gap_frames=6)
        assert list(pulses) == sorted(pulses)
