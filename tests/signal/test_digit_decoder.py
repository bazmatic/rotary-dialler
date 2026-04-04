import numpy as np

from src.signal.digit_decoder import DigitDecoder

SAMPLE_RATE = 16000


class TestDigitDecoder:
    def test_single_digit(self, make_pulse_train, sample_rate):
        audio = make_pulse_train(num_pulses=5, amplitude=0.8)
        # Add trailing silence so digit completes
        silence = np.zeros(int(0.8 * sample_rate), dtype=np.float32)
        audio = np.concatenate([audio, silence])

        decoder = DigitDecoder(
            sample_rate=sample_rate,
            threshold=0.05,
            digit_timeout_seconds=0.5,
        )
        digits = decoder.decode(audio)
        assert digits == [5]

    def test_digit_zero_is_ten_pulses(self, make_pulse_train, sample_rate):
        audio = make_pulse_train(num_pulses=10, amplitude=0.8)
        silence = np.zeros(int(0.8 * sample_rate), dtype=np.float32)
        audio = np.concatenate([audio, silence])

        decoder = DigitDecoder(
            sample_rate=sample_rate,
            threshold=0.05,
            digit_timeout_seconds=0.5,
        )
        digits = decoder.decode(audio)
        assert digits == [0]

    def test_multiple_digits(self, make_dialled_number, sample_rate):
        audio = make_dialled_number(digits=[1, 2, 3])
        silence = np.zeros(int(0.8 * sample_rate), dtype=np.float32)
        audio = np.concatenate([audio, silence])

        decoder = DigitDecoder(
            sample_rate=sample_rate,
            threshold=0.05,
            digit_timeout_seconds=0.5,
        )
        digits = decoder.decode(audio)
        assert digits == [1, 2, 3]

    def test_full_phone_number(self, make_dialled_number, sample_rate):
        audio = make_dialled_number(digits=[0, 2, 1, 5, 5, 5, 1, 2, 3, 4])
        silence = np.zeros(int(0.8 * sample_rate), dtype=np.float32)
        audio = np.concatenate([audio, silence])

        decoder = DigitDecoder(
            sample_rate=sample_rate,
            threshold=0.05,
            digit_timeout_seconds=0.5,
        )
        digits = decoder.decode(audio)
        assert digits == [0, 2, 1, 5, 5, 5, 1, 2, 3, 4]

    def test_silence_produces_no_digits(self, sample_rate):
        silence = np.zeros(SAMPLE_RATE * 3, dtype=np.float32)
        decoder = DigitDecoder(
            sample_rate=sample_rate,
            threshold=0.05,
            digit_timeout_seconds=0.5,
        )
        digits = decoder.decode(silence)
        assert digits == []

    def test_pulses_to_digit_mapping(self):
        assert DigitDecoder.pulses_to_digit(1) == 1
        assert DigitDecoder.pulses_to_digit(9) == 9
        assert DigitDecoder.pulses_to_digit(10) == 0
        assert DigitDecoder.pulses_to_digit(0) is None
        assert DigitDecoder.pulses_to_digit(11) is None
