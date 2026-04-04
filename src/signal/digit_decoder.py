import numpy as np

from src.signal.envelope import compute_rms_envelope
from src.signal.pulse_detector import detect_pulses


class DigitDecoder:
    """Decode rotary dial audio into a sequence of digits.

    Processes a complete audio buffer: detects pulses, groups them by
    silence gaps, and maps pulse counts to digits.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.1,
        min_gap_seconds: float = 0.05,
        digit_timeout_seconds: float = 0.5,
        window_size: int = 160,
        hop_size: int = 80,
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.window_size = window_size
        self.hop_size = hop_size

        # Convert time-based params to frame counts
        seconds_per_frame = hop_size / sample_rate
        self.min_gap_frames = max(1, int(min_gap_seconds / seconds_per_frame))
        self.digit_timeout_frames = int(digit_timeout_seconds / seconds_per_frame)

    @staticmethod
    def pulses_to_digit(pulse_count: int) -> int | None:
        """Convert a pulse count to a digit. Returns None if invalid."""
        if pulse_count == 10:
            return 0
        if 1 <= pulse_count <= 9:
            return pulse_count
        return None

    def decode(self, audio: np.ndarray) -> list[int]:
        """Decode an audio buffer into a list of dialled digits.

        Args:
            audio: 1D float32 audio array.

        Returns:
            List of recognised digits (0-9).
        """
        envelope = compute_rms_envelope(audio, self.window_size, self.hop_size)
        pulse_frames = detect_pulses(envelope, self.threshold, self.min_gap_frames)

        if len(pulse_frames) == 0:
            return []

        # Group pulses into digits based on gaps
        groups: list[list[int]] = [[pulse_frames[0]]]
        for frame in pulse_frames[1:]:
            if frame - groups[-1][-1] >= self.digit_timeout_frames:
                groups.append([frame])
            else:
                groups[-1].append(frame)

        # Map each group's pulse count to a digit
        digits = []
        for group in groups:
            digit = self.pulses_to_digit(len(group))
            if digit is not None:
                digits.append(digit)

        return digits
