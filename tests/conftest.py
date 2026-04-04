import numpy as np
import pytest

SAMPLE_RATE = 16000


def generate_click(duration_samples: int = 80, amplitude: float = 0.8) -> np.ndarray:
    """Generate a single click pulse (short burst of noise)."""
    click = amplitude * np.random.default_rng(42).uniform(-1, 1, duration_samples)
    # Apply envelope to make it click-like
    envelope = np.hanning(duration_samples)
    return (click * envelope).astype(np.float32)


def generate_silence(duration_seconds: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate silence."""
    return np.zeros(int(duration_seconds * sample_rate), dtype=np.float32)


def generate_pulse_train(
    num_pulses: int,
    pulse_interval_seconds: float = 0.1,
    click_duration_samples: int = 80,
    amplitude: float = 0.8,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a train of evenly spaced clicks simulating a rotary dial digit."""
    interval_samples = int(pulse_interval_seconds * sample_rate)
    total_samples = interval_samples * num_pulses
    audio = np.zeros(total_samples, dtype=np.float32)

    click = generate_click(click_duration_samples, amplitude)

    for i in range(num_pulses):
        start = i * interval_samples
        end = start + click_duration_samples
        audio[start:end] = click

    return audio


def generate_dialled_number(
    digits: list[int],
    pulse_interval_seconds: float = 0.1,
    inter_digit_silence_seconds: float = 0.8,
    amplitude: float = 0.8,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate audio for a sequence of dialled digits."""
    segments = []
    for i, digit in enumerate(digits):
        num_pulses = 10 if digit == 0 else digit
        train = generate_pulse_train(
            num_pulses, pulse_interval_seconds, amplitude=amplitude, sample_rate=sample_rate
        )
        segments.append(train)
        if i < len(digits) - 1:
            segments.append(generate_silence(inter_digit_silence_seconds, sample_rate))
    return np.concatenate(segments)


@pytest.fixture
def sample_rate() -> int:
    return SAMPLE_RATE


@pytest.fixture
def make_pulse_train():
    """Factory fixture for generating pulse trains."""
    return generate_pulse_train


@pytest.fixture
def make_dialled_number():
    """Factory fixture for generating dialled number audio."""
    return generate_dialled_number
