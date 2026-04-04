import librosa
import numpy as np


def augment_audio(
    audio: np.ndarray,
    noise_factor: float = 0.005,
    shift_max: int = 1600,
    volume_range: tuple[float, float] = (0.8, 1.2),
) -> np.ndarray:
    """Apply random augmentations to audio: noise, time shift, volume.

    Args:
        audio: 1D float32 audio array.
        noise_factor: Amplitude of additive Gaussian noise.
        shift_max: Maximum samples to shift left/right.
        volume_range: (min, max) random volume multiplier.

    Returns:
        Augmented audio (same length as input).
    """
    rng = np.random.default_rng()
    result = audio.copy()

    # Random volume
    volume = rng.uniform(*volume_range)
    result = result * volume

    # Random time shift
    shift = rng.integers(-shift_max, shift_max)
    result = np.roll(result, shift)

    # Additive noise
    noise = rng.normal(0, noise_factor, len(result)).astype(np.float32)
    result = result + noise

    return result.astype(np.float32)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio to [-1, 1] range by peak amplitude."""
    peak = np.max(np.abs(audio))
    if peak < 1e-8:
        return audio
    return audio / peak


def pad_or_trim_audio(audio: np.ndarray, target_length: int = 32000) -> np.ndarray:
    """Pad with zeros or trim audio to exact target length.

    Args:
        audio: 1D float32 audio array.
        target_length: Desired number of samples (default 32000 = 2s at 16kHz).

    Returns:
        Audio array of exactly target_length samples.
    """
    if len(audio) >= target_length:
        return audio[:target_length]
    padding = target_length - len(audio)
    return np.pad(audio, (0, padding), mode="constant", constant_values=0.0).astype(np.float32)


def audio_to_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """Convert audio to a log-mel spectrogram.

    Args:
        audio: 1D float32 audio array.
        sample_rate: Audio sample rate.
        n_mels: Number of mel frequency bands.
        n_fft: FFT window size.
        hop_length: Hop length between frames.

    Returns:
        2D array of shape (n_mels, time_frames) — log-scaled mel spectrogram.
    """
    mel = librosa.feature.melspectrogram(
        y=audio.astype(np.float32),
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0)
    return log_mel
