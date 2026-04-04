from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 16000) -> None:
    """Save audio to a WAV file. Creates parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sample_rate, audio.astype(np.float32))


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file and return (audio, sample_rate).

    Audio is returned as float32 normalised to [-1, 1].
    """
    path = Path(path)
    sample_rate, audio = wavfile.read(str(path))

    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype != np.float32:
        audio = audio.astype(np.float32)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    return audio, sample_rate


def auto_trim(
    audio: np.ndarray,
    threshold: float = 0.01,
    frame_size: int = 160,
    pad_samples: int = 800,
) -> np.ndarray:
    """Trim leading and trailing silence from audio.

    Args:
        audio: 1D float32 audio array.
        threshold: RMS threshold below which a frame is considered silence.
        frame_size: Number of samples per analysis frame.
        pad_samples: Number of silent samples to keep around the signal.

    Returns:
        Trimmed audio array.
    """
    num_frames = len(audio) // frame_size
    if num_frames == 0:
        return np.array([], dtype=np.float32)

    rms = np.array(
        [
            np.sqrt(np.mean(audio[i * frame_size : (i + 1) * frame_size] ** 2))
            for i in range(num_frames)
        ]
    )

    active = np.where(rms > threshold)[0]
    if len(active) == 0:
        return np.array([], dtype=np.float32)

    start_sample = max(0, active[0] * frame_size - pad_samples)
    end_sample = min(len(audio), (active[-1] + 1) * frame_size + pad_samples)

    return audio[start_sample:end_sample]
