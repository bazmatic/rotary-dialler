import numpy as np


def compute_rms_envelope(
    audio: np.ndarray, window_size: int = 160, hop_size: int = 80
) -> np.ndarray:
    """Compute the RMS amplitude envelope of an audio signal.

    Args:
        audio: 1D float32 audio array.
        window_size: Number of samples per RMS window.
        hop_size: Number of samples to advance between windows.

    Returns:
        1D array of RMS values, one per window position.
    """
    num_frames = (len(audio) - window_size) // hop_size + 1
    envelope = np.empty(num_frames, dtype=np.float32)

    for i in range(num_frames):
        start = i * hop_size
        frame = audio[start : start + window_size]
        envelope[i] = np.sqrt(np.mean(frame**2))

    return envelope
