import numpy as np


def detect_pulses(
    envelope: np.ndarray, threshold: float = 0.1, min_gap_frames: int = 6
) -> np.ndarray:
    """Detect pulse events in an RMS envelope.

    Finds frames where the envelope exceeds the threshold, then applies
    debouncing: within each contiguous above-threshold region, only the
    peak frame is kept. Pulses closer than min_gap_frames are merged.

    Args:
        envelope: 1D RMS envelope array.
        threshold: Minimum RMS to consider a pulse.
        min_gap_frames: Minimum frames between distinct pulses (debounce).

    Returns:
        1D array of frame indices where pulses were detected.
    """
    above = envelope > threshold
    if not np.any(above):
        return np.array([], dtype=np.int64)

    # Find contiguous regions above threshold
    diff = np.diff(above.astype(np.int8), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    # Pick peak frame within each region
    peaks = []
    for start, end in zip(starts, ends):
        region = envelope[start:end]
        peak_frame = start + np.argmax(region)
        peaks.append(peak_frame)

    if len(peaks) == 0:
        return np.array([], dtype=np.int64)

    # Debounce: merge peaks closer than min_gap_frames
    merged = [peaks[0]]
    for peak in peaks[1:]:
        if peak - merged[-1] >= min_gap_frames:
            merged.append(peak)
        else:
            # Keep the louder one
            if envelope[peak] > envelope[merged[-1]]:
                merged[-1] = peak

    return np.array(merged, dtype=np.int64)
