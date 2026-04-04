from collections.abc import Generator

import numpy as np
import sounddevice as sd


class AudioCapture:
    """Capture audio from a microphone in chunks.

    Usage:
        capture = AudioCapture(sample_rate=16000, chunk_seconds=0.1)
        for chunk in capture.stream():
            process(chunk)
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_seconds: float = 0.1,
        device: int | str | None = None,
    ):
        self.sample_rate = sample_rate
        self.chunk_samples = int(chunk_seconds * sample_rate)
        self.device = device

    def stream(self) -> Generator[np.ndarray, None, None]:
        """Yield audio chunks from the microphone.

        Each chunk is a 1D float32 array of length chunk_samples.
        """
        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_samples,
            device=self.device,
        ) as mic:
            while True:
                data, overflowed = mic.read(self.chunk_samples)
                yield data.flatten()

    def record(self, duration_seconds: float) -> np.ndarray:
        """Record a fixed duration of audio.

        Args:
            duration_seconds: How long to record.

        Returns:
            1D float32 audio array.
        """
        num_samples = int(duration_seconds * self.sample_rate)
        audio = sd.rec(
            num_samples,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
        )
        sd.wait()
        return audio.flatten()
