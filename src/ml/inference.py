from pathlib import Path

import numpy as np
import torch

from src.ml.model import RotaryDialCNN
from src.ml.preprocessing import audio_to_mel_spectrogram, normalize_audio, pad_or_trim_audio

TARGET_LENGTH = 32000  # 2 seconds at 16kHz


class RotaryDialClassifier:
    """Classify rotary dial audio using the trained CNN.

    Args:
        model_path: Path to saved model weights (.pt file).
        n_mels: Number of mel bands (must match training).
        sample_rate: Expected audio sample rate.
    """

    def __init__(
        self,
        model_path: str | Path = "models/rotary-cnn/best_model.pt",
        n_mels: int = 128,
        sample_rate: int = 16000,
    ):
        self.n_mels = n_mels
        self.sample_rate = sample_rate

        self.model = RotaryDialCNN(n_mels=n_mels, num_classes=10)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.model.eval()

    def classify(self, audio: np.ndarray) -> tuple[int, float]:
        """Classify a single audio clip.

        Args:
            audio: 1D float32 audio array (any length).

        Returns:
            Tuple of (predicted_digit, confidence) where confidence is 0-1.
        """
        audio = normalize_audio(audio)
        audio = pad_or_trim_audio(audio, TARGET_LENGTH)
        mel = audio_to_mel_spectrogram(audio, sample_rate=self.sample_rate, n_mels=self.n_mels)

        # Shape: (1, 1, n_mels, time)
        tensor = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1)
            confidence, predicted = probs.max(dim=-1)

        return predicted.item(), confidence.item()
