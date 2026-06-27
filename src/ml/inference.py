"""Inference module — supports both CNN and HuBERT backends."""

from pathlib import Path

import numpy as np
import torch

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

        from src.ml.model import RotaryDialCNN
        self.model = RotaryDialCNN(n_mels=n_mels, num_classes=10)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.model.eval()

    def classify(self, audio: np.ndarray) -> tuple[int, float]:
        """Classify a single audio clip."""
        audio = normalize_audio(audio)
        audio = pad_or_trim_audio(audio, TARGET_LENGTH)
        mel = audio_to_mel_spectrogram(audio, sample_rate=self.sample_rate, n_mels=self.n_mels)

        tensor = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1)
            confidence, predicted = probs.max(dim=-1)

        return predicted.item(), confidence.item()


class HuBERTClassifier:
    """Classify rotary dial audio using fine-tuned DistilHuBERT.

    Args:
        model_path: Path to saved model weights (.pt file).
        sample_rate: Expected audio sample rate.
        ensemble_runs: Number of noisy passes to average over.
        noise_factor: Amplitude of noise added per ensemble run.
    """

    def __init__(
        self,
        model_path: str | Path = "models/rotary-hubert/best_model.pt",
        sample_rate: int = 16000,
        ensemble_runs: int = 10,
        noise_factor: float = 0.003,
    ):
        self.sample_rate = sample_rate
        self.ensemble_runs = ensemble_runs
        self.noise_factor = noise_factor

        from src.ml.hubert_model import RotaryDialHuBERT
        self.model = RotaryDialHuBERT(num_classes=10)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        self.model.eval()

    def classify(self, audio: np.ndarray) -> tuple[int, float]:
        """Classify a single audio clip using ensemble averaging.

        Runs the model multiple times with slight noise perturbations
        and averages the softmax probabilities for a more robust prediction.
        """
        audio = normalize_audio(audio)
        audio = pad_or_trim_audio(audio, TARGET_LENGTH)

        avg_probs = torch.zeros(10)

        with torch.no_grad():
            for i in range(self.ensemble_runs):
                if i == 0:
                    noisy = audio
                else:
                    noise = np.random.default_rng().normal(0, self.noise_factor, len(audio)).astype(np.float32)
                    noisy = audio + noise

                tensor = torch.tensor(noisy, dtype=torch.float32).unsqueeze(0)
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                avg_probs += probs

        avg_probs /= self.ensemble_runs
        confidence, predicted = avg_probs.max(dim=0)

        return predicted.item(), confidence.item()
