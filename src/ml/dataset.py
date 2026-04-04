from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, ClassLabel, Features, Sequence, Value

from src.audio.wav_io import auto_trim, load_wav
from src.ml.preprocessing import (
    audio_to_mel_spectrogram,
    augment_audio,
    normalize_audio,
    pad_or_trim_audio,
)

SAMPLE_RATE = 16000
TARGET_LENGTH = 32000  # 2 seconds at 16kHz


def build_dataset(
    data_dir: str | Path = "data/raw",
    test_size: float = 0.2,
    target_length: int = TARGET_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = 128,
    augment_copies: int = 8,
) -> DatasetDict:
    """Build a HuggingFace DatasetDict from recorded WAV files.

    Loads all WAV files from data_dir/digit_N/ directories, converts to
    mel spectrograms, and splits into train/test sets. Each original sample
    also gets augmented copies (noise, time shift, volume variation).

    Args:
        data_dir: Root directory containing digit_0/ through digit_9/ subdirs.
        test_size: Fraction of data to use for test split.
        target_length: Target audio length in samples (padded or trimmed).
        sample_rate: Expected sample rate of WAV files.
        n_mels: Number of mel frequency bands.
        augment_copies: Number of augmented copies per original sample.

    Returns:
        DatasetDict with "train" and "test" splits, each containing
        "mel_spectrogram" and "label" columns.
    """
    data_dir = Path(data_dir)
    spectrograms = []
    labels = []

    for digit in range(10):
        digit_dir = data_dir / f"digit_{digit}"
        if not digit_dir.exists():
            continue

        for wav_path in sorted(digit_dir.glob("*.wav")):
            audio, sr = load_wav(wav_path)
            audio = auto_trim(audio, threshold=0.005, pad_samples=1600)
            if len(audio) == 0:
                continue
            audio = normalize_audio(audio)
            audio = pad_or_trim_audio(audio, target_length)

            # Original sample
            mel = audio_to_mel_spectrogram(audio, sample_rate=sample_rate, n_mels=n_mels)
            spectrograms.append(mel.tolist())
            labels.append(digit)

            # Augmented copies
            for _ in range(augment_copies):
                aug_audio = augment_audio(audio)
                aug_mel = audio_to_mel_spectrogram(aug_audio, sample_rate=sample_rate, n_mels=n_mels)
                spectrograms.append(aug_mel.tolist())
                labels.append(digit)

    dataset = Dataset.from_dict({
        "mel_spectrogram": spectrograms,
        "label": labels,
    })

    # Cast label column to ClassLabel so stratified splitting works
    dataset = dataset.cast_column("label", ClassLabel(num_classes=10, names=[str(i) for i in range(10)]))

    split = dataset.train_test_split(test_size=test_size, stratify_by_column="label", seed=42)
    return DatasetDict({"train": split["train"], "test": split["test"]})
