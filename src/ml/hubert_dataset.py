"""Dataset builder for DistilHuBERT — produces raw waveforms."""

from pathlib import Path

import numpy as np
from datasets import ClassLabel, Dataset, DatasetDict

from src.audio.wav_io import auto_trim, load_wav
from src.ml.preprocessing import augment_audio, normalize_audio, pad_or_trim_audio

SAMPLE_RATE = 16000
TARGET_LENGTH = 32000  # 2 seconds at 16kHz


def build_hubert_dataset(
    data_dir: str | Path = "data/raw",
    test_size: float = 0.2,
    target_length: int = TARGET_LENGTH,
    augment_copies: int = 8,
) -> DatasetDict:
    """Build a HuggingFace DatasetDict with raw waveforms for HuBERT.

    Args:
        data_dir: Root directory containing digit_0/ through digit_9/ subdirs.
        test_size: Fraction of data to use for test split.
        target_length: Target audio length in samples.
        augment_copies: Number of augmented copies per original sample.

    Returns:
        DatasetDict with "train" and "test" splits containing
        "input_values" (raw waveform) and "label" columns.
    """
    data_dir = Path(data_dir)
    waveforms = []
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

            # Original
            waveforms.append(audio.tolist())
            labels.append(digit)

            # Augmented copies
            for _ in range(augment_copies):
                aug = augment_audio(audio)
                aug = pad_or_trim_audio(aug, target_length)
                waveforms.append(aug.tolist())
                labels.append(digit)

    dataset = Dataset.from_dict({
        "input_values": waveforms,
        "label": labels,
    })

    dataset = dataset.cast_column(
        "label", ClassLabel(num_classes=10, names=[str(i) for i in range(10)])
    )

    split = dataset.train_test_split(test_size=test_size, stratify_by_column="label", seed=42)
    return DatasetDict({"train": split["train"], "test": split["test"]})
