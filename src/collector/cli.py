import sys
from pathlib import Path

import numpy as np

from src.audio.capture import AudioCapture
from src.audio.wav_io import auto_trim, load_wav, save_wav


class DataCollector:
    """Manages recording and storing labelled audio samples."""

    def __init__(self, data_dir: str | Path = "data/raw", sample_rate: int = 16000):
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate

    def get_next_sample_path(self, digit: int) -> Path:
        """Get the path for the next sample of a given digit."""
        digit_dir = self.data_dir / f"digit_{digit}"
        digit_dir.mkdir(parents=True, exist_ok=True)

        existing = sorted(digit_dir.glob("sample_*.wav"))
        next_num = len(existing) + 1
        return digit_dir / f"sample_{next_num:03d}.wav"

    def save_sample(
        self, digit: int, audio: np.ndarray, trim: bool = True
    ) -> Path:
        """Save a recorded audio sample."""
        if trim:
            audio = auto_trim(audio)

        path = self.get_next_sample_path(digit)
        save_wav(path, audio, self.sample_rate)
        return path

    def get_sample_counts(self) -> dict[int, int]:
        """Get the number of recorded samples per digit."""
        counts = {}
        for digit in range(10):
            digit_dir = self.data_dir / f"digit_{digit}"
            if digit_dir.exists():
                counts[digit] = len(list(digit_dir.glob("*.wav")))
            else:
                counts[digit] = 0
        return counts

    def guided_sequence(self, samples_per_digit: int = 20) -> list[int]:
        """Generate a guided recording sequence.

        Cycles through 0-9 repeatedly rather than grouping by digit,
        so background noise doesn't correlate with any particular digit.
        """
        sequence = []
        for _ in range(samples_per_digit):
            sequence.extend(range(10))
        return sequence

    def print_status(self) -> None:
        """Print current sample counts."""
        counts = self.get_sample_counts()
        print("\nSamples collected:")
        for digit in range(10):
            bar = "#" * counts[digit]
            print(f"  Digit {digit}: {counts[digit]:3d} {bar}")
        print()


def main() -> None:
    """CLI entry point for data collection."""
    import argparse

    parser = argparse.ArgumentParser(description="Collect rotary dial audio samples")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/raw"), help="Directory to store samples"
    )
    parser.add_argument(
        "--samples-per-digit", type=int, default=20, help="Samples per digit in guided mode"
    )
    parser.add_argument(
        "--mode",
        choices=["guided", "free"],
        default="guided",
        help="Collection mode",
    )
    parser.add_argument(
        "--record-seconds",
        type=float,
        default=5.0,
        help="Max seconds to record per sample",
    )
    args = parser.parse_args()

    collector = DataCollector(data_dir=args.data_dir)
    capture = AudioCapture()

    collector.print_status()

    if args.mode == "guided":
        sequence = collector.guided_sequence(args.samples_per_digit)
        for i, digit in enumerate(sequence):
            print(f"[{i + 1}/{len(sequence)}] Dial digit {digit}")
            input("  Press Enter when ready to record...")
            print("  Recording... (dial now)")
            audio = capture.record(args.record_seconds)
            path = collector.save_sample(digit, audio)
            print(f"  Saved to {path}")

            response = input("  Play back? [y/N] ").strip().lower()
            if response == "y":
                import sounddevice as sd
                loaded, sr = load_wav(path)
                sd.play(loaded, sr)
                sd.wait()

            collector.print_status()

    elif args.mode == "free":
        while True:
            digit_str = input("Enter digit to record (0-9) or 'q' to quit: ").strip()
            if digit_str.lower() == "q":
                break
            if not digit_str.isdigit() or int(digit_str) > 9:
                print("  Invalid digit. Enter 0-9.")
                continue

            digit = int(digit_str)
            input("  Press Enter when ready to record...")
            print("  Recording... (dial now)")
            audio = capture.record(args.record_seconds)
            path = collector.save_sample(digit, audio)
            print(f"  Saved to {path}")

            response = input("  Play back? [y/N] ").strip().lower()
            if response == "y":
                import sounddevice as sd
                loaded, sr = load_wav(path)
                sd.play(loaded, sr)
                sd.wait()

            collector.print_status()

    print("Done! Final counts:")
    collector.print_status()
