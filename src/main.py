import argparse
import sys
import time

import numpy as np

from src.audio.capture import AudioCapture
from src.signal.digit_decoder import DigitDecoder
from src.signal.envelope import compute_rms_envelope
from src.signal.pulse_detector import detect_pulses


class RealtimeDialReader:
    """Real-time rotary dial digit recognition from a microphone."""

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.1,
        min_gap_seconds: float = 0.05,
        digit_timeout_seconds: float = 0.5,
        number_timeout_seconds: float = 2.0,
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_gap_seconds = min_gap_seconds
        self.digit_timeout_seconds = digit_timeout_seconds
        self.number_timeout_seconds = number_timeout_seconds

        self.capture = AudioCapture(sample_rate=sample_rate, chunk_seconds=0.05)

        # State
        self._audio_buffer: list[np.ndarray] = []
        self._current_digits: list[int] = []
        self._last_pulse_time: float = 0.0
        self._last_digit_time: float = 0.0
        self._pulse_count: int = 0
        self._in_digit: bool = False

    def calibrate(self) -> None:
        """Interactive calibration: ask user to dial a known digit."""
        print("=== Calibration ===")
        print("Dial digit 5 (five clicks). Press Enter when ready.")
        input()
        print("Recording for 5 seconds... Dial now!")
        audio = self.capture.record(5.0)

        envelope = compute_rms_envelope(audio)
        if len(envelope) == 0 or np.max(envelope) < 0.001:
            print("No audio detected. Check your microphone.")
            return

        # Set threshold to 30% of peak envelope value
        peak = np.max(envelope)
        self.threshold = peak * 0.3
        print(f"Calibrated threshold: {self.threshold:.4f}")

        # Verify by decoding
        decoder = DigitDecoder(
            sample_rate=self.sample_rate,
            threshold=self.threshold,
            digit_timeout_seconds=self.digit_timeout_seconds,
        )
        digits = decoder.decode(audio)
        if digits == [5]:
            print("Calibration successful! Detected digit 5.")
        else:
            print(f"Warning: detected {digits} instead of [5]. You may want to recalibrate.")
        print()

    def run(self) -> None:
        """Main recognition loop. Prints digits as they are detected."""
        print("Listening for rotary dial... (Ctrl+C to stop)")
        print(f"Threshold: {self.threshold:.4f}")
        print()

        decoder = DigitDecoder(
            sample_rate=self.sample_rate,
            threshold=self.threshold,
            min_gap_seconds=self.min_gap_seconds,
            digit_timeout_seconds=self.digit_timeout_seconds,
        )

        buffer_seconds = 3.0
        max_buffer_samples = int(buffer_seconds * self.sample_rate)
        audio_buffer = np.array([], dtype=np.float32)
        last_output_digits: list[int] = []
        last_activity_time = time.time()
        number_complete = False

        try:
            for chunk in self.capture.stream():
                audio_buffer = np.concatenate([audio_buffer, chunk])

                # Keep buffer from growing unbounded
                if len(audio_buffer) > max_buffer_samples:
                    audio_buffer = audio_buffer[-max_buffer_samples:]

                # Decode current buffer
                digits = decoder.decode(audio_buffer)

                # Print new digits
                if len(digits) > len(last_output_digits):
                    new_digits = digits[len(last_output_digits):]
                    for d in new_digits:
                        print(d, end="", flush=True)
                    last_output_digits = digits
                    last_activity_time = time.time()
                    number_complete = False

                # Check for number-complete timeout
                if (
                    last_output_digits
                    and not number_complete
                    and time.time() - last_activity_time > self.number_timeout_seconds
                ):
                    number_str = "".join(str(d) for d in last_output_digits)
                    print(f"\n  >> Number dialled: {number_str}")
                    print()
                    last_output_digits = []
                    audio_buffer = np.array([], dtype=np.float32)
                    number_complete = True

        except KeyboardInterrupt:
            if last_output_digits:
                number_str = "".join(str(d) for d in last_output_digits)
                print(f"\n  >> Number dialled: {number_str}")
            print("\nStopped.")

    def run_ml(self, model_path: str) -> None:
        """Main recognition loop using ML backend."""
        from src.ml.inference import RotaryDialClassifier

        print("Loading ML model...")
        classifier = RotaryDialClassifier(model_path=model_path)
        print("Listening for rotary dial (ML backend)... (Ctrl+C to stop)")
        print()

        buffer_seconds = 3.0
        max_buffer_samples = int(buffer_seconds * self.sample_rate)
        audio_buffer = np.array([], dtype=np.float32)
        digits: list[int] = []
        last_activity_time = time.time()
        silence_frames = 0
        activity_frames = 0
        digit_pending = False

        try:
            for chunk in self.capture.stream():
                audio_buffer = np.concatenate([audio_buffer, chunk])
                rms = np.sqrt(np.mean(chunk**2))

                if rms > self.threshold:
                    activity_frames += 1
                    silence_frames = 0
                    digit_pending = True
                else:
                    silence_frames += 1

                # Digit complete: had activity, now silence for digit_timeout
                silence_seconds = silence_frames * 0.05  # chunk_seconds
                if digit_pending and silence_seconds > self.digit_timeout_seconds:
                    # Classify the buffered audio
                    digit, confidence = classifier.classify(audio_buffer)
                    print(f"{digit}", end="", flush=True)
                    digits.append(digit)
                    last_activity_time = time.time()

                    # Reset for next digit
                    audio_buffer = np.array([], dtype=np.float32)
                    digit_pending = False
                    activity_frames = 0
                    silence_frames = 0

                # Number complete timeout
                if (
                    digits
                    and time.time() - last_activity_time > self.number_timeout_seconds
                ):
                    number_str = "".join(str(d) for d in digits)
                    print(f"\n  >> Number dialled: {number_str}")
                    print()
                    digits = []

                # Keep buffer bounded
                if len(audio_buffer) > max_buffer_samples:
                    audio_buffer = audio_buffer[-max_buffer_samples:]

        except KeyboardInterrupt:
            if digits:
                number_str = "".join(str(d) for d in digits)
                print(f"\n  >> Number dialled: {number_str}")
            print("\nStopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time rotary dial digit recognition")
    parser.add_argument(
        "--backend",
        choices=["signal", "ml"],
        default="signal",
        help="Classification backend",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/rotary-cnn/best_model.pt",
        help="Path to trained model (for --backend ml)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Pulse detection threshold (use --calibrate to auto-set)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run calibration before listening",
    )
    parser.add_argument(
        "--digit-timeout",
        type=float,
        default=0.5,
        help="Seconds of silence to finalise a digit",
    )
    parser.add_argument(
        "--number-timeout",
        type=float,
        default=2.0,
        help="Seconds of silence to finalise a number",
    )
    args = parser.parse_args()

    reader = RealtimeDialReader(
        threshold=args.threshold,
        digit_timeout_seconds=args.digit_timeout,
        number_timeout_seconds=args.number_timeout,
    )

    if args.calibrate:
        reader.calibrate()

    if args.backend == "ml":
        reader.run_ml(args.model_path)
    else:
        reader.run()
