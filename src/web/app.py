"""Web app for real-time rotary dial digit recognition."""

import threading
import time

import numpy as np
from flask import Flask, jsonify, render_template_string

from src.audio.capture import AudioCapture
from src.ml.inference import RotaryDialClassifier

INDEX_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Rotary Dialler</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            background: #1a1a2e;
            color: #e0e0e0;
            font-family: 'Courier New', monospace;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 100vh;
        }
        h1 {
            font-size: 1.5rem;
            color: #8888aa;
            margin-bottom: 2rem;
            letter-spacing: 0.3em;
            text-transform: uppercase;
        }
        #current-digit {
            font-size: 20rem;
            font-weight: bold;
            color: #00ff88;
            text-shadow: 0 0 40px rgba(0, 255, 136, 0.3);
            transition: all 0.15s ease;
            line-height: 1;
            min-height: 22rem;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        #current-digit.fade {
            color: #335544;
            text-shadow: none;
        }
        #number-display {
            font-size: 3rem;
            color: #ffaa00;
            margin-top: 2rem;
            letter-spacing: 0.2em;
            min-height: 4rem;
        }
        #confidence {
            font-size: 1rem;
            color: #666;
            margin-top: 1rem;
        }
        #status {
            position: fixed;
            bottom: 1rem;
            font-size: 0.8rem;
            color: #444;
        }
        #status.listening { color: #00ff88; }
        #status.error { color: #ff4444; }
    </style>
</head>
<body>
    <h1>Rotary Dialler</h1>
    <div id="current-digit" class="fade">-</div>
    <div id="number-display"></div>
    <div id="confidence"></div>
    <div id="status">Connecting...</div>

    <script>
        const digitEl = document.getElementById('current-digit');
        const numberEl = document.getElementById('number-display');
        const confEl = document.getElementById('confidence');
        const statusEl = document.getElementById('status');

        let currentNumber = '';
        let fadeTimeout = null;
        let numberTimeout = null;

        async function poll() {
            try {
                const resp = await fetch('/api/state');
                const data = await resp.json();

                statusEl.textContent = 'Listening...';
                statusEl.className = 'listening';

                if (data.new_digit !== null) {
                    // New digit detected
                    digitEl.textContent = data.new_digit;
                    digitEl.className = '';
                    confEl.textContent = (data.confidence * 100).toFixed(0) + '% confidence';

                    currentNumber += data.new_digit;
                    numberEl.textContent = currentNumber;

                    // Fade the big digit after 2s
                    clearTimeout(fadeTimeout);
                    fadeTimeout = setTimeout(() => {
                        digitEl.className = 'fade';
                        confEl.textContent = '';
                    }, 2000);

                    // Clear number after 4s of no activity
                    clearTimeout(numberTimeout);
                    numberTimeout = setTimeout(() => {
                        currentNumber = '';
                        numberEl.textContent = '';
                    }, 4000);
                }
            } catch (e) {
                statusEl.textContent = 'Connection lost';
                statusEl.className = 'error';
            }
            setTimeout(poll, 200);
        }

        poll();
    </script>
</body>
</html>
"""


class DialListener:
    """Background thread that listens for rotary dial sounds and classifies them."""

    def __init__(self, model_path: str, threshold: float = 0.01, digit_timeout: float = 0.5):
        self.classifier = RotaryDialClassifier(model_path=model_path)
        self.capture = AudioCapture(sample_rate=16000, chunk_seconds=0.05)
        self.threshold = threshold
        self.digit_timeout = digit_timeout

        self._latest_digit: int | None = None
        self._latest_confidence: float = 0.0
        self._consumed = True
        self._lock = threading.Lock()
        self._running = False

    def start(self) -> None:
        self._running = True
        thread = threading.Thread(target=self._listen_loop, daemon=True)
        thread.start()

    def stop(self) -> None:
        self._running = False

    def get_new_digit(self) -> tuple[int | None, float]:
        """Get the latest digit if not yet consumed. Returns (digit, confidence) or (None, 0)."""
        with self._lock:
            if self._consumed:
                return None, 0.0
            self._consumed = True
            return self._latest_digit, self._latest_confidence

    def _listen_loop(self) -> None:
        audio_buffer = np.array([], dtype=np.float32)
        silence_frames = 0
        digit_pending = False
        max_buffer = int(3.0 * 16000)

        for chunk in self.capture.stream():
            if not self._running:
                break

            audio_buffer = np.concatenate([audio_buffer, chunk])
            rms = np.sqrt(np.mean(chunk**2))

            if rms > self.threshold:
                silence_frames = 0
                digit_pending = True
            else:
                silence_frames += 1

            silence_seconds = silence_frames * 0.05
            if digit_pending and silence_seconds > self.digit_timeout:
                digit, confidence = self.classifier.classify(audio_buffer)
                with self._lock:
                    self._latest_digit = digit
                    self._latest_confidence = confidence
                    self._consumed = False

                audio_buffer = np.array([], dtype=np.float32)
                digit_pending = False
                silence_frames = 0

            if len(audio_buffer) > max_buffer:
                audio_buffer = audio_buffer[-max_buffer:]


def create_app(model_path: str = "models/rotary-cnn/best_model.pt", threshold: float = 0.01) -> Flask:
    app = Flask(__name__)
    listener = DialListener(model_path=model_path, threshold=threshold)
    listener.start()

    @app.route("/")
    def index():
        return render_template_string(INDEX_HTML)

    @app.route("/api/state")
    def state():
        digit, confidence = listener.get_new_digit()
        return jsonify({
            "new_digit": digit,
            "confidence": round(confidence, 3),
        })

    return app


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Rotary dial web app")
    parser.add_argument(
        "--model-path", type=str, default="models/rotary-cnn/best_model.pt",
        help="Path to trained model",
    )
    parser.add_argument("--port", type=int, default=5000, help="Port to serve on")
    parser.add_argument("--threshold", type=float, default=0.01, help="Audio activity threshold")
    args = parser.parse_args()

    app = create_app(model_path=args.model_path, threshold=args.threshold)
    print(f"\nOpen http://localhost:{args.port} in your browser")
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
