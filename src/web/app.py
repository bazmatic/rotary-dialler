"""Web app for rotary dial digit recognition — button-triggered recording."""

import numpy as np
from flask import Flask, jsonify, render_template_string

from src.audio.capture import AudioCapture
from src.audio.wav_io import auto_trim
from src.ml.inference import HuBERTClassifier, RotaryDialClassifier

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
            user-select: none;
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
            transition: all 0.3s ease;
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
        #current-digit.recording {
            color: #ff4444;
            text-shadow: 0 0 40px rgba(255, 68, 68, 0.3);
        }
        #number-display {
            font-size: 3rem;
            color: #ffaa00;
            margin-top: 1rem;
            letter-spacing: 0.2em;
            min-height: 4rem;
        }
        #confidence {
            font-size: 1rem;
            color: #666;
            margin-top: 0.5rem;
            min-height: 1.5rem;
        }
        #record-btn {
            margin-top: 2rem;
            padding: 1rem 3rem;
            font-size: 1.5rem;
            font-family: 'Courier New', monospace;
            background: #2a2a4e;
            color: #00ff88;
            border: 2px solid #00ff88;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s ease;
            letter-spacing: 0.1em;
        }
        #record-btn:hover {
            background: #3a3a5e;
        }
        #record-btn:active, #record-btn.active {
            background: #ff4444;
            border-color: #ff4444;
            color: white;
        }
        #record-btn:disabled {
            opacity: 0.3;
            cursor: not-allowed;
        }
        #clear-btn {
            margin-top: 1rem;
            padding: 0.5rem 1.5rem;
            font-size: 0.9rem;
            font-family: 'Courier New', monospace;
            background: transparent;
            color: #555;
            border: 1px solid #333;
            border-radius: 4px;
            cursor: pointer;
        }
        #clear-btn:hover { color: #888; border-color: #555; }
        #hint {
            position: fixed;
            bottom: 1rem;
            font-size: 0.8rem;
            color: #444;
        }
    </style>
</head>
<body>
    <h1>Rotary Dialler</h1>
    <div id="current-digit" class="fade">-</div>
    <div id="number-display"></div>
    <div id="confidence"></div>
    <button id="record-btn">DIAL</button>
    <button id="clear-btn">Clear</button>
    <div id="hint">Click DIAL (or press Space), then dial a digit on the phone</div>

    <script>
        const digitEl = document.getElementById('current-digit');
        const numberEl = document.getElementById('number-display');
        const confEl = document.getElementById('confidence');
        const btn = document.getElementById('record-btn');
        const clearBtn = document.getElementById('clear-btn');

        let currentNumber = '';
        let recording = false;

        async function record() {
            if (recording) return;
            recording = true;

            btn.disabled = true;
            btn.classList.add('active');
            btn.textContent = 'LISTENING...';
            digitEl.textContent = '...';
            digitEl.className = 'recording';
            confEl.textContent = '';

            try {
                const resp = await fetch('/api/record', { method: 'POST' });
                const data = await resp.json();

                digitEl.textContent = data.digit;
                digitEl.className = '';
                confEl.textContent = (data.confidence * 100).toFixed(0) + '% confidence';

                currentNumber += data.digit;
                numberEl.textContent = currentNumber;
            } catch (e) {
                digitEl.textContent = '?';
                digitEl.className = 'fade';
                confEl.textContent = 'Error';
            }

            btn.disabled = false;
            btn.classList.remove('active');
            btn.textContent = 'DIAL';
            recording = false;
        }

        btn.addEventListener('click', record);

        clearBtn.addEventListener('click', () => {
            currentNumber = '';
            numberEl.textContent = '';
            digitEl.textContent = '-';
            digitEl.className = 'fade';
            confEl.textContent = '';
        });

        document.addEventListener('keydown', (e) => {
            if (e.code === 'Space' && !recording) {
                e.preventDefault();
                record();
            }
        });
    </script>
</body>
</html>
"""


def create_app(model_path: str = "models/rotary-cnn/best_model.pt", model_type: str = "cnn", record_seconds: float = 3.0, debug: bool = False) -> Flask:
    app = Flask(__name__)

    if model_type == "hubert":
        classifier = HuBERTClassifier(model_path=model_path)
    else:
        classifier = RotaryDialClassifier(model_path=model_path)
    capture = AudioCapture(sample_rate=16000)

    @app.route("/")
    def index():
        return render_template_string(INDEX_HTML)

    @app.route("/api/record", methods=["POST"])
    def record():
        audio = capture.record(record_seconds)
        trimmed = auto_trim(audio, threshold=0.005, pad_samples=1600)

        if len(trimmed) == 0:
            trimmed = audio  # fallback to untrimmed if trim removes everything

        if debug:
            from src.audio.wav_io import save_wav
            import time
            debug_path = f"data/debug/live_{int(time.time())}.wav"
            save_wav(debug_path, trimmed, 16000)
            print(f"  DEBUG: saved {debug_path} ({len(trimmed)/16000:.2f}s)")

        digit, confidence = classifier.classify(trimmed)

        if debug:
            print(f"  DEBUG: predicted={digit} confidence={confidence:.2f}")

        return jsonify({
            "digit": digit,
            "confidence": round(confidence, 3),
        })

    return app


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Rotary dial web app")
    parser.add_argument(
        "--model-type", choices=["cnn", "hubert"], default="cnn",
        help="Model backend (cnn or hubert)",
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to trained model (auto-detected from model-type if not set)",
    )
    parser.add_argument("--port", type=int, default=8080, help="Port to serve on")
    parser.add_argument("--record-seconds", type=float, default=3.0, help="Recording duration per digit")
    parser.add_argument("--debug", action="store_true", help="Save live audio clips to data/debug/")
    args = parser.parse_args()

    if args.model_path is None:
        args.model_path = {
            "cnn": "models/rotary-cnn/best_model.pt",
            "hubert": "models/rotary-hubert/best_model.pt",
        }[args.model_type]

    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    app = create_app(model_path=args.model_path, model_type=args.model_type, record_seconds=args.record_seconds, debug=args.debug)
    if args.debug:
        print("DEBUG MODE: saving live clips to data/debug/")
    print(f"\nOpen http://localhost:{args.port} in your browser")
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
