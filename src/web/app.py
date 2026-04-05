"""Web app for rotary dial digit recognition — button-triggered recording with feedback."""

import time

import numpy as np
from flask import Flask, jsonify, render_template_string, request

from src.audio.capture import AudioCapture
from src.audio.wav_io import auto_trim, save_wav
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
        #current-digit.correct {
            color: #00ff88;
        }
        #current-digit.wrong {
            color: #ff8800;
            text-shadow: 0 0 40px rgba(255, 136, 0, 0.3);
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
        #record-btn:hover { background: #3a3a5e; }
        #record-btn:active, #record-btn.active {
            background: #ff4444;
            border-color: #ff4444;
            color: white;
        }
        #record-btn:disabled { opacity: 0.3; cursor: not-allowed; }
        #feedback {
            margin-top: 1.5rem;
            display: none;
            flex-direction: column;
            align-items: center;
            gap: 0.5rem;
        }
        #feedback.show { display: flex; }
        #feedback-label {
            font-size: 0.9rem;
            color: #888;
            margin-bottom: 0.3rem;
        }
        .numpad {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.4rem;
            width: 200px;
        }
        .fb-btn {
            padding: 0.7rem;
            font-size: 1.3rem;
            font-family: 'Courier New', monospace;
            background: #2a2a4e;
            color: #aaa;
            border: 1px solid #444;
            border-radius: 6px;
            cursor: pointer;
            text-align: center;
        }
        .fb-btn:hover { background: #3a3a5e; color: #fff; border-color: #666; }
        .fb-btn.correct-btn { border-color: #00ff88; color: #00ff88; grid-column: span 2; }
        .fb-btn.correct-btn:hover { background: #00ff88; color: #1a1a2e; }
        .fb-btn.bad-btn { border-color: #ff4444; color: #ff4444; }
        .fb-btn.bad-btn:hover { background: #ff4444; color: white; }
        #feedback-status {
            font-size: 0.8rem;
            color: #555;
            margin-top: 0.3rem;
            min-height: 1.2rem;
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
    <div id="feedback">
        <div id="feedback-label">What did you actually dial?</div>
        <div class="numpad">
            <button class="fb-btn" data-value="1">1</button>
            <button class="fb-btn" data-value="2">2</button>
            <button class="fb-btn" data-value="3">3</button>
            <button class="fb-btn" data-value="4">4</button>
            <button class="fb-btn" data-value="5">5</button>
            <button class="fb-btn" data-value="6">6</button>
            <button class="fb-btn" data-value="7">7</button>
            <button class="fb-btn" data-value="8">8</button>
            <button class="fb-btn" data-value="9">9</button>
            <button class="fb-btn correct-btn" data-value="correct">&#10003;</button>
            <button class="fb-btn" data-value="0">0</button>
            <button class="fb-btn bad-btn" data-value="bad">&#10007;</button>
        </div>
        <div id="feedback-status"></div>
    </div>
    <button id="clear-btn">Clear</button>
    <div id="hint">Click DIAL (or press Space), then dial a digit on the phone</div>

    <script>
        const digitEl = document.getElementById('current-digit');
        const numberEl = document.getElementById('number-display');
        const confEl = document.getElementById('confidence');
        const btn = document.getElementById('record-btn');
        const clearBtn = document.getElementById('clear-btn');
        const feedbackEl = document.getElementById('feedback');
        const feedbackStatus = document.getElementById('feedback-status');

        let currentNumber = '';
        let recording = false;
        let lastRecordId = null;
        let lastPredicted = null;

        async function record() {
            if (recording) return;
            recording = true;

            btn.disabled = true;
            btn.classList.add('active');
            btn.textContent = 'LISTENING...';
            digitEl.textContent = '...';
            digitEl.className = 'recording';
            confEl.textContent = '';
            feedbackEl.classList.remove('show');
            feedbackStatus.textContent = '';

            try {
                const resp = await fetch('/api/record', { method: 'POST' });
                const data = await resp.json();

                digitEl.textContent = data.digit;
                digitEl.className = '';
                confEl.textContent = (data.confidence * 100).toFixed(0) + '% confidence';

                lastRecordId = data.record_id;
                lastPredicted = data.digit;

                currentNumber += data.digit;
                numberEl.textContent = currentNumber;

                // Show feedback buttons
                feedbackEl.classList.add('show');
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

        feedbackEl.addEventListener('click', async (e) => {
            const btn = e.target.closest('.fb-btn');
            if (!btn || !lastRecordId) return;

            const value = btn.dataset.value;
            let label;

            if (value === 'correct') {
                label = lastPredicted;
                digitEl.className = 'correct';
            } else if (value === 'bad') {
                label = 'bad';
            } else {
                label = parseInt(value);
                // Fix the accumulated number
                currentNumber = currentNumber.slice(0, -1) + value;
                numberEl.textContent = currentNumber;
                digitEl.textContent = value;
                digitEl.className = 'wrong';
            }

            try {
                const resp = await fetch('/api/feedback', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ record_id: lastRecordId, label: label }),
                });
                const data = await resp.json();
                feedbackStatus.textContent = data.message;
            } catch (e) {
                feedbackStatus.textContent = 'Error saving feedback';
            }

            feedbackEl.classList.remove('show');
            lastRecordId = null;
        });

        btn.addEventListener('click', record);

        clearBtn.addEventListener('click', () => {
            currentNumber = '';
            numberEl.textContent = '';
            digitEl.textContent = '-';
            digitEl.className = 'fade';
            confEl.textContent = '';
            feedbackEl.classList.remove('show');
            feedbackStatus.textContent = '';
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

    # Store recordings temporarily keyed by record_id
    pending_recordings: dict[str, np.ndarray] = {}

    @app.route("/")
    def index():
        return render_template_string(INDEX_HTML)

    @app.route("/api/record", methods=["POST"])
    def record():
        audio = capture.record(record_seconds)
        trimmed = auto_trim(audio, threshold=0.005, pad_samples=1600)

        if len(trimmed) == 0:
            trimmed = audio

        digit, confidence = classifier.classify(trimmed)

        # Store recording for potential feedback
        record_id = str(int(time.time() * 1000))
        pending_recordings[record_id] = trimmed

        # Keep only last 20 recordings in memory
        if len(pending_recordings) > 20:
            oldest = list(pending_recordings.keys())[0]
            del pending_recordings[oldest]

        if debug:
            print(f"  [{record_id}] predicted={digit} confidence={confidence:.2f} duration={len(trimmed)/16000:.2f}s")

        return jsonify({
            "digit": digit,
            "confidence": round(confidence, 3),
            "record_id": record_id,
        })

    @app.route("/api/feedback", methods=["POST"])
    def feedback():
        data = request.get_json()
        record_id = data.get("record_id")
        label = data.get("label")

        if record_id not in pending_recordings:
            return jsonify({"message": "Recording expired"}), 404

        audio = pending_recordings.pop(record_id)

        if label == "bad":
            if debug:
                print(f"  [{record_id}] DISCARDED (bad data)")
            return jsonify({"message": "Discarded"})

        # Save to training data
        digit = int(label)
        from src.collector.cli import DataCollector
        collector = DataCollector(data_dir="data/raw", sample_rate=16000)
        path = collector.get_next_sample_path(digit)
        save_wav(path, audio, 16000)

        print(f"  [{record_id}] Saved as digit {digit} -> {path}")
        return jsonify({"message": f"Saved as digit {digit}"})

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
    parser.add_argument("--debug", action="store_true", help="Log predictions to console")
    args = parser.parse_args()

    if args.model_path is None:
        args.model_path = {
            "cnn": "models/rotary-cnn/best_model.pt",
            "hubert": "models/rotary-hubert/best_model.pt",
        }[args.model_type]

    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    app = create_app(model_path=args.model_path, model_type=args.model_type, record_seconds=args.record_seconds, debug=args.debug)
    print(f"\nOpen http://localhost:{args.port} in your browser")
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
