"""Web app for rotary dial digit recognition — manual and auto modes with feedback."""

import threading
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
        #current-digit.fade { color: #335544; text-shadow: none; }
        #current-digit.recording { color: #ff4444; text-shadow: 0 0 40px rgba(255, 68, 68, 0.3); }
        #current-digit.correct { color: #00ff88; }
        #current-digit.wrong { color: #ff8800; text-shadow: 0 0 40px rgba(255, 136, 0, 0.3); }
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
        .controls {
            margin-top: 1.5rem;
            display: flex;
            gap: 0.8rem;
            align-items: center;
        }
        .mode-btn {
            padding: 0.7rem 1.5rem;
            font-size: 1rem;
            font-family: 'Courier New', monospace;
            background: #2a2a4e;
            color: #888;
            border: 1px solid #444;
            border-radius: 6px;
            cursor: pointer;
        }
        .mode-btn:hover { background: #3a3a5e; color: #ccc; }
        .mode-btn.active { border-color: #00ff88; color: #00ff88; }
        #action-btn {
            padding: 1rem 3rem;
            font-size: 1.5rem;
            font-family: 'Courier New', monospace;
            background: #2a2a4e;
            color: #00ff88;
            border: 2px solid #00ff88;
            border-radius: 8px;
            cursor: pointer;
            letter-spacing: 0.1em;
        }
        #action-btn:hover { background: #3a3a5e; }
        #action-btn.listening { background: #ff4444; border-color: #ff4444; color: white; }
        #action-btn:disabled { opacity: 0.3; cursor: not-allowed; }
        #feedback {
            margin-top: 1.5rem;
            display: none;
            flex-direction: column;
            align-items: center;
            gap: 0.5rem;
        }
        #feedback.show { display: flex; }
        #feedback-label { font-size: 0.9rem; color: #888; margin-bottom: 0.3rem; }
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
        #feedback-status { font-size: 0.8rem; color: #555; margin-top: 0.3rem; min-height: 1.2rem; }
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
        #hint { position: fixed; bottom: 1rem; font-size: 0.8rem; color: #444; }
    </style>
</head>
<body>
    <h1>Rotary Dialler</h1>
    <div id="current-digit" class="fade">-</div>
    <div id="number-display"></div>
    <div id="confidence"></div>
    <div class="controls">
        <button class="mode-btn active" id="mode-single">Single</button>
        <button class="mode-btn" id="mode-auto">Phone Number</button>
        <button id="action-btn">DIAL</button>
    </div>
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
    <div id="hint">Single: click DIAL per digit | Phone Number: click once, dial all digits, click to stop</div>

    <script>
        const digitEl = document.getElementById('current-digit');
        const numberEl = document.getElementById('number-display');
        const confEl = document.getElementById('confidence');
        const actionBtn = document.getElementById('action-btn');
        const clearBtn = document.getElementById('clear-btn');
        const feedbackEl = document.getElementById('feedback');
        const feedbackStatus = document.getElementById('feedback-status');
        const modeSingle = document.getElementById('mode-single');
        const modeAuto = document.getElementById('mode-auto');

        let currentNumber = '';
        let mode = 'single';
        let busy = false;
        let autoListening = false;
        let lastRecordId = null;
        let lastPredicted = null;
        let pollTimer = null;

        // Mode switching
        modeSingle.addEventListener('click', () => {
            if (autoListening) stopAuto();
            mode = 'single';
            modeSingle.classList.add('active');
            modeAuto.classList.remove('active');
            actionBtn.textContent = 'DIAL';
            actionBtn.classList.remove('listening');
        });
        modeAuto.addEventListener('click', () => {
            mode = 'auto';
            modeAuto.classList.add('active');
            modeSingle.classList.remove('active');
            actionBtn.textContent = 'START';
        });

        // Single mode: record one digit
        async function recordSingle() {
            if (busy) return;
            busy = true;
            actionBtn.disabled = true;
            digitEl.textContent = '...';
            digitEl.className = 'recording';
            confEl.textContent = '';
            feedbackEl.classList.remove('show');

            try {
                const resp = await fetch('/api/record', { method: 'POST' });
                const data = await resp.json();
                showResult(data);
                feedbackEl.classList.add('show');
            } catch (e) {
                digitEl.textContent = '?';
                digitEl.className = 'fade';
            }

            actionBtn.disabled = false;
            busy = false;
        }

        // Auto mode: start/stop continuous listening
        async function startAuto() {
            autoListening = true;
            actionBtn.textContent = 'STOP';
            actionBtn.classList.add('listening');
            feedbackEl.classList.remove('show');

            // Calibrate: measure ambient noise for 1 second
            digitEl.textContent = '...';
            digitEl.className = 'recording';
            confEl.textContent = 'Calibrating...';

            try {
                await fetch('/api/calibrate', { method: 'POST' });
                await fetch('/api/auto-start', { method: 'POST' });
                confEl.textContent = 'Listening... dial away!';
                digitEl.textContent = '-';
                digitEl.className = 'fade';
            } catch(e) {}

            // Poll for new digits
            pollTimer = setInterval(async () => {
                if (!autoListening) return;
                try {
                    const resp = await fetch('/api/auto-state');
                    const data = await resp.json();
                    if (data.digit !== null) {
                        showResult(data);
                    }
                    if (data.status === 'recording') {
                        digitEl.textContent = '...';
                        digitEl.className = 'recording';
                    }
                } catch(e) {}
            }, 200);
        }

        function stopAuto() {
            autoListening = false;
            if (pollTimer) clearInterval(pollTimer);
            pollTimer = null;
            actionBtn.textContent = 'START';
            actionBtn.classList.remove('listening');
            fetch('/api/auto-stop', { method: 'POST' });
            confEl.textContent = '';
        }

        function showResult(data) {
            digitEl.textContent = data.digit;
            digitEl.className = '';
            confEl.textContent = (data.confidence * 100).toFixed(0) + '% confidence';
            lastRecordId = data.record_id;
            lastPredicted = data.digit;
            currentNumber += data.digit;
            numberEl.textContent = currentNumber;
        }

        actionBtn.addEventListener('click', () => {
            if (mode === 'single') {
                recordSingle();
            } else {
                if (autoListening) stopAuto();
                else startAuto();
            }
        });

        // Feedback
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
            } catch (e) { feedbackStatus.textContent = 'Error'; }
            feedbackEl.classList.remove('show');
        });

        clearBtn.addEventListener('click', () => {
            currentNumber = '';
            numberEl.textContent = '';
            digitEl.textContent = '-';
            digitEl.className = 'fade';
            confEl.textContent = '';
            feedbackEl.classList.remove('show');
        });

        document.addEventListener('keydown', (e) => {
            if (e.code === 'Space') {
                e.preventDefault();
                actionBtn.click();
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

    pending_recordings: dict[str, np.ndarray] = {}

    # Auto-listen state
    auto_state = {
        "running": False,
        "thread": None,
        "threshold": 0.02,
        "latest": None,  # {"digit": int, "confidence": float, "record_id": str, "status": str}
    }

    def auto_listen_loop():
        RECORD_SECONDS = 2.5
        record_chunks = int(RECORD_SECONDS / 0.05)
        COOLDOWN_SECONDS = 1.0
        cooldown_chunks = int(COOLDOWN_SECONDS / 0.05)

        state = "idle"
        audio_buffer = np.array([], dtype=np.float32)
        chunk_count = 0
        threshold = auto_state["threshold"]

        for chunk in capture.stream():
            if not auto_state["running"]:
                break

            rms = np.sqrt(np.mean(chunk**2))

            if state == "idle":
                if rms > threshold:
                    state = "recording"
                    audio_buffer = np.array([], dtype=np.float32)
                    chunk_count = 0
                    auto_state["latest"] = {"digit": None, "confidence": 0, "record_id": None, "status": "recording"}

            if state == "recording":
                audio_buffer = np.concatenate([audio_buffer, chunk])
                chunk_count += 1

                if chunk_count >= record_chunks:
                    trimmed = auto_trim(audio_buffer, threshold=0.005, pad_samples=1600)
                    if len(trimmed) == 0:
                        trimmed = audio_buffer

                    digit, confidence = classifier.classify(trimmed)
                    record_id = str(int(time.time() * 1000))
                    pending_recordings[record_id] = trimmed

                    if len(pending_recordings) > 50:
                        oldest = list(pending_recordings.keys())[0]
                        del pending_recordings[oldest]

                    auto_state["latest"] = {
                        "digit": digit,
                        "confidence": round(confidence, 3),
                        "record_id": record_id,
                        "status": "detected",
                    }

                    if debug:
                        print(f"  [auto] predicted={digit} confidence={confidence:.2f}")

                    state = "cooldown"
                    chunk_count = 0

            elif state == "cooldown":
                chunk_count += 1
                if chunk_count >= cooldown_chunks:
                    state = "idle"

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
        record_id = str(int(time.time() * 1000))
        pending_recordings[record_id] = trimmed

        if len(pending_recordings) > 50:
            oldest = list(pending_recordings.keys())[0]
            del pending_recordings[oldest]

        if debug:
            print(f"  [{record_id}] predicted={digit} confidence={confidence:.2f}")

        return jsonify({"digit": digit, "confidence": round(confidence, 3), "record_id": record_id})

    @app.route("/api/calibrate", methods=["POST"])
    def calibrate():
        """Record 1 second of ambient noise and set threshold above it."""
        audio = capture.record(1.0)
        ambient_rms = np.sqrt(np.mean(audio**2))
        auto_state["threshold"] = ambient_rms * 3.0
        if debug:
            print(f"  Calibrated: ambient={ambient_rms:.5f} threshold={auto_state['threshold']:.5f}")
        return jsonify({"threshold": round(auto_state["threshold"], 5)})

    @app.route("/api/auto-state")
    def get_auto_state():
        latest = auto_state.get("latest")
        if latest and latest.get("status") == "detected":
            auto_state["latest"]["status"] = "consumed"
            return jsonify(latest)
        status = "recording" if latest and latest.get("status") == "recording" else "idle"
        return jsonify({"digit": None, "confidence": 0, "record_id": None, "status": status})

    @app.route("/api/auto-stop", methods=["POST"])
    def auto_stop():
        auto_state["running"] = False
        return jsonify({"status": "stopped"})

    @app.route("/api/auto-start", methods=["POST"])
    def auto_start():
        if not auto_state["running"]:
            auto_state["running"] = True
            auto_state["latest"] = None
            t = threading.Thread(target=auto_listen_loop, daemon=True)
            t.start()
            auto_state["thread"] = t
        return jsonify({"status": "started"})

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
                print(f"  [{record_id}] DISCARDED")
            return jsonify({"message": "Discarded"})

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
    parser.add_argument("--model-type", choices=["cnn", "hubert"], default="cnn", help="Model backend")
    parser.add_argument("--model-path", type=str, default=None, help="Path to trained model")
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
