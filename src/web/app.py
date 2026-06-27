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
    <div id="hint">Single: click DIAL per digit | Phone Number: START, dial all digits, then STOP</div>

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
            if (autoListening) stopSession();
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

        // Auto mode: record entire session then segment
        async function startSession() {
            autoListening = true;
            actionBtn.textContent = 'STOP';
            actionBtn.classList.add('listening');
            feedbackEl.classList.remove('show');
            digitEl.textContent = '-';
            digitEl.className = 'recording';
            confEl.textContent = 'Dial the full number at your own pace...';
            currentNumber = '';
            numberEl.textContent = '';

            try {
                await fetch('/api/session-start', { method: 'POST' });
            } catch(e) {}
        }

        async function stopSession() {
            autoListening = false;
            actionBtn.textContent = 'START';
            actionBtn.classList.remove('listening');
            digitEl.textContent = '...';
            confEl.textContent = 'Processing...';

            try {
                const resp = await fetch('/api/session-stop', { method: 'POST' });
                const data = await resp.json();

                if (data.number) {
                    currentNumber = data.number;
                    numberEl.textContent = currentNumber;
                    digitEl.textContent = data.number;
                    digitEl.className = '';
                    confEl.textContent = data.digits.map(d =>
                        d.digit + ' (' + (d.confidence * 100).toFixed(0) + '%)'
                    ).join('  ');
                } else {
                    digitEl.textContent = '-';
                    digitEl.className = 'fade';
                    confEl.textContent = 'No digits detected';
                }
            } catch(e) {
                digitEl.textContent = '?';
                digitEl.className = 'fade';
                confEl.textContent = 'Error';
            }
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
                if (autoListening) stopSession();
                else startSession();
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

    # Session recording state
    session_state = {
        "recording": False,
        "thread": None,
        "audio_chunks": [],
    }

    def session_record_loop():
        """Continuously capture audio chunks while session is recording."""
        session_state["mic_ready"] = True
        for chunk in capture.stream():
            session_state["audio_chunks"].append(chunk)
            if not session_state["recording"]:
                break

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

    def segment_and_classify(audio: np.ndarray, sample_rate: int = 16000) -> list[dict]:
        """Segment a long recording into individual digits and classify each.

        Uses smoothed energy valleys to find split points between digits.
        The rotary mechanism is noisy throughout, so we look for relative
        quiet moments rather than absolute silence.
        """
        from scipy.ndimage import uniform_filter1d
        from scipy.signal import find_peaks

        frame_size = int(0.05 * sample_rate)  # 50ms frames
        num_frames = len(audio) // frame_size
        if num_frames == 0:
            return []

        # Compute RMS per frame
        rms = np.array([
            np.sqrt(np.mean(audio[i * frame_size : (i + 1) * frame_size] ** 2))
            for i in range(num_frames)
        ])

        # Smooth the energy curve to find broad valleys between digits
        smoothed = uniform_filter1d(rms, size=15)  # ~0.75s smoothing window

        # Trim leading/trailing silence — keep generous padding
        ambient = np.median(rms)
        active_threshold = max(ambient * 1.5, 0.002)
        active_frames = np.where(rms > active_threshold)[0]
        if len(active_frames) == 0:
            return []

        active_start = max(0, active_frames[0] - 10)
        active_end = min(num_frames, active_frames[-1] + 10)
        smoothed_active = smoothed[active_start:active_end]

        if len(smoothed_active) < 10:
            return []

        # Find valleys in the smoothed energy — these are gaps between digits
        # Invert to find valleys as peaks
        inverted = -smoothed_active
        # Minimum distance between digits: ~1.5s (30 frames at 50ms)
        peaks, properties = find_peaks(inverted, distance=30, prominence=0.002)

        # Filter: only keep valleys where the energy drops below a threshold
        # Real inter-digit gaps have very low energy (~0.001), while
        # within-digit pauses stay higher (~0.007+)
        energy_cutoff = max(ambient * 1.5, 0.002)
        filtered_peaks = [p for p in peaks if smoothed_active[p] < energy_cutoff]

        if debug:
            print(f"  Segmenter: ambient={ambient:.5f} cutoff={energy_cutoff:.5f}")
            print(f"  Segmenter: {active_end - active_start} active frames, {len(peaks)} raw splits, {len(filtered_peaks)} after energy filter")
            for p in peaks:
                marker = "KEEP" if smoothed_active[p] < energy_cutoff else "DROP"
                print(f"    {marker} valley at {(active_start + p) * 0.05:.1f}s (energy={smoothed_active[p]:.5f})")

        peaks = filtered_peaks
        if debug:
            for p in peaks:
                print(f"    valley at {(active_start + p) * 0.05:.1f}s (energy={smoothed_active[p]:.5f})")

        # Split at valleys
        split_points = [0] + list(peaks) + [len(smoothed_active)]

        results = []
        for i in range(len(split_points) - 1):
            seg_start = active_start + split_points[i]
            seg_end = active_start + split_points[i + 1]

            # Skip very short segments (< 0.5s)
            if (seg_end - seg_start) < 10:
                continue

            start_sample = seg_start * frame_size
            end_sample = min(len(audio), seg_end * frame_size)
            segment = audio[start_sample:end_sample]

            trimmed = auto_trim(segment, threshold=0.003, pad_samples=1600)
            if len(trimmed) == 0:
                trimmed = segment

            digit, confidence = classifier.classify(trimmed)
            record_id = str(int(time.time() * 1000))
            pending_recordings[record_id] = trimmed

            if debug:
                print(f"  [segment] {seg_start*0.05:.1f}-{seg_end*0.05:.1f}s -> digit={digit} conf={confidence:.2f}")

            results.append({
                "digit": digit,
                "confidence": round(confidence, 3),
                "record_id": record_id,
            })

        # Keep pending_recordings bounded
        while len(pending_recordings) > 50:
            oldest = list(pending_recordings.keys())[0]
            del pending_recordings[oldest]

        return results

    @app.route("/api/session-start", methods=["POST"])
    def session_start():
        if not session_state["recording"]:
            session_state["recording"] = True
            session_state["mic_ready"] = False
            session_state["audio_chunks"] = []
            t = threading.Thread(target=session_record_loop, daemon=True)
            t.start()
            session_state["thread"] = t
            # Wait for mic to actually be capturing before responding
            for _ in range(100):  # up to 0.5s
                if session_state["mic_ready"]:
                    break
                time.sleep(0.005)
            if debug:
                print("  Session recording started")
        return jsonify({"status": "recording"})

    @app.route("/api/session-stop", methods=["POST"])
    def session_stop():
        session_state["recording"] = False
        # Wait briefly for thread to finish
        if session_state["thread"]:
            session_state["thread"].join(timeout=1.0)

        if not session_state["audio_chunks"]:
            return jsonify({"digits": [], "number": ""})

        audio = np.concatenate(session_state["audio_chunks"])
        session_state["audio_chunks"] = []

        if debug:
            print(f"  Session stopped: {len(audio)/16000:.1f}s recorded")

        results = segment_and_classify(audio)
        number = "".join(str(r["digit"]) for r in results)

        if debug:
            print(f"  Number dialled: {number}")

        return jsonify({"digits": results, "number": number})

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
    parser.add_argument("--record-seconds", type=float, default=4.0, help="Recording duration per digit")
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
