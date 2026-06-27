# rotary-dialler

Recognise digits dialled on a rotary telephone from audio. Records microphone input, classifies each digit using a trained CNN or fine-tuned DistilHuBERT model, and collects labelled training data via an in-browser feedback loop.

## How it works

1. **Record** — capture microphone audio while you dial a digit (or an entire phone number)
2. **Classify** — run inference through a CNN or HuBERT model trained on rotary-dial audio
3. **Feedback** — confirm or correct the prediction in the web UI; correct samples are saved automatically for retraining

Two modes are available:
- **Single digit** — click DIAL, rotate once, see the result
- **Phone number** — click START, dial all digits at your own pace, click STOP; the recording is segmented automatically using energy-valley detection

## Models

| Model | Description |
|---|---|
| `cnn` | Lightweight CNN over mel-spectrograms — fast, low memory |
| `hubert` | Fine-tuned DistilHuBERT with ensemble noise injection — higher accuracy |

Trained models are not included in this repo. See [Training](#training) below.

## Setup

Requires Python 3.11+.

```bash
# Core dependencies only (audio capture + inference)
pip install -e ".[ml]"

# Development + tests
pip install -e ".[ml,dev]"
```

## Running

### Web app

```bash
# CNN backend (default)
python -m src.web.app

# HuBERT backend
python -m src.web.app --model-type hubert

# Options
python -m src.web.app --model-type cnn --model-path models/rotary-cnn/best_model.pt --port 8080 --record-seconds 4.0 --debug
```

Open `http://localhost:8080` in your browser. Press **Space** as a keyboard shortcut for the action button.

### Data collection (CLI)

Collect labelled samples without the web UI:

```bash
rotary-collect
# or
python -m src.collector.cli
```

## Training

### CNN

```bash
bash train.sh
# or
rotary-train
```

### HuBERT

```bash
bash train-hubert.sh
```

Trained models are saved to `models/rotary-cnn/` and `models/rotary-hubert/` respectively.

## Data

Raw audio samples are stored in `data/raw/<digit>/` as `.wav` files at 16 kHz. The feedback loop in the web app writes directly to this directory — dial, correct if needed, retrain.

## Live mode

`live.sh` runs inference in a continuous loop for real-time use without the web UI.

## Tests

```bash
pytest
```
