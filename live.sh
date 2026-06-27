#!/bin/bash
# Run the live training monitor (shows loss/accuracy plot updating in real-time)
# Usage: ./live.sh [--output-dir models/rotary-hubert]

python -c "from src.ml.live_plot import main; main()" \
    --output-dir models/rotary-hubert \
    "$@"
