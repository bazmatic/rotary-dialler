#!/bin/bash
# Train the rotary dial CNN model
# Usage: ./train.sh [--resume] [--epochs N]

python -c "from src.ml.train import main; main()" \
    --data-dir data/raw \
    --batch-size 8 \
    --lr 0.0005 \
    --epochs 250 \
    "$@"
