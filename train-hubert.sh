#!/bin/bash
# Fine-tune DistilHuBERT for rotary dial recognition
# Usage: ./train-hubert.sh [--resume] [--epochs N]

python -c "from src.ml.hubert_train import main; main()" \
    --data-dir data/raw \
    --batch-size 4 \
    --lr 5e-5 \
    --epochs 20 \
    "$@"
