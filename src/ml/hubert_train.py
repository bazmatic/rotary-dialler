"""Training script for DistilHuBERT fine-tuning."""

import argparse
import json
from pathlib import Path

import evaluate
import numpy as np
import torch
from transformers import Trainer, TrainingArguments, TrainerCallback

from src.ml.hubert_dataset import build_hubert_dataset
from src.ml.hubert_model import RotaryDialHuBERT


class WaveformCollator:
    """Collate raw waveforms into batched tensors."""

    def __call__(self, batch: list[dict]) -> dict:
        waveforms = []
        labels = []
        for item in batch:
            waveforms.append(np.array(item["input_values"], dtype=np.float32))
            labels.append(item["label"])

        return {
            "input_values": torch.tensor(np.stack(waveforms)),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class HuBERTTrainer(Trainer):
    """Custom Trainer for HuBERT classification."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        input_values = inputs["input_values"]
        labels = inputs["labels"]
        logits = model(input_values)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return (loss, {"logits": logits}) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        input_values = inputs["input_values"]
        labels = inputs["labels"]

        with torch.no_grad():
            logits = model(input_values)
            loss = torch.nn.functional.cross_entropy(logits, labels)

        if prediction_loss_only:
            return (loss, None, None)
        return (loss, logits, labels)


class MetricsLogger(TrainerCallback):
    """Collect per-epoch metrics for plotting."""

    def __init__(self):
        self.history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "epoch" in logs:
            entry = {"epoch": logs["epoch"]}
            if "loss" in logs:
                entry["train_loss"] = logs["loss"]
            if "eval_loss" in logs:
                entry["eval_loss"] = logs["eval_loss"]
            if "eval_accuracy" in logs:
                entry["eval_accuracy"] = logs["eval_accuracy"]
            if len(entry) > 1:
                self.history.append(entry)


def compute_metrics(eval_pred):
    accuracy_metric = evaluate.load("accuracy")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return accuracy_metric.compute(predictions=predictions, references=labels)


def load_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def save_history(history: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilHuBERT for rotary dial")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/rotary-hubert"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    print("Building dataset...")
    ds = build_hubert_dataset(args.data_dir, test_size=args.test_size)
    print(f"  Train: {len(ds['train'])} samples")
    print(f"  Test:  {len(ds['test'])} samples")

    print("Loading DistilHuBERT...")
    model = RotaryDialHuBERT(num_classes=10)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Total params: {total:,}")
    print(f"  Trainable:    {trainable:,}")

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=5,
        remove_unused_columns=False,
        report_to="none",
    )

    metrics_logger = MetricsLogger()

    trainer = HuBERTTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=WaveformCollator(),
        compute_metrics=compute_metrics,
        callbacks=[metrics_logger],
    )

    print("Training...")
    if args.resume:
        print("  Resuming from latest checkpoint...")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    print("\nFinal evaluation:")
    metrics = trainer.evaluate()
    print(f"  Accuracy: {metrics.get('eval_accuracy', 'N/A')}")
    print(f"  Loss: {metrics.get('eval_loss', 'N/A'):.4f}")

    # Save model
    best_model_path = args.output_dir / "best_model.pt"
    torch.save(model.state_dict(), best_model_path)
    print(f"\nBest model saved to {best_model_path}")

    history_path = args.output_dir / "training_history.json"
    existing = load_history(history_path) if args.resume else []
    save_history(existing + metrics_logger.history, history_path)
    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()
