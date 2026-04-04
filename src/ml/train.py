import argparse
from pathlib import Path

import evaluate
import numpy as np
import torch
from transformers import Trainer, TrainingArguments

from src.ml.dataset import build_dataset
from src.ml.model import RotaryDialCNN


class MelSpectrogramCollator:
    """Collate mel spectrograms into batched tensors for Trainer."""

    def __call__(self, batch: list[dict]) -> dict:
        mels = []
        labels = []
        for item in batch:
            mel = np.array(item["mel_spectrogram"], dtype=np.float32)
            # Add channel dimension: (n_mels, time) -> (1, n_mels, time)
            mel = mel[np.newaxis, :, :]
            mels.append(mel)
            labels.append(item["label"])

        return {
            "pixel_values": torch.tensor(np.stack(mels)),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class RotaryDialTrainer(Trainer):
    """Custom Trainer that passes pixel_values through the CNN."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        pixel_values = inputs["pixel_values"]
        labels = inputs["labels"]
        logits = model(pixel_values)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return (loss, {"logits": logits}) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        pixel_values = inputs["pixel_values"]
        labels = inputs["labels"]

        with torch.no_grad():
            logits = model(pixel_values)
            loss = torch.nn.functional.cross_entropy(logits, labels)

        if prediction_loss_only:
            return (loss, None, None)
        return (loss, logits, labels)


def compute_metrics(eval_pred):
    """Compute accuracy from predictions."""
    accuracy_metric = evaluate.load("accuracy")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return accuracy_metric.compute(predictions=predictions, references=labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train rotary dial CNN")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/raw"),
        help="Directory with recorded samples",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models/rotary-cnn"),
        help="Directory to save trained model",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Fraction for test split"
    )
    args = parser.parse_args()

    print("Building dataset...")
    ds = build_dataset(args.data_dir, test_size=args.test_size)
    print(f"  Train: {len(ds['train'])} samples")
    print(f"  Test:  {len(ds['test'])} samples")

    print("Creating model...")
    model = RotaryDialCNN(n_mels=128, num_classes=10)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,} ({total_params * 4 / 1024:.1f} KB)")

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = RotaryDialTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=MelSpectrogramCollator(),
        compute_metrics=compute_metrics,
    )

    print("Training...")
    trainer.train()

    print("\nFinal evaluation:")
    metrics = trainer.evaluate()
    print(f"  Accuracy: {metrics.get('eval_accuracy', 'N/A')}")
    print(f"  Loss: {metrics.get('eval_loss', 'N/A'):.4f}")

    # Save the best model as a standalone PyTorch file
    best_model_path = args.output_dir / "best_model.pt"
    torch.save(model.state_dict(), best_model_path)
    print(f"\nBest model saved to {best_model_path}")


if __name__ == "__main__":
    main()
