import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_history(history_path: str | Path, output_path: str | Path | None = None) -> None:
    """Plot training/eval loss and accuracy from saved history."""
    with open(history_path) as f:
        history = json.load(f)

    # Separate train and eval entries (HF Trainer logs them separately)
    train_entries = [e for e in history if "train_loss" in e]
    eval_entries = [e for e in history if "eval_loss" in e]

    train_epochs = [e["epoch"] for e in train_entries]
    train_loss = [e["train_loss"] for e in train_entries]

    eval_epochs = [e["epoch"] for e in eval_entries]
    eval_loss = [e["eval_loss"] for e in eval_entries]
    eval_acc = [e["eval_accuracy"] for e in eval_entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss plot
    ax1.plot(train_epochs, train_loss, label="Train Loss", alpha=0.8)
    ax1.plot(eval_epochs, eval_loss, label="Eval Loss", alpha=0.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Evaluation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2.plot(eval_epochs, eval_acc, label="Eval Accuracy", color="green", alpha=0.8)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Evaluation Accuracy")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    best_acc = max(eval_acc)
    best_epoch = eval_epochs[eval_acc.index(best_acc)]
    ax2.axhline(y=best_acc, color="green", linestyle="--", alpha=0.4)
    ax2.annotate(
        f"Best: {best_acc:.1%} (epoch {best_epoch:.0f})",
        xy=(best_epoch, best_acc),
        xytext=(best_epoch + len(eval_epochs) * 0.05, best_acc - 0.05),
        arrowprops=dict(arrowstyle="->", color="green", alpha=0.6),
        fontsize=9,
    )

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {output_path}")
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training history")
    parser.add_argument(
        "--history", type=Path, default=Path("models/rotary-cnn/training_history.json"),
        help="Path to training_history.json",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Save plot to file instead of showing",
    )
    args = parser.parse_args()

    plot_training_history(args.history, args.output)


if __name__ == "__main__":
    main()
