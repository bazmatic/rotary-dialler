"""Live training monitor — polls trainer_state.json from the latest checkpoint and updates a plot."""

import argparse
import glob
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt


def find_latest_trainer_state(output_dir: Path) -> Path | None:
    """Find the most recent trainer_state.json in checkpoint dirs."""
    checkpoints = sorted(glob.glob(str(output_dir / "checkpoint-*")))
    for cp in reversed(checkpoints):
        state_file = Path(cp) / "trainer_state.json"
        if state_file.exists():
            return state_file
    return None


def extract_metrics(log_history: list[dict]) -> dict:
    """Extract train/eval metrics from HF Trainer log history."""
    train_epochs, train_loss = [], []
    eval_epochs, eval_loss, eval_acc = [], [], []

    for entry in log_history:
        if "loss" in entry and "eval_loss" not in entry:
            train_epochs.append(entry["epoch"])
            train_loss.append(entry["loss"])
        if "eval_loss" in entry:
            eval_epochs.append(entry["epoch"])
            eval_loss.append(entry["eval_loss"])
            if "eval_accuracy" in entry:
                eval_acc.append(entry["eval_accuracy"])

    return {
        "train_epochs": train_epochs, "train_loss": train_loss,
        "eval_epochs": eval_epochs, "eval_loss": eval_loss, "eval_acc": eval_acc,
    }


def live_plot(output_dir: Path, poll_interval: float = 10.0) -> None:
    """Poll for trainer state updates and redraw the plot."""
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Live Training Monitor")

    print(f"Watching {output_dir} for checkpoints... (Ctrl+C to stop)")
    last_count = 0

    try:
        while True:
            state_file = find_latest_trainer_state(output_dir)
            if state_file is None:
                time.sleep(poll_interval)
                continue

            with open(state_file) as f:
                state = json.load(f)

            log_history = state.get("log_history", [])
            if len(log_history) == last_count:
                time.sleep(poll_interval)
                continue

            last_count = len(log_history)
            m = extract_metrics(log_history)

            ax1.clear()
            ax2.clear()

            if m["train_loss"]:
                ax1.plot(m["train_epochs"], m["train_loss"], label="Train Loss", alpha=0.8)
            if m["eval_loss"]:
                ax1.plot(m["eval_epochs"], m["eval_loss"], label="Eval Loss", alpha=0.8)
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Loss")
            ax1.set_title("Loss")
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            if m["eval_acc"]:
                ax2.plot(m["eval_epochs"], m["eval_acc"], label="Eval Accuracy", color="green", alpha=0.8)
                best = max(m["eval_acc"])
                ax2.axhline(y=best, color="green", linestyle="--", alpha=0.4, label=f"Best: {best:.1%}")
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Accuracy")
            ax2.set_title("Accuracy")
            ax2.set_ylim(0, 1)
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            fig.canvas.draw()
            fig.canvas.flush_events()
            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        plt.ioff()
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live training monitor")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models/rotary-cnn"),
        help="Training output directory to watch",
    )
    parser.add_argument(
        "--poll", type=float, default=10.0,
        help="Seconds between polls",
    )
    args = parser.parse_args()
    live_plot(args.output_dir, args.poll)


if __name__ == "__main__":
    main()
