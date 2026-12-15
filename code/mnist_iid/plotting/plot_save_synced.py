"""Rebuild SAVE figures using only the synchronized CSV records."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent / "results" / "save_vote"


def main():
    with (ROOT / "accuracy_log.csv").open() as file:
        accuracy = list(csv.DictReader(file))
    with (ROOT / "save_vote_state_log.csv").open() as file:
        states = list(csv.DictReader(file))
    config = json.loads((ROOT / "config.json").read_text())

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        [int(row["round"]) for row in accuracy],
        [float(row["accuracy"]) for row in accuracy],
        label="Backdoor Testset Accuracy",
        linewidth=1.2,
    )
    ax.set(xlabel="Round", ylabel="Backdoor Testset Accuracy (%)",
           title="MNIST IID - SAVE-Vote (50% Poisoning)", ylim=(0, 100))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "accuracy_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    rounds = [int(row["round"]) for row in states]
    probabilities = [json.loads(row["selection_probabilities"]) for row in states]
    for client in range(config["num_clients"]):
        poisoned = client in config["poisoned_client_ids"]
        ax.plot(rounds, [row[client] for row in probabilities],
                color="#d62728" if poisoned else "#1f77b4",
                linestyle="--" if poisoned else "-", linewidth=1.0,
                label=f"Client {client} {'poisoned' if poisoned else 'benign'}")
    ax.set(xlabel="Round", ylabel=r"Selection Probability $p_{i,t}$",
           title="MNIST IID SAVE-Vote Selection Probabilities (50% Poisoning)",
           ylim=(0, 1.05))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "selection_probabilities.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Rebuilt accuracy and probability figures in {ROOT}")


if __name__ == "__main__":
    main()
