"""
Plot mean utility with standard deviation over training episodes.

Reads training_results.json produced by train_drl.py and creates a figure:
- mean utility per episode
- shaded band: mean ± std
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt


def plot_mean_std_utility(results_dir: str):
    training_path = os.path.join(results_dir, "training_results.json")
    if not os.path.exists(training_path):
        raise FileNotFoundError(f"training_results.json not found at: {training_path}")

    with open(training_path, "r", encoding="utf-8") as f:
        tr = json.load(f)

    if "mean_utility" not in tr or "std_utility" not in tr:
        raise ValueError(
            "training_results.json is missing mean_utility/std_utility. "
            "Make sure you added the logging code in _train_agents()."
        )

    mean_u = np.array(tr["mean_utility"], dtype=float)
    std_u = np.array(tr["std_utility"], dtype=float)
    episodes = np.arange(1, len(mean_u) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(episodes, mean_u)
    plt.fill_between(episodes, mean_u - std_u, mean_u + std_u, alpha=0.25)

    plt.xlabel("Episode")
    plt.ylabel("Strategic Agents Utility")
    plt.title("Mean Utility ± Std Over Training")
    plt.grid(True)

    out_path = os.path.join(results_dir, "mean_utility_std_over_training.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved plot to: {out_path}")


if __name__ == "__main__":
    # Example:
    # results_dir = r"C:\Users\AMIT\Desktop\risky-game-2\drl_results_20251218_100203"
    #results_dir = input("Enter results_dir path (drl_results_...): ").strip().strip('"')
    results_dir = r"C:\Users\AMIT\Desktop\risky-game-2\checkpoints\final_model_metrics.json"
    plot_mean_std_utility(results_dir)
