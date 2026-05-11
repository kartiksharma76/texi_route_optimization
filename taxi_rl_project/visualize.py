import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def smooth(values, window: int = 100):
    """Simple moving average."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_training(history: dict, save_path: str = "learning_curve.png"):
    """
    Plot the training history:
      - Episode rewards (raw + smoothed)
      - Steps to completion (raw + smoothed)
      - Epsilon decay curve
    """
    rewards = history["rewards"]
    steps = history["steps"]
    epsilon = history["epsilon"]
    n = len(rewards)
    episodes = np.arange(1, n + 1)
    window = min(100, n // 10 or 1)

    fig = plt.figure(figsize=(15, 10))
    fig.suptitle("Taxi-v3 Q-Learning - Training Progress", fontsize=16, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(episodes, rewards, color="#90CAF9", alpha=0.35, linewidth=0.6, label="Raw reward")
    if len(rewards) >= window:
        s = smooth(rewards, window)
        ax1.plot(
            np.arange(window, n + 1), s,
            color="#1565C0", linewidth=2.2, label=f"Smoothed (w={window})"
        )
    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_xlabel("Episode", fontsize=11)
    ax1.set_ylabel("Total Reward", fontsize=11)
    ax1.set_title("Reward per Episode", fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(episodes, steps, color="#A5D6A7", alpha=0.35, linewidth=0.6, label="Raw steps")
    if len(steps) >= window:
        s = smooth(steps, window)
        ax2.plot(
            np.arange(window, n + 1), s,
            color="#2E7D32", linewidth=2.2, label=f"Smoothed (w={window})"
        )
    ax2.set_xlabel("Episode", fontsize=11)
    ax2.set_ylabel("Steps", fontsize=11)
    ax2.set_title("Steps to Completion per Episode", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(episodes, epsilon, color="#EF9A9A", linewidth=1.8, label="Epsilon")
    ax3.fill_between(episodes, epsilon, alpha=0.15, color="#EF9A9A")
    ax3.set_xlabel("Episode", fontsize=11)
    ax3.set_ylabel("Epsilon", fontsize=11)
    ax3.set_title("Epsilon Decay (Exploration Rate)", fontsize=12)
    ax3.set_ylim(-0.02, 1.05)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Learning curve saved -> {save_path}")


def plot_evaluation(eval_result: dict, save_path: str = "evaluation_results.png"):
    """
    Plot evaluation results:
      - Reward distribution histogram
      - Steps distribution histogram
    """
    rewards = eval_result["rewards"]
    steps = eval_result["steps"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Taxi-v3 Q-Learning - Evaluation Results", fontsize=14, fontweight="bold")

    axes[0].hist(rewards, bins=20, color="#42A5F5", edgecolor="white", linewidth=0.8)
    axes[0].axvline(eval_result["mean_reward"], color="#0D47A1", linestyle="--",
                    linewidth=2, label=f"Mean: {eval_result['mean_reward']:.1f}")
    axes[0].set_xlabel("Total Reward", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].set_title("Reward Distribution", fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(steps, bins=20, color="#66BB6A", edgecolor="white", linewidth=0.8)
    axes[1].axvline(eval_result["mean_steps"], color="#1B5E20", linestyle="--",
                    linewidth=2, label=f"Mean: {eval_result['mean_steps']:.1f}")
    axes[1].set_xlabel("Steps", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_title("Steps-to-Completion Distribution", fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    fig.text(0.5, -0.02,
             f"Success rate: {eval_result['success_rate']:.1f}%  |  "
             f"Avg reward: {eval_result['mean_reward']:.2f}  |  "
             f"Avg steps: {eval_result['mean_steps']:.1f}",
             ha="center", fontsize=11, color="#424242")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Evaluation chart saved  -> {save_path}")


def plot_q_table_heatmap(q_table: np.ndarray, save_path: str = "q_table_heatmap.png"):
    """Visualise the max Q-value per state as a simple heatmap."""
    max_q = q_table.max(axis=1)
    side = int(np.ceil(np.sqrt(len(max_q))))
    padded = np.pad(max_q, (0, side * side - len(max_q)), constant_values=np.nan)
    grid = padded.reshape(side, side)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(grid, cmap="RdYlGn", aspect="auto")
    plt.colorbar(im, ax=ax, label="Max Q-value")
    ax.set_title("Max Q-value per State (all 500 states)", fontsize=13, fontweight="bold")
    ax.set_xlabel("State index (column)")
    ax.set_ylabel("State index (row)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Q-table heatmap saved   -> {save_path}")
