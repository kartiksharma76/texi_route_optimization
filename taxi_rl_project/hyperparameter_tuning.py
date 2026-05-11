"""
Hyperparameter search for the Taxi-v3 Q-learning agent.

Runs a grid search over learning_rate, discount_factor, and epsilon_decay,
training each configuration for a fixed number of episodes and reporting the
average reward over the final 100 episodes.
"""

import itertools
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q_agent import QLearningAgent


PARAM_GRID = {
    "learning_rate":   [0.05, 0.1, 0.2],
    "discount_factor": [0.95, 0.99],
    "epsilon_decay":   [0.990, 0.995, 0.999],
}

N_EPISODES = 3_000
MAX_STEPS = 200


def _run_one(learning_rate, discount_factor, epsilon_decay):
    env = gym.make("Taxi-v3")
    agent = QLearningAgent(
        n_states=env.observation_space.n,
        n_actions=env.action_space.n,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=epsilon_decay,
    )
    rewards = []
    for _ in range(N_EPISODES):
        state, _ = env.reset()
        total = 0
        for _ in range(MAX_STEPS):
            action = agent.choose_action(state, training=True)
            next_state, reward, term, trunc, _ = env.step(action)
            agent.update(state, action, float(reward), next_state, term or trunc)
            state = next_state
            total += reward
            if term or trunc:
                break
        agent.decay_epsilon()
        rewards.append(total)
    env.close()
    return float(np.mean(rewards[-100:]))


def grid_search(save_path="hyperparameter_results.png"):
    keys = list(PARAM_GRID.keys())
    combos = list(itertools.product(*PARAM_GRID.values()))
    results = []

    print(f"Running grid search: {len(combos)} configurations x {N_EPISODES} episodes each\n")
    print(f"{'#':>3} {'lr':>6} {'gamma':>6} {'eps_decay':>10} {'avg_reward':>12}")
    print("-" * 45)

    for i, combo in enumerate(combos, 1):
        params = dict(zip(keys, combo))
        avg_r = _run_one(**params)
        results.append({**params, "avg_reward": avg_r})
        print(f"{i:>3} {params['learning_rate']:>6.3f} {params['discount_factor']:>6.3f} "
              f"{params['epsilon_decay']:>10.4f} {avg_r:>12.2f}")

    results.sort(key=lambda x: x["avg_reward"], reverse=True)
    best = results[0]

    print(f"\nBest configuration:")
    for k, v in best.items():
        print(f"  {k}: {v}")

    labels = [f"lr={r['learning_rate']} g={r['discount_factor']} e_d={r['epsilon_decay']}" for r in results]
    avg_rewards = [r["avg_reward"] for r in results]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = ["#1565C0" if r == results[0] else "#90CAF9" for r in results]
    bars = ax.barh(labels, avg_rewards, color=colors, edgecolor="white")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_xlabel("Avg Reward (last 100 episodes)", fontsize=11)
    ax.set_title("Hyperparameter Grid Search - Taxi-v3", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nHyperparameter chart saved -> {save_path}")

    return results


if __name__ == "__main__":
    grid_search()
