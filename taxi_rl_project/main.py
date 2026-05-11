"""
Taxi Route Optimization with Reinforcement Learning
====================================================
Main entry point — runs the full pipeline:
  1. Train the Q-learning agent
  2. Save the Q-table
  3. Evaluate on unseen test episodes
  4. Generate all visualisation charts

Run:
    python main.py [--episodes N] [--eval-episodes N] [--no-tuning]
"""

import argparse
import os
import numpy as np

from train import train
from evaluate import evaluate
from visualize import plot_training, plot_evaluation, plot_q_table_heatmap


def parse_args():
    parser = argparse.ArgumentParser(description="Taxi-v3 Q-Learning Pipeline")
    parser.add_argument("--episodes",      type=int, default=10_000, help="Training episodes (default 10000)")
    parser.add_argument("--eval-episodes", type=int, default=100,    help="Evaluation episodes (default 100)")
    parser.add_argument("--lr",            type=float, default=0.1,  help="Learning rate (default 0.1)")
    parser.add_argument("--gamma",         type=float, default=0.99, help="Discount factor (default 0.99)")
    parser.add_argument("--epsilon-decay", type=float, default=0.995,help="Epsilon decay rate (default 0.995)")
    parser.add_argument("--no-tuning",     action="store_true",       help="Skip hyperparameter grid search")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs("outputs", exist_ok=True)

    print("=" * 60)
    print("  TAXI ROUTE OPTIMISATION - Q-LEARNING")
    print("=" * 60)
    print(f"  Episodes       : {args.episodes:,}")
    print(f"  Learning rate  : {args.lr}")
    print(f"  Discount (gamma) : {args.gamma}")
    print(f"  Epsilon decay  : {args.epsilon_decay}")
    print("=" * 60)

    print("\n[1/4] Training agent...\n")
    agent, history = train(
        n_episodes=args.episodes,
        learning_rate=args.lr,
        discount_factor=args.gamma,
        epsilon_decay=args.epsilon_decay,
        print_every=max(1, args.episodes // 10),
    )
    agent.save("outputs/q_table.npy")

    print("\n[2/4] Plotting learning curves...\n")
    plot_training(history, save_path="outputs/learning_curve.png")
    plot_q_table_heatmap(agent.q_table, save_path="outputs/q_table_heatmap.png")

    print("\n[3/4] Evaluating trained policy...\n")
    eval_result = evaluate(agent, n_episodes=args.eval_episodes)
    plot_evaluation(eval_result, save_path="outputs/evaluation_results.png")

    if not args.no_tuning:
        print("\n[4/4] Hyperparameter grid search (this may take a few minutes)...\n")
        from hyperparameter_tuning import grid_search
        grid_search(save_path="outputs/hyperparameter_results.png")
    else:
        print("\n[4/4] Hyperparameter search skipped (--no-tuning).")

    print("\n" + "=" * 60)
    print("  ALL DONE")
    print("  Outputs written to ./outputs/")
    print("    q_table.npy              - saved Q-table")
    print("    learning_curve.png       - reward & steps over training")
    print("    q_table_heatmap.png      - max Q-value per state")
    print("    evaluation_results.png   - test-episode distributions")
    if not args.no_tuning:
        print("    hyperparameter_results.png - grid search comparison")
    print("=" * 60)

    return agent, history, eval_result


if __name__ == "__main__":
    main()
