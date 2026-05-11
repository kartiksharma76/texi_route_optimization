# Taxi Route Optimization with Reinforcement Learning

Train a **Q-learning** agent to solve the [Taxi-v3](https://gymnasium.farama.org/environments/toy_text/taxi/)
Gymnasium environment. The agent learns efficient passenger pickup and
drop-off routes using an epsilon-greedy exploration strategy and the
Bellman update rule.

---

## Project Structure

```
taxi_rl_project/
├── main.py                   # Full pipeline entry point
├── q_agent.py                # QLearningAgent class (Q-table, update, epsilon decay)
├── train.py                  # Training loop
├── evaluate.py               # Greedy policy evaluation on test episodes
├── visualize.py              # Learning curve, evaluation, and Q-table heatmap plots
├── hyperparameter_tuning.py  # Grid search over lr / gamma / epsilon_decay
├── requirements.txt          # Python dependencies
└── outputs/                  # Created automatically when you run main.py
    ├── q_table.npy
    ├── learning_curve.png
    ├── q_table_heatmap.png
    ├── evaluation_results.png
    └── hyperparameter_results.png
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python main.py
```

This will:
1. Train the Q-learning agent for **10 000 episodes**
2. Save the Q-table to `outputs/q_table.npy`
3. Plot learning curves (reward per episode, steps to completion, epsilon decay)
4. Evaluate the trained policy on **100 unseen episodes**
5. Run a hyperparameter grid search and plot the comparison chart

### 3. CLI options

| Flag | Default | Description |
|---|---|---|
| `--episodes` | 10000 | Number of training episodes |
| `--eval-episodes` | 100 | Number of evaluation episodes |
| `--lr` | 0.1 | Learning rate (α) |
| `--gamma` | 0.99 | Discount factor (γ) |
| `--epsilon-decay` | 0.995 | Epsilon decay rate per episode |
| `--no-tuning` | — | Skip the hyperparameter grid search |

**Example — quick run, no grid search:**
```bash
python main.py --episodes 5000 --no-tuning
```

**Example — custom hyperparameters:**
```bash
python main.py --episodes 15000 --lr 0.15 --gamma 0.99 --epsilon-decay 0.999
```

---

## Environment: Taxi-v3

| | |
|---|---|
| **State space** | 500 discrete states (taxi position × passenger location × destination) |
| **Action space** | 6 actions: North, South, East, West, Pickup, Dropoff |
| **Rewards** | +20 for successful delivery, −1 per step, −10 for illegal pickup/dropoff |
| **Goal** | Deliver the passenger in as few steps as possible |

---

## Algorithm: Q-Learning

The agent maintains a **Q-table** Q(s, a) of shape (500, 6) initialised to zeros.
After each step it applies the Bellman update:

```
Q(s, a) ← Q(s, a) + α · [r + γ · max_a' Q(s', a') − Q(s, a)]
```

**Exploration:** ε-greedy — with probability ε take a random action,
otherwise take the greedy action `argmax_a Q(s, a)`.

**ε decay:** After each episode `ε ← max(ε_min, ε × ε_decay)`.

### Key Hyperparameters

| Parameter | Symbol | Default | Effect |
|---|---|---|---|
| Learning rate | α | 0.1 | Controls how fast Q-values update |
| Discount factor | γ | 0.99 | Weight of future rewards vs immediate |
| Epsilon | ε | 1.0 | Initial exploration rate |
| Epsilon decay | | 0.995 | Rate at which exploration falls |
| Epsilon min | | 0.01 | Minimum exploration floor |

---

## Outputs

| File | Description |
|---|---|
| `outputs/q_table.npy` | Saved Q-table (500 × 6 numpy array) |
| `outputs/learning_curve.png` | 3-panel chart: rewards, steps, epsilon over training |
| `outputs/q_table_heatmap.png` | Max Q-value per state heatmap |
| `outputs/evaluation_results.png` | Reward & steps distributions on test episodes |
| `outputs/hyperparameter_results.png` | Grid search comparison bar chart |

---

## Evaluation Metrics

- **Average reward per episode** — primary learning signal
- **Steps to completion** — measures route efficiency
- **Success rate** — fraction of episodes where the taxi successfully delivered the passenger
- **Learning curve** — convergence speed and stability

A well-trained agent typically achieves:
- Average reward ≥ 7 over 100 evaluation episodes
- Average steps ≤ 15
- Success rate ≥ 98%
