# Technical Analysis & Documentation: Taxi Route Optimization

This document provides a comprehensive step-by-step analysis of the Taxi-v3 Reinforcement Learning project, the technologies employed, and the underlying mathematical principles.

---

## 1. Project Overview
The goal of this project is to train an autonomous agent (a taxi) to navigate a 5x5 grid, pick up a passenger from one of four locations, and drop them off at a target destination in the fewest possible steps. This is achieved using **Q-Learning**, a fundamental Reinforcement Learning algorithm.

## 2. Technology Stack

### Backend / Core Logic (Python)
- **Python 3.x**: Core programming language.
- **Gymnasium (OpenAI Gym)**: Toolkit for developing and comparing reinforcement learning algorithms. It provides the `Taxi-v3` environment.
- **NumPy**: Used for high-performance matrix operations and managing the Q-table.
- **Matplotlib**: Generates static analytical charts for training progress and Q-table heatmaps.

### Frontend / Visualization (Web)
- **HTML5 & Vanilla CSS**: Structure and premium styling (Glassmorphism, Dark mode).
- **JavaScript (ES6+)**: Re-implementation of the Taxi environment and Q-learning logic for zero-latency browser execution.
- **Chart.js**: Integration for professional-grade, interactive learning curves with EMA smoothing and gradient fills.

---

## 3. Core Algorithm: Q-Learning
Q-Learning is a **model-free** reinforcement learning algorithm that learns the value of an action in a particular state.

### The Bellman Equation
The agent updates its knowledge using the following formula:
`Q(s, a) ← Q(s, a) + α · [r + γ · max(Q(s', a')) - Q(s, a)]`

- **`s` / `s'`**: Current state / Next state.
- **`a` / `a'`**: Action taken / Best future action.
- **`r`**: Reward received.
- **`α` (Alpha)**: Learning rate — how much new information overrides old.
- **`γ` (Gamma)**: Discount factor — importance of future rewards.

### Epsilon-Greedy Strategy
To balance **Exploration** (trying new things) and **Exploitation** (using what it knows):
- With probability **ε (Epsilon)**, the agent takes a random action.
- Otherwise, it takes the best known action (`argmax`).
- Epsilon decays over time (e.g., from 1.0 to 0.01) as the agent becomes more confident.

---

## 4. Environment: Taxi-v3
- **State Space (500 states)**: 25 taxi positions × 5 passenger locations × 4 destinations.
- **Action Space (6 actions)**: South (0), North (1), East (2), West (3), Pickup (4), Dropoff (5).
- **Rewards**:
    - **-1** per step (encourages speed).
    - **+20** for successful delivery.
    - **-10** for illegal pickup/dropoff actions.

---

## 5. Step-by-Step Workflow

### Phase 1: Initialization
1. Create a **Q-Table** initialized to zeros (a 500x6 matrix).
2. Set hyperparameters (LR: 0.1, Gamma: 0.99, Epsilon: 1.0).

### Phase 2: Training Loop
1. **Reset**: Start a new episode at a random position.
2. **Choose Action**: Use epsilon-greedy to pick an action.
3. **Execute**: Move the taxi, get the reward and the next state.
4. **Update**: Apply the Bellman equation to update the Q-value for that state-action pair.
5. **Repeat**: Continue until the passenger is dropped off or 200 steps pass.
6. **Decay**: Reduce Epsilon slightly after each episode.

### Phase 3: Evaluation & Visualization
1. Run the agent using only the **best actions** (Epsilon = 0).
2. Calculate the success rate and average steps.
3. Plot the **Learning Curves** (Rewards vs. Episodes) to visualize convergence.

---

## 7. Project Analysis
- **Convergence**: The agent typically "learns" the optimal route within 2,000–5,000 episodes.
- **Efficiency**: Post-training, the agent achieves a **100% success rate** with an average of **12-15 steps** per delivery.
- **Visualization**: The custom dashboard allows for real-time observation of "Policy Arrows," showing exactly what the agent's "brain" is thinking for every cell in the world.
