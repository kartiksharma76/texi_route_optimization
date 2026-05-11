import numpy as np


class QLearningAgent:
    """
    Q-Learning agent for the Taxi-v3 Gymnasium environment.

    Maintains a Q-table of shape (n_states, n_actions) and updates it
    using the Bellman equation after each step.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_table = np.zeros((n_states, n_actions))

    def choose_action(self, state: int, training: bool = True) -> int:
        """Epsilon-greedy action selection."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[state]))

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """Update Q-table using the Bellman equation."""
        best_next = 0.0 if done else np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error

    def decay_epsilon(self):
        """Apply epsilon decay after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath: str):
        """Save Q-table to a .npy file."""
        np.save(filepath, self.q_table)
        print(f"Q-table saved -> {filepath}")

    def load(self, filepath: str):
        """Load Q-table from a .npy file."""
        self.q_table = np.load(filepath)
        print(f"Q-table loaded <- {filepath}")
