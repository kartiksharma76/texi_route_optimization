import time
import numpy as np
import gymnasium as gym

from q_agent import QLearningAgent


def train(
    n_episodes: int = 10_000,
    learning_rate: float = 0.1,
    discount_factor: float = 0.99,
    epsilon: float = 1.0,
    epsilon_min: float = 0.01,
    epsilon_decay: float = 0.995,
    max_steps_per_episode: int = 200,
    print_every: int = 1_000,
):
    """
    Train a Q-learning agent on the Taxi-v3 environment.

    Returns
    -------
    agent        : trained QLearningAgent
    history      : dict with episode rewards, steps, and epsilon values
    """
    env = gym.make("Taxi-v3")
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    agent = QLearningAgent(
        n_states=n_states,
        n_actions=n_actions,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
    )

    rewards_per_episode = []
    steps_per_episode = []
    epsilon_history = []

    print(f"{'Episode':>10} {'Avg Reward (last 100)':>22} {'Avg Steps (last 100)':>22} {'Epsilon':>10}")
    print("-" * 70)

    start = time.time()

    for episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for _ in range(max_steps_per_episode):
            action = agent.choose_action(state, training=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.update(state, action, float(reward), next_state, done)

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        agent.decay_epsilon()

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)
        epsilon_history.append(agent.epsilon)

        if episode % (print_every // 10) == 0 or episode == n_episodes:
            pct = (episode / n_episodes) * 100
            bar_len = 20
            filled = int(bar_len * episode // n_episodes)
            bar = "█" * filled + "░" * (bar_len - filled)
            
            avg_reward = np.mean(rewards_per_episode[-100:])
            avg_steps = np.mean(steps_per_episode[-100:])
            
            # Print update on same line using carriage return
            print(f"\rProgress: [{bar}] {pct:>3.0f}% | Ep: {episode:>6} | Reward: {avg_reward:>6.1f}", end="")
            
            if episode % print_every == 0 or episode == n_episodes:
                print(f"\n{episode:>10} {avg_reward:>22.2f} {avg_steps:>22.2f} {agent.epsilon:>10.4f}")

    elapsed = time.time() - start
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final epsilon : {agent.epsilon:.4f}")
    print(f"Final avg reward (last 100 eps): {np.mean(rewards_per_episode[-100:]):.2f}")

    env.close()

    history = {
        "rewards": rewards_per_episode,
        "steps": steps_per_episode,
        "epsilon": epsilon_history,
    }
    return agent, history


if __name__ == "__main__":
    agent, history = train()
    agent.save("q_table.npy")
