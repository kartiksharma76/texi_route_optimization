import numpy as np
import gymnasium as gym

from q_agent import QLearningAgent


def evaluate(
    agent: QLearningAgent,
    n_episodes: int = 100,
    max_steps: int = 200,
    render_first: int = 0,
    verbose: bool = True,
):
    """
    Evaluate a trained agent on the Taxi-v3 environment (greedy policy).

    Parameters
    ----------
    agent         : trained QLearningAgent
    n_episodes    : number of test episodes
    max_steps     : step cap per episode
    render_first  : render this many episodes in the terminal (0 = none)
    verbose       : print per-episode stats and summary

    Returns
    -------
    dict with mean / std / min / max reward and steps-to-completion
    """
    render_mode = "ansi" if render_first > 0 else None
    env = gym.make("Taxi-v3", render_mode=render_mode)

    rewards = []
    steps_list = []
    successes = 0

    for ep in range(1, n_episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        steps = 0
        done = False

        while not done and steps < max_steps:
            action = agent.choose_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            state = next_state

            if ep <= render_first:
                frame = env.render()
                print(frame)

        rewards.append(total_reward)
        steps_list.append(steps)

        if done and total_reward > -100:
            successes += 1

        if verbose and ep <= 10:
            status = "SUCCESS" if (done and total_reward > -100) else "FAILED "
            print(f"  Episode {ep:>4}: reward={total_reward:>7.1f}  steps={steps:>4}  [{status}]")

    env.close()

    result = {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_steps": float(np.mean(steps_list)),
        "success_rate": successes / n_episodes * 100,
        "rewards": rewards,
        "steps": steps_list,
    }

    if verbose:
        print(f"\n{'='*50}")
        print(f"Evaluation over {n_episodes} episodes")
        print(f"  Mean reward   : {result['mean_reward']:>8.2f} +/- {result['std_reward']:.2f}")
        print(f"  Min / Max     : {result['min_reward']:>8.2f} / {result['max_reward']:.2f}")
        print(f"  Mean steps    : {result['mean_steps']:>8.2f}")
        print(f"  Success rate  : {result['success_rate']:>8.1f}%")
        print(f"{'='*50}")

    return result


if __name__ == "__main__":
    env_tmp = gym.make("Taxi-v3")
    agent = QLearningAgent(env_tmp.observation_space.n, env_tmp.action_space.n)
    env_tmp.close()
    agent.load("q_table.npy")
    evaluate(agent, n_episodes=100, render_first=1)
