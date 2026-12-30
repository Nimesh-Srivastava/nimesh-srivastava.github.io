"""Part 4: track and plot training metrics for tabular Q-learning."""

from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

LEARNING_RATE = 0.1
DISCOUNT = 0.95
EPISODES = 2_000
SHOW_EVERY = 500

env = gym.make("MountainCar-v0")

DISCRETE_OS_SIZE = [20] * len(env.observation_space.high)
discrete_os_win_size = (
    env.observation_space.high - env.observation_space.low
) / np.array(DISCRETE_OS_SIZE)

epsilon = 0.5
START_EPSILON_DECAYING = 1
END_EPSILON_DECAYING = EPISODES // 2
epsilon_decay_value = epsilon / (END_EPSILON_DECAYING - START_EPSILON_DECAYING)

rng = np.random.default_rng(42)
q_table = rng.uniform(
    low=-2,
    high=0,
    size=(DISCRETE_OS_SIZE + [env.action_space.n]),
)

ep_rewards = []
aggr_ep_rewards = {"ep": [], "avg": [], "min": [], "max": []}


def get_discrete_state(observation):
    discrete_state = (observation - env.observation_space.low) / discrete_os_win_size
    return tuple(discrete_state.astype(int))


for episode in range(EPISODES):
    episode_reward = 0.0
    observation, _ = env.reset(seed=episode)
    discrete_state = get_discrete_state(observation)
    done = False

    while not done:
        if np.random.random() > epsilon:
            action = int(np.argmax(q_table[discrete_state]))
        else:
            action = int(env.action_space.sample())

        new_observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward
        new_discrete_state = get_discrete_state(new_observation)

        if not done:
            max_future_q = np.max(q_table[new_discrete_state])
            current_q = q_table[discrete_state + (action,)]
            new_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * (
                reward + DISCOUNT * max_future_q
            )
            q_table[discrete_state + (action,)] = new_q
        elif terminated and new_observation[0] >= env.unwrapped.goal_position:
            q_table[discrete_state + (action,)] = 0.0

        discrete_state = new_discrete_state

    if END_EPSILON_DECAYING >= episode >= START_EPSILON_DECAYING:
        epsilon -= epsilon_decay_value

    ep_rewards.append(episode_reward)

    if episode % SHOW_EVERY == 0:
        recent = ep_rewards[-SHOW_EVERY:]
        aggr_ep_rewards["ep"].append(episode)
        aggr_ep_rewards["avg"].append(float(np.mean(recent)))
        aggr_ep_rewards["min"].append(float(np.min(recent)))
        aggr_ep_rewards["max"].append(float(np.max(recent)))
        print(
            f"Episode {episode:4d} | avg {aggr_ep_rewards['avg'][-1]:.1f} "
            f"| min {aggr_ep_rewards['min'][-1]:.1f} "
            f"| max {aggr_ep_rewards['max'][-1]:.1f}"
        )

env.close()

output = Path("assets/images/reinforcement-learning/mountaincar-metrics.png")
output.parent.mkdir(parents=True, exist_ok=True)
plt.figure(figsize=(8, 5))
plt.plot(aggr_ep_rewards["ep"], aggr_ep_rewards["avg"], label="avg")
plt.plot(aggr_ep_rewards["ep"], aggr_ep_rewards["min"], label="min")
plt.plot(aggr_ep_rewards["ep"], aggr_ep_rewards["max"], label="max")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title(f"Reward over episodes (window={SHOW_EVERY})")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(output, dpi=150)
plt.show()
