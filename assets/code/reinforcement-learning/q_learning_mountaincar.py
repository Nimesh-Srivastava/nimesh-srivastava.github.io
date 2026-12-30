"""Part 3: train a tabular Q-learning agent on MountainCar-v0."""

import gymnasium as gym
import numpy as np

LEARNING_RATE = 0.1
DISCOUNT = 0.95
EPISODES = 25_000
SHOW_EVERY = 2_000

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


def get_discrete_state(observation):
    discrete_state = (observation - env.observation_space.low) / discrete_os_win_size
    return tuple(discrete_state.astype(int))


for episode in range(EPISODES):
    render = episode % SHOW_EVERY == 0
    observation, _ = env.reset(seed=episode if render else None)
    discrete_state = get_discrete_state(observation)
    done = False

    while not done:
        if np.random.random() > epsilon:
            action = int(np.argmax(q_table[discrete_state]))
        else:
            action = int(env.action_space.sample())

        new_observation, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        new_discrete_state = get_discrete_state(new_observation)

        if not done:
            max_future_q = np.max(q_table[new_discrete_state])
            current_q = q_table[discrete_state + (action,)]
            new_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * (
                reward + DISCOUNT * max_future_q
            )
            q_table[discrete_state + (action,)] = new_q
        elif terminated and new_observation[0] >= env.unwrapped.goal_position:
            print(f"Goal reached on episode {episode}")
            q_table[discrete_state + (action,)] = 0.0

        discrete_state = new_discrete_state

    if END_EPSILON_DECAYING >= episode >= START_EPSILON_DECAYING:
        epsilon -= epsilon_decay_value

    if episode % SHOW_EVERY == 0:
        print(f"Episode {episode}/{EPISODES}, epsilon={epsilon:.4f}")

env.close()
np.save("mountaincar_q_table.npy", q_table)
