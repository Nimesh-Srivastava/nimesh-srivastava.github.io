"""Part 2: explore the MountainCar-v0 environment and inspect its spaces."""

import gymnasium as gym
import numpy as np

DISCRETE_OS_SIZE = None  # filled after the environment is created

env = gym.make("MountainCar-v0", render_mode="human")
observation, info = env.reset(seed=42)

print("Observation high :", env.observation_space.high)
print("Observation low  :", env.observation_space.low)
print("Number of actions:", env.action_space.n)

done = False
while not done:
    action = 2  # push right every step as a quick exploration example
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()

# Discretize the two continuous observation dimensions into 20 buckets each.
DISCRETE_OS_SIZE = [20] * len(env.observation_space.high)
discrete_os_win_size = (
    env.observation_space.high - env.observation_space.low
) / np.array(DISCRETE_OS_SIZE)

# The Q-table has one value per state bucket and action.
rng = np.random.default_rng(42)
q_table = rng.uniform(
    low=-2,
    high=0,
    size=(DISCRETE_OS_SIZE + [env.action_space.n]),
)

print("Window size:", discrete_os_win_size)
print("Q-table shape:", q_table.shape)
