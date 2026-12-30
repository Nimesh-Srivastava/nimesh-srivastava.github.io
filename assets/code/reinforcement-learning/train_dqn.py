"""Part 7: train the DQN agent from Part 6 on the Blob environment."""

import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from blob_env import BlobEnv
from dqn_agent import DQNAgent, MODEL_NAME

EPISODES = 20_000
AGGREGATE_STATS_EVERY = 100
MIN_REWARD = -200
SHOW_PREVIEW = False

epsilon = 1.0
EPSILON_DECAY = 0.99975
MIN_EPSILON = 0.001

random.seed(1)
np.random.seed(1)
tf.random.set_seed(1)

env = BlobEnv()
os.makedirs("models", exist_ok=True)
agent = DQNAgent(env)
ep_rewards = [-200]

for episode in tqdm(range(1, EPISODES + 1), unit="episode"):
    agent.logger.step = episode
    episode_reward = 0
    current_state = env.reset()
    done = False

    while not done:
        if np.random.random() > epsilon:
            action = int(np.argmax(agent.get_qs(current_state)))
        else:
            action = random.randint(0, env.ACTION_SPACE_SIZE - 1)

        new_state, reward, done = env.step(action)
        episode_reward += reward

        if SHOW_PREVIEW and episode % AGGREGATE_STATS_EVERY == 0:
            env.render()

        agent.update_replay_memory((current_state, action, reward, new_state, done))
        agent.train(done)
        current_state = new_state

    ep_rewards.append(episode_reward)

    if episode % AGGREGATE_STATS_EVERY == 0 or episode == 1:
        recent = ep_rewards[-AGGREGATE_STATS_EVERY:]
        average_reward = float(np.mean(recent))
        min_reward = float(np.min(recent))
        max_reward = float(np.max(recent))

        agent.logger.update_stats(
            reward_avg=average_reward,
            reward_min=min_reward,
            reward_max=max_reward,
            epsilon=epsilon,
        )

        if min_reward >= MIN_REWARD:
            agent.model.save(
                f"models/{MODEL_NAME}__{max_reward:_>7.2f}max_"
                f"{average_reward:_>7.2f}avg_{min_reward:_>7.2f}min__"
                f"{episode}.keras"
            )

    if epsilon > MIN_EPSILON:
        epsilon = max(MIN_EPSILON, epsilon * EPSILON_DECAY)

output = Path("assets/images/reinforcement-learning/dqn-rewards.png")
output.parent.mkdir(parents=True, exist_ok=True)
window = min(AGGREGATE_STATS_EVERY, len(ep_rewards))
moving_avg = np.convolve(ep_rewards, np.ones(window) / window, mode="valid")

plt.figure(figsize=(8, 5))
plt.plot(moving_avg)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("DQN training reward (moving average)")
plt.tight_layout()
plt.savefig(output, dpi=150)
plt.show()
