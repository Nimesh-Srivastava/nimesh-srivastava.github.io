"""Part 5: a simple custom grid-world environment for Q-learning.

The Blob class supports nine actions (eight directions plus staying still) so
the same environment can be reused with the DQN in Parts 6-7. The tabular
Q-learning demo in this file uses the four diagonal actions.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2

SIZE = 10
MOVE_PENALTY = 1
ENEMY_PENALTY = 300
FOOD_REWARD = 25

LEARNING_RATE = 0.1
DISCOUNT = 0.95
EPSILON = 0.9
EPS_DECAY = 0.9998
HM_EPISODES = 25_000
SHOW_EVERY = 500

PLAYER_N = 1
FOOD_N = 2
ENEMY_N = 3

# Colours are in BGR format because OpenCV expects BGR.
COLORS = {
    PLAYER_N: (255, 175, 0),
    FOOD_N: (0, 255, 0),
    ENEMY_N: (0, 0, 255),
}


class Blob:
    def __init__(self, size=SIZE):
        self.size = size
        self.x = np.random.randint(0, size)
        self.y = np.random.randint(0, size)

    def __str__(self):
        return f"({self.x}, {self.y})"

    def __sub__(self, other):
        return (self.x - other.x, self.y - other.y)

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y

    def action(self, choice):
        moves = [
            (1, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (0, 0),
        ]
        dx, dy = moves[choice]
        self.move(x=dx, y=dy)

    def move(self, x=None, y=None):
        if x is None:
            self.x += np.random.randint(-1, 2)
        else:
            self.x += x

        if y is None:
            self.y += np.random.randint(-1, 2)
        else:
            self.y += y

        self.x = int(np.clip(self.x, 0, self.size - 1))
        self.y = int(np.clip(self.y, 0, self.size - 1))


class BlobEnv:
    SIZE = 10
    RETURN_IMAGES = True
    MOVE_PENALTY = 1
    ENEMY_PENALTY = 300
    FOOD_REWARD = 25
    OBSERVATION_SPACE_VALUES = (SIZE, SIZE, 3)
    ACTION_SPACE_SIZE = 9
    PLAYER_N = 1
    FOOD_N = 2
    ENEMY_N = 3
    d = {
        1: (255, 175, 0),
        2: (0, 255, 0),
        3: (0, 0, 255),
    }

    def reset(self):
        self.player = Blob(self.SIZE)
        self.food = Blob(self.SIZE)
        while self.food == self.player:
            self.food = Blob(self.SIZE)
        self.enemy = Blob(self.SIZE)
        while self.enemy == self.player or self.enemy == self.food:
            self.enemy = Blob(self.SIZE)

        self.episode_step = 0

        if self.RETURN_IMAGES:
            observation = np.array(self.get_image())
        else:
            observation = (self.player - self.food) + (self.player - self.enemy)
        return observation

    def step(self, action):
        self.episode_step += 1
        self.player.action(action)

        if self.RETURN_IMAGES:
            new_observation = np.array(self.get_image())
        else:
            new_observation = (self.player - self.food) + (self.player - self.enemy)

        if self.player == self.enemy:
            reward = -self.ENEMY_PENALTY
        elif self.player == self.food:
            reward = self.FOOD_REWARD
        else:
            reward = -self.MOVE_PENALTY

        done = (
            reward == self.FOOD_REWARD
            or reward == -self.ENEMY_PENALTY
            or self.episode_step >= 200
        )
        return new_observation, reward, done

    def render(self):
        img = Image.fromarray(self.get_image()).resize((300, 300))
        cv2.imshow("Blob environment", np.array(img))
        cv2.waitKey(1)

    def get_image(self):
        canvas = np.zeros((self.SIZE, self.SIZE, 3), dtype=np.uint8)
        canvas[self.food.x][self.food.y] = self.d[self.FOOD_N]
        canvas[self.enemy.x][self.enemy.y] = self.d[self.ENEMY_N]
        canvas[self.player.x][self.player.y] = self.d[self.PLAYER_N]
        return canvas


def train():
    np.random.seed(42)
    q_table = {}
    for x1 in range(-SIZE + 1, SIZE):
        for y1 in range(-SIZE + 1, SIZE):
            for x2 in range(-SIZE + 1, SIZE):
                for y2 in range(-SIZE + 1, SIZE):
                    q_table[((x1, y1), (x2, y2))] = np.random.uniform(-5, 0, 4)

    episode_rewards = []
    epsilon = EPSILON

    for episode in range(HM_EPISODES):
        player = Blob()
        food = Blob()
        enemy = Blob()

        show = episode % SHOW_EVERY == 0
        if show:
            recent = episode_rewards[-SHOW_EVERY:]
            mean_reward = float(np.mean(recent)) if recent else 0.0
            print(f"episode {episode} | epsilon {epsilon:.4f} | mean {mean_reward:.1f}")

        episode_reward = 0
        for _ in range(200):
            observation = (player - food, player - enemy)

            if np.random.random() > epsilon:
                action = int(np.argmax(q_table[observation]))
            else:
                action = int(np.random.randint(0, 4))

            player.action(action)

            if player == enemy:
                reward = -ENEMY_PENALTY
            elif player == food:
                reward = FOOD_REWARD
            else:
                reward = -MOVE_PENALTY

            new_observation = (player - food, player - enemy)
            max_future_q = np.max(q_table[new_observation])
            current_q = q_table[observation][action]

            if reward == FOOD_REWARD:
                new_q = FOOD_REWARD
            elif reward == -ENEMY_PENALTY:
                new_q = -ENEMY_PENALTY
            else:
                new_q = (1 - LEARNING_RATE) * current_q + LEARNING_RATE * (
                    reward + DISCOUNT * max_future_q
                )

            q_table[observation][action] = new_q
            episode_reward += reward

            if show:
                canvas = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
                canvas[food.y][food.x] = COLORS[FOOD_N]
                canvas[player.y][player.x] = COLORS[PLAYER_N]
                canvas[enemy.y][enemy.x] = COLORS[ENEMY_N]
                frame = np.array(Image.fromarray(canvas).resize((300, 300)))
                cv2.imshow("Blob environment", frame)
                wait_ms = 500 if reward in (FOOD_REWARD, -ENEMY_PENALTY) else 1
                if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                    break

            if reward in (FOOD_REWARD, -ENEMY_PENALTY):
                break

        episode_rewards.append(episode_reward)
        epsilon *= EPS_DECAY

    cv2.destroyAllWindows()

    window = min(SHOW_EVERY, len(episode_rewards))
    moving_avg = np.convolve(
        episode_rewards, np.ones(window) / window, mode="valid"
    )

    output = Path("assets/images/reinforcement-learning/blob-rewards.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(moving_avg)
    plt.ylabel(f"Reward ({window}-episode moving average)")
    plt.xlabel("Episode")
    plt.title("Custom Blob environment learning curve")
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.show()


if __name__ == "__main__":
    train()
