"""Part 6: a Deep Q-Network agent for the Blob environment."""

import random
import time
from collections import deque

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

REPLAY_MEMORY_SIZE = 50_000
MIN_REPLAY_MEMORY_SIZE = 1_000
MINIBATCH_SIZE = 64
DISCOUNT = 0.99
UPDATE_TARGET_EVERY = 5
MODEL_NAME = "256x2"


class TensorBoardLogger:
    def __init__(self, log_dir):
        self.writer = tf.summary.create_file_writer(log_dir)
        self.step = 0

    def update_stats(self, **stats):
        with self.writer.as_default():
            for name, value in stats.items():
                tf.summary.scalar(name, value, step=self.step)
            self.writer.flush()


class DQNAgent:
    def __init__(self, env):
        self.env = env
        self.model = self.create_model()
        self.target_model = self.create_model()
        self.target_model.set_weights(self.model.get_weights())

        self.replay_memory = deque(maxlen=REPLAY_MEMORY_SIZE)
        self.logger = TensorBoardLogger(
            log_dir=f"logs/{MODEL_NAME}-{int(time.time())}"
        )
        self.target_update_counter = 0

    def create_model(self):
        model = keras.Sequential(
            [
                layers.Input(shape=self.env.OBSERVATION_SPACE_VALUES),
                layers.Conv2D(256, (3, 3), activation="relu"),
                layers.MaxPooling2D(2, 2),
                layers.Dropout(0.2),
                layers.Conv2D(256, (3, 3), activation="relu"),
                layers.MaxPooling2D(2, 2),
                layers.Dropout(0.2),
                layers.Flatten(),
                layers.Dense(64, activation="relu"),
                layers.Dense(self.env.ACTION_SPACE_SIZE, activation="linear"),
            ]
        )
        model.compile(
            loss="mse",
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
        )
        return model

    def update_replay_memory(self, transition):
        self.replay_memory.append(transition)

    def get_qs(self, state):
        state = np.asarray(state, dtype=np.float32) / 255.0
        return self.model(state[np.newaxis, ...], training=False).numpy()[0]

    def train(self, terminal_state):
        if len(self.replay_memory) < MIN_REPLAY_MEMORY_SIZE:
            return

        minibatch = random.sample(self.replay_memory, MINIBATCH_SIZE)

        current_states = (
            np.array([transition[0] for transition in minibatch], dtype=np.float32)
            / 255.0
        )
        current_qs_list = self.model(current_states, training=False).numpy()

        new_states = (
            np.array([transition[3] for transition in minibatch], dtype=np.float32)
            / 255.0
        )
        future_qs_list = self.target_model(new_states, training=False).numpy()

        X = []
        y = []

        for index, (_, action, reward, _, done) in enumerate(minibatch):
            if not done:
                max_future_q = np.max(future_qs_list[index])
                new_q = reward + DISCOUNT * max_future_q
            else:
                new_q = reward

            current_qs = current_qs_list[index].copy()
            current_qs[action] = new_q

            X.append(current_states[index])
            y.append(current_qs)

        self.model.fit(
            np.array(X),
            np.array(y),
            batch_size=MINIBATCH_SIZE,
            verbose=0,
            shuffle=False,
        )

        if terminal_state:
            self.target_update_counter += 1

        if self.target_update_counter > UPDATE_TARGET_EVERY:
            self.target_model.set_weights(self.model.get_weights())
            self.target_update_counter = 0
