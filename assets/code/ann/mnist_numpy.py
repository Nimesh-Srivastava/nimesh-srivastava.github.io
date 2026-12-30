"""A one-hidden-layer neural network on MNIST using only NumPy.

The CSV is expected to have one row per image: label, followed by 784 pixels.
Download the Kaggle "MNIST Dataset" (mnist_train.csv) and pass its path:

    python assets/code/ann/mnist_numpy.py --csv path/to/mnist_train.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_mnist_csv(path, train_size=10_000, test_size=2_000):
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    labels = data[:, 0].astype(int)
    pixels = data[:, 1:].T.astype(float) / 255.0

    total = train_size + test_size
    if pixels.shape[1] < total:
        raise ValueError(f"CSV has {pixels.shape[1]} rows; need at least {total}")

    X_train = pixels[:, :train_size]
    y_train = labels[:train_size]
    X_test = pixels[:, train_size:total]
    y_test = labels[train_size:total]
    return X_train, y_train, X_test, y_test


def one_hot(labels, num_classes=10):
    Y = np.zeros((num_classes, labels.size))
    Y[labels, np.arange(labels.size)] = 1
    return Y


def init_params(seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / 784), (10, 784))
    b1 = np.zeros((10, 1))
    W2 = rng.normal(0, np.sqrt(2 / 10), (10, 10))
    b2 = np.zeros((10, 1))
    return W1, b1, W2, b2


def relu(Z):
    return np.maximum(0, Z)


def softmax(Z):
    shifted = Z - np.max(Z, axis=0, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=0, keepdims=True)


def forward(X, params):
    W1, b1, W2, b2 = params
    Z1 = W1 @ X + b1
    A1 = relu(Z1)
    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2)
    return (Z1, A1, Z2, A2)


def cross_entropy(A2, Y):
    return -np.sum(Y * np.log(A2 + 1e-9)) / Y.shape[1]


def backward(X, Y, params, cache):
    W1, b1, W2, b2 = params
    Z1, A1, Z2, A2 = cache
    m = X.shape[1]

    dZ2 = (A2 - Y) / m
    dW2 = dZ2 @ A1.T
    db2 = np.sum(dZ2, axis=1, keepdims=True)

    dZ1 = (W2.T @ dZ2) * (Z1 > 0)
    dW1 = dZ1 @ X.T
    db1 = np.sum(dZ1, axis=1, keepdims=True)

    return dW1, db1, dW2, db2


def accuracy(X, y, params):
    _, _, _, A2 = forward(X, params)
    predictions = np.argmax(A2, axis=0)
    return np.mean(predictions == y)


def train(X, y, X_test, y_test, iterations=400, learning_rate=0.5):
    params = init_params()
    Y = one_hot(y)
    history = {"loss": [], "train_acc": [], "test_acc": []}

    for iteration in range(1, iterations + 1):
        cache = forward(X, params)
        loss = cross_entropy(cache[3], Y)

        gradients = backward(X, Y, params, cache)
        params = tuple(
            parameter - learning_rate * gradient
            for parameter, gradient in zip(params, gradients)
        )

        if iteration % 20 == 0 or iteration == 1:
            train_acc = accuracy(X, y, params)
            test_acc = accuracy(X_test, y_test, params)
            history["loss"].append(loss)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(test_acc)
            print(
                f"iter {iteration:4d} | loss {loss:.3f} | "
                f"train acc {train_acc:.3f} | test acc {test_acc:.3f}"
            )

    return params, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to mnist_train.csv")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--out", default="assets/images/ann/training-curve.png")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist_csv(args.csv)
    _, history = train(
        X_train, y_train, X_test, y_test, iterations=args.iterations
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(1, len(history["loss"]) + 1) * 20

    plt.figure(figsize=(10, 4))
    plt.plot(steps, history["loss"], label="Cross-entropy loss")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training loss")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(steps, history["train_acc"], label="Train accuracy")
    plt.plot(steps, history["test_acc"], label="Test accuracy")
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy over training")
    plt.tight_layout()
    plt.savefig(out_path.with_name("accuracy-curve.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
