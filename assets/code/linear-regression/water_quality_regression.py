"""Simple linear regression example on synthetic water-quality data.

Run from the repository root:
    python assets/code/linear-regression/water_quality_regression.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("assets/data/water_quality.csv")
OUTPUT_DIR = Path("assets/images/simple-linear-regression")


def normalize_quality(series, lower, upper, ideal_low, ideal_high):
    """Map a water-quality measurement to a 0-100 score."""
    values = series.to_numpy(dtype=float)
    scores = np.full(len(values), 100.0)
    below = values < ideal_low
    above = values > ideal_high

    scores[below] = 100 * (values[below] - lower) / (ideal_low - lower)
    scores[above] = 100 * (upper - values[above]) / (upper - ideal_high)
    return np.clip(scores, 0, 100)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])

    # Illustrative parameter ranges. Good values score 100, values outside
    # [lower, upper] score 0.
    ranges = {
        "pH": (6.0, 9.5, 7.0, 8.5),
        "EC": (500, 3000, 500, 1500),
        "TDS": (200, 2000, 200, 1000),
    }
    weights = {"pH": 0.4, "EC": 0.3, "TDS": 0.3}

    for column, (lower, upper, ideal_low, ideal_high) in ranges.items():
        df[f"{column}_score"] = normalize_quality(
            df[column], lower, upper, ideal_low, ideal_high
        )

    df["WQI"] = sum(
        df[f"{column}_score"] * weight for column, weight in weights.items()
    )

    # Convert dates to a numeric feature while keeping a copy for plotting.
    df["DateOrdinal"] = df["Date"].map(pd.Timestamp.toordinal)

    X = df[["DateOrdinal"]]
    y = df["WQI"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("Regression results")
    print(f"MSE : {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R^2 : {r2:.2f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dates = df.loc[X_test.index, "Date"]
    order = np.argsort(dates)
    dates = dates.to_numpy()[order]
    actual = y_test.to_numpy()[order]
    predicted = y_pred[order]

    plt.figure(figsize=(10, 5))
    plt.scatter(dates, actual, label="Actual", alpha=0.7)
    plt.plot(dates, predicted, color="tab:blue", linewidth=2, label="Predicted")
    plt.title("Linear Regression: WQI over Time")
    plt.xlabel("Date")
    plt.ylabel("Water Quality Index (WQI)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wqi-regression.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.scatter(actual, predicted, alpha=0.7)
    limits = [
        min(actual.min(), predicted.min()),
        max(actual.max(), predicted.max()),
    ]
    plt.plot(limits, limits, linestyle="--", color="gray", label="Perfect prediction")
    plt.title(f"Actual vs Predicted WQI (R^2 = {r2:.2f})")
    plt.xlabel("Actual WQI")
    plt.ylabel("Predicted WQI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual-vs-predicted.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
