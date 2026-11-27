import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge


def coefficient_stability():

    df = pd.read_csv("data/clean/subscribers.csv")

    # Only active subscribers
    df = df[df["churned"] == 0].copy()

    features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d"
    ]

    target = "next_cycle_recharge_inr"

    X = df[features]
    y = df[target]

    # Same train-test split as the spend prediction task
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    linear_coefficients = []
    ridge_coefficients = []

    print("\nCOEFFICIENT STABILITY EXPERIMENT")
    print("=" * 70)

    # Five different 80% training samples
    for k in range(5):

        X_sample = X_train.sample(
            frac=0.8,
            random_state=k
        )

        y_sample = y_train.loc[X_sample.index]

        # Linear Regression
        linear_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ])

        linear_pipeline.fit(X_sample, y_sample)

        linear_coefficient = linear_pipeline.named_steps[
            "model"
        ].coef_[features.index("hours_watched_per_week")]

        linear_coefficients.append(linear_coefficient)

        # Ridge Regression with alpha=30
        ridge_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=30))
        ])

        ridge_pipeline.fit(X_sample, y_sample)

        ridge_coefficient = ridge_pipeline.named_steps[
            "model"
        ].coef_[features.index("hours_watched_per_week")]

        ridge_coefficients.append(ridge_coefficient)

        print(f"\nSample {k}")
        print(f"Linear coefficient: {linear_coefficient:.4f}")
        print(f"Ridge coefficient:  {ridge_coefficient:.4f}")

    # Population standard deviation (ddof=0)
    linear_std = np.std(linear_coefficients, ddof=0)
    ridge_std = np.std(ridge_coefficients, ddof=0)

    print("\nSTABILITY RESULTS")
    print("=" * 70)
    print(f"Linear Regression coefficient std: {linear_std:.4f}")
    print(f"Ridge Regression coefficient std:  {ridge_std:.4f}")

    print("\nCOMPARISON")
    if ridge_std < linear_std:
        print("Ridge has more stable coefficients than Linear Regression.")
    else:
        print("Ridge did not show lower coefficient variability in this run.")


if __name__ == "__main__":
    coefficient_stability()
