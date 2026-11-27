import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def spend_prediction():

    # Load subscriber data
    df = pd.read_csv("data/clean/subscribers.csv")

    # Use only subscribers who have not churned
    df = df[df["churned"] == 0].copy()

    # Features and target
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

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nRECHARGE PREDICTION")
    print("=" * 70)
    print("Eligible subscribers:", len(df))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # Common evaluation function
    def evaluate_model(name, model, X_test, y_test):

        predictions = model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        print(f"\n{name}")
        print("-" * 50)
        print(f"Test R2:  {r2:.4f}")
        print(f"Test MAE: {mae:.2f}")
        print(f"Test RMSE: {rmse:.2f}")

        return {
            "Model": name,
            "Test_R2": r2,
            "Test_MAE": mae,
            "Test_RMSE": rmse
        }

    results = []

    # 1. Linear Regression
    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_pipeline.fit(X_train, y_train)

    results.append(
        evaluate_model(
            "Linear Regression",
            linear_pipeline,
            X_test,
            y_test
        )
    )

    # 2. Ridge Regression with GridSearchCV
    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ])

    ridge_parameters = {
        "model__alpha": [
            0.001, 0.01, 0.1, 0.5, 1,
            2, 3, 10, 30, 100
        ]
    }

    ridge_search = GridSearchCV(
        ridge_pipeline,
        ridge_parameters,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    ridge_search.fit(X_train, y_train)

    best_ridge = ridge_search.best_estimator_

    print("\nRIDGE BEST PARAMETERS")
    print(ridge_search.best_params_)
    print("Ridge CV R2:", round(ridge_search.best_score_, 4))

    results.append(
        evaluate_model(
            "Ridge Regression",
            best_ridge,
            X_test,
            y_test
        )
    )

    # 3. Lasso Regression with GridSearchCV
    lasso_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(max_iter=10000))
    ])

    lasso_parameters = {
        "model__alpha": [
            0.001, 0.01, 0.1, 0.5, 1,
            2, 3, 10, 30, 100
        ]
    }

    lasso_search = GridSearchCV(
        lasso_pipeline,
        lasso_parameters,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    lasso_search.fit(X_train, y_train)

    best_lasso = lasso_search.best_estimator_

    print("\nLASSO BEST PARAMETERS")
    print(lasso_search.best_params_)
    print("Lasso CV R2:", round(lasso_search.best_score_, 4))

    results.append(
        evaluate_model(
            "Lasso Regression",
            best_lasso,
            X_test,
            y_test
        )
    )

    # Final comparison
    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print("=" * 70)
    print(results_df.round(4).to_string(index=False))

    # Save fitted models for the next Part C tasks
    os.makedirs("outputs", exist_ok=True)

    import joblib

    joblib.dump(best_ridge, "outputs/best_ridge_model.joblib")
    joblib.dump(best_lasso, "outputs/best_lasso_model.joblib")

    print("\nSaved:")
    print("outputs/best_ridge_model.joblib")
    print("outputs/best_lasso_model.joblib")

    print("\nSPEND PREDICTION COMPLETED!")


if __name__ == "__main__":
    spend_prediction()