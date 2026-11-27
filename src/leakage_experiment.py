import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from features import (
    load_feature_table,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


def build_pipeline(numeric_features, categorical_features):
    """Build a preprocessing and Random Forest classification pipeline."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    return model


def run_leakage_experiment():
    """Compare validation performance with and without leakage features."""

    df = load_feature_table()

    y = df["churned"]

    # Reproduce the exact assignment split
    indices = df.index.to_numpy()

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        stratify=y.iloc[train_val_idx],
        random_state=42
    )

    train_df = df.loc[train_idx]
    val_df = df.loc[val_idx]

    # Experiment 1: legitimate features only
    normal_numeric = NUMERIC_FEATURES.copy()
    normal_categorical = CATEGORICAL_FEATURES.copy()

    # Experiment 2: add the two leakage features
    leakage_numeric = normal_numeric + [
        "next_cycle_recharge_inr"
    ]

    leakage_categorical = normal_categorical + [
        "closure_request_logged"
    ]

    experiments = {
        "Without leakage": (
            normal_numeric,
            normal_categorical
        ),
        "With leakage": (
            leakage_numeric,
            leakage_categorical
        )
    }

    print("\nLEAKAGE EXPERIMENT RESULTS")
    print("=" * 55)

    for name, (numeric_cols, categorical_cols) in experiments.items():

        feature_cols = numeric_cols + categorical_cols

        X_train = train_df[feature_cols]
        X_val = val_df[feature_cols]

        y_train = train_df["churned"]
        y_val = val_df["churned"]

        model = build_pipeline(
            numeric_cols,
            categorical_cols
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        f1 = f1_score(
            y_val,
            predictions,
            pos_label=1
        )

        print(f"\n{name}")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Churn F1: {f1:.3f}")

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    run_leakage_experiment()