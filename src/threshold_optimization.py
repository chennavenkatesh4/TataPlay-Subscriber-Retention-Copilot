import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from features import load_feature_table, FEATURE_COLUMNS
from preprocessing import build_preprocessor


# Business costs from the assignment
MISSED_CHURN_COST = 1200
UNNECESSARY_OFFER_COST = 300

THRESHOLDS = [
    round(x, 2) for x in
    [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
     0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
]


def load_split_data():

    df = load_feature_table()

    y = df["churned"]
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

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["churned"]

    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["churned"]

    return X_train, y_train, X_val, y_val


def calculate_business_cost(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    actual = y_true.to_numpy()

    false_negatives = (
        (actual == 1) & (predictions == 0)
    ).sum()

    false_positives = (
        (actual == 0) & (predictions == 1)
    ).sum()

    total_cost = (
        false_negatives * MISSED_CHURN_COST
        + false_positives * UNNECESSARY_OFFER_COST
    )

    return false_negatives, false_positives, total_cost


def optimize_threshold(model_name, model, X_train, y_train, X_val, y_val):

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for threshold in THRESHOLDS:

        fn, fp, cost = calculate_business_cost(
            y_val,
            probabilities,
            threshold
        )

        results.append({
            "threshold": threshold,
            "false_negatives": fn,
            "false_positives": fp,
            "business_cost": cost
        })

    results_df = pd.DataFrame(results)

    best_result = results_df.loc[
        results_df["business_cost"].idxmin()
    ]

    print(f"\n{model_name} THRESHOLD RESULTS")
    print("=" * 65)
    print(results_df.to_string(index=False))

    print("\nBest Threshold:", best_result["threshold"])
    print("Minimum Business Cost: ₹",
          int(best_result["business_cost"]))

    return model, float(best_result["threshold"])


def main():

    X_train, y_train, X_val, y_val = load_split_data()

    logistic_model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(
            C=100,
            max_iter=1000
        ))
    ])

    random_forest_model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            max_features=5,
            random_state=42
        ))
    ])

    print("BUSINESS COST THRESHOLD OPTIMIZATION")
    print("=" * 65)

    logistic_model, logistic_threshold = optimize_threshold(
        "LOGISTIC REGRESSION",
        logistic_model,
        X_train, y_train,
        X_val, y_val
    )

    random_forest_model, rf_threshold = optimize_threshold(
        "RANDOM FOREST",
        random_forest_model,
        X_train, y_train,
        X_val, y_val
    )

    print("\nFINAL VALIDATION COMPARISON")
    print("=" * 65)
    print("Logistic Regression threshold:", logistic_threshold)
    print("Random Forest threshold:", rf_threshold)

    print("\nTHRESHOLD OPTIMIZATION COMPLETED!")


if __name__ == "__main__":
    main()