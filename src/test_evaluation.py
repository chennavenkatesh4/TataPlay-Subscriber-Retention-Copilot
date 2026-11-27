import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from features import load_feature_table, FEATURE_COLUMNS
from preprocessing import build_preprocessor


MISSED_CHURN_COST = 1200
UNNECESSARY_OFFER_COST = 300


def main():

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
    test_df = df.loc[test_idx]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["churned"]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["churned"]

    models = {
        "Logistic Regression": {
            "model": Pipeline([
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(
                    C=100,
                    max_iter=1000
                ))
            ]),
            "threshold": 0.20
        },

        "Random Forest": {
            "model": Pipeline([
                ("preprocessor", build_preprocessor()),
                ("classifier", RandomForestClassifier(
                    n_estimators=100,
                    max_depth=8,
                    max_features=5,
                    random_state=42
                ))
            ]),
            "threshold": 0.30
        }
    }

    for name, config in models.items():

        model = config["model"]
        threshold = config["threshold"]

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        cost = (
            fn * MISSED_CHURN_COST
            + fp * UNNECESSARY_OFFER_COST
        )

        print("\n", name)
        print("=" * 45)

        print("Threshold:", threshold)
        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("TP:", tp)

        print("Precision:", round(
            precision_score(y_test, predictions), 3
        ))

        print("Recall:", round(
            recall_score(y_test, predictions), 3
        ))

        print("F1 Score:", round(
            f1_score(y_test, predictions), 3
        ))

        print("Test Business Cost: ₹", cost)


if __name__ == "__main__":
    main()