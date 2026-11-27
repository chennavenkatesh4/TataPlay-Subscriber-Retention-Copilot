from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from features import load_feature_table, FEATURE_COLUMNS
from preprocessing import build_preprocessor


def evaluate_logistic_regression():
    """Train and evaluate the baseline logistic regression model."""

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

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    print("LOGISTIC REGRESSION RESULTS")
    print("=" * 40)
    print("Accuracy:", round(accuracy_score(y_val, predictions), 3))
    print("Precision:", round(precision_score(y_val, predictions), 3))
    print("Recall:", round(recall_score(y_val, predictions), 3))
    print("F1:", round(f1_score(y_val, predictions), 3))


if __name__ == "__main__":
    evaluate_logistic_regression()