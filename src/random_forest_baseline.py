from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from features import load_feature_table, FEATURE_COLUMNS
from preprocessing import build_preprocessor


def evaluate_random_forest():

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
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    print("RANDOM FOREST RESULTS")
    print("=" * 40)

    print("Training Accuracy:",
          round(accuracy_score(y_train, train_predictions), 3))

    print("Validation Accuracy:",
          round(accuracy_score(y_val, val_predictions), 3))

    print("Training F1:",
          round(f1_score(y_train, train_predictions), 3))

    print("Validation F1:",
          round(f1_score(y_val, val_predictions), 3))


if __name__ == "__main__":
    evaluate_random_forest()