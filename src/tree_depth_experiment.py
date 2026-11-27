from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

from features import load_feature_table, FEATURE_COLUMNS
from preprocessing import build_preprocessor


def run_depth_experiment():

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

    print("DECISION TREE DEPTH EXPERIMENT")
    print("=" * 65)
    print(f"{'Depth':<10}{'Train Accuracy':<20}{'Validation F1':<20}")
    print("-" * 65)

    for depth in range(1, 11):

        model = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", DecisionTreeClassifier(
                max_depth=depth,
                random_state=42
            ))
        ])

        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        train_accuracy = accuracy_score(y_train, train_predictions)
        validation_f1 = f1_score(y_val, val_predictions)

        print(
            f"{depth:<10}"
            f"{train_accuracy:<20.3f}"
            f"{validation_f1:<20.3f}"
        )


if __name__ == "__main__":
    run_depth_experiment()