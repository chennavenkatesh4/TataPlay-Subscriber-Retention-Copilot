import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from features import load_feature_table, FEATURE_COLUMNS
from preprocessing import build_preprocessor


RANDOM_FOREST_THRESHOLD = 0.30


def prepare_data():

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

    return X_train, y_train, X_test, y_test, test_df


def main():

    os.makedirs("outputs", exist_ok=True)

    X_train, y_train, X_test, y_test, test_df = prepare_data()

    # -------------------------------------------------
    # 1. Train selected Random Forest
    # -------------------------------------------------

    random_forest = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            max_features=5,
            random_state=42
        ))
    ])

    random_forest.fit(X_train, y_train)

    # -------------------------------------------------
    # 2. Random Forest feature importance
    # -------------------------------------------------

    preprocessor = random_forest.named_steps["preprocessor"]
    classifier = random_forest.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": classifier.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    print("\nTOP 5 RANDOM FOREST FEATURES")
    print("=" * 50)
    print(importance_df.head(5).to_string(index=False))

    # -------------------------------------------------
    # 3. Logistic Regression coefficients
    # -------------------------------------------------

    logistic_model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(
            C=100,
            max_iter=1000
        ))
    ])

    logistic_model.fit(X_train, y_train)

    lr_preprocessor = logistic_model.named_steps["preprocessor"]
    lr_classifier = logistic_model.named_steps["classifier"]

    lr_feature_names = lr_preprocessor.get_feature_names_out()

    coefficients_df = pd.DataFrame({
        "feature": lr_feature_names,
        "coefficient": lr_classifier.coef_[0]
    })

    coefficients_df["absolute_coefficient"] = (
        coefficients_df["coefficient"].abs()
    )

    coefficients_df = coefficients_df.sort_values(
        by="absolute_coefficient",
        ascending=False
    )

    print("\nTOP LOGISTIC REGRESSION COEFFICIENTS")
    print("=" * 50)
    print(
        coefficients_df[
            ["feature", "coefficient"]
        ].head(10).to_string(index=False)
    )

    # -------------------------------------------------
    # 4. Save selected model
    # -------------------------------------------------

    model_path = "outputs/churn_model.joblib"

    joblib.dump(random_forest, model_path)

    print("\nMODEL SAVED:", model_path)

    # -------------------------------------------------
    # 5. Reload and verify predictions
    # -------------------------------------------------

    loaded_model = joblib.load(model_path)

    original_probabilities = random_forest.predict_proba(
        X_test
    )[:, 1]

    loaded_probabilities = loaded_model.predict_proba(
        X_test
    )[:, 1]

    identical = (
        original_probabilities == loaded_probabilities
    ).all()

    print("Reloaded predictions identical:", identical)

    # -------------------------------------------------
    # 6. Generate test_scores.csv
    # -------------------------------------------------

    predictions = (
        loaded_probabilities >= RANDOM_FOREST_THRESHOLD
    ).astype(int)

    scores_df = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"].values,
        "churn_probability": loaded_probabilities,
        "churned": predictions
    })

    scores_df.to_csv(
        "outputs/test_scores.csv",
        index=False
    )

    print("\nTEST SCORES FILE CREATED")
    print("File: outputs/test_scores.csv")
    print("Total records:", len(scores_df))
    print("\nFirst five records:")
    print(scores_df.head().to_string(index=False))

    print("\nPART B MODEL EXPLAINABILITY COMPLETED!")


if __name__ == "__main__":
    main()