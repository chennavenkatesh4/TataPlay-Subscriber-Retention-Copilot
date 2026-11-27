import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from features import load_feature_table, FEATURE_COLUMNS
from preprocessing import build_preprocessor


def get_data():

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

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["churned"]

    return X_train, y_train


def tune_models():

    X_train, y_train = get_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Logistic Regression pipeline
    logistic_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    logistic_parameters = {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    }

    logistic_search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid=logistic_parameters,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True
    )

    print("TUNING LOGISTIC REGRESSION...")
    logistic_search.fit(X_train, y_train)

    print("\nLOGISTIC REGRESSION RESULTS")
    print("Best Parameters:", logistic_search.best_params_)
    print("Best CV F1:", round(logistic_search.best_score_, 3))

    # Logistic Regression CV standard deviation
    logistic_best_index = logistic_search.best_index_

    logistic_cv_std = logistic_search.cv_results_[
        "std_test_score"
    ][logistic_best_index]

    print("CV F1 Standard Deviation:", round(logistic_cv_std, 3))

    # Random Forest pipeline
    random_forest_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(random_state=42))
    ])

    random_forest_parameters = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5]
    }

    random_forest_search = GridSearchCV(
        estimator=random_forest_pipeline,
        param_grid=random_forest_parameters,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True
    )

    print("\nTUNING RANDOM FOREST...")
    random_forest_search.fit(X_train, y_train)

    print("\nRANDOM FOREST RESULTS")
    print("Best Parameters:", random_forest_search.best_params_)
    print("Best CV F1:", round(random_forest_search.best_score_, 3))

    # Random Forest CV standard deviation
    random_forest_best_index = random_forest_search.best_index_

    random_forest_cv_std = random_forest_search.cv_results_[
        "std_test_score"
    ][random_forest_best_index]

    print("CV F1 Standard Deviation:", round(random_forest_cv_std, 3))

    print("\nTUNING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    tune_models()