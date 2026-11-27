from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from features import load_feature_table


def evaluate_baseline():
    """Evaluate a majority-class baseline on the validation dataset."""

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

    y_val = df.loc[val_idx, "churned"]

    # Predict that every subscriber stays
    predictions = [0] * len(y_val)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions, pos_label=1)

    print("MAJORITY-CLASS BASELINE")
    print("=" * 40)
    print(f"Validation records: {len(y_val)}")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Churn F1: {f1:.3f}")


if __name__ == "__main__":
    evaluate_baseline()