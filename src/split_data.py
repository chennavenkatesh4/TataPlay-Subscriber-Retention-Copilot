import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from features import load_feature_table


def create_data_split():
    """Create reproducible stratified training, validation and test datasets."""

    df = load_feature_table()

    y = df["churned"]
    indices = np.arange(len(df))

    # First split: 80% development data and 20% final test data
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # Second split: 75% training and 25% validation
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        stratify=y.iloc[train_val_idx],
        random_state=42
    )

    # Create separate datasets
    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Save subscriber IDs to preserve the exact split
    train_df[["subscriber_id"]].to_csv(
        "outputs/train_ids.csv", index=False
    )

    val_df[["subscriber_id"]].to_csv(
        "outputs/validation_ids.csv", index=False
    )

    test_df[["subscriber_id"]].to_csv(
        "outputs/test_ids.csv", index=False
    )

    # Display split statistics
    for name, data in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:
        print(
            f"{name}: Total={len(data)}, "
            f"Churners={int(data['churned'].sum())}"
        )

    print("\nData splitting completed successfully.")


if __name__ == "__main__":
    create_data_split()