import numpy as np

from features import load_feature_table
from preprocessing import build_preprocessor
from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES

from sklearn.model_selection import train_test_split


# Load feature dataset
df = load_feature_table()

y = df["churned"]
indices = np.arange(len(df))

# Official assignment split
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

train_df = df.iloc[train_idx]

# Exclude target and leakage columns
X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

# Build and fit preprocessing on training data only
preprocessor = build_preprocessor()

X_train_transformed = preprocessor.fit_transform(X_train)

# Extract learned statistics
numeric_imputer = (
    preprocessor.named_transformers_["num"]
    .named_steps["imputer"]
)

numeric_scaler = (
    preprocessor.named_transformers_["num"]
    .named_steps["scaler"]
)

print("PREPROCESSING VALIDATION")
print("=" * 45)

print("Output columns:", X_train_transformed.shape[1])

age_index = NUMERIC_FEATURES.index("age")
tenure_index = NUMERIC_FEATURES.index("tenure_months")

print("Learned median age:", numeric_imputer.statistics_[age_index])

print(
    "Scaler mean tenure:",
    round(numeric_scaler.mean_[tenure_index], 2)
)

print(
    "Full dataset mean tenure:",
    round(df["tenure_months"].mean(), 2)
)

print(
    "Missing values after transformation:",
    int(np.isnan(X_train_transformed.toarray()).sum())
    if hasattr(X_train_transformed, "toarray")
    else int(np.isnan(X_train_transformed).sum())
)