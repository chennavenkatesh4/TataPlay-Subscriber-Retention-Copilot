import joblib
import numpy as np

def lasso_feature_selection():

    model = joblib.load("outputs/best_lasso_model.joblib")

    features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d"
    ]

    coefficients = model.named_steps["model"].coef_

    print("\nLASSO FEATURE SELECTION")
    print("=" * 65)

    for feature, coefficient in zip(features, coefficients):
        print(f"{feature:30s}: {coefficient:.8f}")

    print("\nFEATURES WITH EXACT ZERO COEFFICIENTS")
    print("-" * 65)

    zero_features = []

    for feature, coefficient in zip(features, coefficients):
        if coefficient == 0:
            zero_features.append(feature)
            print(feature)

    print("\nTotal zero-coefficient features:", len(zero_features))


if __name__ == "__main__":
    lasso_feature_selection()
