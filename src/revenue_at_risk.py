import os
import pandas as pd
import joblib

def revenue_at_risk():

    # Load saved Part B churn predictions
    churn_df = pd.read_csv("outputs/test_scores.csv")

    # Load saved Ridge model
    ridge_model = joblib.load("outputs/best_ridge_model.joblib")

    # Load clean subscriber data
    subscribers = pd.read_csv("data/clean/subscribers.csv")

    # Load customer segments
    segments = pd.read_csv("outputs/segments.csv")

    # Features used by the Ridge recharge model
    features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d"
    ]

    # Get all test subscribers, including those who churned
    test_data = churn_df.merge(
        subscribers,
        on="subscriber_id",
        how="left",
        suffixes=("", "_actual")
    )

    # Predict next-cycle recharge for all test subscribers
    test_data["predicted_next_recharge_inr"] = (
        ridge_model.predict(test_data[features])
    )

    # Calculate revenue at risk
    test_data["revenue_at_risk_inr"] = (
        test_data["churn_probability"]
        * test_data["predicted_next_recharge_inr"]
    )

    # Add segment names
    test_data = test_data.merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left"
    )

    # Select required columns
    result = test_data[
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned"
        ]
    ]

    # Sort by revenue at risk and select top 15
    result = result.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    ).head(15)

    # Save output
    os.makedirs("outputs", exist_ok=True)

    result.to_csv(
        "outputs/retention_priority.csv",
        index=False
    )

    # Summary
    print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
    print("=" * 100)

    print(result.round(2).to_string(index=False))

    print("\nREVENUE AT RISK SUMMARY")
    print("=" * 60)

    total_revenue_at_risk = result["revenue_at_risk_inr"].sum()
    actual_churners = (result["churned"] == 1).sum()

    print(f"Top 15 revenue at risk: INR {total_revenue_at_risk:,.2f}")
    print(f"Actual churners in top 15: {actual_churners}/15")

    print("\nOUTPUT VERIFICATION")
    print("Rows:", len(result))
    print("Columns:", result.columns.tolist())
    print("Saved: outputs/retention_priority.csv")

    print("\nREVENUE AT RISK COMPLETED!")


if __name__ == "__main__":
    revenue_at_risk()