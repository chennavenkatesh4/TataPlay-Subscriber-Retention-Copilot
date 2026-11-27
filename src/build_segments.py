import os
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist


def build_segments():
    """
    Build four customer segments, profile them, assign business names
    and save the subscriber-level segment assignments.
    """

    # Load clean subscriber data
    df = pd.read_csv("data/clean/subscribers.csv")

    features = [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]

    X = df[features]

    # Standardise features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit K-means with K=4
    kmeans = KMeans(
        n_clusters=4,
        n_init=10,
        random_state=42
    )

    df["segment_id"] = kmeans.fit_predict(X_scaled)

    # Profile each segment
    profile = df.groupby("segment_id").agg(
        segment_size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    ).reset_index()

    # Identify special segments
    at_risk_id = profile.loc[
        profile["churn_rate"].idxmax(), "segment_id"
    ]

    premium_id = profile.loc[
        profile["mean_monthly_recharge"].idxmax(), "segment_id"
    ]

    # Assign business names and recommended actions
    def assign_segment(row):
        if row["segment_id"] == at_risk_id:
            return "At-Risk", "Proactive retention call and service review"

        if row["segment_id"] == premium_id:
            return "Premium", "Offer loyalty benefits and premium add-ons"

        if row["mean_tenure"] < 12:
            return "New Subscribers", "Provide onboarding and engagement support"

        return "Regular Subscribers", "Encourage auto-renewal and relevant upgrades"

    profile[["segment_name", "recommended_action"]] = profile.apply(
        lambda row: pd.Series(assign_segment(row)),
        axis=1
    )

    print("\nCUSTOMER SEGMENT PROFILE")
    print("-" * 100)

    print(
        profile.round(3).to_string(index=False)
    )

    # Map segment names to subscriber records
    name_mapping = dict(
        zip(profile["segment_id"], profile["segment_name"])
    )

    df["segment_name"] = df["segment_id"].map(name_mapping)

    # Save required output
    os.makedirs("outputs", exist_ok=True)

    output = df[
        ["subscriber_id", "segment_id", "segment_name"]
    ]

    output.to_csv("outputs/segments.csv", index=False)

    print("\nSEGMENT ASSIGNMENT")
    print("Total subscribers:", len(output))
    print("Output saved: outputs/segments.csv")

    # Assign a new subscriber manually
    new_subscriber = pd.DataFrame([{
        "tenure_months": 4,
        "hours_watched_per_week": 15,
        "monthly_recharge_inr": 520
    }])

    new_scaled = scaler.transform(new_subscriber)

    distances = cdist(
        new_scaled,
        kmeans.cluster_centers_,
        metric="euclidean"
    )[0]

    nearest_cluster = distances.argmin()

    predicted_cluster = kmeans.predict(new_scaled)[0]

    print("\nNEW SUBSCRIBER ASSIGNMENT")
    print("Input:", new_subscriber.iloc[0].to_dict())
    print("Distances:", distances.round(3))
    print("Nearest segment ID:", nearest_cluster)
    print("Predicted segment ID:", predicted_cluster)
    print("Nearest distance:", round(distances[nearest_cluster], 3))

    assert nearest_cluster == predicted_cluster

    print("\nManual assignment matches KMeans.predict()!")


if __name__ == "__main__":
    build_segments()