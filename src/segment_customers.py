import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_clusters():
    """
    Evaluate K-means clustering for K values from 2 to 8.
    Uses tenure, weekly viewing hours and monthly recharge.
    """

    # Load clean subscriber data
    df = pd.read_csv("data/clean/subscribers.csv")

    # Required clustering features
    features = [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]

    X = df[features]

    # Standardise features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("CUSTOMER SEGMENTATION - K-MEANS EVALUATION")
    print("-" * 65)
    print(f"Total subscribers: {len(df)}")
    print(f"Features used: {features}")
    print("-" * 65)

    results = []

    # Evaluate K from 2 to 8
    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_
        silhouette = silhouette_score(X_scaled, labels)

        results.append({
            "K": k,
            "Inertia": round(inertia, 2),
            "Silhouette Score": round(silhouette, 3)
        })

    results_df = pd.DataFrame(results)

    print("\nCLUSTER EVALUATION RESULTS")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    evaluate_clusters()