import pandas as pd

def correlation_analysis():

    df = pd.read_csv("data/clean/subscribers.csv")

    features = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched"
    ]

    correlation = df[features].corr()

    print("\nFEATURE CORRELATION MATRIX")
    print("=" * 70)
    print(correlation.round(3).to_string())

    print("\nHIGHLY CORRELATED FEATURE PAIRS (ABS CORRELATION > 0.9)")
    print("=" * 70)

    for i in range(len(features)):
        for j in range(i + 1, len(features)):

            value = correlation.loc[features[i], features[j]]

            if abs(value) > 0.9:
                print(
                    f"{features[i]} <-> {features[j]}: {value:.3f}"
                )

if __name__ == "__main__":
    correlation_analysis()