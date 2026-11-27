import pandas as pd
import sqlite3

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "tataplay.db"

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_recharge_features(recharges):
    """Calculate successful, failed and recency features from recharge data."""

    df = recharges.copy()

    df["recharge_date"] = pd.to_datetime(df["recharge_date"])

    df = df[df["recharge_date"] <= SNAPSHOT_DATE].copy()

    df["status"] = (
        df["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["amount_inr"] = pd.to_numeric(
        df["amount_inr"],
        errors="coerce"
    )

    successful = df[df["status"] == "success"]

    failed = df[df["status"] == "failed"]

    success_counts = (
        successful.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        failed.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        successful.groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (
        (SNAPSHOT_DATE - last_success)
        .dt.days
        .rename("recency_days")
    )

    features = pd.concat(
        [success_counts, failed_counts, recency],
        axis=1
    )

    features["n_success_6m"] = (
        features["n_success_6m"].fillna(0).astype(int)
    )

    features["n_failed_6m"] = (
        features["n_failed_6m"].fillna(0).astype(int)
    )

    return features


def build_feature_table(subscribers, recharges):
    """Build the complete modelling table without target leakage."""

    subscriber_df = subscribers.copy()

    recharge_features = build_recharge_features(recharges)

    modelling_df = subscriber_df.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    modelling_df["n_success_6m"] = (
        modelling_df["n_success_6m"].fillna(0).astype(int)
    )

    modelling_df["n_failed_6m"] = (
        modelling_df["n_failed_6m"].fillna(0).astype(int)
    )

    return modelling_df


def load_feature_table():
    """Load cleaned datasets and return the modelling feature table."""

    subscribers = pd.read_csv(
        DATA_DIR / "clean" / "subscribers.csv"
    )

    recharges = pd.read_csv(
        DATA_DIR / "clean" / "recharges.csv"
    )

    return build_feature_table(subscribers, recharges)