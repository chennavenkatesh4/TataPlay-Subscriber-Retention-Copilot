import pandas as pd
import shutil
from pathlib import Path

RAW = Path("data/raw")
CLEAN = Path("data/clean")
CLEAN.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# 1. Load raw datasets
# -------------------------------------------------

subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")
plans = pd.read_csv(RAW / "plans.csv")

print("RAW DATA LOADED")
print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))


# -------------------------------------------------
# 2. Clean subscribers
# -------------------------------------------------

subscribers = subscribers.drop_duplicates().copy()

# Standardise city names
city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Standardise auto-renew
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

# Convert age to numeric
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

# Invalid ages become missing
subscribers.loc[
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100),
    "age"
] = pd.NA

# Save clean subscribers
subscribers.to_csv(
    CLEAN / "subscribers.csv", index=False
)

print("\nSUBSCRIBER CLEANING COMPLETED")
print("Clean subscriber rows:", len(subscribers))
print("\nCity counts:")
print(subscribers["city"].value_counts())

print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts())

print("Missing ages:", subscribers["age"].isna().sum())
print("Missing payment modes:", subscribers["payment_mode"].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())


# -------------------------------------------------
# 3. Clean recharges
# -------------------------------------------------

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Remove orphan subscriber records
valid_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

# Standardise status
recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Convert recharge amounts to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Rebuild invalid amounts using subscriber monthly recharge
monthly_prices = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges["amount_inr"].isna()

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_prices)
)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# Save clean recharges
recharges.to_csv(
    CLEAN / "recharges.csv", index=False
)

print("\nRECHARGE CLEANING COMPLETED")
print("Clean recharge rows:", len(recharges))
print("Rebuilt amounts:", invalid_amounts.sum())

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

successful = recharges[
    recharges["status"] == "success"
]

print(
    "\nTotal successful recharge amount:",
    successful["amount_inr"].sum()
)


# -------------------------------------------------
# 4. Copy plans unchanged
# -------------------------------------------------

shutil.copy2(
    RAW / "plans.csv",
    CLEAN / "plans.csv"
)

print("\nPLANS COPIED")
print("Clean datasets saved successfully!")