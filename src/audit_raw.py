import pandas as pd
import re
from pathlib import Path

RAW = Path("data/raw")

subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")

def audit_table(df, name):
    print("\n" + "=" * 70)
    print(f"RAW DATA AUDIT: {name}")
    print("=" * 70)

    print("\nShape:")
    print(df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = pd.DataFrame({
        "Missing Count": df.isna().sum(),
        "Missing Percentage": (df.isna().mean() * 100).round(2)
    })
    print(missing)

audit_table(subscribers, "SUBSCRIBERS")
audit_table(recharges, "RECHARGES")

print("\n" + "=" * 70)
print("DATA QUALITY CHECKS")
print("=" * 70)

print("\nSUBSCRIBERS")
print("Total rows:", len(subscribers))
print("Exact duplicate rows:", subscribers.duplicated().sum())
print("Distinct subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Blank age:", subscribers["age"].isna().sum())

age = pd.to_numeric(subscribers["age"], errors="coerce")
print("Age outside 10-100:", ((age < 10) | (age > 100)).sum())

print("Blank payment mode:", subscribers["payment_mode"].isna().sum())
print("Distinct raw city spellings:", subscribers["city"].nunique())
print("Distinct raw auto-renew spellings:", subscribers["auto_renew"].nunique())
print("Blank next-cycle recharge:", subscribers["next_cycle_recharge_inr"].isna().sum())

print("\nRECHARGES")
print("Total rows:", len(recharges))
print("Exact duplicate rows:", recharges.duplicated().sum())
print("Distinct recharge IDs:", recharges["recharge_id"].nunique())

amounts = recharges["amount_inr"].astype(str)
plain_numbers = amounts.str.fullmatch(r"\d+(\.\d+)?")
print("Amount values not plain numbers:", (~plain_numbers).sum())

print("Distinct raw status spellings:", recharges["status"].nunique())

orphan_rows = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)
print("Orphan subscriber rows:", orphan_rows.sum())

print("\nAUDIT COMPLETED")