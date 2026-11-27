import sqlite3
import pandas as pd
from pathlib import Path

CLEAN = Path("data/clean")
DB_PATH = "data/tataplay.db"

# Load clean datasets
subscribers = pd.read_csv(CLEAN / "subscribers.csv")
recharges = pd.read_csv(CLEAN / "recharges.csv")
plans = pd.read_csv(CLEAN / "plans.csv")

# Connect to SQLite
connection = sqlite3.connect(DB_PATH)

# Store DataFrames as SQL tables
subscribers.to_sql(
    "subscribers", connection, if_exists="replace", index=False
)

recharges.to_sql(
    "recharges", connection, if_exists="replace", index=False
)

plans.to_sql(
    "plans", connection, if_exists="replace", index=False
)

# Verify database tables
cursor = connection.cursor()

cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
)

print("DATABASE TABLES:")
for table in cursor.fetchall():
    print(table[0])

print("\nTABLE ROW COUNTS:")

for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    print(f"{table}: {cursor.fetchone()[0]}")

connection.close()

print("\nSQLite database created successfully!")