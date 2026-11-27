import joblib
import sqlite3

print("=" * 50)
print("COPILOT ENVIRONMENT CHECK")
print("=" * 50)

# Check trained model
model = joblib.load("outputs/churn_model.joblib")

print("\nMODEL TYPE:")
print(type(model))

print("\nMODEL STEPS:")
print(getattr(model, "named_steps", "No pipeline steps"))

# Check SQLite database
connection = sqlite3.connect("data/tataplay.db")

tables = connection.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()

print("\nDATABASE TABLES:")
for table in tables:
    print(table[0])

# Check subscriber columns
print("\nSUBSCRIBER COLUMNS:")
for column in connection.execute(
    "PRAGMA table_info(subscribers)"
).fetchall():
    print(column[1])

# Check recharge columns
print("\nRECHARGE COLUMNS:")
for column in connection.execute(
    "PRAGMA table_info(recharges)"
).fetchall():
    print(column[1])

connection.close()

print("\nCHECK COMPLETED")