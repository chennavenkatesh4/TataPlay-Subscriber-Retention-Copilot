import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

connection = sqlite3.connect(DB_PATH)

sql_text = SQL_PATH.read_text(encoding="utf-8")
queries = [q.strip() for q in sql_text.split(";") if q.strip()]

for number, query in enumerate(queries, start=1):
    print(f"\n{'=' * 50}")
    print(f"QUERY {number}")
    print("=" * 50)

    df = pd.read_sql_query(query, connection)

    if number == 2:
        print(
            "Subscribers who never successfully recharged:",
            len(df)
        )

    elif number == 3:
        print("Rank 1 subscriber counts by city:")
        print(
            df[df["rank_value"] == 1]
            .groupby("city")
            .size()
        )

        print("\nAvailable columns:", df.columns.tolist())

        print("\nTop 4 subscribers in Kolkata:")
        print(
            df[df["city"] == "Kolkata"]
            .head(4)
            .to_string(index=False)
        )

    else:
        print(df.to_string(index=False))

connection.close()

print("\nAll SQL queries executed successfully!")