import sys
import json
import sqlite3
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import joblib

from pydantic import BaseModel, ValidationError

# --------------------------------------------------
# 1. PROJECT PATHS AND IMPORTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import load_feature_table
from rag_assistant import load_policy_documents, PolicyRetriever
from llm_client import call_llm

import mock_llm


DB_PATH = PROJECT_ROOT / "data" / "tataplay.db"
MODEL_PATH = PROJECT_ROOT / "outputs" / "churn_model.joblib"
PRIORITY_PATH = PROJECT_ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = PROJECT_ROOT / "outputs" / "segments.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "retention_briefs.jsonl"


# --------------------------------------------------
# 2. PYDANTIC VALIDATION MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):

    subscriber_id: str

    risk_band: Literal["High", "Medium", "Low"]

    recommended_action: str

    policy_source: str


# --------------------------------------------------
# 3. DATABASE INFORMATION
# --------------------------------------------------

def get_subscriber_database_facts(subscriber_id):

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    query = """
        SELECT
            s.subscriber_id,
            s.tenure_months,
            COALESCE(
                SUM(
                    CASE
                        WHEN LOWER(TRIM(r.status)) = 'failed'
                        THEN 1 ELSE 0
                    END
                ), 0
            ) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
            AND DATE(r.recharge_date) <= DATE('2026-03-31')
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    """

    row = connection.execute(
        query,
        (subscriber_id,)
    ).fetchone()

    connection.close()

    if row is None:
        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    return {
        "subscriber_id": row["subscriber_id"],
        "tenure_months": int(row["tenure_months"]),
        "n_failed_6m": int(row["n_failed_6m"])
    }


# --------------------------------------------------
# 4. RISK BAND
# --------------------------------------------------

def get_risk_band(probability):

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 5. BUILD POLICY CONTEXT
# --------------------------------------------------

def build_policy_context(results):

    context_parts = []

    for result in results:

        context_parts.append(
            f"[{result['source']}]\n"
            f"{result['text']}"
        )

    return "\n\n".join(context_parts)


# --------------------------------------------------
# 6. LLM RESPONSE AND VALIDATION
# --------------------------------------------------

def generate_validated_brief(
    subscriber_id,
    risk_band,
    user_message,
    policy_files
):

    system_message = """
RETENTION BRIEF

You are a customer retention assistant.

Return exactly one valid JSON object.
Do not include markdown or explanations.

Use ONLY the supplied POLICY CONTEXT.
Never invent a policy or retention offer.

Follow the retention policy rules exactly.

The JSON must contain:
- subscriber_id
- risk_band
- recommended_action
- policy_source

policy_source must be the actual policy filename
supporting the recommendation.

For subscribers who do not qualify for an offer,
use the policy-supported no-offer recommendation.
"""

    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    for attempt in range(3):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:

            brief = RetentionBrief.model_validate_json(
                response
            )

            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Subscriber ID does not match."
                )

            if brief.risk_band != risk_band:
                raise ValueError(
                    "Risk band does not match."
                )

            if brief.policy_source not in policy_files:
                raise ValueError(
                    "Invalid policy source."
                )

            return brief, attempt + 1

        except (ValidationError, ValueError) as error:

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    user_message
                    + "\n\nVALIDATION ERROR:\n"
                    + str(error)
                    + "\nReturn a corrected JSON object only."
                )
            })

    raise ValueError(
        f"Could not validate brief for {subscriber_id}"
    )


# --------------------------------------------------
# 7. BUILD ONE SUBSCRIBER BRIEF
# --------------------------------------------------

def build_brief(
    subscriber_id,
    model,
    feature_table,
    priority_lookup,
    segment_lookup,
    retriever,
    policy_files
):

    # Read database facts using SQL.
    db_facts = get_subscriber_database_facts(
        subscriber_id
    )

    # Find the same feature row used in Part B.
    matching_rows = feature_table[
        feature_table["subscriber_id"] == subscriber_id
    ]

    if matching_rows.empty:
        raise ValueError(
            f"Feature row missing: {subscriber_id}"
        )

    feature_row = matching_rows.iloc[[0]].copy()

    # Convert Python None values to NumPy NaN.
    feature_row = feature_row.replace(
        {None: np.nan}
    )

    # Re-score with the saved model.
    calculated_probability = float(
        model.predict_proba(
            feature_row
        )[0][1]
    )

    # Compare with the saved priority-list probability.
    saved_probability = float(
        priority_lookup[subscriber_id]
    )

    assert round(calculated_probability, 4) == round(
        saved_probability, 4
    ), (
        f"Probability mismatch for {subscriber_id}: "
        f"model={calculated_probability:.4f}, "
        f"saved={saved_probability:.4f}"
    )

    # Determine risk band.
    risk_band = get_risk_band(
        saved_probability
    )

    # Read subscriber segment.
    segment = segment_lookup[subscriber_id]

    tenure_months = db_facts["tenure_months"]
    failed_recharges = db_facts["n_failed_6m"]

    # Confirm SQL and shared feature calculation agree.
    feature_failed = int(
        feature_row.iloc[0]["n_failed_6m"]
    )

    assert failed_recharges == feature_failed, (
        f"Failed recharge mismatch for {subscriber_id}"
    )

    # Retrieve top three policy chunks.
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure "
        f"and {failed_recharges} failed recharges"
    )

    retrieved = retriever.retrieve(
        query,
        k=3
    )

    if len(retrieved) == 0:
        raise ValueError(
            f"No policy context retrieved for {subscriber_id}"
        )

    policy_context = build_policy_context(
        retrieved
    )

    # Exact required FACTS and POLICY CONTEXT structure.
    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(failed_recharges)}\n"
        f"segment: {segment}\n"
        "\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    brief, attempts = generate_validated_brief(
        subscriber_id,
        risk_band,
        user_message,
        policy_files
    )

    return {
        "subscriber_id": subscriber_id,
        "facts": {
            "churn_probability": saved_probability,
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": failed_recharges,
            "segment": segment
        },
        "brief": brief.model_dump(),
        "attempts": attempts,
        "retrieved_policy_sources": [
            item["source"] for item in retrieved
        ]
    }


# --------------------------------------------------
# 8. MAIN RETENTION COPILOT
# --------------------------------------------------

def main():

    print("=" * 60)
    print("TATAPLAY RETENTION COPILOT")
    print("=" * 60)

    mock_llm.reset()

    # Load trained model.
    print("\nLoading churn model...")

    model = joblib.load(MODEL_PATH)

    # Load shared Part B feature table.
    print("Loading subscriber features...")

    feature_table = load_feature_table()

    # Load priority subscribers.
    print("Loading retention priority list...")

    priority_df = pd.read_csv(PRIORITY_PATH)

    priority_lookup = dict(
        zip(
            priority_df["subscriber_id"],
            priority_df["churn_probability"]
        )
    )

    # Load segments.
    print("Loading subscriber segments...")

    segments_df = pd.read_csv(SEGMENTS_PATH)

    segment_lookup = dict(
        zip(
            segments_df["subscriber_id"],
            segments_df["segment_name"]
        )
    )

    # Load policy documents.
    print("Loading policy documents...")

    documents = load_policy_documents()

    policy_files = {
        item["source"] for item in documents
    }

    # Build retriever.
    print("Building policy retriever...")

    retriever = PolicyRetriever(documents)

    # Generate retention briefs.
    print("\nGenerating retention briefs...")
    print("-" * 60)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    valid_count = 0
    risk_counts = {}
    action_counts = {}
    attempt_counts = {}

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as output_file:

        for index, subscriber_id in enumerate(
            priority_df["subscriber_id"],
            start=1
        ):

            print(
                f"\n[{index}/{len(priority_df)}] "
                f"Processing {subscriber_id}"
            )

            result = build_brief(
                subscriber_id,
                model,
                feature_table,
                priority_lookup,
                segment_lookup,
                retriever,
                policy_files
            )

            output_file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

            valid_count += 1

            band = result["brief"]["risk_band"]

            action = result["brief"]["recommended_action"]

            attempts = result["attempts"]

            risk_counts[band] = (
                risk_counts.get(band, 0) + 1
            )

            action_counts[action] = (
                action_counts.get(action, 0) + 1
            )

            attempt_counts[attempts] = (
                attempt_counts.get(attempts, 0) + 1
            )

            print("Risk band:", band)
            print("Action:", action)
            print("Policy:", result["brief"]["policy_source"])
            print("Attempts:", attempts)

    # Final summary.
    print("\n")
    print("=" * 60)
    print("RETENTION COPILOT SUMMARY")
    print("=" * 60)

    print("\nTotal subscribers:", len(priority_df))
    print("Valid briefs:", valid_count)

    print("\nRISK BAND COUNTS:")

    for band, count in sorted(risk_counts.items()):
        print(f"{band}: {count}")

    print("\nRECOMMENDED ACTION COUNTS:")

    for action, count in action_counts.items():
        print(f"{action}: {count}")

    print("\nVALIDATION ATTEMPTS:")

    for attempt, count in sorted(attempt_counts.items()):
        print(f"{attempt} attempt(s): {count}")

    print("\nRate-limit retries:", mock_llm._state["calls"] // 9)

    print("\nSaved output:")
    print(OUTPUT_PATH)

    print("\nRETENTION COPILOT COMPLETED")


if __name__ == "__main__":
    main()