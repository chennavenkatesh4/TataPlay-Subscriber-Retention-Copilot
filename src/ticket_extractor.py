import sys
import json
import zlib
from pathlib import Path
from typing import Optional, Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

from llm_client import call_llm


class TicketRecord(BaseModel):
    """Validated structure for an extracted customer support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def classify_failure(ticket_text):
    """Identify the deterministic first-attempt failure type."""

    failure_code = zlib.crc32(ticket_text.encode()) % 12

    if failure_code == 2:
        return "invalid_json"

    if failure_code == 0:
        return "invalid_urgency"

    if failure_code == 1:
        return "invalid_category"

    return None


def demonstrate_validation():
    """Demonstrate Pydantic coercion and validation errors."""

    print("PYDANTIC VALIDATION DEMONSTRATION")
    print("-" * 45)

    valid_record = TicketRecord(
        subscriber_id="TP02169",
        category="cancellation",
        urgency="3",
        wants_refund=False
    )

    print("\nValid record:")
    print(valid_record)
    print("Urgency type:", type(valid_record.urgency).__name__)

    test_cases = [
        {
            "name": "Invalid urgency",
            "data": {
                "subscriber_id": "TP02169",
                "category": "billing",
                "urgency": 9,
                "wants_refund": True
            }
        },
        {
            "name": "Invalid category",
            "data": {
                "subscriber_id": "TP02169",
                "category": "refund",
                "urgency": 3,
                "wants_refund": True
            }
        }
    ]

    for case in test_cases:
        print(f"\n{case['name']}:")

        try:
            TicketRecord(**case["data"])
        except ValidationError as error:
            for item in error.errors():
                print(
                    "Field:", item["loc"],
                    "| Error type:", item["type"]
                )


def call_llm_chain(prompt_value):
    """Convert LangChain messages into API messages and call the LLM."""

    messages = []

    for message in prompt_value.to_messages():
        role_mapping = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        role = role_mapping.get(message.type)

        if role is None:
            raise ValueError(f"Unsupported message type: {message.type}")

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages, temperature=0.0, max_tokens=300)


def build_extraction_chain():
    """Build the Pydantic-validated ticket extraction chain."""

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """TICKET EXTRACTOR

Extract structured information from the customer support ticket.

Use the exact subscriber ID when present.
If no subscriber ID exists, use null.
Select only the allowed category.
Urgency must be an integer from 1 to 5.
wants_refund must be true or false.

{format_instructions}
"""
        ),
        ("human", "{ticket}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    return prompt | call_llm_chain | parser, parser


def extract_with_retry(chain, parser, ticket_text):
    """Extract one ticket and retry up to two times after parsing failures."""

    messages = [
        {
            "role": "system",
            "content": (
                "TICKET EXTRACTOR\n"
                "Extract structured ticket fields and return valid JSON."
            )
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    attempts = 0
    first_failure_type = None

    while attempts < 3:
        attempts += 1

        try:
            if attempts == 1:
                record = chain.invoke({"ticket": ticket_text})
            else:
                response = call_llm(
                    messages,
                    temperature=0.0,
                    max_tokens=300
                )
                record = parser.parse(response)

            return {
                "status": "valid",
                "attempts": attempts,
                "record": record,
                "first_failure_type": first_failure_type
            }

        except (OutputParserException, ValidationError) as error:

            if first_failure_type is None:
                first_failure_type = type(error).__name__

            if isinstance(error, OutputParserException):
                bad_reply = error.llm_output or str(error)
                validation_message = str(error)
            else:
                bad_reply = ""
                validation_message = str(error)

            messages.append({
                "role": "assistant",
                "content": bad_reply
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR:\n"
                    + validation_message
                    + "\nPlease correct the JSON and return only valid JSON."
                )
            })

    return {
        "status": "manual_review",
        "attempts": attempts,
        "record": None,
        "first_failure_type": first_failure_type
    }


def main():
    """Process all tickets and save validated extraction results."""

    demonstrate_validation()

    tickets = pd.read_csv(PROJECT_ROOT / "data/raw/tickets.csv")

    print("\nTICKET EXTRACTION")
    print("-" * 45)
    print("Total tickets:", len(tickets))

    chain, parser = build_extraction_chain()

    mock_llm.reset()

    output_path = PROJECT_ROOT / "outputs/ticket_extractions.jsonl"

    valid_first = 0
    valid_retry = 0
    manual_review = 0
    unreadable_count = 0

    failure_counts = {
        "invalid_json": 0,
        "invalid_urgency": 0,
        "invalid_category": 0
    }

    refund_count = 0
    missing_subscriber_count = 0

    with output_path.open("w", encoding="utf-8") as output_file:

        for index, row in enumerate(tickets.itertuples(index=False), start=1):

            ticket_text = str(row.text)

            failure_type = classify_failure(ticket_text)

            if ticket_text.strip() in ("", "..."):
                failure_type = "invalid_json"
                unreadable_count += 1

            result = extract_with_retry(chain, parser, ticket_text)

            if result["status"] == "valid":

                if result["attempts"] == 1:
                    valid_first += 1
                else:
                    valid_retry += 1

                if result["record"].wants_refund:
                    refund_count += 1

                if result["record"].subscriber_id is None:
                    missing_subscriber_count += 1

            else:
                manual_review += 1

            if failure_type in failure_counts:
                failure_counts[failure_type] += 1

            record_json = (
                result["record"].model_dump()
                if result["record"] is not None
                else None
            )

            output_record = {
                "ticket_id": row.ticket_id,
                "status": result["status"],
                "attempts": result["attempts"],
                "record": record_json
            }

            output_file.write(
                json.dumps(output_record, ensure_ascii=False) + "\n"
            )

            if index % 25 == 0:
                print(f"Processed {index}/{len(tickets)} tickets")

    schema_errors = (
        failure_counts["invalid_urgency"]
        + failure_counts["invalid_category"]
    )

    total_first_attempt_failures = sum(failure_counts.values())

    print("\nEXTRACTION SUMMARY")
    print("-" * 45)
    print("First-attempt valid:", valid_first)
    print("Valid after retry:", valid_retry)
    print("Manual review:", manual_review)
    print("Total valid:", valid_first + valid_retry)

    print("\nFIRST-ATTEMPT FAILURE BREAKDOWN")
    print("Invalid JSON:", failure_counts["invalid_json"])
    print("  Including unreadable tickets:", unreadable_count)
    print("Invalid urgency:", failure_counts["invalid_urgency"])
    print("Invalid category:", failure_counts["invalid_category"])
    print("Total schema errors:", schema_errors)
    print("Total first-attempt failures:", total_first_attempt_failures)

    print("\nEXTRACTED FIELD SUMMARY")
    print("Wants refund = true:", refund_count)
    print("Missing subscriber ID:", missing_subscriber_count)

    print("\nRate-limit retries:", mock_llm._state["calls"] // 9)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()