import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


LABELS = ["billing", "signal", "plan_change", "cancellation"]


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

    return call_llm(messages, temperature=0.0, max_tokens=100)


def build_weak_chain():
    """Build the deliberately weak classification prompt."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER. Classify the ticket."),
        ("human", "{ticket}")
    ])

    return prompt | call_llm_chain | StrOutputParser()


def build_zero_shot_chain():
    """Build the strong zero-shot classification prompt."""
    system_prompt = """
TICKET CLASSIFIER

ROLE:
You are a customer-support ticket classification assistant.

TASK:
Classify the customer's ticket into exactly one category.

ALLOWED LABELS:
- billing
- signal
- plan_change
- cancellation

INSTRUCTIONS:
Return only the label.
Do not explain your answer.
Do not create new labels.
Choose the category that best represents the customer's main issue.
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | call_llm_chain | StrOutputParser()


def build_few_shot_chain(examples):
    """Build a few-shot classifier using all 13 examples."""
    example_text = "\n\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples(index=False)
    )

    system_prompt = f"""
TICKET CLASSIFIER

ROLE:
You are a customer-support ticket classification assistant.

TASK:
Classify the customer's ticket into exactly one category.

ALLOWED LABELS:
- billing
- signal
- plan_change
- cancellation

INSTRUCTIONS:
Return only the label.
Do not explain your answer.
Do not create new labels.
Choose the category that best represents the customer's main issue.

EXAMPLES:
{example_text}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | call_llm_chain | StrOutputParser()


def evaluate_chain(chain, tickets, prompt_name):
    """Evaluate classification results and count recovered rate limits."""
    predictions = []
    valid_count = 0
    correct_count = 0

    mock_llm.reset()

    for row in tickets.itertuples(index=False):
        prediction = chain.invoke({"ticket": row.text}).strip().lower()

        predictions.append(prediction)

        if prediction in LABELS:
            valid_count += 1

        if prediction == str(row.true_category).strip().lower():
            correct_count += 1

    total = len(tickets)
    accuracy = correct_count / total if total else 0

    print(f"\n{prompt_name} RESULTS")
    print("-" * 40)
    print("Total tickets:", total)
    print("Valid labels:", valid_count)
    print("Correct classifications:", correct_count)
    print(f"Accuracy: {accuracy:.2%}")
    print("Recovered rate limits:", mock_llm._state["calls"] - total)

    return predictions, valid_count, correct_count


def main():
    """Evaluate weak, zero-shot, and few-shot classification prompts."""
    tickets = pd.read_csv(PROJECT_ROOT / "data/raw/tickets.csv")
    examples = pd.read_csv(PROJECT_ROOT / "data/raw/few_shot_examples.csv")

    readable_tickets = tickets[
        tickets["text"].astype(str).str.strip() != "..."
    ].copy()

    print("Total tickets:", len(tickets))
    print("Readable tickets:", len(readable_tickets))
    print("Few-shot examples:", len(examples))

    weak_chain = build_weak_chain()
    zero_shot_chain = build_zero_shot_chain()
    few_shot_chain = build_few_shot_chain(examples)

    weak_predictions, weak_valid, weak_correct = evaluate_chain(
        weak_chain, readable_tickets, "WEAK PROMPT"
    )

    zero_predictions, zero_valid, zero_correct = evaluate_chain(
        zero_shot_chain, readable_tickets, "ZERO-SHOT PROMPT"
    )

    few_predictions, few_valid, few_correct = evaluate_chain(
        few_shot_chain, readable_tickets, "FEW-SHOT PROMPT"
    )

    results = readable_tickets[
        ["ticket_id", "true_category"]
    ].copy()

    results["zero_shot"] = zero_predictions
    results["few_shot"] = few_predictions

    output_path = PROJECT_ROOT / "outputs/ticket_classification.csv"
    results.to_csv(output_path, index=False)

    print("\nFINAL COMPARISON")
    print("-" * 50)
    print(f"Weak prompt: {weak_valid}/146 valid, {weak_correct}/146 correct")
    print(f"Zero-shot: {zero_valid}/146 valid, {zero_correct}/146 correct")
    print(f"Few-shot: {few_valid}/146 valid, {few_correct}/146 correct")

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()