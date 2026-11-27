import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
RATE_LIMIT_RETRIES = 0
LAST_FINISH_REASON = None

MODEL = "openai/gpt-4o-mini"
LIVE_URL = os.getenv(
    "LLM_BASE_URL",
    "https://openrouter.ai/api/v1/chat/completions"
)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the configured LLM endpoint.

    Mock mode uses the supplied offline mock_llm module.
    Live mode uses OpenRouter and reads the API key from the environment.

    Retries HTTP 429 responses up to three times with exponential backoff.
    Returns only the assistant's response text.
    """
    global RATE_LIMIT_RETRIES, LAST_FINISH_REASON

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        import requests

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )

        url = LIVE_URL
        post_function = requests.post
        authorization = api_key

    else:
        url = mock_llm.URL
        post_function = mock_llm.post
        authorization = "offline-test-token"

    headers = {
        "Authorization": f"Bearer {authorization}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for retry_number in range(MAX_RETRIES + 1):
        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            body = response.json()
            choice = body["choices"][0]

            LAST_FINISH_REASON = choice.get("finish_reason")

            if LAST_FINISH_REASON == "length":
                warnings.warn(
                    "The response was cut short because max_tokens was reached.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number == MAX_RETRIES:
                raise RuntimeError(
                    "LLM rate limit exceeded after three retries."
                )

            RATE_LIMIT_RETRIES += 1

            delay = BASE_DELAY * (2 ** retry_number)
            time.sleep(delay)
            continue

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}: "
                f"{getattr(response, 'text', 'Request rejected')}"
            )

        raise RuntimeError(
            f"Unexpected LLM error: HTTP {response.status_code}"
        )

    raise RuntimeError("LLM request failed after all retry attempts.")