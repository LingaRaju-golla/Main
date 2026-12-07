"""Reliable offline/live chat-completion client for the Tata Play capstone."""
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
RECOVERED_RATE_LIMITS = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages, retry HTTP 429 up to three times, and return response text."""
    global RECOVERED_RATE_LIMITS
    live = os.getenv("LLM_MODE", "mock").lower() == "live"
    headers = {"Content-Type": "application/json"}
    if live:
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("LLM_MODE=live requires OPENROUTER_API_KEY in the environment")
        headers["Authorization"] = f"Bearer {key}"
    else:
        headers["Authorization"] = "Bearer offline-mock-token"
    payload = {"model": "openai/gpt-4o-mini", "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    endpoint = LIVE_URL if live else mock_llm.URL
    post = requests.post if live else mock_llm.post
    for retry_number in range(4):
        response = post(endpoint, headers=headers, json=payload, timeout=30) if live else post(endpoint, headers=headers, json=payload)
        if response.status_code == 200:
            body = response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                print("NOTICE: response finish_reason=length (output may be truncated).")
            return choice["message"]["content"]
        if response.status_code == 429 and retry_number < 3:
            RECOVERED_RATE_LIMITS += 1
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue
        detail = response.json().get("error", {}).get("message", getattr(response, "text", "Unknown error"))
        raise RuntimeError(f"Chat API failed with HTTP {response.status_code}: {detail}")
    raise RuntimeError("Chat API failed after 3 retries for HTTP 429")


def messages_to_dicts(messages):
    """Convert LangChain message objects to the role/content shape expected by the API."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": roles[m.type], "content": m.content} for m in messages]


def reset_recovered_count():
    """Reset the diagnostic count of recovered rate-limit responses."""
    global RECOVERED_RATE_LIMITS
    RECOVERED_RATE_LIMITS = 0
