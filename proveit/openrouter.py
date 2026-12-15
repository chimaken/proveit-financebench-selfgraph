"""OpenRouter adapter: one chat model, one embedding model, with cost tracking.

Both retrieval systems use the **same** chat model and the **same** embedding
model, so the only difference between them is the retrieval structure.

The key comes from the ``OPENROUTER_API_KEY`` environment variable. It is
never written to disk and never printed: the adapter reports only the key's
length, so a log can be checked for leaks without leaking the key.

A local model is used instead when the key is absent, so the whole benchmark
still runs offline. Which path was taken is recorded in the results, so the
numbers always say which LLM produced them.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
MAX_RETRIES = 4
RETRY_DELAY = 2.0


class OpenRouterError(RuntimeError):
    """Raised when the API cannot be reached or refuses the request."""


@dataclass
class CallUsage:
    """What one API call cost."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0


def get_api_key() -> str:
    """The key from the environment, or an empty string."""
    return os.environ.get("OPENROUTER_API_KEY", "").strip()


def describe_key() -> dict:
    """Describe the credential without revealing it."""
    key = get_api_key()
    return {
        "source": "OPENROUTER_API_KEY" if key else "none",
        "present": bool(key),
        "key_length": len(key),
    }


def _request(path: str, payload: dict[str, Any], timeout: int = 120) -> tuple[dict, float]:
    key = get_api_key()
    if not key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set")
    request = urllib.request.Request(
        f"{OPENROUTER_BASE}/{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/chimaken/proveit-financebench-selfgraph",
            "X-Title": "ProveIt-FinanceBench",
        },
        method="POST",
    )
    started = time.perf_counter()
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8")), time.perf_counter() - started
        except urllib.error.HTTPError as error:
            last_error = error
            body = error.read()[:400].decode("utf-8", "replace")
            if error.code == 429 or error.code >= 500:
                time.sleep(RETRY_DELAY * (attempt + 1))
                continue
            raise OpenRouterError(f"HTTP {error.code}: {body}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
            time.sleep(RETRY_DELAY * (attempt + 1))
    raise OpenRouterError(f"request failed after {MAX_RETRIES} attempts: {last_error}")


def chat(
    messages: list[dict[str, str]],
    model: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> tuple[str, CallUsage]:
    """One chat completion. Returns (text, usage)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    body, elapsed = _request("chat/completions", payload)
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as error:
        raise OpenRouterError(f"unexpected reply: {str(body)[:300]}") from error
    usage = body.get("usage") or {}
    return text.strip(), CallUsage(
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        cost_usd=float(usage.get("cost", 0.0) or 0.0),
        seconds=elapsed,
    )


def embed(texts: list[str], model: str) -> tuple[list[list[float]], CallUsage]:
    """Embed a batch of texts. Returns (vectors, usage)."""
    body, elapsed = _request("embeddings", {"model": model, "input": texts})
    data = body.get("data") or []
    data.sort(key=lambda item: item.get("index", 0))
    vectors = [item["embedding"] for item in data]
    usage = body.get("usage") or {}
    return vectors, CallUsage(
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        cost_usd=float(usage.get("cost", 0.0) or 0.0),
        seconds=elapsed,
    )


def list_models() -> list[str]:
    """The model ids the key can reach."""
    key = get_api_key()
    if not key:
        return []
    request = urllib.request.Request(
        f"{OPENROUTER_BASE}/models", headers={"Authorization": f"Bearer {key}"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read().decode("utf-8"))
    return [item["id"] for item in body.get("data", [])]
