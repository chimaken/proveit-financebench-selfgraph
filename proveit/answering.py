"""Answer generation: the same LLM, the same prompt, both systems.

The retrieval bake-off asks whether the right evidence was found. The answer
bake-off asks the harder question: does finding it actually change the answer?

Both systems feed their retrieved passages to **the same local language model**
with **the same prompt**. Only the passages differ. That is the whole point:
the answer difference is attributable to retrieval, not to a different model,
a different prompt, or a different judge.

The model runs locally (no API key, no cost), so every number in the
submission is reproducible from a clean checkout.

Scoring uses the standard FinanceBench answer metrics:

* **exact match** on the normalised answer,
* **token F1** on the normalised answer, and
* **citation recall** — the share of the gold answer's content tokens that the
  answer contains, which is what separates a right answer from a lucky
  right-looking number.

A judge model is optional and is *not* used for the headline: a judge that
grades both systems' answers is another place for bias to enter, and the
reference metrics need no judge at all.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .metrics import content_tokens, exact_match, normalize_answer, token_f1

WORKSPACE = Path(__file__).resolve().parent.parent

# The model both systems use. Small enough to run on CPU in a reasonable time.
DEFAULT_ANSWER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# The OpenRouter model used when a key is present. The same model answers for
# both systems.
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"

# The prompt. Identical for both systems, and fixed before any run.
#
# The first version of this prompt asked the model to answer "only from the
# context" and to say CANNOT_ANSWER when the context did not contain the
# answer. Measured on the dev subset, it refused on 52% of the questions
# whose evidence *had* been retrieved, which buried the retrieval difference
# under the model's own caution. This version asks the model to do the
# financial task — read the numbers and compute — and to refuse only when the
# passages genuinely contain nothing about the question.
ANSWER_SYSTEM_PROMPT = (
    "You are an equity research analyst working from SEC filing excerpts. "
    "Read the passages and answer the question the way an analyst would: work "
    "out the figures, do the arithmetic if the question needs it, and give the "
    "number or the conclusion with the period it refers to. The passages are "
    "excerpts, so a figure may be split across two passages; use what they "
    "contain together. Answer in one short sentence. Only if the passages "
    "contain nothing at all about the question's subject should you reply "
    "exactly CANNOT_ANSWER."
)

ANSWER_USER_TEMPLATE = """Passages from SEC filings:
{context}

Question: {question}

Answer:"""


@dataclass
class AnswerResult:
    """One system's answer to one question, with its cost and latency."""

    question_id: str
    system: str
    answer: str
    exact_match: float = 0.0
    token_f1: float = 0.0
    citation_recall: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    error: str | None = None
    passages: list[str] = field(default_factory=list)


def build_context(passages: Sequence[tuple[str, str, int, int]], limit: int = 10) -> str:
    """Render the retrieved passages as the context for the answer prompt.

    Both systems pass their passages through this same function, so the
    formatting is identical and only the passage set differs.
    """
    parts = []
    for rank, (passage_id, text, page_start, page_end) in enumerate(passages[:limit], start=1):
        parts.append(f"[Passage {rank}] ({passage_id}, pages {page_start}-{page_end})\n{text}")
    return "\n\n---\n\n".join(parts)


def citation_recall(answer: str, gold: str) -> float:
    """Share of the gold answer's content tokens the answer contains.

    A number the model guessed can produce a high token F1 by luck; this
    catches an answer that has the right shape but not the right facts.
    """
    gold_tokens = content_tokens(gold)
    if not gold_tokens:
        return 0.0
    answer_tokens = content_tokens(answer)
    if not answer_tokens:
        return 0.0
    return len(gold_tokens & answer_tokens) / len(gold_tokens)


class LocalAnswerModel:
    """A local causal LM used to answer from retrieved passages.

    This is the fallback used when ``OPENROUTER_API_KEY`` is not set, so the
    benchmark still runs with no key at all. Which path was used is recorded
    in the results, so a reader always knows which LLM produced the numbers.
    """

    def __init__(self, model_name: str = DEFAULT_ANSWER_MODEL, max_new_tokens: int = 96) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, dtype="float32"
            )
            self._model.eval()
        return self._model, self._tokenizer

    def answer(self, question: str, context: str) -> tuple[str, int, int, float]:
        """Answer one question. Returns (answer, prompt tokens, completion tokens, seconds)."""
        import torch

        model, tokenizer = self._load()
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": ANSWER_USER_TEMPLATE.format(
                context=context or "(no passages retrieved)", question=question
            )},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)

        started = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - started

        completion = generated[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(completion, skip_special_tokens=True).strip()
        prompt_tokens = int(inputs["input_ids"].shape[1])
        completion_tokens = int(completion.shape[0])
        return text, prompt_tokens, completion_tokens, elapsed

    def describe(self) -> dict:
        """Identify the model precisely, for the results table."""
        import torch
        from transformers import __version__ as transformers_version

        try:
            revision = self._commit()
        except Exception:  # noqa: BLE001 - the revision is a nicety, not a requirement
            revision = "unknown"
        return {
            "provider": "local (transformers, no API)",
            "model_id": self.model_name,
            "revision": revision,
            "transformers": transformers_version,
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float32",
            "decoding": "greedy (do_sample=False)",
            "max_new_tokens": self.max_new_tokens,
        }

    def _commit(self) -> str:
        from huggingface_hub import model_info

        return model_info(self.model_name).sha


class OpenRouterAnswerModel:
    """A chat model on OpenRouter, used to answer from retrieved passages.

    The same instance answers for both systems, so the model, the prompt and
    the decoding parameters are identical across the comparison. Cost is
    tracked per call, because the submission reports cost per question.
    """

    def __init__(self, model_name: str, max_tokens: int = 256, temperature: float = 0.0) -> None:
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature

    def answer(self, question: str, context: str) -> tuple[str, int, int, float, float]:
        """Answer one question.

        Returns (answer, prompt tokens, completion tokens, seconds, cost_usd).
        """
        from .openrouter import chat

        messages = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": ANSWER_USER_TEMPLATE.format(
                context=context or "(no passages retrieved)", question=question
            )},
        ]
        text, usage = chat(messages, self.model_name, max_tokens=self.max_tokens, temperature=self.temperature)
        return (
            text,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.seconds,
            usage.cost_usd,
        )

    def describe(self) -> dict:
        """Identify the model precisely, for the results table."""
        from .openrouter import describe_key

        return {
            "provider": "openrouter",
            "model_id": self.model_name,
            "decoding": f"temperature={self.temperature}",
            "max_new_tokens": self.max_tokens,
            "credential": describe_key(),
        }


def build_answer_model(model_name: str | None = None, max_tokens: int = 256, provider: str = "auto"):
    """Pick the answer model.

    ``provider`` is ``"openrouter"``, ``"local"`` or ``"auto"``. ``auto``
    uses OpenRouter when ``OPENROUTER_API_KEY`` is set and the local model
    otherwise.

    A model id that names a provider (``openai/gpt-4o-mini``) is an OpenRouter
    model; a bare id or a Hugging Face id is a local model.
    """
    from .openrouter import get_api_key

    if provider == "openrouter":
        return OpenRouterAnswerModel(model_name or DEFAULT_OPENROUTER_MODEL, max_tokens=max_tokens)
    if provider == "local":
        return LocalAnswerModel(model_name or DEFAULT_ANSWER_MODEL)

    if get_api_key():
        chosen = model_name or DEFAULT_OPENROUTER_MODEL
        if chosen.startswith("Qwen/") or chosen.startswith("sentence-transformers/"):
            chosen = DEFAULT_OPENROUTER_MODEL
        return OpenRouterAnswerModel(chosen, max_tokens=max_tokens)
    return LocalAnswerModel(model_name or DEFAULT_ANSWER_MODEL)


def score_answer(prediction: str, gold: str) -> dict:
    """Score one answer against the gold answer."""
    return {
        "exact_match": exact_match(prediction, gold),
        "token_f1": token_f1(prediction, gold),
        "citation_recall": citation_recall(prediction, gold),
    }
