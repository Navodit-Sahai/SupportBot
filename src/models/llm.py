"""Groq-hosted Qwen LLM backend (replaces local HuggingFace causal LM).

Preserves the `generate()` and `classify_choice()` interface expected by
LangGraph nodes while avoiding local GPU/RAM overhead.
"""
from __future__ import annotations

import os
import re
import time
from typing import Dict, List

import httpx
from dotenv import load_dotenv

from config import GENERATION
from src.utils.logger import log_event

load_dotenv()

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "qwen/qwen3-32b"
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.S)


def _call_groq(
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add GROQ_API_KEY to your .env or environment."
        )

    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(GROQ_API_URL, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    raw_text = data["choices"][0]["message"]["content"] or ""
    text = _THINK_BLOCK.sub("", raw_text).strip()
    usage = data.get("usage", {})
    log_event(
        "llm",
        "generated",
        model=model,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        output_tokens=usage.get("completion_tokens"),
    )
    return text


def classify_choice(messages: List[Dict[str, str]], choices: List[str]) -> str:
    """Pick the best matching choice using Groq chat completion."""
    prompt_suffix = {
        "role": "system",
        "content": f"Reply with ONLY one of these exact choices: {', '.join(choices)}",
    }
    raw = _call_groq(
        [*messages, prompt_suffix],
        max_tokens=16,
        temperature=0.0,
        top_p=1.0,
    )
    lowered = raw.lower()
    for c in choices:
        if c.lower() in lowered:
            log_event("llm", "classify_choice", choice=c)
            return c
    log_event("llm", "classify_choice", choice=choices[0], fallback=True)
    return choices[0]


def generate(
    messages: List[Dict[str, str]],
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> str:
    """Run a chat-formatted generation via Groq. `messages` follows OpenAI chat schema."""
    max_tokens = GENERATION.max_new_tokens if max_new_tokens is None else max_new_tokens
    temp = GENERATION.temperature if temperature is None else temperature
    tp = GENERATION.top_p if top_p is None else top_p
    return _call_groq(messages, max_tokens=max_tokens, temperature=temp, top_p=tp)
