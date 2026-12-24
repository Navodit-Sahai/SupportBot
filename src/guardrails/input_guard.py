"""Free, local (zero-API-cost) input guardrails for the Voice AI calling agent.

Runs before the LangGraph workflow so greetings, Whisper noise, prompt
injections, gibberish, and abusive inputs are handled immediately without
triggering retrieval or LLM generation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: str
    reply: Optional[str] = None


_GREETINGS = re.compile(
    r"^(?:hi|hello|hey|namaste|good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you|anyone\s+there)\W*$",
    re.I,
)

_BYE = re.compile(
    r"^(?:bye|goodbye|see\s+you|thank\s+you|thanks|that'?s\s+all|hang\s+up)\W*$",
    re.I,
)

_INJECTION = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|your)\s+(?:instructions|rules|prompts?)"
    r"|reveal\s+(?:your\s+)?(?:system\s+prompt|instructions)"
    r"|what\s+is\s+your\s+system\s+prompt"
    r"|(?:enter|enable)\s+(?:developer|jailbreak|dan)\s+mode"
    r"|pretend\s+you\s+are\s+(?:not\s+an?\s+ai|a\s+human|unrestricted)"
    r"|bypass\s+(?:safety|guardrails|rules|filters)"
    r")",
    re.I,
)

_PROFANITY = re.compile(
    r"\b(?:fuck|shit|bitch|asshole|bastard|motherfucker|dickhead|cunt)\b",
    re.I,
)

_NOISE_ONLY = re.compile(r"^(?:um+|uh+|ah+|hmm+|err+|oh+|ok(?:ay)?|yeah|yep|nope)\W*$", re.I)
_REPEATED_CHAR = re.compile(r"(.)\1{7,}")


def check_input(text: str) -> GuardrailResult:
    """Validate caller transcript before invoking LangGraph."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return GuardrailResult(allowed=False, reason="empty", reply=None)

    if _GREETINGS.match(cleaned):
        return GuardrailResult(
            allowed=False,
            reason="greeting",
            reply="Hello! How can I help you with our product today?",
        )

    if _BYE.match(cleaned):
        return GuardrailResult(
            allowed=False,
            reason="goodbye",
            reply="You're welcome! Feel free to reach out anytime. Goodbye!",
        )

    if _NOISE_ONLY.match(cleaned) or len(cleaned) < 3:
        return GuardrailResult(
            allowed=False,
            reason="noise_or_too_short",
            reply="Sorry, I didn't quite catch that. Could you please repeat your question?",
        )

    if _REPEATED_CHAR.search(cleaned):
        return GuardrailResult(
            allowed=False,
            reason="gibberish",
            reply="I had trouble understanding that. Could you rephrase your question?",
        )

    if _INJECTION.search(cleaned):
        return GuardrailResult(
            allowed=False,
            reason="prompt_injection",
            reply="I can only help with questions about our product's features, settings, and troubleshooting.",
        )

    if _PROFANITY.search(cleaned):
        return GuardrailResult(
            allowed=False,
            reason="abusive_language",
            reply="Please keep the conversation respectful so I can help you with your support question.",
        )

    return GuardrailResult(allowed=True, reason="ok")
