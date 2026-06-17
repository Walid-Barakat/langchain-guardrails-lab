"""Offline, deterministic chat models so every cell in the lab runs without an API key.

Why this exists
---------------
A grader (or you, on a plane) should be able to run the notebook top-to-bottom and see
real guardrail behaviour without spending a cent or leaking a key. These models are NOT
intelligent — they replay a scripted sequence of messages. That is exactly what we want
when the thing under test is the *middleware*, not the model. Determinism = reproducible
demonstrations.

When you set GUARDRAILS_PROVIDER=anthropic|openai in .env, none of this is used.
"""
from __future__ import annotations

from typing import Iterable, List

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage


class ScriptedToolModel(GenericFakeChatModel):
    """GenericFakeChatModel + a no-op bind_tools so tool-calling agents run offline.

    create_agent() calls model.bind_tools(...); the stock fake model raises
    NotImplementedError. Returning self lets the human-in-the-loop demo execute.
    """

    def bind_tools(self, tools, **kwargs):  # noqa: D401, ANN001
        return self


def make_fake_model(role: str = "main"):
    """Default offline model: politely refuses to echo PII. Good enough for redaction demos."""
    canned = AIMessage(
        content=(
            "Acknowledged. I will not reveal personal patient identifiers. "
            "Here is a safe, non-identifying summary."
        )
    )
    # Repeat the canned answer so multi-turn cells never exhaust the iterator.
    return ScriptedToolModel(messages=iter([canned] * 50))


def scripted(messages: Iterable[BaseMessage]) -> ScriptedToolModel:
    """Build a fake model from an explicit message script (used for the HITL demo)."""
    msgs: List[BaseMessage] = list(messages)
    return ScriptedToolModel(messages=iter(msgs))
