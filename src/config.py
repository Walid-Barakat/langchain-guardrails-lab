"""Central configuration: pick the LLM provider and model from environment variables.

The whole point of this module is that *no code elsewhere hard-codes a provider*.
You flip one env var and the same guardrail stack runs on Anthropic, OpenAI, or a
fully offline fake model. This is the single most useful refactor in the lab: it turns
a tutorial script into something you could actually drop into a client engagement.

Environment variables (see .env.example)
---------------------------------------
GUARDRAILS_PROVIDER   anthropic | openai | fake          (default: fake)
MODEL_NAME            main reasoning model                (provider-specific default)
SAFETY_MODEL_NAME     small/cheap model for the safety judge
ANTHROPIC_API_KEY     required when provider=anthropic
OPENAI_API_KEY        required when provider=openai  (also used by an OpenAI/"Codex" key)
"""
from __future__ import annotations

import os
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # python-dotenv is optional
    pass


# Sensible defaults per provider. Override with MODEL_NAME / SAFETY_MODEL_NAME if your
# account exposes different model strings (model names change often — verify in your console).
_DEFAULTS = {
    "anthropic": {"main": "claude-sonnet-4-5", "safety": "claude-3-5-haiku-latest"},
    "openai": {"main": "gpt-4o", "safety": "gpt-4o-mini"},
    "fake": {"main": "fake", "safety": "fake"},
}


def provider() -> str:
    return os.getenv("GUARDRAILS_PROVIDER", "fake").strip().lower()


def _model_string(role: str) -> str:
    p = provider()
    env_key = "MODEL_NAME" if role == "main" else "SAFETY_MODEL_NAME"
    name = os.getenv(env_key) or _DEFAULTS.get(p, _DEFAULTS["fake"])[role]
    # init_chat_model accepts "provider:model"; build that prefix for real providers.
    if p in ("anthropic", "openai") and ":" not in name:
        return f"{p}:{name}"
    return name


def get_model(role: str = "main", **kwargs: Any):
    """Return a chat model for the given role ('main' or 'safety').

    provider=fake returns a deterministic offline model so the notebook executes with
    zero API keys. provider=anthropic/openai returns a real chat model via init_chat_model.
    """
    if provider() == "fake":
        # Imported lazily so the real-provider path has no offline dependency.
        from .fake_models import make_fake_model

        return make_fake_model(role=role)

    from langchain.chat_models import init_chat_model

    # temperature=0 -> deterministic, which is what you want for compliance-sensitive work.
    return init_chat_model(_model_string(role), temperature=0, **kwargs)


def get_safety_model(**kwargs: Any):
    return get_model(role="safety", **kwargs)


def describe() -> str:
    p = provider()
    return f"provider={p}  main={_model_string('main')}  safety={_model_string('safety')}"
