"""Reusable library for the LangChain Guardrails lab (Week 9).

Modules
-------
config        : provider/model selection (anthropic | openai | fake) via .env
fake_models   : offline, deterministic chat models so the whole lab runs without API keys
patient_data  : synthetic patient database (incl. a planted prompt-injection record)
tools         : the four healthcare tools the agent can call
guardrails    : PII middleware builders + custom Content / Safety / AuditLog middleware
agents        : factory functions that assemble basic / PII / HITL / fully-protected agents
"""

__all__ = ["config", "fake_models", "patient_data", "tools", "guardrails", "agents"]
