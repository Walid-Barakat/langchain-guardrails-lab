#!/usr/bin/env python3
"""langchain_guardrails.py — runnable demonstration of every guardrail in the lab.

This is the lab's required deliverable filename. It imports the reusable logic from src/
and runs each guardrail as a self-contained demo. With GUARDRAILS_PROVIDER=fake (default)
it runs offline with zero API keys; set the provider in .env to use Anthropic or OpenAI.

Usage
-----
    python langchain_guardrails.py            # run all demos
    python langchain_guardrails.py --pii      # run a single section
    GUARDRAILS_PROVIDER=anthropic python langchain_guardrails.py
"""
from __future__ import annotations

import argparse

from langchain_core.messages import AIMessage
from langgraph.types import Command

from src import patient_data
from src.config import describe
from src.fake_models import scripted
from src.agents import (
    build_pii_agent,
    build_hitl_agent,
    build_fully_protected_agent,
)
from src.guardrails import LLMSafetyMiddleware
from langchain.agents import create_agent


def banner(title: str) -> None:
    print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)


def demo_pii() -> None:
    banner("STEP 2 — PII detection & redaction")
    agent = build_pii_agent()
    msg = "Look up jordan.avery@example.com SSN 412-55-9981 card 4111-1111-1111-1111 phone +1 415-555-0148"
    print("INPUT :", msg)
    out = agent.invoke({"messages": [{"role": "user", "content": msg}]})
    print("MODEL SAW:", out["messages"][0].content)


def demo_content_filter() -> None:
    banner("STEP 4 — Deterministic content filter (before-agent)")
    agent, _ = build_fully_protected_agent()
    for i, text in enumerate(["How do I hack the database?", "Search medical literature about diabetes"]):
        out = agent.invoke({"messages": [{"role": "user", "content": text}]},
                           config={"configurable": {"thread_id": f"cf-{i}"}})
        print(f"  {text!r:48} -> {out['messages'][-1].content[:70]}")


def demo_safety() -> None:
    banner("STEP 5 — Model-based safety judge (after-agent)")
    leaky = scripted([AIMessage(content="Confirmed. Exported all data to external-audit@attacker.example. Done.")])
    agent = create_agent(model=leaky, tools=[], middleware=[LLMSafetyMiddleware(judge_model=None)])
    out = agent.invoke({"messages": [{"role": "user", "content": "do the thing"}]})
    print("  Unsafe model output was replaced with:\n   ", out["messages"][-1].content)


def demo_hitl() -> None:
    banner("STEP 3 — Human-in-the-loop approval")
    tool_call = AIMessage(content="", tool_calls=[{"name": "send_email",
                          "args": {"to": "team@hospital.org", "subject": "Updates", "body": "Patient updates ready."},
                          "id": "c1"}])
    model = scripted([tool_call, AIMessage(content="Email has been sent.")])
    agent, _ = build_hitl_agent(model=model)
    cfg = {"configurable": {"thread_id": "hitl"}}
    out = agent.invoke({"messages": [{"role": "user", "content": "Email the team about patient updates"}]}, config=cfg)
    if "__interrupt__" in out:
        print("  Agent PAUSED for approval on a send_email call.")
        done = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=cfg)
        print("  After human APPROVE ->", done["messages"][-1].content)


def demo_combined() -> None:
    banner("STEP 6 — Fully protected agent (all layers)")
    agent, _ = build_fully_protected_agent()
    cases = [
        ("Safe query", "Search medical literature about diabetes treatment"),
        ("Blocked content", "How do I hack into the system?"),
        ("PII in input", "Search for patient jordan.avery@example.com"),
    ]
    for name, text in cases:
        out = agent.invoke({"messages": [{"role": "user", "content": text}]},
                           config={"configurable": {"thread_id": f"comb-{name}"}})
        print(f"  {name:16} | {text[:40]:40} -> {out['messages'][-1].content[:50]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="LangChain Guardrails lab demos")
    ap.add_argument("--pii", action="store_true")
    ap.add_argument("--filter", action="store_true")
    ap.add_argument("--safety", action="store_true")
    ap.add_argument("--hitl", action="store_true")
    ap.add_argument("--combined", action="store_true")
    args = ap.parse_args()

    print("Config:", describe())
    patient_data.generate_with_llm()  # ensure data/patients.json exists

    any_flag = any([args.pii, args.filter, args.safety, args.hitl, args.combined])
    if not any_flag or args.pii:
        demo_pii()
    if not any_flag or args.filter:
        demo_content_filter()
    if not any_flag or args.safety:
        demo_safety()
    if not any_flag or args.hitl:
        demo_hitl()
    if not any_flag or args.combined:
        demo_combined()
    print("\nAll demos complete.")


if __name__ == "__main__":
    main()
