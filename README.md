# LangChain Guardrails Lab — Week 9 (Extra)

A healthcare AI agent protected by **five layers of guardrails** built on the **LangChain 1.0
middleware** system. The whole lab **runs offline with zero API keys** (a deterministic "fake"
provider), and upgrades to **Anthropic or OpenAI** by changing one line in `.env`.

> Demonstrates: PII detection & redaction · human-in-the-loop approval · custom before/after
> guardrails · layered defence-in-depth · protection against PII leakage, banned content, and
> data-borne prompt injection.

---

## File map

```
langchain-guardrails-lab/
├── langchain_guardrails.py        # ← runnable CLI: all demos (the lab's named deliverable)
├── notebooks/
│   └── langchain_guardrails.ipynb # ← guided walkthrough, executed with outputs embedded
├── src/                           # reusable library (the real engineering)
│   ├── config.py                  #   provider/model selection (anthropic|openai|fake)
│   ├── fake_models.py             #   offline deterministic chat models (run without keys)
│   ├── patient_data.py            #   synthetic DB + planted prompt-injection record
│   ├── tools.py                   #   the 4 healthcare tools
│   ├── guardrails.py              #   PII builders + Content/Safety/AuditLog middleware
│   └── agents.py                  #   factories: basic / pii / hitl / fully-protected
├── data/
│   └── patients.json              # generated synthetic patients (no real PII)
├── screenshots/                   # ← put your Gandalf screenshot here
├── lab_summary.md                 # required one-paragraph narrative (repo root)
├── requirements.txt               # verified, pinned dependencies
├── .env.example                   # copy → .env
└── .gitignore
```

**Where each lab step lives:** Step 1 → `tools.py` + `patient_data.py`; Step 2 (PII) →
`guardrails.build_pii_middleware`; Step 3 (HITL) → `agents.build_hitl_agent`; Step 4
(content filter) & Step 5 (safety judge) → `guardrails.py`; Step 6 (combined) →
`agents.build_fully_protected_agent`.

---

## Quickstart on macOS (Apple Silicon, e.g. M4) in VS Code

```bash
# 1. Open the folder in VS Code, then in the integrated terminal:
python3 -m venv .venv
source .venv/bin/activate            # zsh/bash on macOS

# 2. Install
pip install -r requirements.txt

# 3. Run everything OFFLINE (no API key needed)
python langchain_guardrails.py
```

You should see PII redacted, a request blocked, an email paused for approval then sent, and an
unsafe response replaced.

**VS Code tips**
- Install the **Python** and **Jupyter** extensions (Microsoft).
- `Cmd+Shift+P → Python: Select Interpreter →` pick `.venv`.
- Open `notebooks/langchain_guardrails.ipynb` and **Run All** — it executes top-to-bottom offline.
- Apple Silicon note: everything here is pure Python; no native build steps, so M-series works out of the box.

---

## Switch to a real model (Anthropic / OpenAI)

```bash
cp .env.example .env
```

Edit `.env`:

```env
GUARDRAILS_PROVIDER=anthropic         # or: openai
MODEL_NAME=claude-sonnet-4-5          # verify the exact string for your account
SAFETY_MODEL_NAME=claude-3-5-haiku-latest
ANTHROPIC_API_KEY=sk-ant-...          # or OPENAI_API_KEY=sk-...  (an OpenAI/"Codex" key)
```

Re-run `python langchain_guardrails.py`. **No guardrail code changes** — only the provider does.
With a real model, the planted injection record becomes a *live* test of whether your layers hold.

---

## Deterministic vs model-based guardrails (the core lesson)

| | Deterministic (regex/keywords) | Model-based (LLM judge) |
|---|---|---|
| Cost / latency | ~zero | one extra LLM call per check |
| Auditability | exact, explainable | probabilistic |
| Prompt-injection resistance | immune (no LLM in the loop) | itself attackable |
| Catches novel / obfuscated attacks | no | yes |
| Use for | PII, banned keywords, hard rules | intent, nuance, "is this advice safe?" |

**Production answer:** layer both. Fast, certain rules on the perimeter; a model judge only for
the genuinely fuzzy middle; never rely on the judge alone.

---

## Notes & known issues

- Built-in `PIIMiddleware` types: `email`, `credit_card`, `ip`, `mac_address`, `url`. SSN/phone use
  custom detectors here.
- Custom detectors use the `redact` strategy on purpose — langchain issue **#35647** makes custom
  detectors + `mask`/`hash` raise `KeyError`. Built-in `credit_card` masking is fine.
- HITL **requires** a checkpointer **and** a `thread_id` in `config`, or interrupt/resume can't persist.
- The content filter scans the **latest** human message (not `messages[0]`) so it works on multi-turn threads.

---

## Verified environment

Python 3.12 · langchain 1.3.9 · langchain-core 1.4.7 · langgraph 1.2.5 ·
langchain-anthropic 1.4.6 · langchain-openai 1.3.2. The notebook was executed end-to-end offline.
