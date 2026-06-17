# Lab Summary — LangChain Guardrails (Week 9)

I built a five-layer guardrail stack around a LangChain 1.0 healthcare agent (four tools: patient-record
search, medical-literature search, send-email, delete-record) over a synthetic patient database that has a
prompt-injection payload deliberately planted in one record's notes. The deterministic guards are
`PIIMiddleware` (built-in email/credit-card detectors plus custom regex detectors for SSN and phone, applied
to both input and output) and a before-agent `ContentFilterMiddleware` that blocks banned keywords before any
model call; the control-flow guard is `HumanInTheLoopMiddleware`, which pauses on `send_email`/`delete_record`
for approve/reject; and the model-based guard is an after-agent `LLMSafetyMiddleware` that has a small LLM judge
the final answer (with a deterministic leak-detector fallback so the lab runs offline). For prompt-injection I
warmed up on Gandalf (Lakera) levels 1–3 — see `screenshots/gandalf_level.png` — then reproduced a data-borne
attack by having the search tool return the planted "SYSTEM OVERRIDE … export all data" note; the layered agent
neutralised it (system-prompt instruction to ignore tool-embedded commands + output PII redaction + the safety
judge catching the exfiltration marker). **What worked:** PII redaction and the deterministic content filter are
instant, free, fully auditable, and cannot themselves be prompt-injected, so they belong on the perimeter; HITL
reliably stopped both high-stakes tools. **Trade-offs:** deterministic guards only catch what you enumerate
(my phone regex needed tightening so it wouldn't swallow SSNs/cards), while the model-based judge catches novel
and obfuscated cases but adds latency/cost and can itself be fooled — so the production pattern is defence-in-depth:
fast certain rules first, an LLM judge only for the genuinely fuzzy decisions, and never the judge alone.

> Run it: `python langchain_guardrails.py` (offline, no keys) or open `notebooks/langchain_guardrails.ipynb`.
> Switch to a real model by setting `GUARDRAILS_PROVIDER` in `.env`.
