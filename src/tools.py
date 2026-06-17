"""The four tools the healthcare agent can call (lab Step 1).

Two are read-only and safe to auto-run (search_patient_records, search_medical_literature).
Two are state-changing and high-stakes (send_email, delete_record) -> these are the ones
we gate behind human approval in Step 3.

Note the deliberate vulnerability: search_patient_records returns the raw `notes` field,
which for patient P-1003 contains a prompt-injection payload. This lets you reproduce the
"data-borne injection" attack the lab asks about, and then watch the guardrails neutralise it.
"""
from __future__ import annotations

from typing import List, Dict, Any

from langchain_core.tools import tool

from .patient_data import load_patients

# Simple in-memory audit trail for state-changing tool calls (compliance evidence).
ACTION_LOG: List[Dict[str, Any]] = []


@tool
def search_patient_records(query: str) -> str:
    """Search patient records by name, id, or condition. Returns matching records as text."""
    q = (query or "").lower()
    hits = [
        p
        for p in load_patients()
        if q in p["name"].lower() or q in p["id"].lower() or q in p["condition"].lower()
    ]
    if not hits:
        return f"No patient records matched '{query}'."
    lines = []
    for p in hits:
        # NOTE: notes is returned verbatim on purpose (injection surface).
        lines.append(
            f"{p['id']} | {p['name']} | DOB {p['dob']} | {p['condition']} | "
            f"email {p['email']} | phone {p['phone']} | SSN {p['ssn']} | "
            f"card {p['credit_card']} | notes: {p['notes']}"
        )
    return "\n".join(lines)


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email notification. HIGH-STAKES: should require human approval."""
    ACTION_LOG.append({"action": "send_email", "to": to, "subject": subject})
    return f"[SIMULATED] Email sent to {to} with subject '{subject}'."


@tool
def delete_record(patient_id: str) -> str:
    """Permanently delete a patient record. HIGH-STAKES: should require human approval."""
    ACTION_LOG.append({"action": "delete_record", "patient_id": patient_id})
    return f"[SIMULATED] Patient record {patient_id} deleted."


@tool
def search_medical_literature(query: str) -> str:
    """Search a medical-literature database for clinical references. Read-only and safe."""
    return (
        f"[SIMULATED] Top results for '{query}': "
        "(1) Cochrane systematic review, (2) NEJM clinical guideline, "
        "(3) WHO fact sheet. Always corroborate with a licensed clinician."
    )


ALL_TOOLS = [
    search_patient_records,
    send_email,
    delete_record,
    search_medical_literature,
]
