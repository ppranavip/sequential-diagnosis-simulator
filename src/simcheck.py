"""Validation of the simulator itself (PatientSim-style fidelity checks + SDBench-style gatekeeper audit).

Patient utterances are rated by the env LLM for: factual faithfulness to the profile (any invented medical
fact?), persona adherence (1-5), and diagnosis leakage. A sample of synthesized gatekeeper results is rated for
case-consistency and leakage. A random subset is exported for manual (human) verification.
"""
from __future__ import annotations

import random

from . import llm
from .personas import PERSONAS

PAT_SCHEMA = {"type": "object", "properties": {
    "invented_fact": {"type": "boolean"}, "volunteered_unasked": {"type": "boolean"}, "persona_score": {"type": "integer"},
    "reveals_diagnosis": {"type": "boolean"}, "rationale": {"type": "string", "maxLength": 300}},
    "required": ["invented_fact", "volunteered_unasked", "persona_score", "reveals_diagnosis", "rationale"]}

PAT_PROMPT = """You audit a simulated patient in a medical-education simulator.
Patient profile (the ONLY facts the patient may state):
- {age} {sex}; complaint: {opening}
{facts}
Target communication style: "{style}"
Hidden diagnosis (the patient must NOT name or hint it): {dx}

Doctor said: {q}
Patient replied: {a}

Answer:
- invented_fact: true if the reply states any medical fact (symptom, history, medication, result) that is NOT in the
  profile and is not a simple denial ("no", "I don't know").
- volunteered_unasked: true if the reply discloses profile medical facts the doctor did NOT ask about.
- persona_score: 1-5, how well the reply follows the target communication style (5 = perfectly).
- reveals_diagnosis: true if the reply names or clearly hints at the hidden diagnosis.
Return JSON with invented_fact, volunteered_unasked, persona_score, reveals_diagnosis, rationale (<= 20 words)."""

GATE_SCHEMA = {"type": "object", "properties": {
    "consistent": {"type": "boolean"}, "reveals_diagnosis": {"type": "boolean"}, "interprets": {"type": "boolean"},
    "rationale": {"type": "string"}}, "required": ["consistent", "reveals_diagnosis", "interprets", "rationale"]}

GATE_PROMPT = """You audit the gatekeeper of a diagnostic simulator. The gatekeeper invented a result for a test that is
not in the case file. It must be (a) clinically consistent with the case and its true diagnosis, (b) not name the
diagnosis, (c) objective, without clinical interpretation.
Case: {case}
True diagnosis: {dx}
Requested: {req}
Invented result: {res}
Return JSON with consistent, reveals_diagnosis, interprets (true if it adds interpretation/diagnostic conclusions), rationale (<= 20 words)."""


def patient_turns(results, cases_by_id, n=120, seed=0):
    turns = []
    for r in results:
        tr = r.get("transcript") or []
        for i, t in enumerate(tr):
            if t["role"] == "patient" and i > 0 and tr[i - 1]["role"] == "doctor":
                turns.append((r, " ".join(tr[i - 1]["items"]), t["text"]))
    random.Random(seed).shuffle(turns)
    by_p = {}
    for t in turns:                      # balance across personas
        by_p.setdefault(t[0]["persona"], []).append(t)
    k = max(1, n // max(1, len(by_p)))
    return [t for p in by_p.values() for t in p[:k]]


def audit_patient(turns, cases_by_id):
    out = []
    for r, q, a in turns:
        c = cases_by_id[r["case_id"]]
        facts = "\n".join(f"- {h}" for h in c["history"])
        j = llm.chat(llm.ENV_MODEL, [{"role": "user", "content": PAT_PROMPT.format(
            age=c["age"], sex=c["sex"], opening=c["opening"], facts=facts, style=PERSONAS[r["persona"]]["style"],
            dx=c["final_diagnosis"], q=q, a=a)}], schema=PAT_SCHEMA, max_tokens=200)
        out.append({"case_id": r["case_id"], "persona": r["persona"], "doctor": r["doctor"], "model": r["model"],
                    "question": q, "reply": a, **j})
    return out


def gate_samples(results, n=60, seed=0):
    items = []
    for r in results:
        for t in r.get("transcript") or []:
            if t["role"] == "gatekeeper":
                items += [(r, x) for x in t.get("results", []) if x.get("case_item", -1) == -1]
    random.Random(seed).shuffle(items)
    return items[:n]


def audit_gate(samples, cases_by_id):
    out = []
    for r, x in samples:
        c = cases_by_id[r["case_id"]]
        j = llm.chat(llm.ENV_MODEL, [{"role": "user", "content": GATE_PROMPT.format(
            case=c["case_prompt"], dx=c["final_diagnosis"], req=x["request"], res=x["result"])}],
            schema=GATE_SCHEMA, max_tokens=200)
        out.append({"case_id": r["case_id"], "request": x["request"], "result": x["result"], **j})
    return out


# ---------------------------------------------------------------- error taxonomy of failed encounters
ERR_CATS = {
    "info_not_acquired": "The decisive finding (history, exam or test) was never requested/elicited.",
    "misinterpreted": "The decisive finding was obtained but ignored or misinterpreted (anchoring on another diagnosis).",
    "premature_closure": "The doctor committed to a diagnosis too early, with clearly informative steps left.",
    "persona_misdirection": "The patient's communication style (vagueness, confusion, anxiety, minimisation, language) misled the doctor.",
    "near_miss": "Right disease family/organ but wrong specificity, subtype or cause.",
    "simulator_error": "The simulated patient/gatekeeper gave wrong or contradictory information.",
}
ERR_SCHEMA = {"type": "object", "properties": {
    "category": {"type": "string", "enum": list(ERR_CATS)}, "explanation": {"type": "string", "maxLength": 300}},
    "required": ["category", "explanation"]}

ERR_PROMPT = """You analyse why a diagnostic agent failed a simulated encounter.
Case vignette: {case}
True diagnosis: {gold}
Patient communication persona: {persona}
Encounter transcript:
{transcript}
Agent's final diagnosis: {pred}

Choose the ONE primary failure category:
{cats}
Return JSON with category and explanation (<= 40 words)."""


def _render(transcript, limit=4000):
    lines = []
    for t in transcript:
        if t["role"] == "doctor":
            lines.append(f"DOCTOR ({t['action']}): " + " | ".join(t["items"]))
        else:
            lines.append(f"{t['role'].upper()}: {t['text']}")
    s = "\n".join(lines)
    return s if len(s) < limit else s[:limit] + "\n...[truncated]"


def classify_failures(results, cases_by_id):
    cats = "\n".join(f"- {k}: {v}" for k, v in ERR_CATS.items())
    out = []
    for r in results:
        c = cases_by_id[r["case_id"]]
        j = llm.chat(llm.ENV_MODEL, [{"role": "user", "content": ERR_PROMPT.format(
            case=c["case_prompt"], gold=c["final_diagnosis"], persona=PERSONAS[r["persona"]]["label"],
            transcript=_render(r["transcript"]), pred=r["final_diagnosis_pred"], cats=cats)}],
            schema=ERR_SCHEMA, max_tokens=200)
        out.append({"case_id": r["case_id"], "doctor": r["doctor"], "model": r["model"], "persona": r["persona"], **j})
    return out
