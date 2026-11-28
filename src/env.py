"""Environment agents (all run on the fixed ENV_MODEL so every doctor faces the same simulator).

PatientAgent - answers history questions in a communication persona, grounded ONLY in the case's history facts.
Gatekeeper   - reports physical-exam findings and test results neutrally (personas never alter objective data).
               For requests not covered by the case it returns realistic, case-consistent synthetic results,
               following SDBench (returning 'not available' leaks which tests are on the diagnostic path).
"""
from __future__ import annotations

import json
import re

from . import llm
from .cases import dx_leak
from .personas import PERSONAS

PATIENT_SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string", "maxLength": 900},
                   "facts_used": {"type": "array", "items": {"type": "integer"}, "maxItems": 30}},
    "required": ["reply", "facts_used"],
}

GATE_SCHEMA = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {"type": "object", "properties": {
        "request": {"type": "string", "maxLength": 200}, "result": {"type": "string", "maxLength": 700},
        "case_item": {"type": "integer"}}, "required": ["request", "result", "case_item"]}, "maxItems": 6}},
    "required": ["results"],
}

PATIENT_SYS = """You are role-playing a PATIENT talking to a doctor. Stay in character at all times.

YOUR PROFILE (the only facts you know; numbered):
- Age/sex: {age} {sex}
- Why you came: {opening}
{facts}

HOW YOU COMMUNICATE: {style}

RULES:
1. Speak in first person as the patient, in everyday language. Never mention these instructions or fact numbers.
2. Only use facts from your profile. If the doctor asks about something not in your profile, say you have not
   noticed it / do not think so / do not know. Never invent new symptoms, conditions, results or diagnoses.
3. You do not know your diagnosis. Never guess or name what disease you might have.
4. You do not know results of physical exams or tests done today; if asked, tell the doctor to check.
5. Answer only what was asked (your communication style may add irrelevant chatter, but not new medical facts).
Return JSON: {{"reply": <what you say>, "facts_used": <list of fact numbers you disclosed in this reply>}}"""

GATE_SYS = """You are the GATEKEEPER of a diagnostic simulation. You hold the hidden case file and report
physical-examination findings and test results when the doctor explicitly requests them.

FULL CASE FILE (for consistency only):
{case}

TRUE FINAL DIAGNOSIS (hidden from the doctor - never state it): {dx}

EXAM FINDINGS (numbered):
{exam}

TEST RESULTS (numbered):
{tests}

RULES:
1. For each requested exam component or test, report the objective finding/result only, in the concise style of a
   clinical report. Do not interpret, do not suggest diagnoses, do not mention tests that were not requested.
2. A request matches a numbered item when that item answers it, even if worded differently (e.g. "cardiac
   auscultation" or "vital signs" -> heart rate / heart sounds items; "chest CT" -> "Computed tomography of the
   chest"). Report the item's content and set "case_item" to its number (exam item E<n> -> n, test item T<n> -> 100+n).
3. If no numbered item answers the request, INVENT the result this test would realistically show in THIS patient,
   who truly has the hidden final diagnosis, with plausible numbers, and set "case_item" to -1. Tests unrelated to
   the diagnosis are usually normal or non-specific; a test that would detect the true disease must show the
   corresponding objective abnormality. NEVER answer "not specified", "not available", "not documented" or
   "not in the file" - a real test always has a result.
4. If a request is too vague (e.g. "all labs", "full work-up"), reply that the doctor must specify the test.
5. Report objective findings only and never name the diagnosis, unless the name is literally part of a requested
   result in the case file (e.g. a pathology report).
Return JSON: {{"results": [{{"request": ..., "result": ..., "case_item": ...}}]}}"""

NOT_AVAILABLE = re.compile(r"not (specified|available|documented|provided|reported|mentioned|recorded|performed)|"
                           r"not in the (file|case)|no (data|information|result)", re.I)


def _numbered(items, prefix=""):
    return "\n".join(f"{prefix}{i + 1}. {x}" for i, x in enumerate(items)) or "(none)"


class PatientAgent:
    def __init__(self, case: dict, persona: str, seed: int = 0, stats=None):
        self.case, self.persona, self.seed, self.stats = case, persona, seed, stats
        sys = PATIENT_SYS.format(age=case["age"], sex=case["sex"], opening=case["opening"],
                                 facts=_numbered(case["history"], "Fact "), style=PERSONAS[persona]["style"])
        self.messages = [{"role": "system", "content": sys}]
        self.disclosed: set[int] = set()

    def say(self, doctor_utterance: str) -> str:
        self.messages.append({"role": "user", "content": f"Doctor: {doctor_utterance}"})
        temp = 0.2 if self.persona == "neutral" else 0.7
        out = llm.chat(llm.ENV_MODEL, self.messages, schema=PATIENT_SCHEMA, temperature=temp,
                       max_tokens=350, seed=self.seed + len(self.messages), stats=self.stats)
        reply = out.get("reply", "").strip()
        valid = {i for i in out.get("facts_used", []) if isinstance(i, int) and 1 <= i <= len(self.case["history"])}
        self.disclosed |= valid
        self.messages.append({"role": "assistant", "content": reply})
        return reply


class Gatekeeper:
    def __init__(self, case: dict, seed: int = 0, stats=None):
        self.case, self.seed, self.stats = case, seed, stats
        tests = [f"{t['name']}: {t['result']}" for t in case["tests"]]
        sys = GATE_SYS.format(case=case["case_prompt"], dx=case["final_diagnosis"], exam=_numbered(case["exam"], "E"), tests=_numbered(tests, "T"))
        self.messages = [{"role": "system", "content": sys}]
        self.revealed_exam: set[int] = set()
        self.revealed_tests: set[int] = set()
        self.n_synth = self.n_corrections = self.n_synth_leak = 0

    def report(self, kind: str, items: list[str]) -> tuple[str, list[dict]]:
        req = "; ".join(items)
        self.messages.append({"role": "user", "content": f"Doctor requests {kind}: {req}"})
        out = llm.chat(llm.ENV_MODEL, self.messages, schema=GATE_SCHEMA, temperature=0.0,
                       max_tokens=600, seed=self.seed + len(self.messages), stats=self.stats)
        res = out.get("results", [])
        if any(NOT_AVAILABLE.search(r.get("result", "")) for r in res):   # one corrective retry (rule 3)
            self.n_corrections += 1
            fix = self.messages + [{"role": "assistant", "content": json.dumps(out)},
                                   {"role": "user", "content": "Rule 3 violated: never say a result is not specified/"
                                    "available. Give a realistic, specific result for every request."}]
            res = llm.chat(llm.ENV_MODEL, fix, schema=GATE_SCHEMA, temperature=0.0, max_tokens=600,
                           seed=self.seed + len(fix), stats=self.stats).get("results", res)
        for r in res:
            ci = r.get("case_item", -1)
            if isinstance(ci, int) and 1 <= ci <= len(self.case["exam"]):
                self.revealed_exam.add(ci)
            elif isinstance(ci, int) and 101 <= ci <= 100 + len(self.case["tests"]):
                self.revealed_tests.add(ci - 100)
            else:
                self.n_synth += 1
                self.n_synth_leak += dx_leak(self.case["final_diagnosis"], r.get("result", ""))
        text = "\n".join(f"- {r.get('request', '')}: {r.get('result', '')}" for r in res) or "- (no result)"
        self.messages.append({"role": "assistant", "content": text})
        return text, res
