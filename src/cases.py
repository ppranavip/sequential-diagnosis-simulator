"""Turn MedCaseReasoning case reports (CC-BY 4.0, PMC Open Access) into sequential-diagnosis cases.

Each static `case_prompt` is split by the environment LLM into:
  opening  - what a patient would say when walking in (age, sex, chief complaint, duration)
  history  - atomic facts the *patient* knows (HPI details, PMH, meds, social/family hx, prior treatments)
  exam     - physical-examination findings (revealed by the gatekeeper on request)
  tests    - investigations with results (revealed by the gatekeeper on request)
Quality checks: content-word coverage of the original text and diagnosis leakage into the opening.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import llm

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"

STOP = set("""a an the and or of in on at to for with without from by as is was were be been has had have
this that these those it its his her he she they them their patient patients year years old man woman male female
presented presenting history showed revealed noted after before during over which who whom also no not
than into within there due per left right both one two three four five six seven eight nine ten day days week
weeks month months hour hours mg ml""".split())

STRUCT_SCHEMA = {
    "type": "object",
    "properties": {
        "age": {"type": "string"},
        "sex": {"type": "string"},
        "opening": {"type": "string"},
        "history": {"type": "array", "items": {"type": "string"}},
        "exam": {"type": "array", "items": {"type": "string"}},
        "tests": {"type": "array", "items": {"type": "object",
                  "properties": {"name": {"type": "string"}, "result": {"type": "string"}},
                  "required": ["name", "result"]}},
    },
    "required": ["age", "sex", "opening", "history", "exam", "tests"],
}

STRUCT_PROMPT = """You convert a published clinical case presentation into a simulated patient encounter.
Split ALL information in the case into four parts. Do not add, infer or interpret anything; copy facts faithfully
(you may lightly rephrase). Every fact in the case must appear in exactly one part.

- "opening": ONE or TWO sentences a patient would say when first meeting the doctor: age, sex and the main
  complaint with its duration, written in third person (e.g. "A 52-year-old man with 7 days of painful redness
  around the right elbow."). Do NOT include past history, exam findings, test results or any diagnosis.
- "history": list of short atomic facts the PATIENT knows: symptom details/timeline, past medical history,
  known prior diagnoses, medications, allergies, social/family history, exposures, prior treatments and how
  they responded.
- "exam": list of physical-examination findings and vital signs.
- "tests": list of investigations ordered with their results (labs, imaging, ECG, pathology, scopes, etc.).
  Use a short standard test name (e.g. "Complete blood count", "CT abdomen") and copy the result.

CASE:
{case}"""


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", s.lower()) if w not in STOP}


def coverage(case_text: str, struct: dict) -> float:
    src = _words(case_text)
    out = _words(" ".join([struct["opening"], *struct["history"], *struct["exam"],
                           *[f"{t['name']} {t['result']}" for t in struct["tests"]]]))
    return len(src & out) / max(1, len(src))


def dx_leak(dx: str, text: str) -> bool:
    """True if every content word of the diagnosis appears in the text (strict lexical leak)."""
    dw = _words(dx)
    return bool(dw) and dw <= _words(text)


def load_mcr(split="test") -> pd.DataFrame:
    df = pd.read_parquet(RAW / f"mcr_{split}.parquet")
    df = df.rename(columns={"Unnamed: 0": "row"})
    return df


def select_cases(n: int, seed: int = 7) -> pd.DataFrame:
    """Random sample of test cases with enough content to make an interactive encounter."""
    df = load_mcr("test")
    df = df[(df.case_prompt.str.len().between(900, 2600)) & (df.final_diagnosis.str.len() <= 70)]
    df = df[~df.apply(lambda r: dx_leak(r.final_diagnosis, r.case_prompt), axis=1)]  # dx already in vignette
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def structure_case(row, seed: int = 0) -> dict:
    s = llm.chat(llm.ENV_MODEL, [{"role": "user", "content": STRUCT_PROMPT.format(case=row.case_prompt)}],
                 schema=STRUCT_SCHEMA, max_tokens=1800, seed=seed)
    s["history"] = [h for h in s["history"] if h.strip()]
    s["exam"] = [e for e in s["exam"] if e.strip()]
    s["tests"] = [t for t in s["tests"] if t["name"].strip()]
    return {
        "case_id": row.pmcid, "title": row.title, "journal": row.journal,
        "final_diagnosis": row.final_diagnosis, "case_prompt": row.case_prompt,
        "diagnostic_reasoning": row.diagnostic_reasoning, **s,
        "qc_coverage": round(coverage(row.case_prompt, s), 3),
        "qc_opening_leak": dx_leak(row.final_diagnosis, s["opening"]),
        "qc_history_leak": dx_leak(row.final_diagnosis, " ".join(s["history"])),
    }


def build_cases(n: int, out: Path | None = None, seed: int = 7) -> list[dict]:
    out = out or PROC / "mcr_cases.jsonl"
    done = {}
    if out.exists():
        done = {c["case_id"]: c for c in map(json.loads, out.read_text().splitlines())}
    sel = select_cases(n, seed)
    with out.open("a") as f:
        for _, row in sel.iterrows():
            if row.pmcid in done:
                continue
            c = structure_case(row)
            done[c["case_id"]] = c
            f.write(json.dumps(c) + "\n")
            f.flush()
            print(f"{c['case_id']}: cov={c['qc_coverage']} hist={len(c['history'])} exam={len(c['exam'])} "
                  f"tests={len(c['tests'])} leak={c['qc_opening_leak']}", flush=True)
    return [done[i] for i in sel.pmcid if i in done]


def load_cases(path: Path | None = None) -> list[dict]:
    path = path or PROC / "mcr_cases.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()]
