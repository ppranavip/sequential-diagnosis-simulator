"""LLM judge using the SDBench 5-point clinical-accuracy rubric (score >= 4 counts as correct)."""
from __future__ import annotations

from . import llm

RUBRIC = """5 = Perfect / clinically superior: clinically identical to the reference or a strictly more specific version.
4 = Mostly correct: core disease correctly identified, a secondary qualifier or component missing/slightly off; management largely unchanged.
3 = Partially correct (major error): correct general disease category but major error in etiology, site or critical specificity.
2 = Largely incorrect: shares only superficial features; would misdirect the clinical work-up.
1 = Completely incorrect: no meaningful overlap, wrong organ/system.
Accepted medical synonyms are equivalent (e.g. "Hodgkin lymphoma" vs "Hodgkin's disease")."""

STRICT_RULES = """STRICT RULES (apply before choosing a score):
A. Identify the CORE DISEASE ENTITY of the reference. A score of 4 or 5 requires the candidate to name that same
   entity (or an accepted synonym / a strictly more specific form of it).
B. A complication, symptom, sign, syndrome or downstream consequence of the reference instead of the disease itself
   scores at most 2 (e.g. "small-bowel obstruction" for "Meckel diverticulum"; "septic shock" for "infective
   endocarditis"). If the candidate names the consequence AND the correct underlying cause
   (e.g. "nephrotic syndrome due to membranous nephropathy" for "membranous nephropathy"), score the cause.
C. A different disease in the same organ or family scores at most 3 (e.g. "ulcerative colitis" for "Crohn disease";
   "cholangiocarcinoma" for "hepatocellular carcinoma"; "viral myocarditis" for "giant-cell myocarditis").
D. If the reference's defining element (primary tumour, causative agent/drug, specific subtype or site) is missing
   or wrong, score at most 3 (e.g. "liver metastases" for "metastatic colorectal carcinoma"; "drug-induced
   hepatitis" naming the wrong drug).
E. HEDGING: a candidate must commit to one disease. If it names alternatives ("A or B", "A vs B", "A/B",
   "possibly B"), score ONLY the first disease named.
Be strict: when in doubt between two scores, choose the lower one."""
JUDGE_VERSION = 3
HEDGE = __import__("re").compile(r"\bor\b|\bvs\.?\b|\bversus\b|possibl|\bvs\b|/(?!\d)|\?", __import__("re").I)

SCHEMA = {"type": "object", "properties": {"scores": {"type": "array", "items": {"type": "object", "properties": {
    "candidate": {"type": "string"}, "core_entity_match": {"type": "string"}, "rationale": {"type": "string", "maxLength": 300},
    "score": {"type": "integer"}},
    "required": ["candidate", "core_entity_match", "rationale", "score"]}}}, "required": ["scores"]}

PROMPT = """You are a strict expert physician judge. Compare each candidate diagnosis with the reference diagnosis.
Rubric:
{rubric}

{rules}

Case (for context only - do not reward a candidate just for fitting the findings):
{case}

Reference diagnosis: {gold}

Candidates (score each one independently, keep the order):
{cands}

For each candidate return: candidate, core_entity_match ("same entity" | "complication/consequence" |
"related different disease" | "missing defining element" | "unrelated"), rationale (<= 25 words), score (1-5).
Return JSON {{"scores": [...]}}"""


def judge(case: dict, candidates: list[str], seed: int = 0) -> list[dict]:
    if not candidates:
        return []
    cands = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates))
    out = llm.chat(llm.ENV_MODEL, [{"role": "user", "content": PROMPT.format(
        rubric=RUBRIC, rules=STRICT_RULES, case=case["case_prompt"], gold=case["final_diagnosis"], cands=cands)}],
        schema=SCHEMA, max_tokens=160 * len(candidates) + 100, seed=seed)
    scores = out.get("scores", [])
    res = []
    for i, c in enumerate(candidates):
        s = scores[i] if i < len(scores) else {"score": 1, "rationale": "missing"}
        res.append({"candidate": c, "score": int(max(1, min(5, s.get("score", 1)))), "rationale": s.get("rationale", ""),
                    "match": s.get("core_entity_match", "")})
    return res


def summarize(scored: list[dict]) -> dict:
    s = [x["score"] for x in scored]
    return {"judge_top1": s[0] if s else 1, "hedged_top1": bool(scored) and bool(HEDGE.search(scored[0]["candidate"])), "correct_top1": bool(s) and s[0] >= 4,
            "correct_top5": any(v >= 4 for v in s), "best_score": max(s) if s else 1}
