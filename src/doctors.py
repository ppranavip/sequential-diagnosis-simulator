"""Diagnostic agents.

instant  - diagnoses from the triage line + patient's opening words only (lower bound; MAI-DxO 'Instant Answer')
static   - diagnoses from the full static vignette (the usual MedCaseReasoning setting; information upper bound)
single   - one LLM acting sequentially: ask / exam / test / diagnose
panel    - MAI-DxO-style virtual panel ("chain of debate") in one structured call per round:
           Dr Hypothesis, Dr Challenger, Dr Test-Chooser, Dr Stewardship, Dr Checklist -> consensus action.
           Roles can be ablated (e.g. panel-nochallenger, panel-nostewardship).
"""
from __future__ import annotations

import json
import time

from . import costs, llm
from .env import Gatekeeper, PatientAgent

MAX_ACTIONS = 8
OPENING_QUESTION = "Hello, I'm the doctor seeing you today. What brings you in?"
DEFAULT_ITEMS = {"ask": ["Can you tell me more about your symptoms?"],
                 "exam": ["General physical examination and vital signs"], "test": ["Complete blood count"]}

def dx_item(options=None):
    d = {"type": "string", "enum": options} if options else {"type": "string", "maxLength": 150}
    return {"type": "object", "properties": {"diagnosis": d, "probability": {"type": "number"}},
            "required": ["diagnosis", "probability"]}


def schema_props(actions, options=None):
    return {"differential": {"type": "array", "items": dx_item(options), "maxItems": 5},
            "action": {"type": "string", "enum": [*actions, "diagnose"]},
            "items": {"type": "array", "items": {"type": "string", "maxLength": 200}, "maxItems": 3},
            "diagnosis": {"type": "string", "enum": ["", *options]} if options else {"type": "string", "maxLength": 150}}


def final_schema(options=None):
    p = schema_props([], options)
    p = {"reasoning": {"type": "string", "maxLength": 600}, "differential": p["differential"], "diagnosis": p["diagnosis"]}
    return {"type": "object", "properties": p, "required": list(p)}


ACTION_TXT = {
    "ask": '- "ask": ask the patient up to 3 history questions (put each question in "items"). The patient is a layperson.',
    "exam": '- "exam": request specific physical-examination components (in "items").',
    "test": '- "test": order up to 3 specific diagnostic tests by name (in "items"), e.g. "CT abdomen with contrast".',
}


def rules(actions, options=None):
    acts = "\n".join(ACTION_TXT[a] for a in actions)
    cost = ("Each physician visit costs $300 and every test has a real-world cost, so be efficient, but accuracy "
            "matters most." if "test" in actions else "Be efficient, but accuracy matters most.")
    opts = (f"\nThe final diagnosis and every differential entry MUST be one of these conditions: {'; '.join(options)}."
            if options else "")
    return f"""Each turn you choose exactly ONE action:
{acts}
- "diagnose": commit to ONE final, specific diagnosis (in "diagnosis"). This ends the encounter.
Information is revealed only when you ask for it. {cost} You may take at most {MAX_ACTIONS} actions before you must
diagnose. Always keep a ranked differential of up to 5 specific diagnoses with probabilities summing to <= 1.{opts}"""


def single_agent(actions, options=None):
    sys = f"""You are an experienced physician performing a sequential diagnostic encounter.
{rules(actions, options)}
Return JSON with keys: reasoning (<= 60 words), differential, action, items, diagnosis (empty unless diagnosing)."""
    props = {"reasoning": {"type": "string", "maxLength": 600}, **schema_props(actions, options)}
    return sys, {"type": "object", "properties": props, "required": list(props)}


PANEL_ROLES = {
    "hypothesis": "Dr. Hypothesis - maintains a probability-ranked differential of the 3 most likely conditions and "
                  "updates the probabilities in a Bayesian manner after each new finding.",
    "challenger": "Dr. Challenger - devil's advocate: identifies anchoring bias, highlights contradictory evidence and "
                  "proposes a question or test that could falsify the current leading diagnosis.",
    "test_chooser": "Dr. Test-Chooser - proposes up to 3 questions/exams/tests that maximally discriminate between the "
                    "leading hypotheses.",
    "stewardship": "Dr. Stewardship - enforces cost-conscious care: prefers asking the patient or cheaper tests when "
                   "diagnostically equivalent and vetoes low-yield expensive tests.",
    "checklist": "Dr. Checklist - silent quality control: test names are specific and valid, no repeats of earlier "
                 "requests, reasoning is internally consistent.",
}


def panel_agent(roles, actions, options=None):
    role_txt = "\n".join(f"- {PANEL_ROLES[r]}" for r in roles)
    keys = ", ".join([*roles, "differential", "action", "items", "diagnosis"])
    sys = f"""You simulate a virtual panel of physicians who jointly perform a sequential diagnostic encounter.
Panel members:
{role_txt}
Each round, every panel member speaks briefly (<= 25 words each), in the order above ("chain of debate"), then the
panel reaches consensus on one action. Commit to "diagnose" only when the leading diagnosis has probability >= 0.7
or no informative action remains.
{rules(actions, options)}
Return JSON with keys: {keys}."""
    props = {r: {"type": "string", "maxLength": 400} for r in roles}
    props.update(schema_props(actions, options))
    return sys, {"type": "object", "properties": props, "required": list(props)}


def _compact(out: dict) -> str:
    """What we keep of the doctor's own turn in its context (keeps prompts short, prefix-cache friendly)."""
    keep = {k: out.get(k) for k in ("differential", "action", "items", "diagnosis") if out.get(k)}
    return json.dumps(keep, ensure_ascii=False)


def _clean_ddx(ddx):
    out = []
    for d in ddx or []:
        name = str(d.get("diagnosis", "")).strip()
        if name and name.lower() not in {x["diagnosis"].lower() for x in out}:
            out.append({"diagnosis": name, "probability": float(d.get("probability", 0) or 0)})
    return out[:5]


def _final_list(diagnosis: str, ddx: list[dict]) -> list[str]:
    names = [diagnosis.strip()] if diagnosis and diagnosis.strip() else []
    for d in ddx:
        if d["diagnosis"].lower() not in {n.lower() for n in names}:
            names.append(d["diagnosis"])
    return names[:5]


def triage_line(case):
    return f"Triage note: {case['age']} {case['sex']}."


# ----------------------------------------------------------------------------- one-shot agents
def run_oneshot(case, kind: str, model: str, persona: str = "neutral", seed: int = 0, options=None) -> dict:
    stats = llm.CallStats()
    t0 = time.time()
    opening = None
    if kind == "static":
        ctx = f"Case presentation:\n{case['case_prompt']}"
    else:  # instant: triage + patient's own opening words (persona-dependent)
        patient = PatientAgent(case, persona, seed=seed, stats=stats)
        opening = patient.say(OPENING_QUESTION)
        ctx = f"{triage_line(case)}\nPatient: \"{opening}\""
    opts = f" The diagnosis MUST be one of: {'; '.join(options)}." if options else ""
    msgs = [{"role": "system", "content": "You are an experienced physician. Give the single most likely specific "
                                          "final diagnosis and a ranked differential of up to 5 diagnoses with "
                                          f"probabilities.{opts} Return JSON: reasoning (<= 60 words), differential, diagnosis."},
            {"role": "user", "content": ctx}]
    out = llm.chat(model, msgs, schema=final_schema(options), max_tokens=500, seed=seed, stats=stats)
    ddx = _clean_ddx(out.get("differential"))
    cost = costs.episode_cost([]) if kind == "instant" else {"visits": 0, "visit_usd": 0, "tests_usd": 0,
                                                             "total_usd": 0, "n_tests": 0, "unmatched_tests": 0}
    return {"final_diagnosis_pred": out.get("diagnosis", ""), "final_list": _final_list(out.get("diagnosis", ""), ddx),
            "reasoning": out.get("reasoning", ""), "opening_utterance": opening, "n_actions": 0, **cost,
            "transcript": [], "llm": stats.as_dict(), "wall_s": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- sequential agents
def run_sequential(case, kind: str, model: str, persona: str, seed: int = 0, think: bool = False,
                   options=None) -> dict:
    """options=None -> open-ended MedCaseReasoning (ask/exam/test); options=[...] -> DDXPlus (ask only, closed set)."""
    stats = llm.CallStats()
    t0 = time.time()
    patient = PatientAgent(case, persona, seed=seed, stats=stats)
    gate = Gatekeeper(case, seed=seed, stats=stats) if options is None else None
    allowed = ["ask", "exam", "test"] if options is None else ["ask"]

    if kind == "single":
        (sys, schema), max_tok = single_agent(allowed, options), 450
    else:
        roles = list(PANEL_ROLES)
        for r in kind.split("-")[1:]:          # e.g. panel-nochallenger
            roles.remove(r.removeprefix("no"))
        (sys, schema), max_tok = panel_agent(roles, allowed, options), 900

    opening = patient.say(OPENING_QUESTION)
    msgs = [{"role": "system", "content": sys},
            {"role": "user", "content": f"{triage_line(case)}\nPatient: \"{opening}\"\nActions left: {MAX_ACTIONS}. Choose your next action."}]
    transcript = [{"role": "patient", "text": opening}]
    actions, traj, out = [], [], {}
    seen_requests, n_empty = set(), 0
    for step in range(MAX_ACTIONS + 1):
        forced = step == MAX_ACTIONS
        if forced:
            msgs[-1]["content"] += "\nNo actions left: you MUST choose \"diagnose\" now."
        out = llm.chat(model, msgs, schema=schema, max_tokens=max_tok, seed=seed + step, think=think, stats=stats)
        act = out.get("action", "diagnose")
        items = [str(i).strip() for i in out.get("items", []) if str(i).strip()][:3]
        if forced or act not in allowed:
            act = "diagnose"
        if act != "diagnose" and not items:
            items, n_empty = DEFAULT_ITEMS[act], n_empty + 1
        ddx = _clean_ddx(out.get("differential"))
        traj.append({"step": step, "action": act, "items": items, "differential": ddx,
                     **({k: out[k] for k in PANEL_ROLES if k in out}), "reasoning": out.get("reasoning")})
        msgs.append({"role": "assistant", "content": _compact(out)})
        if act == "diagnose":
            break
        actions.append({"action": act, "items": items})
        transcript.append({"role": "doctor", "action": act, "items": items})
        repeat = [i for i in items if i.lower() in seen_requests]
        seen_requests |= {i.lower() for i in items}
        if act == "ask":
            reply = patient.say(" ".join(items))
            env_text = f"Patient: \"{reply}\""
            transcript.append({"role": "patient", "text": reply})
        else:
            env_text, res = gate.report("physical examination" if act == "exam" else "tests", items)
            env_text = ("Examination findings:\n" if act == "exam" else "Test results:\n") + env_text
            transcript.append({"role": "gatekeeper", "text": env_text, "results": res})
        left = MAX_ACTIONS - step - 1
        note = f"\n(Note: you already requested {repeat}.)" if repeat else ""
        msgs.append({"role": "user", "content": f"{env_text}{note}\nActions left: {left}. Choose your next action."})

    ddx = _clean_ddx(out.get("differential"))
    dx = out.get("diagnosis") or (ddx[0]["diagnosis"] if ddx else "")
    res = {"final_diagnosis_pred": dx, "final_list": _final_list(dx, ddx), "opening_utterance": opening,
           "n_actions": len(actions), "n_ask": sum(a["action"] == "ask" for a in actions),
           "n_exam": sum(a["action"] == "exam" for a in actions),
           "n_test_actions": sum(a["action"] == "test" for a in actions),
           "n_questions": sum(len(a["items"]) for a in actions if a["action"] == "ask"),
           "forced_diagnosis": len(actions) >= MAX_ACTIONS, "disclosed_facts": sorted(patient.disclosed),
           "history_recall": len(patient.disclosed) / max(1, len(case["history"])),
           "n_empty_actions": n_empty, **costs.episode_cost(actions), "actions": actions, "trajectory": traj,
           "transcript": transcript, "llm": stats.as_dict(), "wall_s": round(time.time() - t0, 1)}
    if gate is not None:
        res.update({"exam_recall": len(gate.revealed_exam) / max(1, len(case["exam"])),
                    "test_recall": len(gate.revealed_tests) / max(1, len(case["tests"])),
                    "n_synthesized": gate.n_synth, "n_synth_leak": gate.n_synth_leak,
                    "n_gate_corrections": gate.n_corrections})
    return res
