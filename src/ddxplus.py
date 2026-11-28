"""DDXPlus (Fansi Tchango et al., NeurIPS 2022 D&B; CC-BY) as a controlled, judge-free testbed.

Each synthetic patient = age, sex, pathology (1 of 49) and a set of evidences (symptoms/antecedents) answered
by the patient. We render every evidence *question* the patient answers positively as one numbered fact for the
PatientAgent; anything else is a 'no'. Because each fact maps to known evidence codes we can measure exactly
which evidences a doctor agent elicited, and feed them to a classical classifier trained on DDXPlus
(information-acquisition quality, independent of the LLM's reasoning).
"""
from __future__ import annotations

import ast
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .cases import RAW

FIX_EN = {"heartbreaking": "tearing", "haunting": "shooting", "tedious": "nagging", "sensitive": "tender",
          "a knife stroke": "stabbing"}


@lru_cache
def meta():
    ev = json.load(open(RAW / "release_evidences.json"))
    co = json.load(open(RAW / "release_conditions.json"))
    return ev, co


def conditions() -> list[str]:
    return sorted(meta()[1])


def _value_text(e, v):
    if e["value_meaning"] and v in e["value_meaning"]:
        t = e["value_meaning"][v]["en"]
        return FIX_EN.get(t, t)
    return str(v)


def patient_facts(evidences: list[str]) -> tuple[list[str], list[list[str]]]:
    """Group raw evidence tokens (E_x or E_x_@_V) by evidence -> one fact each. Returns facts and their codes."""
    ev, _ = meta()
    groups: dict[str, list[str]] = {}
    for tok in evidences:
        code, _, val = tok.partition("_@_")
        groups.setdefault(code, [])
        if val:
            groups[code].append(val)
    facts, codes = [], []
    for code, vals in groups.items():
        e = ev[code]
        q = e["question_en"].strip()
        if e["data_type"] == "B":
            ans = "yes"
        elif e["data_type"] == "C" and e["possible-values"] and isinstance(e["possible-values"][0], int):
            ans = f"{vals[0]} on a scale of 0 to 10" if vals else "yes"
        else:
            vals_t = [_value_text(e, v) for v in vals if _value_text(e, v) not in ("NA", "N", "nowhere")]
            if not vals_t:
                continue
            ans = ", ".join(vals_t)
        facts.append(f'"{q}" -> {ans}')
        codes.append([code] + [f"{code}_@_{v}" for v in vals])
    return facts, codes


def load_split(split="test") -> pd.DataFrame:
    return pd.read_csv(RAW / f"release_{split}_patients")


def select_patients(per_condition=1, seed=11) -> list[dict]:
    df = load_split("test")
    df = df.groupby("PATHOLOGY").sample(n=per_condition, random_state=seed)
    out = []
    for i, r in df.reset_index().iterrows():
        evs = ast.literal_eval(r.EVIDENCES)
        facts, codes = patient_facts(evs)
        init_code = r.INITIAL_EVIDENCE
        init_idx = next((i for i, c in enumerate(codes) if c[0] == init_code), 0)
        sex = "female" if r.SEX == "F" else "male"
        opening = f"{r.AGE}-year-old {sex} patient whose main reason for consulting is: {facts[init_idx]}"
        out.append({"case_id": f"ddx{r['index']}", "age": f"{r.AGE}-year-old", "sex": sex, "opening": opening,
                    "history": facts, "fact_codes": codes, "initial_fact": init_idx + 1,
                    "final_diagnosis": r.PATHOLOGY, "evidences": evs,
                    "ddx_ref": ast.literal_eval(r.DIFFERENTIAL_DIAGNOSIS)})
    return out


# ---------------------------------------------------------------- classical "information" probe
def _vocab():
    ev, _ = meta()
    toks = []
    for code, e in ev.items():
        toks.append(code)
        for v in (e["value_meaning"] or {}):
            toks.append(f"{code}_@_{v}")
        if e["data_type"] == "C" and e["possible-values"] and isinstance(e["possible-values"][0], int):
            toks += [f"{code}_@_{v}" for v in e["possible-values"]]
    return {t: i for i, t in enumerate(dict.fromkeys(toks))}


@lru_cache
def vocab():
    return _vocab()


def featurize(token_lists) -> np.ndarray:
    V = vocab()
    X = np.zeros((len(token_lists), len(V)), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        for t in toks:
            code = t.partition("_@_")[0]
            for k in (t, code):
                if k in V:
                    X[i, V[k]] = 1
    return X


def train_probe(n=60000, seed=0):
    """Multinomial logistic regression on the DDXPlus *validation* split (disjoint from our test patients)."""
    df = load_split("validate").sample(n, random_state=seed)
    X = featurize([ast.literal_eval(s) for s in df.EVIDENCES])
    clf = LogisticRegression(max_iter=300, C=1.0)
    clf.fit(X, df.PATHOLOGY.values)
    return clf


def elicited_tokens(case: dict, disclosed: set[int]) -> list[str]:
    toks = []
    for i in sorted(disclosed | {case["initial_fact"]}):
        toks += case["fact_codes"][i - 1]
    return toks
