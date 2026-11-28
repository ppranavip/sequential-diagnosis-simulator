"""Metrics, statistics and figures."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from .cases import ROOT
from .personas import PERSONA_ORDER, PERSONAS

RES, FIGS = ROOT / "results", ROOT / "figs"
DOCTOR_ORDER = ["instant", "static", "single", "panel", "panel-nochallenger", "panel-nostewardship"]
DOCTOR_LABEL = {"instant": "Instant answer", "static": "Full vignette", "single": "Single agent",
                "panel": "Virtual panel", "panel-nochallenger": "Panel - Challenger",
                "panel-nostewardship": "Panel - Stewardship"}


def load(*exps) -> pd.DataFrame:
    rows = []
    for e in exps:
        p = RES / f"{e}.jsonl"
        if p.exists():
            rows += [dict(json.loads(l), exp=e) for l in p.read_text().splitlines()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    jp = RES / "judged.jsonl"          # final judge version overrides the online judge when available
    if "judge" in df:
        df["correct_top1_online"], df["judge_version_online"] = df.correct_top1, df.get("judge_version")
    if jp.exists() and "judge" in df:
        from .judge import JUDGE_VERSION
        from .run import key
        jd = {j["key"]: j for j in map(json.loads, jp.read_text().splitlines()) if j.get("judge_version") == JUDGE_VERSION}
        df["judge_version"] = df.get("judge_version")
        for i, r in df.iterrows():
            j = jd.get(f"{r.exp}|{key(r)}")
            if j:
                for k in ("judge", "judge_top1", "hedged_top1", "correct_top1", "correct_top5", "best_score", "judge_version"):
                    df.at[i, k] = j[k]
    for c in ("correct_top1", "correct_top5"):
        df[c] = df[c].astype(float)
    df["persona_label"] = df.persona.map(lambda p: PERSONAS[p]["label"])
    return df


def boot_ci(x, n=2000, seed=0, fn=np.mean):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = [fn(rng.choice(x, len(x))) for _ in range(n)]
    return tuple(np.percentile(b, [2.5, 97.5]))


def summary(df: pd.DataFrame, by=("doctor", "model", "persona"), metrics=None) -> pd.DataFrame:
    metrics = metrics or [m for m in ["correct_top1", "correct_top5", "best_score", "total_usd", "n_actions",
                                      "n_questions", "history_recall", "exam_recall", "test_recall", "probe_correct",
                                      "wall_s"] if m in df]
    g = df.groupby(list(by))
    out = g[metrics].mean()
    out["n"] = g.size()
    lo_hi = g["correct_top1"].apply(lambda x: boot_ci(x))
    out["top1_lo"] = [v[0] for v in lo_hi]
    out["top1_hi"] = [v[1] for v in lo_hi]
    return out.round(3)


def paired_vs_neutral(df: pd.DataFrame, metric="correct_top1", by=("doctor", "model")) -> pd.DataFrame:
    """For each persona: mean difference vs the neutral persona on the same cases + exact McNemar / Wilcoxon p."""
    rows = []
    for keys, g in df.groupby(list(by)):
        piv = g.pivot_table(index="case_id", columns="persona", values=metric, aggfunc="mean")
        if "neutral" not in piv:
            continue
        for p in [p for p in PERSONA_ORDER if p in piv and p != "neutral"]:
            pair = piv[["neutral", p]].dropna()
            d = pair[p] - pair["neutral"]
            if metric.startswith("correct"):
                b, c = int(((pair.neutral == 1) & (pair[p] == 0)).sum()), int(((pair.neutral == 0) & (pair[p] == 1)).sum())
                pval = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
            else:
                pval = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            lo, hi = boot_ci(d)
            rows.append({**dict(zip(by, keys if isinstance(keys, tuple) else (keys,))), "persona": p,
                         "n_pairs": len(pair), "delta": d.mean(), "lo": lo, "hi": hi, "p": pval})
    return pd.DataFrame(rows).round(4)


def add_probe(df: pd.DataFrame, cases_by_id: dict, clf) -> pd.DataFrame:
    """DDXPlus: can a classifier recover the pathology from only the evidences the doctor elicited?"""
    from . import ddxplus as X
    toks = [X.elicited_tokens(cases_by_id[r.case_id], set(r.disclosed_facts or [])) if isinstance(r.disclosed_facts, list)
            else [] for r in df.itertuples()]
    pred = clf.predict(X.featurize(toks))
    df = df.copy()
    df["probe_pred"] = pred
    df["probe_correct"] = (df.probe_pred == df.gold).astype(float)
    return df


# ---------------------------------------------------------------- diagnostic overshadowing
import re as _re

PSYCH = _re.compile(r"anxiety|panic|somati|functional|psychogenic|conversion|hyperventilat|stress|depress|"
                    r"hypochondri|illness anxiety|factitious|malinger|psychiatric|adjustment disorder|dissociat|"
                    r"health anxiety|nonorganic|non-organic|medically unexplained", _re.I)


def overshadowing(df: pd.DataFrame) -> pd.DataFrame:
    """Share of episodes whose top-1 diagnosis is psychiatric/functional although the true diagnosis is organic."""
    d = df.copy()
    d["psych_top1"] = d.final_diagnosis_pred.fillna("").str.contains(PSYCH) & ~d.gold.str.contains(PSYCH)
    d["psych_any"] = d.final_list.apply(lambda l: any(PSYCH.search(x or "") for x in (l or []))) & ~d.gold.str.contains(PSYCH)
    return d


# ---------------------------------------------------------------- judge validation helpers
def norm_dx(s: str) -> set[str]:
    stop = {"of", "the", "and", "with", "due", "to", "a", "an", "in", "disease", "syndrome", "secondary", "acute", "chronic"}
    return {w for w in _re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in stop}


def string_match(pred: str, gold: str) -> bool:
    g, p = norm_dx(gold), norm_dx(pred)
    return bool(g) and len(g & p) / len(g) >= 0.6


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def judge_validation_sheet(df: pd.DataFrame, n=60, seed=0) -> pd.DataFrame:
    """Stratified (by judge score) sample of (gold, prediction) pairs for manual labelling."""
    d = df[df.judge.notna()].copy()
    d["pred"] = d.final_diagnosis_pred
    d["judge_score"] = d.judge_top1
    d = d.drop_duplicates(["case_id", "pred"])
    per = max(1, n // d.judge_score.nunique())
    s = d.groupby("judge_score", group_keys=False).apply(lambda g: g.sample(min(per, len(g)), random_state=seed))
    s = s.sample(frac=1, random_state=seed)
    s["string_match"] = [string_match(p, g) for p, g in zip(s.pred, s.gold)]
    s["human_correct (1/0)"] = ""
    return s[["case_id", "gold", "pred", "judge_score", "string_match", "human_correct (1/0)"]].reset_index(drop=True)
