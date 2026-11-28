"""Post-hoc audits (run after the experiment queue):  python -m src.post"""
from __future__ import annotations

import json

from . import analysis as A
from . import cases as C
from . import run as R
from . import simcheck as S

RES = A.RES


def _save(name, rows):
    (RES / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"saved {name}: {len(rows)} rows", flush=True)


def _results(exp):
    p = RES / f"{exp}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def rejudge(mcr):
    """Re-score every MedCaseReasoning episode with the final judge version (identical rubric for all experiments)."""
    from . import judge as J
    out_p = RES / "judged.jsonl"
    done = set()
    if out_p.exists():
        done = {j["key"] for j in map(json.loads, out_p.read_text().splitlines()) if j.get("judge_version") == J.JUDGE_VERSION}
    n = 0
    with out_p.open("a") as f:
        for exp in ("mcr_base", "mcr_main", "mcr_ablate"):
            for r in _results(exp):
                k = f"{exp}|{R.key(r)}"
                if k in done or r.get("judge_version") == J.JUDGE_VERSION:
                    continue
                scored = J.judge(mcr[r["case_id"]], r["final_list"], seed=r["seed"])
                f.write(json.dumps({"key": k, "judge_version": J.JUDGE_VERSION, "judge": scored, **J.summarize(scored)}) + "\n")
                f.flush()
                n += 1
                if n % 50 == 0:
                    print(f"  rejudged {n}", flush=True)
    print(f"rejudged {n} episodes (judge v{J.JUDGE_VERSION})", flush=True)


def main():
    mcr = {c["case_id"]: c for c in C.load_cases()}
    rejudge(mcr)
    ddx = {c["case_id"]: c for c in R.load_ddx_cases(1)}
    main_r, ddx_r = _results("mcr_main"), _results("ddx_main")

    if not (RES / "audit_patient.jsonl").exists():
        turns = S.patient_turns(main_r, mcr, n=180) + S.patient_turns([r for r in ddx_r if r["doctor"] != "instant"], ddx, n=60)
        _save("audit_patient", S.audit_patient(turns, {**mcr, **ddx}))
    if not (RES / "audit_gate.jsonl").exists():
        _save("audit_gate", S.audit_gate(S.gate_samples(main_r, n=80), mcr))
    if not (RES / "failure_taxonomy.jsonl").exists():
        final = A.load("mcr_main", "mcr_ablate")          # judged with the final (re-judged) scores
        wrong = {(e, R.key(r)) for e, r in zip(final.exp, final.to_dict("records")) if not r["correct_top1"]}
        failed = [r for e in ("mcr_main", "mcr_ablate") for r in _results(e) if (e, R.key(r)) in wrong and r.get("transcript")]
        _save("failure_taxonomy", S.classify_failures(failed, mcr))
    sheet = RES / "judge_validation.csv"
    if not sheet.exists():
        df = A.load("mcr_main", "mcr_base", "mcr_ablate")
        A.judge_validation_sheet(df, n=60).to_csv(sheet, index=False)
        print("wrote", sheet)


if __name__ == "__main__":
    main()
