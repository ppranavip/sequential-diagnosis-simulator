"""Resumable experiment runner.

Every finished episode is appended as one JSON line to results/<exp>.jsonl; re-running skips finished keys,
so a run can be stopped (Ctrl-C) at any time and continued later without losing work.

Example:
  python -m src.run --exp main --doctors single panel --models qwen3.5-9b --personas all --n 40
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from . import cases as C
from . import ddxplus as X
from . import doctors as D
from . import judge as J
from . import llm
from .personas import PERSONA_ORDER

RES = C.ROOT / "results"


def pressure() -> int:
    """macOS memory pressure: 1 normal, 2 warn, 4 critical."""
    try:
        return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                                  capture_output=True, text=True).stdout.strip() or 1)
    except Exception:
        return 1


def swap_used_gb() -> float:
    try:
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        return float(out.split("used =")[1].split("M")[0]) / 1024
    except Exception:
        return 0.0


SWAP0 = None


def memory_critical() -> bool:
    """Pause only when the Mac is really struggling: pressure CRITICAL, or WARN while swap has grown > 3 GB since
    the runner started (macOS keeps old swap allocated long after memory is freed, so absolute swap is misleading)."""
    global SWAP0
    swap = swap_used_gb()
    SWAP0 = swap if SWAP0 is None else min(SWAP0, swap)
    lvl = pressure()
    return lvl >= 4 or (lvl >= 2 and swap - SWAP0 > 3)


def wait_for_memory():
    waited = 0
    while memory_critical():
        if waited == 0:
            print(f"  .. memory critical ({time.strftime('%H:%M')}, pressure {pressure()}, swap {swap_used_gb():.1f} GB, "
                  f"baseline {SWAP0:.1f} GB), pausing", flush=True)
        time.sleep(30)
        waited += 30
    if waited:
        print(f"  .. resumed after {waited}s", flush=True)


def ollama_up() -> bool:
    try:
        llm._client.list()
        return True
    except Exception:
        return False


def wait_for_ollama(max_min=60):
    """If the server is down, wait for it (e.g. after a restart) instead of burning through jobs as failures."""
    for i in range(max_min * 2):
        if ollama_up():
            if i:
                print(f"  .. ollama back after {i * 30}s", flush=True)
            return
        if i == 0:
            print(f"  .. ollama unreachable ({time.strftime('%H:%M')}), waiting", flush=True)
        time.sleep(30)
    raise SystemExit("ollama unreachable for too long - stopping (rerun ./resume.sh)")


def key(r):
    return f"{r['case_id']}|{r['doctor']}|{r['model']}|{r['persona']}|{r.get('think', False)}|{r['seed']}"


def load(exp) -> list[dict]:
    p = RES / f"{exp}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def load_ddx_cases(per_condition=1) -> list[dict]:
    p = C.PROC / f"ddx_cases_{per_condition}.jsonl"
    if not p.exists():
        p.write_text("".join(json.dumps(c) + "\n" for c in X.select_patients(per_condition)))
    return [json.loads(l) for l in p.read_text().splitlines()]


def run_one(case, doctor, model_key, persona, seed=0, think=False, bed="mcr") -> dict:
    model = llm.DOCTOR_MODELS[model_key]
    options = X.conditions() if bed == "ddx" else None
    if doctor in ("static", "instant"):
        out = D.run_oneshot(case, doctor, model, persona, seed, options=options)
    else:
        out = D.run_sequential(case, doctor, model, persona, seed, think=think, options=options)
    base = {"case_id": case["case_id"], "doctor": doctor, "model": model_key, "persona": persona, "seed": seed,
            "think": think, "gold": case["final_diagnosis"], **out}
    if bed == "ddx":   # closed label set -> exact match, no LLM judge
        fl = [x.lower() for x in out["final_list"]]
        g = case["final_diagnosis"].lower()
        return {**base, "correct_top1": bool(fl) and fl[0] == g, "correct_top5": g in fl,
                "rank": fl.index(g) + 1 if g in fl else None}
    scored = J.judge(case, out["final_list"], seed=seed)
    return {**base, "judge": scored, "judge_version": J.JUDGE_VERSION, **J.summarize(scored)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="main")
    ap.add_argument("--bed", default="mcr", choices=["mcr", "ddx"])
    ap.add_argument("--per-condition", type=int, default=1, help="DDXPlus patients per pathology")
    ap.add_argument("--doctors", nargs="+", default=["single"])
    ap.add_argument("--models", nargs="+", default=["qwen3.5-9b"])
    ap.add_argument("--personas", nargs="+", default=["neutral"])
    ap.add_argument("--n", type=int, default=40, help="number of cases (first n of the structured set)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--order", default="case", choices=["case", "condition"])
    a = ap.parse_args()

    personas = PERSONA_ORDER if a.personas == ["all"] else a.personas
    pool = C.load_cases() if a.bed == "mcr" else load_ddx_cases(a.per_condition)
    cases = pool[a.offset:a.offset + a.n]
    RES.mkdir(exist_ok=True)
    out_path = RES / f"{a.exp}.jsonl"
    done = {key(r) for r in load(a.exp)}

    jobs = []
    for case in cases:
        for doctor in a.doctors:
            for m in a.models:
                for p in (["neutral"] if doctor == "static" else personas):
                    if doctor == "static" and a.bed == "ddx":
                        continue
                    for s in a.seeds:
                        jobs.append((case, doctor, m, p, s))
    if a.order == "condition":   # finish one condition across all cases before the next
        jobs.sort(key=lambda j: (a.doctors.index(j[1]), a.models.index(j[2]), personas.index(j[3])))
    todo = [j for j in jobs if key({"case_id": j[0]["case_id"], "doctor": j[1], "model": j[2], "persona": j[3],
                                    "think": a.think, "seed": j[4]}) not in done]
    print(f"[{a.exp}] {len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    t_start = time.time()
    with out_path.open("a") as f:
        for i, (case, doctor, m, p, s) in enumerate(todo):
            wait_for_memory()
            wait_for_ollama()
            t0 = time.time()
            try:
                r = run_one(case, doctor, m, p, s, think=a.think, bed=a.bed)
            except Exception as e:  # keep going; failures are logged and retried on the next invocation
                print(f"  !! {case['case_id']} {doctor} {m} {p}: {e}", flush=True)
                if not ollama_up():
                    wait_for_ollama()
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t_start
            eta = el / (i + 1) * (len(todo) - i - 1) / 3600
            print(f"  [{i + 1}/{len(todo)}] {case['case_id']} {doctor:<18} {m:<11} {p:<16} "
                  f"top1={int(r['correct_top1'])} top5={int(r['correct_top5'])} acts={r['n_actions']:>2} "
                  f"${r['total_usd']:>5} {time.time() - t0:5.0f}s  eta {eta:.1f}h  | pred: {r['final_diagnosis_pred'][:40]} "
                  f"| gold: {r['gold'][:40]}", flush=True)


if __name__ == "__main__":
    main()
