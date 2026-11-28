#!/bin/bash
# Full experiment queue (resumable: re-running skips finished episodes).
# Runs under `caffeinate -i` so the Mac does not idle-sleep; keep it plugged in with the lid open.
# Stop any time with:  pkill -f run_all.sh; pkill -f src.run
cd "$(dirname "$0")"
PY=~/miniconda3/envs/deeplearning/bin/python
N=30

stage() { echo "=== $(date '+%a %H:%M') $1"; shift; $PY -m src.run "$@"; }

{
# 1. one-shot baselines on the 30 evaluation cases (instant answer under every persona; full vignette)
stage "E1 baselines qwen3.5" --exp mcr_base --bed mcr --doctors static instant --models qwen3.5-9b --personas all --n $N
stage "E1 baselines qwen2.5" --exp mcr_base --bed mcr --doctors static instant --models qwen2.5-7b --personas neutral --n $N
# 2. core: sequential single agent vs virtual panel x 6 communication personas
stage "E2 persona grid" --exp mcr_main --bed mcr --doctors single panel --models qwen3.5-9b --personas all --n $N
# 3. DDXPlus controlled replication (49 pathologies, judge-free)
stage "E3 ddx instant" --exp ddx_main --bed ddx --doctors instant --models qwen3.5-9b --personas all --n 49
stage "E3 ddx single" --exp ddx_main --bed ddx --doctors single --models qwen3.5-9b --personas all --n 49
stage "E3 ddx panel"  --exp ddx_main --bed ddx --doctors panel --models qwen3.5-9b --personas neutral low_english --n 49
# 4. ablations: panel roles and model generation
stage "E4 panel ablations" --exp mcr_ablate --bed mcr --doctors panel-nochallenger panel-nostewardship --models qwen3.5-9b --personas neutral --n $N
stage "E4 qwen2.5 sequential" --exp mcr_ablate --bed mcr --doctors single panel --models qwen2.5-7b --personas neutral --n $N
echo "=== $(date '+%a %H:%M') ALL DONE"
} 2>&1 | tee -a results/run_all.log
