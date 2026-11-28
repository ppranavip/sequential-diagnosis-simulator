#!/bin/bash
cd "$(dirname "$0")"
pgrep -f run_all.sh >/dev/null && echo "queue: RUNNING" || echo "queue: STOPPED"
curl -s localhost:11434 >/dev/null && echo "ollama: up" || echo "ollama: down"
echo "memory pressure: $(sysctl -n kern.memorystatus_vm_pressure_level) (1 normal, 2 warn = OK, 4 critical = runner pauses) | swap $(sysctl -n vm.swapusage | cut -d" " -f6-7)"
for f in results/mcr_base.jsonl results/mcr_main.jsonl results/ddx_main.jsonl results/mcr_ablate.jsonl; do
  [ -f "$f" ] && echo "$(wc -l < $f | tr -d ' ') episodes  $f"; done
grep "===" results/run_all.log | tail -1; tail -1 results/run_all.log | cut -c1-150
