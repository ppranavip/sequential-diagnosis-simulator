#!/bin/bash
# Pause all experiment work. Finished episodes are safe in results/*.jsonl; only the episode in progress is redone.
pkill -f "kill -0"          # post-processing waiter (must go first, otherwise it would start the audits)
pkill -f run_all.sh
pkill -f "src.run"
pkill -f "src.post"
pkill -f "caffeinate -i"
sleep 1
if [ "$1" == "--stop-ollama" ]; then pkill -f "ollama serve"; echo "ollama stopped (models unloaded, memory freed)"; fi
pgrep -fl "run_all|src.run|src.post" >/dev/null && echo "WARNING: something is still running" || echo "paused at $(date '+%a %H:%M')"
