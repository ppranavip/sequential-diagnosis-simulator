#!/bin/bash
# Resume the experiment queue (skips every finished episode), then run the audits when it ends.
cd "$(dirname "$0")"
if ! curl -s localhost:11434 >/dev/null; then
  echo "starting ollama..."
  OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=15m OLLAMA_CONTEXT_LENGTH=4096 \
  OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 LLAMA_ARG_CACHE_RAM=512 LLAMA_ARG_CTX_CHECKPOINTS=8 nohup ollama serve > /tmp/ollama.log 2>&1 &
  sleep 5
fi
if pgrep -f run_all.sh >/dev/null; then echo "already running"; exit 0; fi
nohup caffeinate -i ./run_all.sh > /dev/null 2>&1 &
QPID=$!
nohup caffeinate -i bash -c "while kill -0 $QPID 2>/dev/null; do sleep 60; done; ~/miniconda3/envs/deeplearning/bin/python -m src.post" >> results/post.log 2>&1 &
sleep 3; echo "resumed at $(date '+%a %H:%M')"; tail -2 results/run_all.log
