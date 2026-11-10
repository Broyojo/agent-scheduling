#!/usr/bin/env bash
# Start llama-server for the experiments: usage scripts/server.sh MODEL.gguf [NP] [CTX_PER_SLOT]
set -euo pipefail
MODEL=${1:-models/Qwen3.5-4B-Q4_K_M.gguf}
NP=${2:-16}
CTX=${3:-8192}
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH
pkill -f "llama-server.*--port 8080" 2>/dev/null || true
sleep 1
exec llama-server -m "$MODEL" -ngl 99 -fa on -np "$NP" -c $((NP * CTX)) \
  -ctk q8_0 -ctv q8_0 --cache-ram 0 --metrics --slots --port 8080 --host 127.0.0.1 --no-webui
