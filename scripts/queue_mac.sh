#!/usr/bin/env bash
# Experiment queue for the M4 mac-mini (unified memory). Run from the repo root.
set -x
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH
uv run agentsched interference --out results/m4/interference.json
uv run agentsched sweep --mix coding --gen-mean 200 --ns 2,4,8,16 --duration 150 --warmup 30 --outdir results/m4/sweep_coding
uv run agentsched sweep --mix cpu --gen-mean 60 --ns 2,4,8,16 --duration 150 --warmup 30 --outdir results/m4/sweep_cpu
echo QUEUE_DONE
