#!/usr/bin/env bash
# Experiment queue for the M4 mac-mini (unified memory). Run from the repo root.
set -x
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH
O=results/m4
uv run agentsched interference --tools cpu:60,membw:440,test --ks 1,2,4,8 --out $O/interference.json
uv run agentsched sweep --mix coding --gen-mean 200 --sys-tokens 500 --ns 2,4,8,16 --duration 150 --warmup 30 --outdir $O/sweep_coding
uv run agentsched sweep --mix membw --gen-mean 200 --sys-tokens 500 --ns 2,4,8,16 --duration 150 --warmup 30 --outdir $O/sweep_membw
echo QUEUE_DONE
