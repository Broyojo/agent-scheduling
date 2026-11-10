#!/usr/bin/env bash
# M4 follow-up: batch scan, then longer replicated naive-vs-joint runs with memory-heavy tools.
set -x
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH
O=results/m4
uv run agentsched batchscan --bs 1,2,4,8,16 --n 192 --out $O/batchscan.json
for seed in 0 1; do
  uv run agentsched sweep --mix membw --gen-mean 200 --sys-tokens 500 --ns 4,8,16 --policies naive,joint \
    --duration 540 --warmup 60 --seed $seed --outdir $O/sweep_membw_long_s$seed
done
echo QUEUE2_DONE
