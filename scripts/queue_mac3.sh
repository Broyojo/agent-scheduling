#!/usr/bin/env bash
# M4 rerun of the runs lost to the prompt-cache swap stall (server now has --cache-ram 0).
set -x
export PATH=/opt/homebrew/bin:/usr/local/bin:$PATH
O=results/m4
uv run agentsched run --mix membw --gen-mean 200 --sys-tokens 500 --n 16 --policy joint --duration 540 --warmup 60 --seed 0 --out $O/sweep_membw_long_s0/joint_n16
uv run agentsched sweep --mix membw --gen-mean 200 --sys-tokens 500 --ns 4,8,16 --policies naive,joint \
  --duration 540 --warmup 60 --seed 1 --outdir $O/sweep_membw_long_s1
echo QUEUE3_DONE
