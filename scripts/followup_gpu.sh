#!/usr/bin/env bash
# Follow-up on a GPU server: decode throughput vs batch size (fits A(b) for the provisioning model).
set -x
cd "${WORKDIR:-$HOME/sky_workdir}"
export PYTHONPATH=$PWD
OUT=${OUT:-results/gpu}
mkdir -p "$OUT" logs
taskset -c "${VLLM_CPUS:-0-3}" vllm serve "$MODEL" --port 8000 --enable-prefix-caching --max-num-seqs 128 \
  --gpu-memory-utilization 0.85 --max-model-len 16384 > logs/vllm_followup.log 2>&1 &
for i in $(seq 1 180); do curl -sf localhost:8000/health && break; sleep 5; done
python3 -m agentsched.run batchscan --server http://127.0.0.1:8000 --backend vllm --model "$MODEL" \
  --bs 1,4,16,64,128 --n 256 --out $OUT/batchscan.json
pkill -f "[v]llm serve"
echo FOLLOWUP_DONE
