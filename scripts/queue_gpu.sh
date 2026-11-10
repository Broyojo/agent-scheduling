#!/usr/bin/env bash
# GPU-server experiment queue (run inside the SkyPilot task). vLLM gets cores 0-3.
set -x
cd ~/sky_workdir
export PYTHONPATH=$PWD
OUT=${OUT:-results/gpu}
mkdir -p "$OUT" logs
nproc; nvidia-smi --query-gpu=name,memory.total --format=csv
taskset -c 0-3 vllm serve "$MODEL" --port 8000 --enable-prefix-caching --max-num-seqs 128 \
  --gpu-memory-utilization 0.85 --max-model-len 16384 > logs/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -sf localhost:8000/health && break; sleep 5; done
R="python3 -m agentsched.run"
S="--server http://127.0.0.1:8000 --backend vllm --model $MODEL --sandbox process"
$R toolbase --sandbox process --tool-cpus 4-7 --reps 3 --out $OUT/toolbase.json
# E1: tools on vLLM's own cores (co-located) vs on disjoint cores.
$R interference $S --tool-cpus 0-3 --ks 1,4,16 --out $OUT/interference_overlap.json
$R interference $S --tool-cpus 4-35 --ks 1,4,16 --out $OUT/interference_disjoint.json
# E2: CPU:GPU ratio sweep with disjoint sandbox cores (disaggregated-style).
$R sweep $S --mix coding --gen-mean 200 --ns 16,64 --policies naive,static_cap,joint \
  --cpu-sets "4-7;4-11;4-19;4-35" --duration 120 --warmup 20 --outdir $OUT/sweep_ratio
# E3: co-located: sandboxes share vLLM's cores.
$R sweep $S --mix coding --gen-mean 200 --ns 16,64 --policies naive,joint \
  --cpu-sets "0-7" --duration 120 --warmup 20 --outdir $OUT/sweep_coloc
echo QUEUE_DONE
sleep infinity
