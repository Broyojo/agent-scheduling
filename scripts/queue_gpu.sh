#!/usr/bin/env bash
# GPU-server experiment queue. vLLM is pinned to $VLLM_CPUS; tools run as pinned processes.
# Env: MODEL, OUT, WORKDIR, VLLM_CPUS, COLOC_CPUS (overlaps vLLM), DISJ_CPUS, RATIO_SETS, NS
set -x
cd "${WORKDIR:-$HOME/sky_workdir}"
export PYTHONPATH=$PWD
OUT=${OUT:-results/gpu}
VLLM_CPUS=${VLLM_CPUS:-0-3}
COLOC_CPUS=${COLOC_CPUS:-0-3}
DISJ_CPUS=${DISJ_CPUS:-4-35}
RATIO_SETS=${RATIO_SETS:-4-7;4-11;4-19;4-35}
COLOC_SWEEP=${COLOC_SWEEP:-0-7}
NS=${NS:-16,64}
DUR=${DURATION:-300}
WARM=${WARMUP:-60}
POLS=${POLICIES:-naive,static_cap,joint}
mkdir -p "$OUT" logs
nproc --all; nvidia-smi --query-gpu=name,memory.total --format=csv
taskset -c "$VLLM_CPUS" vllm serve "$MODEL" --port 8000 --enable-prefix-caching --max-num-seqs 128 \
  --gpu-memory-utilization 0.85 --max-model-len 16384 > logs/vllm.log 2>&1 &
for i in $(seq 1 180); do curl -sf localhost:8000/health && break; sleep 5; done
R="python3 -m agentsched.run"
S="--server http://127.0.0.1:8000 --backend vllm --model $MODEL --sandbox process"
if [ -z "$SKIP_E1" ]; then
# Warm the server so the first baseline is not a cold measurement.
$R interference $S --tools cpu:60 --ks 1 --tool-cpus "$DISJ_CPUS" --out $OUT/warmup.json
$R toolbase --sandbox process --tool-cpus "$DISJ_CPUS" --reps 3 --out $OUT/toolbase.json
# E1: tools on vLLM's own cores (co-located) vs. on disjoint cores.
$R interference $S --tools cpu:60,membw:440,test --tool-cpus "$COLOC_CPUS" --ks 1,4,16 --out $OUT/interference_overlap.json
$R interference $S --tools cpu:60,membw:440,test --tool-cpus "$DISJ_CPUS" --ks 1,4,16 --out $OUT/interference_disjoint.json
fi
# E2: CPU:GPU ratio sweep with disjoint sandbox cores (disaggregated-style).
AGENTSCHED_NICE=${RATIO_NICE:-0} $R sweep $S --mix coding --gen-mean 200 --ns $NS --n-per-core ${N_PER_CORE:-0} --policies $POLS \
  --cpu-sets "$RATIO_SETS" --duration $DUR --warmup $WARM --outdir $OUT/sweep_ratio
# E3: co-located: sandboxes share vLLM's cores.
$R sweep $S --mix coding --gen-mean 200 --ns $NS --policies $POLS \
  --cpu-sets "$COLOC_SWEEP" --duration $DUR --warmup $WARM --outdir $OUT/sweep_coloc
echo QUEUE_DONE
