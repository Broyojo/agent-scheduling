#!/usr/bin/env bash
# DeltaAI GH200 job: 1 GPU + the 72 Grace cores of its own socket (cgroup-bound).
#   MODE=sweep : engine-CPU sweep. vLLM pinned to N cores (N=1,2,4,8,16), tools fixed on 48 disjoint cores.
#   MODE=coloc : scheduler replicate. Tools share vLLM's 16 cores; naive/static_cap/joint x seeds 0-2,
#                plus a disjoint-core reference.
# Core layout (indices into the job's allowed cpu list C):
#   C[0..3] harness | C[4..19] vLLM (first N) | C[20..23] spare | C[24..71] tools (48)
#SBATCH --account=bfcv-dtai-gh
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=110G
#SBATCH --gres-flags=enforce-binding
set -x
cd /projects/bfcv/dandrews2/mp3
module load python/vllm/0.33.0
export PYTHONPATH=/projects/bfcv/dandrews2/mp3/pydeps:$PWD
export HF_HOME=/work/hdd/bfcv/dandrews2/.hf HF_HUB_OFFLINE=1
export TMPDIR=${SLURM_TMPDIR:-/work/hdd/bfcv/dandrews2/tmp}
MODEL=Qwen/Qwen3.5-4B
# Shared node: use a job-specific port, and keep any proxy settings away from localhost traffic.
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export NO_PROXY='*' no_proxy='*'
env | grep -i proxy
# Tools read/grep/compile the Python stdlib. Here lib/python3.12 also holds GBs of site-packages on a
# network filesystem, so give the tools a node-local copy of the stdlib alone (as in the A100 container).
LOCAL=${SLURM_TMPDIR:-/tmp}/mp3_$SLURM_JOB_ID; mkdir -p $LOCAL
SRC=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['stdlib'])")
rsync -a --exclude site-packages --exclude __pycache__ $SRC/ $LOCAL/stdlib/
export AGENTSCHED_STDLIB=$LOCAL/stdlib
du -sh $LOCAL/stdlib; df -h $LOCAL | tail -1
MODE=${MODE:-sweep}
OUT=results/gh200/$MODE
mkdir -p "$OUT" logs

# Allowed cores for this job, expanded to a list.
ALLOWED=$(python3 -c "import os; print(' '.join(map(str, sorted(os.sched_getaffinity(0)))))")
read -ra C <<< "$ALLOWED"
[ ${#C[@]} -ge 72 ] || { echo "need 72 cores, got ${#C[@]}"; exit 1; }
echo "allowed ${#C[@]} cores: ${C[0]}..${C[-1]}"
join() { local IFS=,; echo "$*"; }
HARN=$(join "${C[@]:0:4}")
TOOLS=$(join "${C[@]:24:48}")
nvidia-smi --query-gpu=name,memory.total --format=csv
lscpu | grep -E 'Model name|NUMA node'

start_vllm() {  # $1 = cpu list
  taskset -c "$1" vllm serve $MODEL --host 127.0.0.1 --port $PORT --enable-prefix-caching --max-num-seqs 256 \
    --gpu-memory-utilization 0.85 --max-model-len 16384 > logs/vllm_${MODE}_$2.log 2>&1 &
  VPID=$!
  set +x
  for i in $(seq 1 240); do
    # (system curl breaks under the vllm module's LD_LIBRARY_PATH, so check with python)
    python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=5)" 2>/dev/null && { set -x; return 0; }
    if [ $i = 60 ]; then echo "DIAG"; ss -ltnp 2>/dev/null | grep -E ":$PORT|vllm|python" | head; fi
    sleep 5
  done
  echo "vLLM failed to start"; ss -ltnp 2>/dev/null | head -20; tail -50 logs/vllm_${MODE}_$2.log; exit 1
}
stop_vllm() { pkill -TERM -P $VPID; kill $VPID; wait $VPID; sleep 10; }  # only this job's server

R="taskset -c $HARN python3 -m agentsched.run"
S="--server http://127.0.0.1:$PORT --backend vllm --model $MODEL --sandbox process --mix coding --gen-mean 200 --duration 480 --warmup 120"

if [ "$MODE" = sweep ]; then
  [ -f $OUT/toolbase.json ] || $R toolbase --sandbox process --tool-cpus "$TOOLS" --reps 3 --out $OUT/toolbase.json
  for N in 16 4 1 8 2; do
    V=$(join "${C[@]:4:$N}")
    start_vllm "$V" n$N
    [ "$N" = 16 ] && $R batchscan --server http://127.0.0.1:$PORT --backend vllm --model $MODEL \
        --bs 1,4,16,64,128 --n 256 --out $OUT/batchscan.json
    $R run $S --n 96 --policy naive --tool-cpus "$TOOLS" --out $OUT/vllm_n$N
    stop_vllm
  done
elif [ "$MODE" = light ]; then
  # Near-free tools (cat/grep): sandboxes never bind, so the engine sees its highest request rate.
  L="--server http://127.0.0.1:$PORT --backend vllm --model $MODEL --sandbox process --mix light --gen-mean 200 --duration 360 --warmup 90"
  for N in 16 1 4; do
    V=$(join "${C[@]:4:$N}")
    start_vllm "$V" n$N
    # Prefill/decode baseline with no tools running (for the GPU's max steps/s in the sizing rule).
    [ "$N" = 16 ] && $R interference --server http://127.0.0.1:$PORT --backend vllm --model $MODEL --sandbox process \
        --tools cpu:60 --ks 1 --tool-cpus "$TOOLS" --out results/gh200/interference_disjoint.json
    $R run $L --n 160 --policy naive --tool-cpus "$TOOLS" --out $OUT/vllm_n$N
    stop_vllm
  done
else
  V=$(join "${C[@]:4:16}")
  start_vllm "$V" n16
  $R run $S --n 16 --policy naive --tool-cpus "$TOOLS" --duration 120 --warmup 0 --out $OUT/warm  # warm caches
  for SEED in 0 1 2; do
    for P in naive static_cap joint; do
      $R run $S --n 64 --policy $P --seed $SEED --tool-cpus "$V" --out $OUT/coloc_${P}_s$SEED
    done
  done
  for P in naive joint; do
    $R run $S --n 64 --policy $P --tool-cpus "$TOOLS" --out $OUT/disjoint_${P}_s0
  done
  stop_vllm
fi
echo JOB_DONE
