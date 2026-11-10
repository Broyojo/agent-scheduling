#!/usr/bin/env bash
# Run the GPU queue on the RTX 4090 workstation (i9-9900K: cpus i and i+8 are hyperthread siblings).
docker rm -f agentsched-pc 2>/dev/null
docker run -d --gpus all --name agentsched-pc --ipc=host \
  -v "$HOME/agent-scheduling:/work" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e MODEL=Qwen/Qwen3.5-4B -e OUT=results/pc4090 -e WORKDIR=/work \
  -e VLLM_CPUS=0,8 -e COLOC_CPUS=0-1,8-9 -e DISJ_CPUS=1-7,9-15 \
  -e "RATIO_SETS=1,9;1-2,9-10;1-4,9-12;1-7,9-15" -e COLOC_SWEEP=0-3,8-11 -e NS=24 -e DURATION=600 -e WARMUP=150 -e SKIP_E1=1 \
  --entrypoint bash vllm/vllm-openai:v0.29.0 \
  -c "cd /work && pip install -q httpx psutil pytest hypothesis && bash scripts/queue_gpu.sh > logs/queue_pc.log 2>&1"
