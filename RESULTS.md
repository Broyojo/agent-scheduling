# Results so far

_Last updated overnight, Nov 9–10, 2026. Status of each item: **solid**, **preliminary** or **pending**._

## Setup
- **Workload:** N closed-loop agents. Each step is an LLM call (about 200 generated tokens, lognormal, with a prefix-cached growing context) followed by one real tool call in the agent's own sandbox.
- **Tool mix** (coding-agent-like): read 30%, grep 25%, compile 15%, numpy test suite 25%, larger test suite ("build") 5%. Synthetic kernels are used for the interference tests: a pure-Python CPU loop and a 2×64 MB memory stream.
- **Model:** Qwen3.5-4B everywhere: llama.cpp (Q4_K_M, Metal) on the M4, and vLLM 0.29 (BF16) on the GPUs.
- **Platforms:**

  | Name | Hardware | Role |
  |---|---|---|
  | M4 | Mac mini, 16 GB unified memory | laptop / edge |
  | 4090 | RTX 4090 + i9-9900K, 16 threads | workstation |
  | A5000 | dmserv2 | mid-range server |
  | A100 | A100-80GB | datacenter server |

  On the GPU machines, vLLM is pinned to 4 cores (A100/A5000) or 1 physical core (4090). Tools are pinned either to the **same** cores (co-located) or to **disjoint** cores (disaggregated-style).
- **Policies:**
  - `naive`: everything runs at once.
  - `static_cap`: a fixed limit of 10 concurrent tools, like the sandbox semaphores RL frameworks ship.
  - `kv_aimd`: admission controlled only by KV usage, like prime-rl and ThunderAgent.
  - `joint` (ours): tools are capped at the core count and run shortest-expected-first; on unified memory, memory-heavy tools are held during decode; admission grows while tools never queue and shrinks when more tools wait than there are cores.

## 1. CPU↔GPU interference (solid)
GPU decode speed (4 streams) relative to no tools. Data: `results/*/interference*.json`. Figure: `poster/fig/interference.png`.

| Platform, tool placement | 1 tool | 4 tools | 16 tools |
|---|---|---|---|
| **M4**, memory-streaming tool | **×0.73** | **×0.54** | ×0.45 (8 tools) |
| M4, CPU-bound tool | ×1.01 | ×0.96 | ×0.96 (8 tools) |
| M4, numpy tests | ×0.97 | ×0.88 | ×0.82 (8 tools) |
| **A100**, tools on vLLM's 4 cores (memory / test / CPU) | 0.95 / 0.99 / 0.99 | 0.65 / 0.96 / 0.95 | **0.19 / 0.46 / 0.77** |
| A5000, tools on vLLM's 4 cores (memory / test / CPU) | 0.98 / 1.00 / 1.00 | 0.86 / 0.91 / 1.01 | 0.17 / 0.81 / 0.99 |
| **4090**, tools on vLLM's core (memory / test / CPU) | 1.01 / 1.01 / 1.01 | 0.93 / 0.99 / 0.99 | **0.56 / 0.58 / 0.66** |
| Any GPU server, tools on **separate** cores | ×1.0 | ×1.0 | ×1.0 (4090 memory-heavy: ×0.80) |

- **Unified memory couples through DRAM bandwidth.** A single memory-heavy tool costs 27% of decode, and the tool itself runs about 1.5× slower while the LLM decodes. CPU-bound tools barely matter.
- **Discrete GPUs couple through the inference engine's CPU cores.** When tools oversubscribe the engine's cores, decode collapses (×0.2–0.6). Separate cores protect decode completely.
- **Caveat (preliminary):** prefill throughput (2048-token prompts) drops roughly 2× with memory-heavy or numpy tools **even on separate cores** (A100 ×0.53, 4090 ×0.41). Short prefills are dominated by CPU-side overhead, which shared cache and memory bandwidth still affect. This is only 2 repetitions per point, so it's noisy.
- Tool CPU time varies a lot by host CPU. The numpy test suite takes 5.8 s on the M4, 16.8 s on the i9-9900K, 22 s on the A100 host and 23 s on the A5000 host.

## 2. Provisioning rule (model solid; validation pending)
By Little's law, busy sandbox cores = step throughput × CPU-seconds per tool call. At GPU saturation:

> **sandbox cores per GPU ≈ X_max (GPU steps/s) × W (CPU-s per tool call)**

| Platform | X_max (steps/s) | W (CPU-s) | Cores needed |
|---|---|---|---|
| M4 | 0.34 (B1/B4 fit; likely an overestimate) | 2.4 | **≈ 0.8** |
| A100 | 11.1 (B1/B4 fit) | 7.8 | **≈ 87** |
| 4090, A5000 | pending batch scan | | |

- **M4 validation:** the coding sweep is GPU-bound (GPU 99–100% busy, CPU 12–32%) at every agent count, as predicted.
- **Simulator** (`agentsched/sim.py`, calibrated from the measurements): within about 30% of measured M4 throughput. The batch-scaling fit overestimates llama.cpp at batch 16 (fit 130 tok/s, measured about 85). The batch scans on each GPU will replace the fit.
- **Measured core sweeps** (A100 8–64 cores, A5000 4–32, 4090 2–14) are running, to compare the knee against the prediction.

## 3. Scheduling policies (preliminary)
- **M4, coding mix:** all policies are within noise (8 → 15 steps/min from 2 → 8 agents). That's expected, since the GPU is the only bottleneck.
- **Simulation, A100 with disaggregated 32 cores and 256 agents:**
  - Joint scheduling matches naive throughput (3.74 vs 3.91 steps/s) while keeping far fewer agents active, which means fewer live sandboxes and less KV memory.
  - The static cap of 10 tools is about 3× worse (1.2 steps/s), because it wastes 22 cores.
- **Simulation, M4 with memory-heavy tools:** the decode gate is roughly neutral (−9% to +1%). At saturation the GPU has no idle windows to shift memory-heavy work into.
- **Pending:** measured sweeps on the M4 (memory-heavy tools), A100, A5000 and 4090.

## Methodology notes and fixes made overnight
- The first M4 runs were invalid because of swapping: 16 slots × 12K context plus 512 MB memory tools on a 16 GB machine. They were rerun with 8K slots, a q8 KV cache and 64 MB tool arrays (`results/m4_swapped_invalid` on the mac-mini).
- The first GPU sweeps used 120 s windows, too short for 20–40 s tools on server CPUs (kept in `results/a100/sweep_ratio_short120s`, not used). They were rerun with 300 s windows and a 60 s warmup.
- A phase-tagging bug in the interference benchmark was fixed: tool runs are now only counted if they start and end in the same phase.
- The joint controller's first version cut admission whenever tools queued, which starves a CPU-bound system. It now holds admission steady while the bottleneck is saturated.
- The numpy tools were relabeled from "mem" to "cpu" based on the M4 data. The decode gate now applies only on unified memory.
- **Shared lab hosts:** sandbox cores were capped at 64 on the A100 host and 32 on dmserv2, and sweep tools run at `nice 10`. Other users' GPUs (A100 host GPUs 2–3) are untouched.
