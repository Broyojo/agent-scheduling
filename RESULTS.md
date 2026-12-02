# MP3 results: scheduling agentic workloads across CPUs and GPUs

_Written overnight, Nov 9–10, 2026, for review in the morning. All experiments are finished, all machines are cleaned up, and no SkyPilot clusters are running. Each finding is marked **solid**, **preliminary** or **negative**._

## TL;DR
1. **Tools slow the GPU through different routes on different machines (solid).**
   - On unified memory (Apple M4) the route is DRAM bandwidth. One memory-heavy tool cuts decode speed by 27%; CPU-bound tools cost under 5%.
   - On discrete GPU servers the route is the inference engine's CPU cores. Tools that oversubscribe vLLM's cores cut decode by up to 81%.
   - Tools on separate cores leave decode untouched.
2. **An "agent roofline" sizes the sandbox pool (solid at low core counts; confirmed on a fifth platform, GH200, within 8%).** Throughput ≤ min(GPU capacity, cores / CPU-seconds per tool call), so **sandbox cores per GPU ≈ GPU steps/s × CPU-s per tool call** (Little's law).
   - **Correction (Nov 30):** the "engine-CPU ceiling" (4 → 16 vLLM cores = 2× on the A100) did **not** reproduce on GH200 with vLLM 0.33: 1 engine core is within 3% of 16 cores, up to ~19 requests/s. The A100 result was a single pair of runs on a shared host and is withdrawn from the poster. See section 5.
   - Measured requirements: **M4 ≈ 0.6, RTX 4090 ≈ 73, A5000 ≈ 66, A100 ≈ 125** cores per GPU for our coding-agent tool mix.
   - Measured 4090 and A100 throughput lands on the predicted CPU-bound line within about 15–20%.
   - A typical GPU server has 16–32 cores per GPU, so coding agents run CPU-bound on GPU servers. That explains why DeepSeek built a separate sandbox cluster (DSec).
3. **Fixed sandbox caps are the costly mistake (solid).** A hand-set cap of 10 concurrent tools, the common RL-framework practice, delivers flat throughput as cores grow: **4.9× below naive at 64 cores** on the A100.
4. **Our joint scheduler (preliminary, modest).**
   - It matches the best policy where nothing is shared, and helps when tools share the engine's cores (+13% on the A100).
   - On the 4090 it is +19% vs naive and 1.9× vs the cap at 1 core.
   - **Negative result:** on a saturated M4, gating memory-heavy tools makes them 20–35% faster but does not raise throughput. The GPU has no idle time to absorb them, which the simulator also predicts.

## Setup
- **Agents:** N closed-loop agents. Each step is an LLM call (lognormal, mean about 227 generated tokens) on a prefix-cached, growing context, followed by one real tool call in the agent's own sandbox. The tool mix is read 30%, grep 25%, compile 15%, numpy test suite 25% and a larger numpy suite 5%.
- **Model:** Qwen3.5-4B on all platforms: llama.cpp (Q4_K_M, Metal, 8-bit KV) on the M4, and vLLM 0.29 (BF16) on the GPUs.
- **Platforms:**

  | Platform | Engine pinning | Sandbox |
  |---|---|---|
  | M4 Mac mini, 16 GB | llama.cpp | Docker (OrbStack) |
  | RTX 4090 + i9-9900K (8 cores / 16 threads) | vLLM on 1 physical core | pinned processes |
  | A5000 on dmserv2 (EPYC 7452) | vLLM on 4 cores | pinned processes |
  | A100-80GB (EPYC 7702) | vLLM on 4 cores | pinned processes |

- **Policies:**
  - `naive`: run everything at once.
  - `static_cap`: at most 10 concurrent tools, FIFO.
  - `kv_aimd`: admission driven only by KV usage, like prime-rl and ThunderAgent.
  - `joint` (ours): tools capped at the sandbox cores and run shortest-expected-first; admission grows while tools never queue and shrinks when more tools wait than there are cores; on unified memory, memory-heavy tools are held while the GPU decodes.
- **Metrics:** agent steps/min, plus work-weighted steps/min. The work-weighted version counts each completed step by its tool's CPU cost relative to the mix mean, which avoids crediting cheap tools that cycle while expensive ones are still running.

## 1. Interference (solid)
GPU decode speed with 4 streams, relative to no tools. Data in `results/*/interference*.json`; figure in `poster/fig/interference.png`.

| Platform, tool placement | 1 tool | 4 tools | 16 tools |
|---|---|---|---|
| M4, memory-streaming tool | ×0.73 | ×0.54 | ×0.45 (at 8) |
| M4, CPU-bound tool | ×1.01 | ×0.96 | ×0.96 (at 8) |
| M4, numpy tests | ×0.97 | ×0.88 | ×0.82 (at 8) |
| A100, tools on vLLM's 4 cores (memory / test / CPU) | 0.95 / 0.99 / 0.99 | 0.65 / 0.96 / 0.95 | 0.19 / 0.46 / 0.77 |
| A5000, tools on vLLM's 4 cores (memory / test / CPU) | 0.98 / 1.00 / 1.00 | 0.86 / 0.91 / 1.01 | 0.17 / 0.81 / 0.99 |
| 4090, tools on vLLM's core (memory / test / CPU) | 1.01 / 1.01 / 1.01 | 0.93 / 0.99 / 0.99 | 0.56 / 0.58 / 0.66 |
| A100 or A5000, tools on separate cores | ×1.00 | ×0.99 | ×1.00 |
| 4090, tools on separate cores | ×1.01 | ×1.01 | ×0.80 (memory-heavy only) |

- **The reverse direction:** on the M4, memory-heavy tools run about 1.4–1.5× slower while the LLM decodes. On the servers, tool runtime is unaffected by the LLM.
- **Prefill (preliminary, noisy, 2 repetitions):** 2048-token prefill drops about 2× with memory-heavy or numpy tools **even on separate cores** (A100 ×0.53, 4090 ×0.41). Short prefills are CPU-overhead-bound and feel shared cache and memory. Decode is fully protected.
- **Tool CPU cost depends on the host:** the numpy suite takes 5.8 s on the M4, 16.8 s on the i9-9900K, 22 s on the EPYC 7702 and 23 s on the EPYC 7452. The CPU-seconds per tool call (W) is a property of the host CPU as well as the tool.

## 2. Provisioning: the agent roofline
GPU capacity X_max comes from a decode batch scan (aggregate tok/s at batch 1–128). Each agent step costs about 227 decode tokens plus prefill of new tokens, weighted by decode/prefill speed. W is the mix-weighted median tool runtime on one idle core (`results/*/toolbase.json`).

| Platform | Max decode (tok/s) | X_max (steps/s) | W (CPU-s) | **Cores per GPU** |
|---|---|---|---|---|
| M4 | 82 (batch 16) | 0.23 | 2.40 | **0.6** |
| RTX 4090 | 3,448 (batch 128) | 12.3 | 5.96 | **73** |
| A5000 | 1,911 (batch 128)* | 6.8 | 9.69 | **66** |
| A100 | 5,048 (batch 128) | 15.9 | 7.87 | **125** |

\*The A5000 batch scan was reconstructed from console output (rounded), because the cluster was torn down before the file was copied. See `results/a5000/README.md`.

**Validation.** Figure: `poster/fig/roofline.png`, with throughput normalized by X_max and cores normalized by the predicted knee.
- **4090** (physical cores; vLLM has its own core; 24 agents; 10-minute runs). Predicted CPU-bound throughput is C/W: 10, 20, 40 and 70 steps/min at 1, 2, 4 and 7 cores. Measured (naive) 9.3, 23.3, 47.7, 69.5, within 20%; the excess at 2–4 cores comes from hyperthreads.
- **A100** (2 agents per core; 8-minute runs). Predicted 61, 122, 244, 488 steps/min at 8, 16, 32, 64 cores. Measured (naive) 68.7, 122.8, 193.2, 334.8. It holds at 8–16 cores and falls short by 20–30% at 32–64 cores.
  - With 4 agents per core it is still short: 177.7 and 308.7.
  - **A third ceiling: the inference engine's own CPU (solid).** In a back-to-back A100 test (64 sandbox cores, 128 agents, harness pinned to 4 other cores), giving vLLM **16 cores instead of 4 doubled throughput: 155 → 315 steps/min**, and decode per stream rose from 38.7 to 51.9 tok/s. At high agent throughput, the engine's API server, scheduler and request parsing are CPU-bound.
  - The client side needs CPU too. An earlier run with the harness unpinned reached 335 steps/min with vLLM on 4 cores. Only the controlled pair above is claimed.
- **M4:** the coding sweep is GPU-bound at every agent count (GPU busy 0.99–1.00, CPU 12–36%), as predicted for a 0.6-core requirement. The best throughput (15.5–16 steps/min) is about at X_max (13.9 steps/min).

## 3. Scheduling policies
Steps/min. Figure: `poster/fig/policy_bars.png`.

| Scenario | naive | static cap | KV-only | **joint** |
|---|---|---|---|---|
| A100, 8 sandbox cores, 16 agents | 68.7 | 66.8 | – | 60.7 (0.88×) |
| A100, 16 cores, 32 agents | 122.8 | 89.3 | – | 123.5 |
| A100, 32 cores, 64 agents | 193.2 | 82.0 | – | 202.2 |
| A100, 64 cores, 128 agents | 334.8 | **71.2** | – | 347.2 |
| A100, tools share vLLM's cores (16 cores, 64 agents) | 108.0 | 40.0 | – | **122.2 (1.13×)** |
| 4090, 1 core, 24 agents | 9.3 | 5.9 | – | **11.1 (1.19×)** |
| 4090, 2 / 4 / 7 cores | 23.3 / 47.7 / 69.5 | 22.9 / 49.3 / 66.9 | – | 22.5 / 47.2 / 67.3 |
| 4090, tools share vLLM's core (4 cores) | 42.8 | **49.1** | – | 44.5 |
| M4, coding mix, 8 agents | 15.0 | 15.5 | 12.5 | 15.5 |
| M4, memory-heavy tools, 4 agents (seeds 1 / 2) | 12.50 / 12.50 | – | – | 12.38 / 12.50 |
| M4, memory-heavy tools, 8 agents (seeds 1 / 2) | 16.38 / 16.38 | – | – | 16.12 / 16.50 |
| M4, memory-heavy tools, 16 agents (seeds 1 / 2) | 18.88 / 18.75 | – | – | 18.50 / 19.00 |

- **The static cap's loss grows with cores:** 1.0× at 8 cores, 1.4× at 16, 2.4× at 32 and **4.9× at 64**. With a mix of short and long tools, the cap of 10 also starves the GPU (GPU busy 0.44–0.67).
- **Joint** is within ±12% of naive when nothing is shared and there's no heavy oversubscription. It is +13% when tools share the engine's cores on the A100, but not on the 4090 (−9% vs the cap).
- **M4 gating (negative, replicated over 2 clean seeds):** memory-heavy tools take 2.5 s under joint vs 3.1–4.2 s under naive (20–40% faster), but throughput is unchanged (±1.5%). The GPU is saturated, so the faster tools don't turn into more steps. The simulator predicted the same neutral outcome.
- **Oversubscription is harmless in steady state (correction).** A100, 8 sandbox cores, 64 agents, 15-minute runs with a 5-minute warmup: naive gets 55.6 steps/min and joint 56.1, against a CPU limit of 61.
  - Linux's scheduler handles 8× oversubscription of CPU-bound tools without losing throughput.
  - The large gap seen in the earlier 5-minute runs with 128 agents was a startup transient: naive completed almost no expensive tools early on, while joint (shortest-first) did.
  - That transient might matter when a whole batch of agents starts at once (synchronous RL rollouts), but batch completion time hasn't been measured, so the poster makes no claim about it.

## 4. Simulator
`agentsched/sim.py` is a discrete-event model: processor-sharing GPU with A(b) fitted to measurements, processor-sharing CPU, and a coupling term per deployment. It is calibrated from the measurements above.
- It reproduces the M4 trend within about 30%, though it was calibrated before the batch scan.
- It predicted the static-cap loss and the neutral M4 gate before we measured them.

## 5. GH200 follow-up (DeltaAI, Nov 30)
One GH200 (H100-class GPU, 96 GB HBM) plus the 72 Neoverse-V2 cores of its own Grace socket, under Slurm (`scripts/deltaai_job.sh`). vLLM 0.33 (site module), Qwen3.5-4B BF16. Harness on 4 cores, vLLM on up to 16, tools on 48 disjoint cores. Raw data in `results/gh200/`.
- **Tool cost:** W = 4.31 CPU-s per tool call for the coding mix (A100's EPYC: 7.87). The tools grep and compile a node-local stdlib copy, because the site Python's lib dir also holds GBs of site-packages on a network filesystem (grep took 55 s there).
- **GPU capacity:** 9,750 tok/s decode at batch 128 (A100: 5,048) and 24.4 steps/s, so **the GH200 needs ~105 sandbox cores per GPU**.
- **Roofline check:** with 48 sandbox cores and 96 agents, measured 602–623 steps/min against a predicted CPU-bound limit of 668 (92%).
- **Engine CPU (withdraws the A100 claim):**

  | vLLM cores | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | coding tools, 96 agents (steps/min) | 602 | 621 | 615 | 613 | 623 |
  | near-free tools (read/grep), 160 agents | 1,115 | – | 1,150 | – | 1,152 |

  One Grace core serves ~19 requests/s, and the GPU saturates first. The A100's 2× (155 → 315 steps/min at only 2.6–5 req/s) most likely came from contention on cores 0–3 of the shared host, or from vLLM 0.29's heavier CPU path. It is no longer claimed.

- **Scheduler replicate (tools share vLLM's 16 cores, 64 agents, 8-minute runs, 3 seeds):**

  | policy | seed 0 | seed 1 | seed 2 | paired ratio to naive |
  |---|---|---|---|---|
  | naive | 217.5 | 211.3 | 187.2 | 1.00 |
  | static cap | 154.2 | 126.5 | 118.0 | 0.65 (0.60–0.71) |
  | joint | 222.0 | 222.8 | 195.2 | **1.04 (1.02–1.05)** |

  Joint beats naive on every seed, but by less than the A100's single-run +13%. Joint's reported "step latency" is about half of naive's (8.4 s vs 18.7 s). That is **not** a real win: it leaves out the time agents spend parked by admission control. With 64 closed-loop agents, the true cycle time is 64 ÷ throughput, about 4% better. Only throughput is claimed.
- **Roofline points:** the disjoint-core runs (64 agents on 48 cores: naive 523.5, joint 520.0 steps/min) and the engine sweep are plotted on the roofline as GH200.

## Limitations and next steps
- Agents are synthetic: real tool processes and real inference, but synthetic token content and a fixed tool mix. **Next:** replay real SWE-bench or TraceLab traces.
- The engine-CPU ceiling was shown with one controlled pair of runs. It needs a sweep over engine cores, and a check of how much comes from the client side (HTTP/JSON with long token arrays).
- The A100 and A5000 hosts are shared lab machines, so other users add CPU noise. Sweeps there ran at low priority, and A5000 sweep data was discarded (see below).
- Prefill interference is based on few repetitions.

## What went wrong overnight, and how it was handled
- **M4 swapping (twice).** First, the context/KV sizing plus 512 MB memory tools was too much for 16 GB. Later, llama.cpp's host-RAM prompt cache grew to about 17 GB of swap. Fixes: 8K slots, 8-bit KV, 64 MB tool arrays and `--cache-ram 0`. Affected runs are kept but marked invalid or degraded (`*_invalid`, `*_degraded_promptcache`).
- **SkyPilot API outage.** The memory pressure restarted the API pod, and OrbStack then lost `localhost:80` to Tailscale Serve. Fixed by restoring the startup order (see the memory note).
- **Short windows.** 120–300 s windows were too short for 20–40 s tools under oversubscription. Those runs are discarded or kept separately (`sweep_ratio_short120s`, `sweep_ratio_n128_oversub`).
- **Nice-19 starvation on dmserv2.** Tools at low priority on a busy shared host barely ran, so the A5000 core sweep was discarded (`sweep_ratio_n128_nice19_invalid`).
- **Corrections to the code:**
  - Fixed a phase-tagging bug in the interference benchmark.
  - Fixed the joint controller, which originally throttled CPU-bound systems.
  - Relabeled the numpy tools from "mem" to "cpu" using the M4 data.
  - Limited the memory gate to unified memory.

## Files
- **Poster:** `poster/poster.pdf` (36×24 in) and `poster/poster.html`.
- **Talk outline:** `poster/pitch.md`.
- **Figures:** `poster/fig/*.png`.
- **Code:** `agentsched/` (harness, interference, simulator), `analysis/` (plots, provisioning) and `scripts/` (experiment queues).
- **Raw data:** `results/<platform>/`.
