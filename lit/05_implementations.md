# Subtopic 5: What is already implemented in real software (checked 2026-11-09)

**Bottom line:** no shipping system uses CPU or tool-side load as an admission or scheduling signal. Every admission controller reacts only to the GPU KV cache, and tool concurrency is a fixed cap.

## Serving engines
- **vLLM:** ships KV offload to CPU (OffloadingConnector, LMCache), FCFS and priority policies, and cross-turn prefix retention heuristics. Session IDs, KV TTL and pinning, and client "tool pending" hints are still **open RFCs** (#37003, #48049, #51428, #52113, #57103); the Q4-2026 roadmap (#61024) lists them as not done.
- **SGLang:** HiCache KV tiering. `--enable-streaming-session` protects session KV until an idle timeout, so a long tool call can still lose it.
- **TensorRT-LLM:** `KvCacheRetentionConfig` sets a priority and duration per token range. This is the closest shipped "keep KV for N seconds" primitive, but it isn't tool-aware.
- **Dynamo:** session IDs, `agent_hints` (priority, expected output length, speculative prefill), KV-aware routing. TTL and prefetch are future work. Its ThunderAgent program scheduler pauses programs at tool boundaries, using KV utilization as its only signal.
- **llama.cpp server:** prompt cache, host-RAM cache, slot save and restore; CPU placement through `-t`, `--cpu-mask`, `--prio` and `--numa`. All static.
- **MLX-LM:** an LRU prompt cache only. **Ollama:** `keep_alive` keeps the model loaded, not session KV.

## Agent runtimes and sandboxes
Claude Code, LangGraph, OpenHands, SWE-ReX, the Kubernetes agent-sandbox, Ray and Modal offer only static concurrency caps or warm pools, with no feedback from inference load.

## Agentic RL frameworks (the most real CPU/GPU overlap)
- **verl:** an asyncio agent loop overlaps tool waits; worker and sandbox counts are static.
- **prime-rl:** an AIMD controller on in-flight episodes driven by **vLLM KV usage only**. Sandboxes are capped by hand with `max_inflight`.
- **SkyRL, AReaL, ROLL, OpenRLHF:** async rollouts with static limits and semaphores.
- **slime:** fixed node splits (3 training, 3 inference, 2 sandbox). Its sandbox scheduler admits on memory, GPU slots and UIDs, and doesn't consult the GPU.
- **CPU:GPU ratios are chosen by hand in every framework.**

## Joint CPU+GPU
- **MARS** (code on GitHub at Afterglow231/MARS_preview): the paper claims GPU-CPU co-scheduling, but the README's admission controller uses KV blocks only, and a code search found no CPU-utilization logic. Bundles baselines: Autellix, InferCept, Continuum, CONCUR.
- **2607.22242:** CPU or GPU placement for tools; no code released.
- **Laptops:** only manual tricks (`--cpu-mask`, `nice`).

## Not implemented anywhere (the openings)
1. **Admission or scheduling that uses CPU/sandbox load and GPU KV/decode load together.** High confidence.
2. A server API meaning "tool pending, expected ~T s", used to decide keep, offload or prefetch. Exists only as RFCs. High confidence.
3. **Dynamic CPU:GPU ratio sizing** based on time spent waiting on CPU versus GPU. Medium-high confidence.
4. Prefetching KV timed to predicted tool completion. Planned in vLLM and Dynamo. High confidence.
5. **Single-machine or unified-memory co-scheduling** (dividing cores and bandwidth between tools and llama.cpp/MLX). Only manual flags exist. High confidence; **the most open area**.
6. Prioritizing tools by their effect on the critical path or GPU idleness. Medium confidence.

**Risks of overlap:** MARS (check its full code), ThunderAgent and prime-rl controllers, and the vLLM hint RFCs, which could land within months.

## Frontier-scale practice: DeepSeek DSec (arXiv 2609.22978, Sep 2026), PDF in papers/
- Sandboxes run on a **separate CPU cluster** (one production unit is about 160 nodes) that is decoupled from the preemptible GPU training pool. The agent harness and its tools run inside the sandbox or worker container, outside the GPU pool.
- "a sandbox often waits for the LLM to generate the next action, so CPU usage is sparse": about 90% of sandboxes use 5% or less of their requested CPU on average, so they **overcommit heavily** (800 microVMs or 3,200 containers per node). **Memory is the harder constraint.**
- CPU interference still matters at that density. With 50% best-effort co-located load, latency-sensitive per-step latency rises 45.2% without QoS and 17.3% with SCHED_IDLE plus core scheduling.
- Implication for us: at frontier scale the CPU/GPU problem is "solved" by disaggregation plus overcommit, so the open problem is **co-located** setups: a single GPU server, a workstation or a laptop, where the harness, sandboxes and model share one machine.
