# Subtopic 2: KV handling during tool calls, and overlapping tools with generation

| # | Short name | Title | Authors / venue | arXiv |
|---|---|---|---|---|
| 1 | InferCept | Efficient Intercept Support for Augmented LLM Inference | Abhyankar et al., ICML'24 | 2402.01869 |
| 2 | Continuum | Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live | H. Li et al., 2025 (on the ICLR'26 site) | 2511.02230 |
| 3 | Tokencake | KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications | Bian et al., 2025 | 2510.18586 |
| 4 | Conveyor | Efficient Tool-aware LLM Serving with Tool Partial Execution | Y. Xu et al., 2024 | 2406.00059 |
| 5 | PASTE | Parallelizing Tool Execution and LLM Generation for Low-Latency Agent Serving | Y. Sui et al., 2026 (MSR) | 2603.18897 |
| 6 | AsyncLM | Asynchronous LLM Function Calling | I. Gim et al., 2024 | 2412.07017 |
| 7 | Speculative Actions | A Lossless Framework for Faster Agentic Systems | N. Ye et al., ICLR'26 | 2510.04371 |
| 8 | Autellix | Efficient Serving Engine for LLM Agents as General Programs | M. Luo et al., 2025 | 2502.13965 |
| 9 | KVFlow | Efficient Prefix Caching for LLM-Based Multi-Agent Workflows | Z. Pan et al., NeurIPS'25 | 2507.07400 |
| 10 | CachedAttention | Cost-Efficient LLM Serving for Multi-turn Conversations | B. Gao et al., ATC'24 | 2403.19708 |
| 11 | Pensieve | Stateful LLM Serving with Pensieve | L. Yu et al., EuroSys'25 | 2312.05516 |
| 12 | LLMCompiler | An LLM Compiler for Parallel Function Calling | S. Kim et al., ICML'24 | 2312.04511 |
| 13 | AgentServeSim | Serving-System Simulation and Policy Search for LLM Agent Programs | R. H. Rajib et al., Jun 2026 | 2606.09613 |
| 14 | Agentic workload chars. | Agentic AI Workload Characteristics | Y. Yuan et al., May 2026 | 2605.26297 |

## What each paper does
- **InferCept** decides per request whether to keep, recompute or swap the KV cache during a tool call, based on how much it wastes. 1.6–2x throughput.
- **Continuum** keeps the KV cache pinned for a TTL based on reload cost and queueing delay, with program-level FCFS. Over 8x lower JCT on SWE-Bench, BFCL and OpenHands.
- **Tokencake** offloads a stalled agent's KV to CPU during a function call and prefetches it back; it also reserves GPU memory for critical-path agents. 47% lower latency than vLLM.
- **Conveyor** starts tools while the model is still decoding. Up to 38.8% lower latency.
- **PASTE** speculatively runs predicted tool calls while the model generates. 43–48% lower task time.
- **AsyncLM** runs function calls asynchronously with an interrupt mechanism. 1.6–5.4x lower latency.
- **Speculative Actions** has a fast model guess the next actions, which run in parallel. Up to 55% accuracy.
- **Autellix** schedules at the program level (PLAS/ATLAS). 4–15x throughput, but it evicts KV at the end of each turn.
- **KVFlow** evicts and prefetches using an agent step graph. 2.19x over SGLang HiCache.
- **CachedAttention and Pensieve** tier the multi-turn KV cache across GPU, DRAM and disk.
- **LLMCompiler** runs independent function calls in parallel at the application level.
- **AgentServeSim** simulates agent programs (under about 5.5% JCT error against vLLM) and searches KV/scheduling policies. **It may be useful as our simulator baseline.**
- **Workload characteristics** finds that with caching, runs are decode-dominated and rely on long-lived KV. The abstract gives no CPU/GPU time breakdown.

## Gap (according to the search)
These systems treat a tool call as an opaque delay. They tune the GPU side (keep, swap or recompute KV, TTL, prefetch) or hide latency on the CPU side (partial, async or speculative execution). **None schedules CPU tool workers as a limited resource alongside GPU memory and batch slots.** Speculative methods spend CPU with no cost model, and TTL/offload policies take tool duration as given even though CPU contention changes it. None looks at small, shared-memory platforms.

## Unverified leads
IntentKV (2606.09916), conversation-level disaggregation (2606.01839), SPORK (2607.03333), ToolSpec (2604.13519) and DualSpec.
