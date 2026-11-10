# Subtopic 1: Agent-aware and program-aware LLM serving

| # | Short name | Title | Authors / venue | arXiv |
|---|---|---|---|---|
| 1 | **MARS** | Efficient, Adaptive Co-Scheduling for Heterogeneous Agentic Systems | Yifei Wang et al. (Duke), Apr 2026 | 2604.26963 |
| 2 | **TAO** | Tool-Aware Joint Scheduling for LLM-Based Agentic Serving | Shuhuai Li et al., Oct 2026 | 2610.37230 |
| 3 | Continuum | Multi-Turn LLM Agent Scheduling with KV Cache TTL | Hanchen Li et al., ICLR'26 | 2511.02230 |
| 4 | ThunderAgent | Simple, Fast and Program-Aware Agentic Inference System | Hao Kang et al., ICML'26 | 2602.13692 |
| 5 | Autellix | Efficient Serving Engine for LLM Agents as General Programs | M. Luo et al., 2025 | 2502.13965 |
| 6 | InferCept | Efficient Intercept Support for Augmented LLM Inference | Abhyankar et al., ICML'24 | 2402.01869 |
| 7 | **CPU-centric** | Agentic AI Execution: A CPU-Centric Perspective | Ritik Raj et al. (**GT**/Intel), 2025–26 | 2511.00739 |
| 8 | **Agora** | Architectural Implications of Agentic AI Workflows | Jirong Yang et al., Aug 2026 | 2608.04458 |
| 9 | Conveyor | Tool-aware LLM Serving with Tool Partial Execution | Y. Xu et al. (Duke), 2024 | 2406.00059 |
| 10 | KVFlow | Prefix Caching for LLM-Based Multi-Agent Workflows | Z. Pan et al., NeurIPS'25 | 2507.07400 |
| 11 | HexAGenT | Workflow- and Heterogeneity-Aware Agentic Serving | You Peng et al., May 2026 | 2605.16637 |
| 12 | Murakkab | Resource-Efficient Agentic Workflow Orchestration in Cloud | G. I. Chaudhry et al., OSDI'26 | 2508.18298 |
| 13 | Parrot | Serving LLM-based Applications with Semantic Variable | C. Lin et al., OSDI'24 | 2405.19888 |
| 14 | Teola/Ayo | End-to-End Optimization of LLM-based Applications | X. Tan et al., ASPLOS'25 | 2407.00326 |
| 15 | LLMCompiler | LLM Compiler for Parallel Function Calling | S. Kim et al., ICML'24 | 2312.04511 |
| + | SGLang | Efficient Execution of Structured LM Programs | L. Zheng et al., NeurIPS'24 | 2312.07104 |
| + | Pie | Programmable Serving System for Emerging LLM Apps | I. Gim et al., SOSP'25 | 2510.24051 |

## Closest to our idea. Read these first.
- **MARS**: a control plane does AIMD admission control with **both CPU-overload and KV limits**, and keeps KV during tool calls only when a warm resume pays off. Up to 1.87x faster task completion as the OpenHands backend. Limitations: a coarse CPU model (tool backlog plus a moving average of tool time, no core or sandbox model), a single node, and ReAct loops only.
- **CPU-centric (GT/Intel; Tushar Krishna's group?)**: COMB, CPU-aware overlapped micro-batching, and MAS, admission that distinguishes CPU-heavy from GPU-heavy requests. Tool processing is up to about 90% of latency.
- **Agora** (Azure production study): the CPU is often on the critical path and CPU/GPU capacity is left stranded. Agora borrows idle cores, oversubscribes GPU memory with prefetching, and pins cores by role.
- **TAO**: scores waiting sessions by how soon their tool results will be ready, by cache credit and by token footprint, then uses a dynamic program for admission and placement across GPUs. Tools run on distributed CPUs, but CPU contention isn't modeled.

## Gap (according to the search)
Most systems treat a tool call as a delay of known or predicted length, used only to decide what to do with the KV cache. MARS, COMB/MAS and Agora are the exceptions, but they use coarse CPU signals, run on a single node or a single datacenter tier, and assume ReAct loops. Nothing jointly optimizes batch formation, KV residency and CPU tool scheduling **across platforms**, and especially not on unified-memory laptops.
