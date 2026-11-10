# MP3 literature review: CPU+GPU scheduling for agentic LLM workloads

PDFs are in `../papers/` (48 papers; each title checked against its arXiv ID). The notes for each subtopic:
- `01_agent_aware_serving.md`: program-aware serving (MARS, TAO, Continuum, Autellix, ...)
- `02_kv_toolcall.md`: KV handling during tool calls and tool/generation overlap (InferCept, PASTE, ...)
- `03_cpu_side_and_rl.md`: workload characterizations, CPU bottlenecks, agentic RL rollouts
- `04_edge_unified_memory.md`: laptops and edge devices (PhaseGate, EdgeAgent, Agent.xpu, ...)
- `05_implementations.md`: what actually ships in vLLM, SGLang, Dynamo, llama.cpp and the RL frameworks

## Read first (closest prior work)
1. MARS (2604.26963): admission using CPU overload and KV. The code appears to use KV only.
2. CPU-centric agentic AI (2511.00739, GT/Intel): COMB and MAS schedulers; tools up to about 90% of latency.
3. PhaseGate (2610.04537): on an M2 Pro, CPU tools slow GPU decode through unified-memory bandwidth.
4. Agora (2608.04458): Azure production study; the CPU is on the critical path and capacity is stranded.
5. TraceLab (2606.30560): real Claude Code/Codex traces; tool time 60%, heavy-tailed.
6. EdgeAgent (2610.03394): on an M4, suspends agents waiting on tool calls.
7. Continuum (2511.02230) and InferCept (2402.01869): KV handling during tool calls.
8. CPU-induced slowdowns (2603.22774, GT, Hyesoon Kim): too few cores starve the GPU.

## Where the gap is
- Every system and paper reacts to **GPU/KV signals only**. The CPU is either a static cap or a coarse signal.
- **No CPU:GPU provisioning ratio has been derived** for agents (only industry claims, about 1:8 moving to 1:1–1:2).
- **Nothing spans platform scales.** Datacenter systems ignore laptops, and laptop papers (PhaseGate, EdgeAgent) are Apple-only and narrow.
- Tool share of time depends on GPU speed (2–29% with slow local models, 60–90% with fast hosted ones). The faster the GPU, the more the CPU dominates.
