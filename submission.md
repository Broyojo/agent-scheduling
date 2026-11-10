# MP3a: Project Info Submission (paste into Canvas text entry)

Project title (working): Efficient Scheduling of Agentic LLM Workloads on CPUs and GPUs

Mini Project 3 advisor: Prof. Celine (Yingyan) Lin, School of Computer Science (ylin715@gatech.edu)

PhD advisor: Prof. Chao Zhang

---

# MP3 plan (working notes, not for submission)

## Deadlines (from Canvas; the description text gives different dates in places, so confirm in class)
- MP3a info submission: Oct 14, 5:00pm
- MP3b poster draft: Nov 9, 5:00pm. Peer review in class Nov 11; bring 5+ letter-size B&W printouts
- MP3c final poster: Dec 2, 5:00pm per Canvas (the description says Dec 9). Submit a PDF, then print 36x24 at the GT Library and present it at the final poster session
- MP3c rubric (24 pts): Design 8 (mostly images, little text, large fonts, white space), Content 8 (title, name, motivation, methods, contribution), Presentation 8 (elevator pitch, Q&A)

## Question
An agent loop alternates between GPU phases (prefill and decode) and CPU phases: tool calls, code execution, tests, retrieval, sandboxes. When it runs naively, the GPU sits idle during tool calls and the CPU sits idle during generation. How should we schedule many concurrent agents so that both resources stay busy and tasks finish fast, and how does the best policy change from a multi-GPU cluster to a single workstation to a laptop with unified memory?

## Plan
1. **Characterize.** Trace real agent runs, such as SWE-bench-style coding agents or our own Claude Code/OpenHands runs. Record each phase's duration, token counts, KV-cache size and CPU cores used. Output: GPU/CPU phase distributions and the idle-time breakdown.
2. **Model and simulate.** Build a discrete-event simulator of N agents on a machine with G GPUs, C cores and M memory, driven by the traces. Calibrate it against a small real setup (vLLM or SGLang plus a CPU tool pool).
3. **Policies to compare:**
   - Baseline FCFS continuous batching, with a tool pool that knows nothing about the agents.
   - KV-cache handling during a tool call: keep it, swap it to CPU memory, or drop it and recompute, chosen by predicted tool duration (InferCept-style).
   - Agent-level, program-aware priority (Autellix/Parrot-style), so that whole tasks finish rather than single requests.
   - Overlap scheduling: deliberately admit agents so that the number of agents in a GPU phase stays near the batch size the GPU saturates at, while the rest occupy the CPU.
   - CPU core partitioning between tool sandboxes and the inference server's own CPU work (tokenization, sampling, scheduling). This matters most on laptops.
   - Starting tools speculatively or early, from partial output (Conveyor-style).
4. **Platforms:**
   - Cluster: multi-GPU node, e.g. PACE/ICE H100 or the lab's server.
   - Workstation: one GPU and many cores.
   - Laptop: Apple Silicon unified memory with llama.cpp or MLX, where CPU and GPU share memory bandwidth.
5. **Metrics:** GPU and CPU utilization, end-to-end task latency (p50/p99), tasks/hour, $/task and J/task.
6. **Poster story:** a timeline figure showing idle gaps before and after scheduling, the utilization–latency frontier per platform, and a policy recommendation for each platform.

## Related work to check (verify the citations before use)
Parrot (OSDI'24), InferCept (ICML'24), Autellix (2025), Conveyor (2024), LLMCompiler (ICML'24), vLLM/PagedAttention, SGLang.

## Timeline
- Oct 14–21: confirm scope with Celine; collect traces
- Oct 21–Nov 2: simulator and baselines; first real-system calibration
- Nov 2–9: main policy results; poster draft
- Nov 11: peer review
- Nov 11–Dec 1: laptop and cluster experiments; revise the poster; print early
