# Subtopic 4: Laptops and edge devices, on-device LLMs and agents on shared-memory SoCs

| # | Short name | Title | Authors / venue | arXiv / URL |
|---|---|---|---|---|
| 1 | Agent.xpu | Efficient Scheduling of Agentic LLM Workloads on Heterogeneous SoC | X. Wei et al. (PKU), 2025/26 | 2506.24045 |
| 2 | **EdgeAgent** | Orchestrating On-Device LLM inference for End-User Multi-Agent Systems on CPU-GPU Unified Memory | Y. Long et al., Oct 2026 | 2610.03394 |
| 3 | **PhaseGate** | Phase-Aware CPU Retrieval Scheduling for On-Device LLMs on Unified Memory | S. Yum, S. Kim, NeurIPS'26 workshop | 2610.04537 |
| 4 | SERENO | Taming Memory Bandwidth Contention in Mobile LLM Inference | T. Xin et al., OSDI'26 | usenix.org/system/files/osdi26-xin.pdf |
| 5 | HeRo | Adaptive Orchestration of Agentic RAG on Heterogeneous Mobile SoC | M. Li et al., DAC'26 | 2603.01661 |
| 6 | ConsumerBench | Benchmarking GenAI Applications on End-User Devices | Y. Gu et al., 2025 | 2506.17538 |
| 7 | HeteroLLM/HeteroInfer | Characterizing Mobile SoC for Heterogeneous LLM Inference | L. Chen et al., 2025 | 2501.14794 |
| 8 | EnerInfer | Energy-Aware On-Device LLM Inference | B. Zou et al., 2026 | 2606.23001 |
| 9 | llm.npu | Fast On-device LLM Inference with NPUs | D. Xu et al., ASPLOS'25 | 2407.05858 |
| 10 | PowerInfer-2 | Fast LLM Inference on a Smartphone | Z. Xue et al., 2024 | 2406.06282 |
| 11 | PowerInfer | Fast LLM Serving with a Consumer-grade GPU | Y. Song et al., SOSP'24 | 2312.12456 |
| 12 | Fiddler | CPU-GPU Orchestration for MoE Inference | K. Kamahori et al., ICLR'25 | 2402.07033 |
| 13 | TinyAgent | Function Calling at the Edge | L. E. Erdogan et al., EMNLP'24 demo | 2409.00608 |
| + | **Agentic CPU-GPU Sched.** | Agentic CPU-GPU Scheduling for Heterogeneous AI Workloads | Lu & Reda, 2026 | 2607.22242 |

## Closest to our idea. Read these first.
- **PhaseGate**: on M4, M2 and **M2 Pro** Macs, concurrent CPU retrieval workers greatly increase p95 GPU decode latency but barely affect prefill. Gating CPU concurrency by phase (4 workers during prefill, 1 during decode) gives 2x retrieval throughput with LLM latency within 1.25x. This is direct evidence of CPU-tool-to-GPU-decode interference on unified memory, measured on the same chip as your laptop.
- **EdgeAgent**: on an M4, uses unified-memory CPU+GPU tensor parallelism and speculative decoding. Its suspend-and-yield mechanism evicts agents stalled on tool calls, for a 1.77x speedup under high tool latency.
- **Agent.xpu**: schedules reactive and proactive LLM flows on CPU, iGPU and NPU, splitting prefill and decode across NPU and iGPU to reduce DDR contention. It does not model CPU tool execution.
- **Lu & Reda 2607.22242**: places agent tools on CPU or GPU under a VRAM budget on discrete GPUs over PCIe. Needs checking.

## Background
- SERENO: LLM inference on phones degrades foreground apps through DRAM latency spikes.
- HeteroInfer: GPU and NPU in parallel because one accelerator can't saturate bandwidth.
- PowerInfer, PowerInfer-2 and Fiddler use the CPU for inference, so CPU tools would compete with them directly.
- ConsumerBench is a useful evaluation methodology (SLOs, CPU/GPU utilization, bandwidth).

## Gap (according to the search)
Edge systems speed up the LLM itself or arbitrate between LLM flows and foreground apps, and assume CPU and bandwidth are free for inference. Only PhaseGate and EdgeAgent treat the agent's own CPU tools as co-scheduled jobs, both narrowly and only on Apple. No one has a unified scheduler covering generation and CPU tools under shared bandwidth, power and thermal budgets **across platform scales**. APU and Jetson contention has only informal blog measurements.
