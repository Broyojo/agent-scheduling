# agent-scheduling

Scheduling agentic LLM workloads across CPUs and GPUs, from laptops to clusters.

An agent loop alternates a **GPU phase**, where the model generates the next action, with a **CPU phase**, where the harness and its tools run in a sandbox. Our thesis is that agent CPU work sits on the GPU's critical path, so it should be scheduled by its effect on GPU idle time rather than treated as a fixed delay or capped by hand. We test this across deployments:

| Deployment | Example | Coupling between CPU and GPU |
|---|---|---|
| Laptop, unified memory | local agent on an M2 Pro | shared cores, memory bandwidth and power |
| Single server, co-located | 8-GPU lab box | shared cores |
| Disaggregated | sandbox CPU cluster plus GPU pool (e.g. DeepSeek DSec) | the critical path only |

Scheduler knobs: agent admission, CPU priority for tool calls, core and bandwidth split (or overcommit), and KV retention during tool calls.

## Layout
- `lit/`: literature review notes (PDFs live locally in `papers/` and are not committed)
- `submission.md`: CS 7001 MP3 project info

CS 7001 Mini Project 3 (Georgia Tech), advised by Prof. Celine (Yingyan) Lin.
