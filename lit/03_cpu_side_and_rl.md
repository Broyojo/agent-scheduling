# Subtopic 3: Agent workload characterizations, CPU bottlenecks, and agentic RL rollouts

## Characterizations
| Short name | Title | Authors / venue | arXiv | Key numbers |
|---|---|---|---|---|
| **CPU-centric** | Agentic AI Execution: A CPU-Centric Perspective | R. Raj et al. (GT/Intel) | 2511.00739 | CPU tool time up to 88–90.6% of latency; CPU dynamic energy up to 44%; COMB 1.7x, MAS 2.37x |
| **TraceLab** | Characterizing Coding Agent Workloads for LLM Serving | Kan Zhu et al. (UW), Jun 2026 | 2606.30560 | 4.3K Claude Code/Codex sessions. Tool time 59.8% vs LLM 41.0%. Tool calls: median 0.3 s, mean 18.4 s, p99 3.6 min; calls over 1 min are 4% of calls but 85% of tool time. Prefix hit rate 95.7%, input:output 550:1 |
| Workload chars. | Agentic AI Workload Characterization | Y. Yuan et al., IISWC'26 | 2605.26297 | Local ~30B models: LLM 71–98%, tools 2–29%; context 50–80K tokens; 12–62 turns |
| **AgentCgroup** | Understanding and Controlling OS Resources of AI Agents | Y. Zheng et al., 2026 | 2602.09345 | OS execution 55–60% of latency; **memory limits concurrency**; tool spikes 15.4x peak-to-average |
| LLM→Agentic | Characterization and Implications for Serving Systems | C. Chang et al., Aug 2026 | 2608.15127 | Non-LLM work dominates in 5 of 10 apps; sandbox memory up to 28 GB |
| PASTE | Parallelizing Tool Execution and LLM Generation | Y. Sui et al., 2026 | 2603.18897 | Tools are about 60% of time on SWE-bench and 35–61% overall |
| **CPU slowdowns** | CPU-Induced Slowdowns in Multi-GPU LLM Inference | E. Chung, ... **Hyesoon Kim** (**GT**), IISWC'26 | 2603.22774 | Too few cores starve GPUs; enough cores cut TTFT 1.47–7.11x |
| Lu & Reda | Agentic CPU-GPU Scheduling for Heterogeneous AI Workloads | T. Lu, S. Reda, Jul 2026 | 2607.22242 | Places tools on CPU or GPU under a VRAM budget |

**Key point:** tool share depends on GPU speed. It is 2–29% with slow local models and 60–90% with fast hosted models. The faster the GPU, the more the CPU dominates. This is a nice framing for the cluster-to-laptop question.

## Agentic RL rollout systems (CPU environments, GPU generation)
| Short name | Authors / venue | arXiv | Notes |
|---|---|---|---|
| RollArt | W. Gao et al. (Alibaba ROLL) | 2512.22560 | Disaggregated: environments on CPU clusters, prefill and decode on different GPU types; 1.31–2.05x |
| SkyRL-Agent | S. Cao et al. (Berkeley) | 2511.16108 | Bounded queues overlap CPU sandbox and GPU stages; 1.55x |
| AReaL | W. Fu et al. | 2505.24298 | Fully asynchronous rollout/training |
| RollPacker | W. Gao et al., NSDI'26 | 2509.21009 | Long-tail rollout batching |
| ROSE | W. Gao et al., 2026 | 2605.06534 | Runs rollouts on borrowed serving GPUs |

## CPU:GPU provisioning ratio
No peer-reviewed derivation exists. Only industry claims, moving from about 1:4–1:8 toward 1:1–1:2.

## Gap (according to the search)
No work jointly schedules GPU decode and CPU tools using tool-duration models, or derives CPU:GPU ratios from them. Nothing spans the range from clusters down to laptops.
