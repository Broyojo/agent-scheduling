# Elevator pitch (about 90 s), plus the figure to point at for each beat

1. **Hook** (the agent loop diagram): "AI agents like Claude Code alternate between two things: the GPU thinks of the next action, then the CPU runs it: tests, shell commands, docker. Run one agent and each side sits idle half the time."
2. **Why it matters** (the 60% stat): "In real coding-agent traces, tool execution is about 60% of the time. So you run many agents at once to overlap them."
3. **The gap** (the '0 schedulers' stat): "But every serving system and RL framework we checked decides how many agents to run by looking only at GPU memory. CPU sandboxes get a fixed cap someone picked by hand."
4. **Our idea** (the thesis box): "Agent CPU work is on the GPU's critical path, so schedule it by its effect on GPU idle time. One scheduler covers laptops, single servers and disaggregated clusters; only the coupling between CPU and GPU changes."
5. **Key result** (the interference figure): "On a Mac with unified memory, cores aren't the problem. One memory-heavy tool slows GPU decode by 21% and runs twice as slow itself. On an A100 server ... [result]."
6. **Payoff** (sweep and ratio figures): "Our joint scheduler ... [result]. And we measure how many sandbox cores per GPU you actually need: ... [result]."
7. **Close** (takeaways table): "So the right policy depends on the machine: on a laptop, gate memory-heavy tools during decode; on servers, ...; on disaggregated clusters, overcommit sandboxes and prioritize the tools that unblock the GPU."

## Likely questions
- *How is this different from MARS, Continuum or InferCept?* They manage the GPU side (KV cache during tool calls), or use a coarse CPU signal on one platform. We schedule the CPU side by its GPU effect, across platforms. KV policies are orthogonal and plug in.
- *Doesn't DeepSeek just use a separate sandbox cluster?* Yes. At frontier scale the CPU is cheap and overcommitted, but slow sandbox steps still stall the GPU (their own data shows 45% step-latency inflation under co-location). Most people (labs, workstations, laptops) co-locate.
- *Why synthetic agents?* They give a controlled LLM-to-tool time ratio and real tool processes. Real SWE-bench traces are next.
