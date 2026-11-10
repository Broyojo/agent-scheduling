"""Discrete-event model of N agents on one GPU plus C sandbox cores, calibrated from measurements.

GPU: processor sharing with aggregate token rate A(b) = A_max * b / (b + b0), split evenly
over the b in-flight requests. Prefill tokens cost `kappa` decode-token equivalents.
CPU: tools are processor-shared over C cores (each runs at min(1, C/k) of a core).
Coupling between them:
  none   disaggregated: tools never slow the GPU
  cores  co-located discrete GPU: tools on the inference cores starve the engine:
         GPU rate x 1 / (1 + gamma * k_tools / C)
  membw  unified memory: memory-heavy tools running during decode slow the GPU
         (x 1 / (1 + delta * m)) and run slower themselves (x 1 / (1 + eps))
Little's law gives the provisioning rule this model is checked against:
  busy sandbox cores = step throughput x CPU-seconds per tool call,
  so cores needed per GPU ~= X_gpu_max * E[W].
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field


@dataclass
class Platform:
    name: str
    r1: float  # decode tok/s, 1 stream
    r4: float  # decode tok/s per stream, 4 streams
    prefill: float  # prefill tok/s
    tools: dict[str, tuple[float, str]]  # tool -> (CPU-seconds alone, class)
    coupling: str = "none"
    gamma: float = 0.3
    delta: float = 0.27
    eps: float = 0.9

    def fit(self) -> tuple[float, float]:
        """A(b) = Amax b / (b + b0) through (1, r1) and (4, 4 r4)."""
        a1, a4 = self.r1, 4 * self.r4
        # a4 / a1 = 4 (1 + b0) / (4 + b0)  =>  b0 = 4 (a4 - a1) / (4 a1 - a4)
        b0 = 4 * (a4 - a1) / (4 * a1 - a4) if 4 * a1 > a4 else 1e6
        return a1 * (1 + b0), b0


MIX = {"read": 0.30, "grep": 0.25, "compile": 0.15, "test": 0.25, "build": 0.05}
OBS = {"read": 900, "grep": 120, "compile": 60, "test": 250, "build": 300, "cpu": 50, "membw": 50}


@dataclass
class Job:
    agent: int
    work: float  # remaining (tokens for GPU, cpu-seconds for tools)
    cls: str = ""
    name: str = ""
    t0: float = 0.0


@dataclass
class SimResult:
    steps_per_s: float
    gpu_busy: float
    mean_batch: float
    cpu_busy_cores: float
    step_latency: float
    gpu_util: float = 0.0  # achieved token rate / max token rate (batch-aware)
    active_agents: float = 0.0  # agents holding a live sandbox/KV at once
    extra: dict = field(default_factory=dict)


def simulate(
    p: Platform,
    n_agents: int,
    cores: float,
    policy: str = "naive",
    mix: dict[str, float] | None = None,
    gen_mean: float = 200,
    horizon: float = 3000.0,
    warmup: float = 300.0,
    seed: int = 0,
    tool_cap: int = 10,
) -> SimResult:
    rng = random.Random(seed)
    mix = mix or MIX
    amax, b0 = p.fit()
    kappa = amax / p.prefill
    names, weights = zip(*mix.items())
    exp_w = {k: p.tools[k][0] for k in names}

    t = 0.0
    gpu: dict[int, Job] = {}
    cpu_run: dict[int, Job] = {}
    cpu_q: list = []  # (prio, seq, Job)
    seq = 0
    admitted = n_agents if policy != "joint" else 2
    waiting: list[int] = []  # agents waiting for admission
    active = 0
    stats = dict(steps=0, busy=0.0, batch=0.0, cores=0.0, lat=0.0, util=0.0, active=0.0)
    step_start: dict[int, float] = {}
    last_ctrl = 0.0
    window = dict(busy=0.0, wait=0.0, nwait=0, t0=0.0, qsum=0.0, qn=0)

    def tool_limit() -> float:
        if policy == "naive":
            return math.inf
        if policy == "static_cap":
            return tool_cap
        return max(1, int(cores))

    def start_llm(a: int):
        g = max(30, min(800, rng.lognormvariate(math.log(gen_mean), 0.5)))
        name = rng.choices(names, weights)[0]
        prefill_tokens = OBS[name] + g
        gpu[a] = Job(a, g + kappa * prefill_tokens, name=name, t0=t)

    def admit():
        nonlocal active
        while waiting and active < admitted:
            a = waiting.pop(0)
            active += 1
            step_start[a] = t
            start_llm(a)

    def mem_running() -> int:
        return sum(1 for j in cpu_run.values() if j.cls == "mem")

    def dispatch():
        nonlocal seq
        lim = tool_limit()
        held = []
        while cpu_q and len(cpu_run) < lim:
            pr, s, j = heapq.heappop(cpu_q)
            if policy == "joint" and p.coupling == "membw" and j.cls == "mem" and gpu and mem_running() >= 1:
                held.append((pr, s, j))
                continue
            window["wait"] += t - j.t0
            window["nwait"] += 1
            j.t0 = t
            cpu_run[j.agent] = j
        for h in held:
            heapq.heappush(cpu_q, h)

    def rates():
        b = len(gpu)
        k = len(cpu_run)
        g = amax * b / (b + b0) if b else 0.0
        if p.coupling == "cores":
            g /= 1 + p.gamma * k / max(cores, 1)
        elif p.coupling == "membw" and b:
            g /= 1 + p.delta * mem_running()
        per_gpu = g / b if b else 0.0
        per_cpu = min(1.0, cores / k) if k else 0.0
        return per_gpu, per_cpu

    for a in range(n_agents):
        waiting.append(a)
    admit()

    while t < horizon:
        per_gpu, per_cpu = rates()
        # time to next completion
        dt = math.inf
        for j in gpu.values():
            dt = min(dt, j.work / per_gpu)
        for j in cpu_run.values():
            slow = 1 + p.eps if (p.coupling == "membw" and j.cls == "mem" and gpu) else 1.0
            dt = min(dt, j.work * slow / per_cpu)
        ctrl_dt = last_ctrl + 2.0 - t if policy == "joint" else math.inf
        dt = min(dt, ctrl_dt, horizon - t)
        # advance
        if t >= warmup:
            stats["busy"] += dt if gpu else 0.0
            stats["batch"] += dt * len(gpu)
            stats["util"] += dt * per_gpu * len(gpu) / amax
            stats["active"] += dt * active
            stats["cores"] += dt * min(len(cpu_run), cores)
        window["busy"] += dt if gpu else 0.0
        window["qsum"] += dt * len(cpu_q)
        window["qn"] += dt
        for j in gpu.values():
            j.work -= per_gpu * dt
        for j in cpu_run.values():
            slow = 1 + p.eps if (p.coupling == "membw" and j.cls == "mem" and gpu) else 1.0
            j.work -= per_cpu * dt / slow
        t += dt
        # completions
        for a, j in list(gpu.items()):
            if j.work <= 1e-9:
                del gpu[a]
                w, cls = p.tools[j.name]
                w *= rng.lognormvariate(0, 0.25)
                prio = exp_w[j.name] if policy == "joint" else 0.0
                seq += 1
                heapq.heappush(cpu_q, (prio, seq, Job(a, w, cls, j.name, t)))
        for a, j in list(cpu_run.items()):
            if j.work <= 1e-9:
                del cpu_run[a]
                active -= 1
                if t >= warmup:
                    stats["steps"] += 1
                    stats["lat"] += t - step_start[a]
                waiting.append(a)
        if policy == "joint" and t >= last_ctrl + 2.0 - 1e-9:
            # Keep the bottleneck saturated without overloading it: grow while tools never
            # queue (CPU has headroom), shrink only when more tools wait than there are cores.
            q = window["qsum"] / max(window["qn"], 1)
            step = max(1, int(admitted * 0.1))
            if q < 0.5:
                admitted = min(n_agents, admitted + step)
            elif q > max(1.0, cores):
                admitted = max(1, admitted - step)
            window.update(busy=0.0, wait=0.0, nwait=0, t0=t, qsum=0.0, qn=0)
            last_ctrl = t
        admit()
        dispatch()

    span = horizon - warmup
    n = max(stats["steps"], 1)
    return SimResult(
        steps_per_s=stats["steps"] / span,
        gpu_busy=stats["busy"] / span,
        mean_batch=stats["batch"] / span,
        cpu_busy_cores=stats["cores"] / span,
        step_latency=stats["lat"] / n,
        gpu_util=stats["util"] / span,
        active_agents=stats["active"] / span,
    )


def gpu_max_steps_per_s(p: Platform, gen_mean: float = 200, mix: dict[str, float] | None = None) -> float:
    """Step throughput when the GPU is the only bottleneck (large batch)."""
    mix = mix or MIX
    amax, _ = p.fit()
    kappa = amax / p.prefill
    obs = sum(w * OBS[k] for k, w in mix.items())
    g = gen_mean * math.exp(0.125)  # mean of the lognormal(log m, 0.5)
    return amax / (g + kappa * (obs + g))


def cpu_seconds_per_step(p: Platform, mix: dict[str, float] | None = None) -> float:
    mix = mix or MIX
    return sum(w * p.tools[k][0] for k, w in mix.items()) * math.exp(0.25**2 / 2)


def cores_needed(p: Platform, mix=None, gen_mean: float = 200) -> float:
    """Little's law: busy cores = throughput x CPU-seconds per step, at GPU saturation."""
    return gpu_max_steps_per_s(p, gen_mean, mix) * cpu_seconds_per_step(p, mix)
