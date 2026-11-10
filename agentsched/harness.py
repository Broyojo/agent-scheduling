"""Closed-loop agent harness with pluggable CPU+GPU scheduling policies.

Each of N agents repeatedly runs a task of S steps. A step is:
  1. an LLM call to llama-server (GPU): the prompt is the agent's full history as
     token ids, so the server's prompt cache reuses the prefix, and the server
     generates G tokens;
  2. a tool call in the agent's own Docker sandbox (CPU), whose observation
     tokens are appended to the history.

Policies decide (a) how many agents may be inside a step at once (admission)
and (b) which queued tool calls run, and when (tool dispatch).
  naive      all agents admitted; every tool runs immediately
  static_cap all agents admitted; at most `tool_cap` tools at once, FIFO (what RL
             frameworks ship: a fixed sandbox semaphore)
  kv_aimd    AIMD admission on the server's KV-cache usage (prime-rl / ThunderAgent
             style); tools are uncapped
  joint      ours: tools capped at cores - reserve, shortest-expected-first;
             memory-bound tools gated while the GPU is decoding (unified memory);
             AIMD admission driven by GPU idleness and tool queueing delay
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import json
import math
import os
import random
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field

import httpx
import psutil

from .tools import make_pool, parse, sample_tool

VOCAB = (1000, 60000)  # token-id range for synthetic prompt and observation tokens


@dataclass
class Config:
    server: str = "http://127.0.0.1:8080"
    n_agents: int = 4
    policy: str = "naive"
    mix: str = "coding"
    duration: float = 180.0
    warmup: float = 20.0
    steps_per_task: int = 10
    sys_tokens: int = 1500
    max_ctx: int = 8000  # start a new task before an agent's context outgrows its server slot
    gen_mean: int = 200
    seed: int = 0
    tool_cap: int = 10
    reserve_cores: int = 1
    mem_cap_during_decode: int = 1
    backend: str = "llamacpp"  # llamacpp | vllm
    model: str = ""  # served model name (vllm)
    sandbox: str = "docker"  # docker | process
    tool_cpus: str = ""  # cpu list for process sandboxes, e.g. "0-15"
    unified_memory: bool = sys.platform == "darwin"  # CPU and GPU share DRAM bandwidth
    cores: int = field(default_factory=lambda: os.cpu_count() or 8)
    out: str = "results/run"


class Monitor:
    """GPU busy (any LLM request in flight) and host CPU utilization timelines."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.inflight = 0
        self.busy_since: float | None = None
        self.busy_intervals: list[tuple[float, float]] = []
        self.cpu: list[tuple[float, float]] = []
        self.counts: list[tuple[float, int, int, int, int]] = []  # t, llm, tools_run, tools_q, admitted
        self._stop = threading.Event()
        self.on_gpu_change = None

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def llm_begin(self):
        if self.inflight == 0:
            self.busy_since = self.now()
            if self.on_gpu_change:
                self.on_gpu_change()
        self.inflight += 1

    def llm_end(self):
        self.inflight -= 1
        if self.inflight == 0:
            self.busy_intervals.append((self.busy_since, self.now()))
            self.busy_since = None
            if self.on_gpu_change:
                self.on_gpu_change()

    def busy_frac(self, a: float, b: float) -> float:
        iv = list(self.busy_intervals)
        if self.busy_since is not None:
            iv.append((self.busy_since, self.now()))
        tot = sum(max(0.0, min(e, b) - max(s, a)) for s, e in iv)
        return tot / max(1e-9, b - a)

    def _cpu_loop(self):
        psutil.cpu_percent(interval=None)
        while not self._stop.wait(0.5):
            self.cpu.append((self.now(), psutil.cpu_percent(interval=None)))

    def start(self):
        threading.Thread(target=self._cpu_loop, daemon=True).start()

    def stop(self):
        self._stop.set()


class ToolDispatcher:
    """Admits queued tool calls according to the policy."""

    def __init__(self, cfg: Config, mon: Monitor):
        self.cfg, self.mon = cfg, mon
        p = cfg.policy
        if p in ("naive", "kv_aimd"):
            self.limit = math.inf
        elif p == "static_cap":
            self.limit = cfg.tool_cap
        else:
            self.limit = max(1, cfg.cores - cfg.reserve_cores)
        self.sjf = p == "joint"
        self.gate_mem = p == "joint" and cfg.unified_memory
        self.running = 0
        self.mem_running = 0
        self.heap: list = []
        self.seq = itertools.count()
        self.ewma: dict[str, float] = {}
        self.waits: list[tuple[float, float]] = []  # (t, queue wait)
        mon.on_gpu_change = self._kick

    def _ok(self, cls: str) -> bool:
        if self.running >= self.limit:
            return False
        if self.gate_mem and cls == "mem" and self.mon.inflight > 0:
            return self.mem_running < self.cfg.mem_cap_during_decode
        return True

    def _kick(self):
        # Start every queued tool that is now allowed, in priority order.
        skipped = []
        while self.heap:
            item = heapq.heappop(self.heap)
            _, _, cls, fut = item
            if fut.done():
                continue
            if self._ok(cls):
                self.running += 1
                self.mem_running += cls == "mem"
                fut.set_result(None)
            else:
                skipped.append(item)
                if self.running >= self.limit:
                    break
        for it in skipped:
            heapq.heappush(self.heap, it)

    async def acquire(self, name: str, cls: str) -> float:
        t = self.mon.now()
        prio = self.ewma.get(name, 1.0) if self.sjf else 0.0
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self.heap, (prio, next(self.seq), cls, fut))
        self._kick()
        await fut
        w = self.mon.now() - t
        self.waits.append((self.mon.now(), w))
        return w

    def release(self, name: str, cls: str, dur: float):
        self.running -= 1
        self.mem_running -= cls == "mem"
        self.ewma[name] = 0.7 * self.ewma.get(name, dur) + 0.3 * dur
        self._kick()

    def queued(self) -> int:
        return sum(1 for *_, f in self.heap if not f.done())


class Admission:
    """Limits how many agents can be inside a step at once."""

    def __init__(self, cfg: Config, mon: Monitor, disp: ToolDispatcher, client: httpx.AsyncClient):
        self.cfg, self.mon, self.disp, self.client = cfg, mon, disp, client
        self.adaptive = cfg.policy in ("kv_aimd", "joint")
        self.limit = 2 if self.adaptive else cfg.n_agents
        self.active = 0
        self.cond = asyncio.Condition()
        self.trace: list[tuple[float, int]] = []

    async def enter(self):
        async with self.cond:
            await self.cond.wait_for(lambda: self.active < self.limit)
            self.active += 1

    async def leave(self):
        async with self.cond:
            self.active -= 1
            self.cond.notify_all()

    async def _kv_usage(self) -> float:
        try:
            r = await self.client.get(f"{self.cfg.server}/metrics", timeout=2)
            m = re.search(
                r"^(?:llamacpp:kv_cache_usage_ratio|vllm:(?:gpu_)?(?:kv_)?cache_usage_perc)(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
                r.text,
                re.M,
            )
            return float(m.group(1)) if m else 0.0
        except Exception:
            return 0.0

    async def control_loop(self, stop: asyncio.Event):
        period = 2.0
        while not stop.is_set():
            await asyncio.sleep(period)
            n = self.cfg.n_agents
            if self.cfg.policy == "kv_aimd":
                u = await self._kv_usage()
                self.limit = min(n, self.limit + 1) if u < 0.7 else max(1, int(self.limit * 0.5))
            elif self.cfg.policy == "joint":
                # Keep the bottleneck saturated without overloading it: grow while tools never
                # queue (CPU has headroom), shrink only when more tools wait than there are cores.
                t = self.mon.now()
                qs = [c[3] for c in self.mon.counts if c[0] > t - period]
                q = sum(qs) / len(qs) if qs else 0.0
                step = max(1, int(self.limit * 0.1))
                if q < 0.5:
                    self.limit = min(n, self.limit + step)
                elif q > max(1.0, self.cfg.cores):
                    self.limit = max(1, self.limit - step)
            self.trace.append((self.mon.now(), self.limit))
            async with self.cond:
                self.cond.notify_all()


async def llm_call(client: httpx.AsyncClient, cfg: Config, hist: list[int], n_gen: int, slot: int):
    """One generation step. Returns (generated token ids, timing fields)."""
    if cfg.backend == "llamacpp":
        r = await client.post(
            f"{cfg.server}/completion",
            json={
                "prompt": hist,
                "n_predict": n_gen,
                "ignore_eos": True,
                "cache_prompt": True,
                "id_slot": slot,
                "temperature": 0.8,
                "return_tokens": True,
            },
            timeout=600,
        )
        j = r.json()
        tm = j.get("timings", {})
        return j.get("tokens"), {
            "prompt_n": tm.get("prompt_n"),
            "prompt_ms": tm.get("prompt_ms"),
            "gen_n": tm.get("predicted_n"),
            "gen_ms": tm.get("predicted_ms"),
            "cache_n": tm.get("cache_n"),
        }
    # vLLM OpenAI-compatible completions; prefix caching does the reuse.
    t0 = time.perf_counter()
    r = await client.post(
        f"{cfg.server}/v1/completions",
        json={
            "model": cfg.model,
            "prompt": hist,
            "max_tokens": n_gen,
            "min_tokens": n_gen,
            "ignore_eos": True,
            "temperature": 0.8,
            "return_token_ids": True,
        },
        timeout=600,
    )
    dt = (time.perf_counter() - t0) * 1000
    j = r.json()
    ch = (j.get("choices") or [{}])[0]
    toks = ch.get("token_ids")
    u = j.get("usage") or {}
    det = u.get("prompt_tokens_details") or {}
    return toks, {
        "prompt_n": u.get("prompt_tokens"),
        "cache_n": det.get("cached_tokens"),
        "gen_n": u.get("completion_tokens"),
        "gen_ms": dt,  # end-to-end, includes prefill
    }


async def agent(i: int, cfg: Config, client, mon, disp, adm, pool, rng, log, stop):
    task = 0
    while not stop.is_set():
        hist = [rng.randint(*VOCAB) for _ in range(cfg.sys_tokens)]
        for step in range(cfg.steps_per_task):
            if stop.is_set():
                return
            rec = {"agent": i, "task": task, "step": step}
            t_adm = mon.now()
            await adm.enter()
            try:
                rec["t_admit_wait"] = mon.now() - t_adm
                n_gen = max(30, min(800, int(rng.lognormvariate(math.log(cfg.gen_mean), 0.5))))
                if len(hist) + n_gen > cfg.max_ctx:
                    break
                rec["t_llm0"] = mon.now()
                mon.llm_begin()
                try:
                    toks, tm = await llm_call(client, cfg, hist, n_gen, i)
                finally:
                    mon.llm_end()
                rec["t_llm1"] = mon.now()
                rec.update(tm)
                hist += toks or [rng.randint(*VOCAB) for _ in range(n_gen)]

                spec = sample_tool(cfg.mix, rng)
                name, cmd, cls, obs = parse(spec)
                rec.update(tool=name, cls=cls)
                rec["t_tq"] = mon.now()
                rec["tool_wait"] = await disp.acquire(name, cls)
                rec["t_t0"] = mon.now()
                try:
                    dur, rc = await pool.exec(i, cmd)
                finally:
                    disp.release(name, cls, mon.now() - rec["t_t0"])
                rec["t_t1"] = mon.now()
                rec["tool_rc"] = rc
                hist += [rng.randint(*VOCAB) for _ in range(obs)]
            finally:
                await adm.leave()
            log.append(rec)
        task += 1


async def sampler(mon: Monitor, disp: ToolDispatcher, adm: Admission, stop: asyncio.Event):
    while not stop.is_set():
        mon.counts.append((mon.now(), mon.inflight, disp.running, disp.queued(), adm.limit))
        await asyncio.sleep(0.25)


async def run(cfg: Config) -> dict:
    rng = random.Random(cfg.seed)
    mon = Monitor()
    disp = ToolDispatcher(cfg, mon)
    pool = make_pool(cfg.sandbox, cfg.n_agents, cfg.tool_cpus or None)
    await pool.start()
    log: list[dict] = []
    stop = asyncio.Event()
    limits = httpx.Limits(max_connections=cfg.n_agents + 8)
    async with httpx.AsyncClient(limits=limits) as client:
        # Clear any slot state left by the previous run.
        for s in range(cfg.n_agents if cfg.backend == "llamacpp" else 0):
            try:
                await client.post(f"{cfg.server}/slots/{s}?action=erase", timeout=10)
            except Exception:
                pass
        adm = Admission(cfg, mon, disp, client)
        mon.t0 = time.perf_counter()
        mon.start()
        tasks = [
            asyncio.create_task(agent(i, cfg, client, mon, disp, adm, pool, random.Random(cfg.seed * 1000 + i), log, stop))
            for i in range(cfg.n_agents)
        ]
        bg = [asyncio.create_task(adm.control_loop(stop)), asyncio.create_task(sampler(mon, disp, adm, stop))]
        await asyncio.sleep(cfg.duration)
        stop.set()
        for t in tasks + bg:
            t.cancel()
        await asyncio.gather(*tasks, *bg, return_exceptions=True)
    mon.stop()
    await pool.stop()
    summ = summarize(cfg, mon, disp, log)
    os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
    with open(cfg.out + ".json", "w") as f:
        json.dump(
            {
                "config": asdict(cfg),
                "summary": summ,
                "steps": log,
                "busy": mon.busy_intervals,
                "cpu": mon.cpu,
                "counts": mon.counts,
                "admission": adm.trace,
            },
            f,
        )
    return summ


def summarize(cfg: Config, mon: Monitor, disp: ToolDispatcher, log: list[dict]) -> dict:
    a, b = cfg.warmup, cfg.duration
    win = b - a
    done = [r for r in log if a <= r.get("t_t1", -1) <= b]
    gen = sum(r.get("gen_n") or 0 for r in done)
    cpu = [c for t, c in mon.cpu if a <= t <= b]
    dec = [r["gen_n"] / (r["gen_ms"] / 1000) for r in done if r.get("gen_ms")]
    tools: dict[str, list[float]] = {}
    for r in done:
        tools.setdefault(r["tool"], []).append(r["t_t1"] - r["t_t0"])
    step_lat = [r["t_t1"] - r["t_llm0"] + r.get("t_admit_wait", 0) for r in done]
    return {
        "policy": cfg.policy,
        "n_agents": cfg.n_agents,
        "tool_cpus": cfg.tool_cpus,
        "mix": cfg.mix,
        "steps": len(done),
        "steps_per_min": 60 * len(done) / win,
        "gen_tok_per_s": gen / win,
        "gpu_busy": mon.busy_frac(a, b),
        "cpu_util": sum(cpu) / len(cpu) if cpu else None,
        "decode_tok_s_per_stream": sum(dec) / len(dec) if dec else None,
        "tool_time_mean": {k: sum(v) / len(v) for k, v in tools.items()},
        "tool_wait_mean": sum(r["tool_wait"] for r in done) / len(done) if done else None,
        "admit_wait_mean": sum(r.get("t_admit_wait", 0) for r in done) / len(done) if done else None,
        "step_latency_mean": sum(step_lat) / len(step_lat) if step_lat else None,
        "prompt_tokens_mean": sum(r.get("prompt_n") or 0 for r in done) / len(done) if done else None,
    }
