"""E1: how much do concurrent CPU tools slow down GPU decode (and vice versa)?

For each tool kind T and background concurrency k, keep k sandboxes running T in a
loop, then measure:
  * decode tok/s per stream with B concurrent streams (GPU side)
  * prefill tok/s for one uncached prompt (GPU side)
  * tool runtime with and without concurrent LLM decode (CPU side)
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time

import httpx

from .harness import Config, llm_call
from .tools import make_pool, parse

VOCAB = (1000, 60000)


async def bg_loop(pool, i: int, cmd: str, stop: asyncio.Event, durs: list, tag: dict):
    while not stop.is_set():
        start_phase = tag["phase"]
        d, _ = await pool.exec(i, cmd)
        # Only runs that started and finished in the same phase count.
        if tag["phase"] == start_phase:
            durs.append((start_phase, d))


async def decode(client, cfg: Config, B: int, n: int, slot0: int, rng) -> list[float]:
    async def one(s):
        prompt = [rng.randint(*VOCAB) for _ in range(256)]
        _, t = await llm_call(client, cfg, prompt, n, s)
        return t["gen_n"] / (t["gen_ms"] / 1000)

    return await asyncio.gather(*(one(slot0 + s) for s in range(B)))


async def prefill(client, cfg: Config, n: int, slot: int, rng) -> float:
    prompt = [rng.randint(*VOCAB) for _ in range(n)]
    t0 = time.perf_counter()
    _, t = await llm_call(client, cfg, prompt, 1, slot)
    ms = t.get("prompt_ms") or (time.perf_counter() - t0) * 1000
    return n / (ms / 1000)


async def point(cfg: Config, spec: str, k: int, Bs: list[int], reps: int, tool_secs: float, rng) -> dict:
    name, cmd, cls, _ = parse(spec)
    pool = make_pool(cfg.sandbox, max(k, 1), cfg.tool_cpus or None, prefix="bg")
    if k:
        await pool.start()
    stop = asyncio.Event()
    durs: list = []
    tag = {"phase": "warm"}
    res = {"tool": spec, "cls": cls, "k": k}
    async with httpx.AsyncClient(timeout=600) as client:
        bg = [asyncio.create_task(bg_loop(pool, i, cmd, stop, durs, tag)) for i in range(k)]
        await asyncio.sleep(3 if k else 0)
        # Tool time with no LLM running.
        if k:
            tag["phase"] = "alone"
            t0 = time.perf_counter()
            # Run until every worker has finished at least two runs (bounded).
            while time.perf_counter() - t0 < max(tool_secs, 120):
                await asyncio.sleep(1)
                if time.perf_counter() - t0 >= tool_secs and sum(p == "alone" for p, _ in durs) >= 2 * k:
                    break
        # GPU throughput while the tools run.
        tag["phase"] = "with_llm"
        for B in Bs:
            vals = []
            for _ in range(reps):
                vals += await decode(client, cfg, B, 192, 0, rng)
            res[f"decode_B{B}"] = sum(vals) / len(vals)
        pf = [await prefill(client, cfg, 2048, 0, rng) for _ in range(reps)]
        res["prefill"] = sum(pf) / len(pf)
        # Keep the LLM busy until the tools have also completed runs under load.
        while k and sum(p == "with_llm" for p, _ in durs) < k:
            await decode(client, cfg, max(Bs), 192, 0, rng)
        stop.set()
        await asyncio.gather(*bg, return_exceptions=True)
    if k:
        await pool.stop()
        for ph in ("alone", "with_llm"):
            v = [d for p, d in durs if p == ph]
            res[f"tool_{ph}"] = sum(v) / len(v) if v else None
            res[f"tool_{ph}_n"] = len(v)
    return res


async def main(cfg: Config, specs: list[str], ks: list[int], Bs: list[int], reps: int, tool_secs: float, out: str):
    rng = random.Random(0)
    rows = []
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    base = await point(cfg, "cpu:1", 0, Bs, reps, tool_secs, rng)
    base["tool"] = "none"
    rows.append(base)
    print(json.dumps(base), flush=True)
    for spec in specs:
        for k in ks:
            if k == 0:
                continue
            r = await point(cfg, spec, k, Bs, reps, tool_secs, rng)
            rows.append(r)
            print(json.dumps(r), flush=True)
            with open(out, "w") as f:
                json.dump(rows, f, indent=1)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)


async def batchscan(cfg: Config, Bs: list[int], n: int, out: str):
    """Aggregate decode throughput vs batch size (no tools), to fit A(b) for the provisioning model."""
    rng = random.Random(1)
    rows = []
    async with httpx.AsyncClient(timeout=900, limits=httpx.Limits(max_connections=max(Bs) + 8)) as client:
        await decode(client, cfg, 2, 32, 0, rng)  # warm
        for B in Bs:
            t0 = time.perf_counter()
            per = await decode(client, cfg, B, n, 0, rng)
            wall = time.perf_counter() - t0
            rows.append({"B": B, "per_stream": sum(per) / len(per), "aggregate": B * n / wall})
            print(json.dumps(rows[-1]), flush=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
