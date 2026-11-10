"""CLI: agentsched {run,sweep,interference,toolbase}."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics

from . import harness, interference
from .tools import TOOLS, make_pool, parse


def ncpus(spec: str) -> int:
    """'0-3,8' -> 5."""
    n = 0
    for part in filter(None, spec.split(",")):
        lo, _, hi = part.partition("-")
        n += int(hi or lo) - int(lo) + 1
    return n


def _cfg(a) -> harness.Config:
    cores = a.cores or (ncpus(a.tool_cpus) if a.tool_cpus else (os.cpu_count() or 8))
    return harness.Config(
        cores=cores,
        server=a.server,
        n_agents=a.n,
        policy=a.policy,
        mix=a.mix,
        duration=a.duration,
        warmup=a.warmup,
        seed=a.seed,
        tool_cap=a.tool_cap,
        reserve_cores=a.reserve,
        gen_mean=a.gen_mean,
        sys_tokens=a.sys_tokens,
        backend=a.backend,
        model=a.model,
        sandbox=a.sandbox,
        tool_cpus=a.tool_cpus,
        out=a.out,
    )


async def toolbase(specs: list[str], reps: int, out: str, sandbox: str = "docker", cpus: str = ""):
    pool = make_pool(sandbox, 1, cpus or None, prefix="base")
    await pool.start()
    res = {}
    for s in specs:
        _, cmd, cls, _ = parse(s)
        await pool.exec(0, cmd)  # warm
        ds = [(await pool.exec(0, cmd))[0] for _ in range(reps)]
        res[s] = {"cls": cls, "median": statistics.median(ds), "min": min(ds), "max": max(ds)}
        print(s, res[s], flush=True)
    await pool.stop()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--server", default="http://127.0.0.1:8080")
        p.add_argument("--mix", default="coding")
        p.add_argument("--duration", type=float, default=180)
        p.add_argument("--warmup", type=float, default=20)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--tool-cap", type=int, default=10)
        p.add_argument("--reserve", type=int, default=1)
        p.add_argument("--gen-mean", type=int, default=200)
        p.add_argument("--sys-tokens", type=int, default=1500)
        p.add_argument("--backend", default="llamacpp")
        p.add_argument("--model", default="")
        p.add_argument("--sandbox", default="docker")
        p.add_argument("--tool-cpus", default="")
        p.add_argument("--cores", type=int, default=0, help="cores the scheduler assumes (default: os.cpu_count)")

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--policy", default="naive")
    p.add_argument("--out", default="results/run")

    p = sub.add_parser("sweep")
    common(p)
    p.add_argument("--ns", default="1,2,4,8,12,16")
    p.add_argument("--policies", default="naive,static_cap,kv_aimd,joint")
    p.add_argument("--cpu-sets", default="", help="semicolon-separated tool cpu lists to sweep, e.g. '0-3;0-7;0-15'")
    p.add_argument("--n-per-core", type=float, default=0, help="if set, agents = this x cores of each cpu set (overrides --ns)")
    p.add_argument("--outdir", default="results/sweep")

    p = sub.add_parser("interference")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--backend", default="llamacpp")
    p.add_argument("--model", default="")
    p.add_argument("--sandbox", default="docker")
    p.add_argument("--tool-cpus", default="")
    p.add_argument("--tools", default="cpu:60,membw:440,test")
    p.add_argument("--ks", default="0,1,2,4,8")
    p.add_argument("--bs", default="1,4")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--tool-secs", type=float, default=15)
    p.add_argument("--out", default="results/interference.json")

    p = sub.add_parser("batchscan")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--backend", default="llamacpp")
    p.add_argument("--model", default="")
    p.add_argument("--bs", default="1,4,16,64,128")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--out", default="results/batchscan.json")

    p = sub.add_parser("toolbase")
    p.add_argument("--sandbox", default="docker")
    p.add_argument("--tool-cpus", default="")
    p.add_argument("--tools", default=",".join(k for k in TOOLS if k not in ("cpu", "membw")) + ",cpu:60,membw:440")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out", default="results/toolbase.json")

    a = ap.parse_args()
    if a.cmd == "run":
        print(json.dumps(asyncio.run(harness.run(_cfg(a)))))
    elif a.cmd == "sweep":
        os.makedirs(a.outdir, exist_ok=True)
        rows = []
        for cs in (a.cpu_sets.split(";") if a.cpu_sets else [a.tool_cpus]):
            ns = [max(1, int(round(a.n_per_core * ncpus(cs))))] if a.n_per_core and cs else list(map(int, a.ns.split(",")))
            for n in ns:
                for pol in a.policies.split(","):
                    a.n, a.policy, a.tool_cpus = n, pol, cs
                    tag = f"_c{cs.replace(',', '+')}" if cs else ""
                    a.out = f"{a.outdir}/{pol}_n{n}{tag}"
                    s = asyncio.run(harness.run(_cfg(a)))
                    rows.append(s)
                    print(json.dumps(s), flush=True)
                    json.dump(rows, open(f"{a.outdir}/summary.json", "w"), indent=1)
    elif a.cmd == "interference":
        asyncio.run(
            interference.main(
                harness.Config(
                    server=a.server, backend=a.backend, model=a.model, sandbox=a.sandbox, tool_cpus=a.tool_cpus
                ),
                a.tools.split(","),
                list(map(int, a.ks.split(","))),
                list(map(int, a.bs.split(","))),
                a.reps,
                a.tool_secs,
                a.out,
            )
        )
    elif a.cmd == "batchscan":
        cfg = harness.Config(server=a.server, backend=a.backend, model=a.model)
        asyncio.run(interference.batchscan(cfg, list(map(int, a.bs.split(","))), a.n, a.out))
    elif a.cmd == "toolbase":
        asyncio.run(toolbase(a.tools.split(","), a.reps, a.out, a.sandbox, a.tool_cpus))


if __name__ == "__main__":
    main()
