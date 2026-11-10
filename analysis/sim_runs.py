"""Simulator experiments calibrated from measured results. Usage: python -m analysis.sim_runs [out.json]"""
from __future__ import annotations

import json
import sys

from agentsched.sim import Platform, cores_needed, cpu_seconds_per_step, gpu_max_steps_per_s, simulate

# Calibration from results/*/interference*.json and toolbase.json (tool CPU-seconds alone).
M4_TOOLS = {"read": (0.055, "light"), "grep": (0.45, "light"), "compile": (0.37, "cpu"), "test": (6.1, "cpu"), "build": (13.5, "cpu"), "membw": (1.5, "mem")}
A100_TOOLS = {"read": (0.004, "light"), "grep": (0.077, "light"), "compile": (0.43, "cpu"), "test": (22.25, "cpu"), "build": (44.0, "cpu"), "membw": (3.4, "mem")}

PLATFORMS = {
    "M4 (unified)": Platform("M4", r1=29.8, r4=19.7, prefill=370, tools=M4_TOOLS, coupling="membw"),
    "A100 disaggregated": Platform("A100", r1=137.3, r4=121.4, prefill=33615, tools=A100_TOOLS, coupling="none"),
    "A100 co-located": Platform("A100c", r1=137.3, r4=121.4, prefill=33615, tools=A100_TOOLS, coupling="cores"),
}


def main(out: str):
    res = {"provisioning": {}, "ratio": [], "agents": []}
    for name, p in PLATFORMS.items():
        res["provisioning"][name] = {
            "gpu_max_steps_per_s": gpu_max_steps_per_s(p),
            "cpu_s_per_step": cpu_seconds_per_step(p),
            "cores_needed": cores_needed(p),
        }
        print(name, res["provisioning"][name], flush=True)
    # Throughput vs sandbox cores per GPU, with enough agents to saturate.
    for name in ("A100 disaggregated", "M4 (unified)"):
        p = PLATFORMS[name]
        cs = [1, 2, 4, 8, 16, 32, 64, 128, 256] if "A100" in name else [0.5, 1, 2, 4, 8]
        n = 256 if "A100" in name else 16
        for c in cs:
            for pol in ("naive", "static_cap", "joint"):
                r = simulate(p, n, c, pol, horizon=1500, warmup=200)
                row = {"platform": name, "cores": c, "n_agents": n, "policy": pol, **r.__dict__}
                res["ratio"].append(row)
                print(json.dumps(row), flush=True)
    # Throughput vs agents at a fixed core budget.
    for name, c, ns, mixname in (
        ("M4 (unified)", 9, [1, 2, 4, 8, 16, 32], "coding"),
        ("M4 (unified)", 9, [1, 2, 4, 8, 16, 32], "membw"),
        ("A100 co-located", 8, [4, 8, 16, 32, 64, 128], "coding"),
        ("A100 disaggregated", 32, [4, 8, 16, 32, 64, 128, 256], "coding"),
    ):
        mix = {"membw": 1.0} if mixname == "membw" else None
        for n in ns:
            for pol in ("naive", "static_cap", "joint"):
                r = simulate(PLATFORMS[name], n, c, pol, mix=mix, horizon=1500, warmup=200)
                row = {"platform": name, "mix": mixname, "cores": c, "n_agents": n, "policy": pol, **r.__dict__}
                res["agents"].append(row)
                print(json.dumps(row), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/sim.json")
