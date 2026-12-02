"""Little's-law provisioning: predicted sandbox cores per GPU vs. the knee measured in core sweeps.

For each platform:
  X_max  = max agent steps/s the GPU can serve (from the batch scan, or the B=1/B=4 fit)
  W      = mean CPU-seconds per tool call for the coding mix (from toolbase)
  C*     = X_max * W  (busy sandbox cores at GPU saturation, by Little's law)
  knee   = fewest cores in the measured sweep reaching 90% of the best throughput
Usage: python -m analysis.provision results figures
"""
from __future__ import annotations

import json
import math
import os
import sys

MIX = {"read": 0.30, "grep": 0.25, "compile": 0.15, "test": 0.25, "build": 0.05}
OBS = {"read": 900, "grep": 120, "compile": 60, "test": 250, "build": 300}
GEN = 200 * math.exp(0.125)  # mean generated tokens per step (lognormal, sigma 0.5)

PLATFORMS = {  # label -> results subdir, prefill tok/s fallback
    "Apple M4": "m4",
    "RTX 4090": "pc4090",
    "A5000": "a5000",
    "A100": "a100",
    "GH200": "gh200",
}

# Single runs (not sweep summaries) that are also roofline points, per platform.
EXTRA_RUNS = {"gh200": ["sweep/vllm_n*.json", "coloc/disjoint_*.json"]}


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def ncpus(spec: str, smt_mod: int = 0) -> int:
    """Physical cores in a cpu list. smt_mod: hyperthread siblings are (i, i + smt_mod)."""
    cpus = set()
    for part in filter(None, (spec or "").split(",")):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return len({c % smt_mod for c in cpus}) if smt_mod else len(cpus)


# Hyperthread sibling numbering per host (checked via /sys/.../thread_siblings_list).
SMT_MOD = {"pc4090": 8, "a5000": 64}


def amax_from(res: str, sub: str) -> tuple[float | None, float | None, str]:
    """(max aggregate decode tok/s, prefill tok/s, source)."""
    bs = _load(f"{res}/{sub}/batchscan.json")
    inter = _load(f"{res}/{sub}/interference.json") or _load(f"{res}/{sub}/interference_disjoint.json")
    base = next((r for r in (inter or []) if r.get("tool") == "none"), None)
    prefill = base.get("prefill") if base else None
    if bs:
        return max(r["aggregate"] for r in bs), prefill, "batch scan"
    if base:
        a1, a4 = base["decode_B1"], 4 * base["decode_B4"]
        b0 = 4 * (a4 - a1) / (4 * a1 - a4) if 4 * a1 > a4 else 1e6
        return a1 * (1 + b0), prefill, "B1/B4 fit"
    return None, prefill, "none"


def cpu_s_per_step(res: str, sub: str) -> float | None:
    tb = _load(f"{res}/{sub}/toolbase.json")
    if not tb:
        return None
    return sum(w * tb[k]["median"] for k, w in MIX.items() if k in tb)


def knee(res: str, sub: str) -> dict | None:
    rows = _load(f"{res}/{sub}/sweep_ratio/summary.json")
    if not rows:
        return None
    best = {}
    for r in rows:
        c = ncpus(r["tool_cpus"], SMT_MOD.get(sub, 0))
        best[c] = max(best.get(c, 0), r["steps_per_min"])
    top = max(best.values())
    k = min(c for c, v in best.items() if v >= 0.9 * top)
    return {"knee_cores": k, "best_steps_per_min": top, "curve": sorted(best.items()), "max_cores_tested": max(best)}


def main(res="results", out="figures"):
    rows = []
    for label, sub in PLATFORMS.items():
        amax, prefill, src = amax_from(res, sub)
        w = cpu_s_per_step(res, sub)
        if amax is None or w is None:
            continue
        obs = sum(wt * OBS[k] for k, wt in MIX.items())
        kappa = amax / prefill if prefill else 0.0
        x = amax / (GEN + kappa * (obs + GEN))
        row = {"platform": label, "amax_tok_s": amax, "amax_source": src, "prefill_tok_s": prefill,
               "gpu_max_steps_per_s": x, "cpu_s_per_step": w, "cores_predicted": x * w}
        kn = knee(res, sub)
        if kn:
            row.update(kn)
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "curve"}))
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(f"{out}/provision.json", "w"), indent=1)
    plot(rows, out)
    roofline(res, out)


def plot(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plots import INK, INK2, POLICY_COLOR, _save

    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    xs = [0.05, 100]
    for w, ls in ((0.5, ":"), (2, "--"), (8, "-."), (32, "-")):
        ax.plot(xs, [x * w for x in xs], color=INK2, lw=1.2, ls=ls)
        ax.annotate(f"{w:g} CPU-s / tool call", (xs[1] * 0.55, xs[1] * 0.55 * w), color=INK2, fontsize=12,
                    ha="right", va="bottom", rotation=0)
    for r in rows:
        ax.plot(r["gpu_max_steps_per_s"], r["cores_predicted"], "o", ms=13, color=POLICY_COLOR["joint"])
        ax.annotate(f"{r['platform']}\n{r['cores_predicted']:.0f} cores" if r["cores_predicted"] >= 2 else f"{r['platform']}\n{r['cores_predicted']:.1f} cores",
                    (r["gpu_max_steps_per_s"], r["cores_predicted"]), xytext=(10, -4), textcoords="offset points",
                    color=INK, fontsize=13, va="top")
        if r.get("knee_cores"):
            lab = f"measured knee ≥{r['knee_cores']}" if r["knee_cores"] == r.get("max_cores_tested") else "measured knee"
            ax.plot(r["gpu_max_steps_per_s"], r["knee_cores"], "s", ms=12, mfc="none", mew=2.5, color=POLICY_COLOR["naive"])
    ax.plot([], [], "o", color=POLICY_COLOR["joint"], label="predicted (Little's law)")
    ax.plot([], [], "s", mfc="none", mew=2.5, color=POLICY_COLOR["naive"], label="measured knee (90% of max)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0.1, 3000)
    ax.set_xlabel("GPU capacity (agent steps / s)")
    ax.set_ylabel("sandbox cores needed per GPU")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, out, "provision_map")



def work_throughput(run_json: str, tb: dict) -> tuple[float, float, dict]:
    """(steps/s, work-weighted steps/s, completed-tool mix) for one run.

    Work-weighted throughput counts each completed step as W[tool] / E[W]. It equals steps/s in
    steady state but is not inflated when cheap tools cycle while expensive ones are still running.
    """
    d = json.load(open(run_json))
    a, b = d["config"]["warmup"], d["config"]["duration"]
    done = [r for r in d["steps"] if a <= r.get("t_t1", -1) <= b]
    mean_w = sum(w * tb[k]["median"] for k, w in MIX.items())
    work = sum(tb[r["tool"]]["median"] for r in done if r["tool"] in tb)
    mix = {}
    for r in done:
        mix[r["tool"]] = mix.get(r["tool"], 0) + 1
    return len(done) / (b - a), work / mean_w / (b - a), mix


def sweep_points(res: str, sub: str) -> list[dict]:
    """(cores, steps/s, work-weighted steps/s, policy, agents) from every measured sweep for a platform."""
    import glob

    tb = _load(f"{res}/{sub}/toolbase.json")
    pts = []
    for f in glob.glob(f"{res}/{sub}/sweep_*/summary.json"):
        if "invalid" in f or "short" in f or "oversub" in f:
            continue
        for r in json.load(open(f)):
            c = ncpus(r.get("tool_cpus"), SMT_MOD.get(sub, 0)) or (9 if sub == "m4" else None)  # M4: Docker VM, 10 cores, 1 reserved
            run = os.path.join(os.path.dirname(f), f"{r['policy']}_n{r['n_agents']}" + (f"_c{r['tool_cpus'].replace(',', '+')}" if r.get("tool_cpus") else "") + ".json")
            x, xw = r["steps_per_min"] / 60, None
            if tb and os.path.exists(run) and r.get("mix", "coding") == "coding":
                x, xw, _ = work_throughput(run, tb)
            if r.get("mix", "coding") != "coding":
                continue
            if c and x > 0:
                pts.append({"cores": c, "x": x, "xw": xw if xw is not None else x, "policy": r["policy"],
                            "n": r["n_agents"], "sweep": os.path.basename(os.path.dirname(f))})
    for g in EXTRA_RUNS.get(sub, []):
        for run in glob.glob(f"{res}/{sub}/{g}"):
            d = json.load(open(run))
            if d["config"].get("mix", "coding") != "coding" or not tb:
                continue
            x, xw, _ = work_throughput(run, tb)
            pts.append({"cores": ncpus(d["config"]["tool_cpus"]), "x": x, "xw": xw, "policy": d["config"]["policy"],
                        "n": d["config"]["n_agents"], "sweep": "extra"})
    return pts


def roofline(res="results", out="figures"):
    """Normalized agent roofline: x = cores / C*, y = throughput / X_max, all platforms on one plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis.plots import INK, INK2, POLICY_COLOR, _save

    prov = {r["platform"]: r for r in json.load(open(f"{out}/provision.json"))}
    marker = {"Apple M4": "o", "RTX 4090": "s", "A5000": "D", "A100": "^", "GH200": "v"}
    fig, ax = plt.subplots(figsize=(6.2, 6.6))
    ax.plot([0.01, 1, 100], [0.01, 1, 1], color=INK, lw=3)
    ax.annotate("CPU-bound", (0.011, 0.4), color=INK, fontsize=19, fontweight="bold")
    ax.annotate("GPU-\nbound", (26, 0.42), color=INK, fontsize=19, fontweight="bold")
    seen = set()
    for label, sub in PLATFORMS.items():
        p = prov.get(label)
        if not p:
            continue
        for q in sweep_points(res, sub):
            if q["policy"] not in POLICY_COLOR or q["sweep"].startswith("sweep_coloc"):
                continue
            key = (label, q["policy"])
            ax.plot(q["cores"] / p["cores_predicted"], q["xw"] / p["gpu_max_steps_per_s"], marker[label],
                    color=POLICY_COLOR[q["policy"]], ms=12, mfc="none" if q["policy"] != "joint" else POLICY_COLOR["joint"],
                    mew=2.5, alpha=0.9, label=None)
            seen.add(key)
    for label, m in marker.items():
        if any(k[0] == label for k in seen):
            ax.plot([], [], m, color=INK2, mfc="none", mew=2.5, ms=12, label=label.replace("Apple ", "").replace("RTX ", ""))
    for pol in ("joint", "naive", "static_cap", "kv_aimd"):
        if any(k[1] == pol for k in seen):
            ax.plot([], [], "o", color=POLICY_COLOR[pol], ms=12, label={"static_cap": "fixed cap", "kv_aimd": "KV-only"}.get(pol, pol))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 100)
    ax.set_ylim(0.005, 2)
    ax.set_xlabel("sandbox cores ÷ predicted need", fontsize=19)
    ax.set_ylabel("throughput ÷ GPU capacity", fontsize=19)
    ax.tick_params(labelsize=16)
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=15, handletextpad=0.2, columnspacing=0.8)
    _save(fig, out, "roofline")


if __name__ == "__main__":
    main(*sys.argv[1:])
