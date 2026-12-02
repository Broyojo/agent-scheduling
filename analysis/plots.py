"""Poster figures from results/. Usage: python -m analysis.plots [results_dir] [out_dir]"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Categorical slots from the reference palette (light surface); color follows the policy everywhere.
# Georgia Tech brand palette (brand.gatech.edu): Navy, Gold, Dark Gold, Campanile.
POLICY_COLOR = {"joint": "#051E39", "naive": "#B39051", "static_cap": "#9C9A93", "kv_aimd": "#048A81"}
POLICY_LABEL = {"joint": "joint (ours)", "naive": "naive", "static_cap": "static tool cap", "kv_aimd": "KV-only AIMD"}
TOOL_COLOR = {"cpu": "#051E39", "membw": "#B39051", "test": "#048A81"}
TOOL_LABEL = {"cpu": "CPU-bound tool", "membw": "memory-bound tool", "test": "unit tests (numpy)"}
INK, INK2, GRID, SURF = "#051E39", "#4B4F54", "#E6E3DA", "#FFFFFF"

plt.rcParams.update(
    {
        "font.size": 17,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
        "savefig.facecolor": SURF,
        "lines.linewidth": 2,
        "lines.markersize": 8,
    }
)


def ncpus(spec: str) -> int:
    """'0-3,8' -> 5 (same as agentsched.run.ncpus, without its server deps)."""
    n = 0
    for part in filter(None, (spec or "").split(",")):
        lo, _, hi = part.partition("-")
        n += int(hi or lo) - int(lo) + 1
    return n


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def _label_end(ax, xs, ys, text, color):
    ax.annotate(text, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=11)
    ax.plot([], [], color=color)


def interference(files: dict[str, str], out: str):
    """Decode slowdown and tool slowdown vs number of concurrent tools, one panel per platform."""
    rows = {k: json.load(open(v)) for k, v in files.items() if os.path.exists(v)}
    if not rows:
        return
    ncol = 2
    nrow = (len(rows) + 1) // 2
    fig, grid = plt.subplots(nrow, ncol, figsize=(9.5, 3.1 * nrow + 0.6), squeeze=False, sharey=True)
    axes = [[grid[k // ncol][k % ncol] for k in range(len(rows))]]
    for j, (plat, rs) in enumerate(rows.items()):
        base = next(r for r in rs if r["tool"] == "none")
        for tool in TOOL_COLOR:
            pts = sorted((r for r in rs if r["tool"].split(":")[0] == tool), key=lambda r: r["k"])
            if not pts:
                continue
            ks = [0] + [r["k"] for r in pts]
            dec = [1.0] + [r["decode_B4"] / base["decode_B4"] for r in pts]
            axes[0][j].plot(ks, dec, marker="o", color=TOOL_COLOR[tool], label=TOOL_LABEL[tool])

        axes[0][j].set_title(plat, color=INK, fontsize=14)
        if j % ncol == 0:
            axes[0][j].set_ylabel("GPU decode speed\n(vs. no tools)")
        if j >= len(rows) - ncol:
            axes[0][j].set_xlabel("concurrent tools")
        axes[0][j].axhline(1, color=INK2, lw=1, ls="--")
        axes[0][j].set_ylim(0, 1.1)
        axes[0][j].xaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [plt.Line2D([], [], color=c, marker="o", label=TOOL_LABEL[t]) for t, c in TOOL_COLOR.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=14)
    fig.tight_layout()
    _save(fig, out, "interference")


def sweep(summary: str, out: str, name: str, title: str, x="n_agents"):
    if not os.path.exists(summary):
        return
    rows = json.load(open(summary))
    metrics = [("steps_per_min", "agent steps / min"), ("gpu_busy", "GPU busy fraction"), ("step_latency_mean", "mean step latency (s)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.4))
    for ax, (m, lab) in zip(axes, metrics):
        for pol in POLICY_COLOR:
            pts = sorted((r for r in rows if r["policy"] == pol and r.get(m) is not None), key=lambda r: r[x])
            if not pts:
                continue
            xs, ys = [r[x] for r in pts], [r[m] for r in pts]
            ax.plot(xs, ys, marker="o", color=POLICY_COLOR[pol], label=POLICY_LABEL[pol])
        ax.set_xlabel("concurrent agents")
        ax.set_ylabel(lab)
    axes[0].legend(frameon=False)
    fig.suptitle(title, color=INK)
    _save(fig, out, name)


def ratio(summary: str, out: str, name: str, title: str):
    """Throughput vs sandbox cores per GPU (one line per policy, one panel per agent count)."""
    if not os.path.exists(summary):
        return
    rows = json.load(open(summary))
    ns = sorted({r["n_agents"] for r in rows})
    fig, axes = plt.subplots(1, len(ns), figsize=(5.2 * len(ns), 4.4), squeeze=False)
    for ax, n in zip(axes[0], ns):
        for pol in POLICY_COLOR:
            pts = sorted(
                ((ncpus(r["tool_cpus"]), r["steps_per_min"]) for r in rows if r["policy"] == pol and r["n_agents"] == n)
            )
            if pts:
                ax.plot(*zip(*pts), marker="o", color=POLICY_COLOR[pol], label=POLICY_LABEL[pol])
        ax.set_title(f"{n} agents, 1 GPU", color=INK)
        ax.set_xlabel("sandbox CPU cores per GPU")
        ax.set_ylabel("agent steps / min")
        ax.set_xscale("log", base=2)
    axes[0][0].legend(frameon=False)
    fig.suptitle(title, color=INK)
    _save(fig, out, name)


def timeline(run_json: str, out: str, name: str, t0: float = 40, t1: float = 100):
    """GPU-busy intervals and running/queued tools over a 60 s window of one run."""
    if not os.path.exists(run_json):
        return
    d = json.load(open(run_json))
    fig, ax = plt.subplots(figsize=(10, 3))
    for s, e in d["busy"]:
        if e > t0 and s < t1:
            ax.axvspan(max(s, t0), min(e, t1), ymin=0.0, ymax=0.12, color=POLICY_COLOR["joint"], lw=0)
    c = [r for r in d["counts"] if t0 <= r[0] <= t1]
    ax.step([r[0] for r in c], [r[2] for r in c], where="post", color=POLICY_COLOR["naive"], label="tools running")
    ax.step([r[0] for r in c], [r[3] for r in c], where="post", color=INK2, label="tools queued")
    ax.set_xlabel("time (s)  —  blue band: GPU busy")
    ax.set_ylabel("tool processes")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"{d['config']['policy']}, {d['config']['n_agents']} agents", color=INK)
    _save(fig, out, name)


def sim_ratio(sim_json: str, out: str, measured: dict[str, str] | None = None):
    """Simulated throughput vs sandbox cores per GPU, with the Little's-law knee; measured points overlaid."""
    if not os.path.exists(sim_json):
        return
    d = json.load(open(sim_json))
    plats = [p for p in ("A100 disaggregated", "M4 (unified)") if any(r["platform"] == p for r in d["ratio"])]
    fig, axes = plt.subplots(1, len(plats), figsize=(6 * len(plats), 4.6), squeeze=False)
    for ax, plat in zip(axes[0], plats):
        for pol in ("naive", "static_cap", "joint"):
            pts = sorted((r["cores"], r["steps_per_s"] * 60) for r in d["ratio"] if r["platform"] == plat and r["policy"] == pol)
            if pts:
                ax.plot(*zip(*pts), marker="o", color=POLICY_COLOR[pol], label=POLICY_LABEL[pol] + " (sim)")
        knee = d["provisioning"][plat]["cores_needed"]
        ax.axvline(knee, color=INK2, ls="--", lw=1.5)
        ax.annotate(f"Little's law: {knee:.1f} cores", (knee, ax.get_ylim()[1] * 0.08), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=11)
        if measured and plat in measured and os.path.exists(measured[plat]):
            rows = json.load(open(measured[plat]))
            for pol in ("naive", "static_cap", "joint"):
                pts = sorted((ncpus(r["tool_cpus"]), r["steps_per_min"]) for r in rows if r["policy"] == pol and r["n_agents"] == max(x["n_agents"] for x in rows))
                if pts:
                    ax.plot(*zip(*pts), marker="s", ls="none", mfc="none", mew=2, color=POLICY_COLOR[pol])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("sandbox CPU cores per GPU")
        ax.set_ylabel("agent steps / min")
        ax.set_title(plat, color=INK)
    axes[0][0].legend(frameon=False, fontsize=11)
    _save(fig, out, "sim_ratio")


def provisioning(sim_json: str, out: str, extra: dict[str, float] | None = None):
    """Cores needed per GPU (Little's law) by platform: one horizontal bar each."""
    if not os.path.exists(sim_json):
        return
    d = json.load(open(sim_json))["provisioning"]
    items = {k: v["cores_needed"] for k, v in d.items() if "co-located" not in k}
    items.update(extra or {})
    names = list(items)
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(names) + 0.9))
    ax.barh(names, [items[n] for n in names], color=POLICY_COLOR["joint"], height=0.55)
    for i, n in enumerate(names):
        ax.text(items[n], i, f"  {items[n]:.1f}", va="center", color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("sandbox cores needed per GPU")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    _save(fig, out, "provisioning")


def policy_bars(scenarios: list[tuple[str, list[str], dict]], out: str, name: str = "policy_bars"):
    """Throughput per policy relative to naive, one group per scenario.

    scenarios: (label, [summary.json paths to average over], match-dict on summary rows)
    """
    import statistics

    groups = []
    for label, paths, match in scenarios:
        rows = []
        for pth in paths:
            for f in sorted(glob.glob(pth)):
                d = json.load(open(f))
                d = [dict(d["summary"], _seed=d["config"].get("seed"))] if isinstance(d, dict) else d  # run file or sweep summary
                rows += [r for r in d if all(r.get(k) == v for k, v in match.items())]
        vals = {}
        for r in rows:
            if r["steps_per_min"] > 0:
                vals.setdefault(r["policy"], []).append(r["steps_per_min"])
        seeds = {r.get("_seed") for r in rows}
        if None not in seeds and len(seeds) > 1:
            # Paired by seed (same workload): ratio to naive within each seed, then mean and min-max.
            nv = {r["_seed"]: r["steps_per_min"] for r in rows if r["policy"] == "naive"}
            ratios = {}
            for r in rows:
                if r["_seed"] in nv:
                    ratios.setdefault(r["policy"], []).append(r["steps_per_min"] / nv[r["_seed"]])
            groups.append((label, {k: statistics.mean(v) for k, v in ratios.items()},
                           {k: (min(v), max(v)) for k, v in ratios.items() if k != "naive"}))
            continue
        if "naive" in vals and "joint" in vals:
            base = statistics.mean(vals["naive"])
            groups.append((label, {k: statistics.mean(v) / base for k, v in vals.items()},
                           {k: (min(v) / base, max(v) / base) for k, v in vals.items() if len(v) > 1}))
    if not groups:
        return
    pols = [p for p in ("naive", "static_cap", "kv_aimd", "joint") if any(p in g for _, g, _ in groups)]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(groups) * len(pols) / 2 + 1.3))
    h = 0.8 / len(pols)
    for gi, (label, g, rng) in enumerate(groups):
        for pi, pol in enumerate(pols):
            if pol in g:
                y = gi + (pi - (len(pols) - 1) / 2) * h
                ax.barh(y, g[pol], height=h * 0.9, color=POLICY_COLOR[pol])
                x_txt = g[pol]
                if pol in rng:  # min-max over seeds
                    lo, hi = rng[pol]
                    ax.plot([lo, hi], [y, y], color=INK, lw=2, solid_capstyle="butt")
                    ax.plot([lo, lo], [y - h * 0.25, y + h * 0.25], color=INK, lw=2)
                    ax.plot([hi, hi], [y - h * 0.25, y + h * 0.25], color=INK, lw=2)
                    x_txt = max(x_txt, hi)
                ax.text(x_txt + 0.015, y, f"{g[pol]:.2f}x", va="center", fontsize=17, color=INK,
                        bbox=dict(facecolor=SURF, edgecolor="none", pad=0.5))
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups], fontsize=18)
    ax.axvline(1, color=INK2, lw=1, ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("agent steps / min, relative to naive")
    ax.set_xlim(0, max(max(list(g.values()) + [v[1] for v in r.values()]) for _, g, r in groups) * 1.15)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=POLICY_COLOR[p], label=POLICY_LABEL[p]) for p in pols], frameon=False,
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=len(pols), fontsize=17)
    _save(fig, out, name)


def engine_cpu(gh_dir: str, a100_dir: str, out: str):
    """Agent throughput vs cores given to the inference engine (sandbox cores fixed)."""
    pts = []
    for f in glob.glob(f"{gh_dir}/vllm_n*.json"):
        sm = json.load(open(f))["summary"]
        pts.append((int(re.search(r"vllm_n(\d+)", f).group(1)), sm["steps_per_min"], sm["decode_tok_s_per_stream"]))
    if not pts:
        return
    pts.sort()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs, ys, "o-", color=POLICY_COLOR["joint"], label="GH200 (48 sandbox cores)")
    a = []
    for n, f in ((4, "vllm_0-3.json"), (16, "vllm_76-91.json")):
        if os.path.exists(f"{a100_dir}/{f}"):
            a.append((n, json.load(open(f"{a100_dir}/{f}"))["summary"]["steps_per_min"]))
    if a:
        ax.plot([p[0] for p in a], [p[1] for p in a], "s--", color=POLICY_COLOR["naive"], label="A100 (64 sandbox cores)")
    tb = f"{gh_dir}/toolbase.json"
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(set(xs + [p[0] for p in a])))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, max(ys + [p[1] for p in a]) * 1.15)
    ax.set_xlabel("CPU cores given to the inference engine")
    ax.set_ylabel("agent steps / min")
    ax.legend(frameon=False, loc="lower right", fontsize=14)
    _save(fig, out, "engine_cpu")


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else "figures"
    interference(
        {
            "M4 · unified memory": f"{res}/m4/interference.json",
            "4090 · shared cores": f"{res}/pc4090/interference_overlap.json",
            "A100 · shared cores": f"{res}/a100/interference_overlap.json",
            "A100 · separate cores": f"{res}/a100/interference_disjoint.json",
        },
        out,
    )
    sweep(f"{res}/m4/sweep_coding/summary.json", out, "m4_coding", "Apple M4: coding-agent tools")
    sweep(f"{res}/m4/sweep_membw/summary.json", out, "m4_membw", "Apple M4: memory-heavy tools")
    sweep(f"{res}/pc4090/sweep_coloc/summary.json", out, "pc_coloc", "RTX 4090: sandboxes share vLLM's cores")
    ratio(f"{res}/pc4090/sweep_ratio/summary.json", out, "pc_ratio", "RTX 4090: sandbox cores per GPU")
    ratio(f"{res}/a5000/sweep_ratio/summary.json", out, "a5000_ratio", "A5000: sandbox cores per GPU")
    sweep(f"{res}/a100/sweep_coloc/summary.json", out, "a100_coloc", "A100: sandboxes share vLLM's cores")
    ratio(f"{res}/a100/sweep_ratio/summary.json", out, "a100_ratio", "A100: how many sandbox cores does a GPU need?")
    policy_bars(
        [
            ("A100, 64 sandbox cores\n128 agents", [f"{res}/a100/sweep_ratio/summary.json"], {"tool_cpus": "4-67"}),
            ("A100, tools share\nvLLM's cores", [f"{res}/a100/sweep_coloc/summary.json"], {}),
            ("GH200, tools share\nvLLM's cores (3 seeds)", [f"{res}/gh200/coloc/coloc_*_s*.json"], {}),
            ("4090, 1 sandbox core\n24 agents", [f"{res}/pc4090/sweep_ratio/summary.json"], {"tool_cpus": "1,9"}),
        ],
        out,
    )
    engine_cpu(f"{res}/gh200/sweep", f"{res}/a100/engine_cpu", out)
    sim_ratio(f"{res}/sim.json", out, {"A100 disaggregated": f"{res}/a100/sweep_ratio/summary.json"})
    provisioning(f"{res}/sim.json", out)
    for f in sorted(glob.glob(f"{res}/*/sweep_*/naive_n16*.json"))[:2] + sorted(glob.glob(f"{res}/*/sweep_*/joint_n16*.json"))[:2]:
        tag = f.replace(res + "/", "").replace("/", "_").replace(".json", "")
        timeline(f, out, f"timeline_{tag}")


if __name__ == "__main__":
    main()
