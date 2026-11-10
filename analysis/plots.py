"""Poster figures from results/. Usage: python -m analysis.plots [results_dir] [out_dir]"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots from the reference palette (light surface); color follows the policy everywhere.
POLICY_COLOR = {"joint": "#2a78d6", "naive": "#eb6834", "static_cap": "#1baf7a", "kv_aimd": "#eda100"}
POLICY_LABEL = {"joint": "joint (ours)", "naive": "naive", "static_cap": "static tool cap", "kv_aimd": "KV-only AIMD"}
TOOL_COLOR = {"cpu": "#2a78d6", "membw": "#eb6834", "test": "#1baf7a"}
TOOL_LABEL = {"cpu": "CPU-bound tool", "membw": "memory-bound tool", "test": "unit tests (numpy)"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update(
    {
        "font.size": 13,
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


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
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
    fig, axes = plt.subplots(2, len(rows), figsize=(5.2 * len(rows), 8), squeeze=False)
    for j, (plat, rs) in enumerate(rows.items()):
        base = next(r for r in rs if r["tool"] == "none")
        for tool in TOOL_COLOR:
            pts = sorted((r for r in rs if r["tool"].split(":")[0] == tool), key=lambda r: r["k"])
            if not pts:
                continue
            ks = [0] + [r["k"] for r in pts]
            dec = [1.0] + [r["decode_B4"] / base["decode_B4"] for r in pts]
            axes[0][j].plot(ks, dec, marker="o", color=TOOL_COLOR[tool], label=TOOL_LABEL[tool])
            tk = [r["k"] for r in pts if r.get("tool_alone")]
            ts = [r["tool_with_llm"] / r["tool_alone"] for r in pts if r.get("tool_alone")]
            axes[1][j].plot(tk, ts, marker="o", color=TOOL_COLOR[tool], label=TOOL_LABEL[tool])
        axes[0][j].set_title(plat, color=INK)
        axes[0][j].set_ylabel("GPU decode speed\n(relative to no tools)")
        axes[1][j].set_ylabel("tool runtime with LLM running\n(relative to tool alone)")
        axes[1][j].set_xlabel("concurrent tool processes")
        axes[0][j].axhline(1, color=INK2, lw=1, ls="--")
        axes[1][j].axhline(1, color=INK2, lw=1, ls="--")
    axes[0][0].legend(frameon=False)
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
    from agentsched.run import ncpus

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


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else "figures"
    interference(
        {
            "Apple M4 (unified memory)": f"{res}/m4/interference.json",
            "A100 server, tools on vLLM's cores": f"{res}/a100/interference_overlap.json",
            "A100 server, tools on separate cores": f"{res}/a100/interference_disjoint.json",
        },
        out,
    )
    sweep(f"{res}/m4/sweep_coding/summary.json", out, "m4_coding", "Apple M4: coding-agent tools")
    sweep(f"{res}/m4/sweep_cpu/summary.json", out, "m4_cpu", "Apple M4: CPU-heavy tools, short actions")
    sweep(f"{res}/a100/sweep_coloc/summary.json", out, "a100_coloc", "A100: sandboxes share vLLM's cores")
    ratio(f"{res}/a100/sweep_ratio/summary.json", out, "a100_ratio", "A100: how many sandbox cores does a GPU need?")
    for f in sorted(glob.glob(f"{res}/*/sweep_*/naive_n16*.json"))[:2] + sorted(glob.glob(f"{res}/*/sweep_*/joint_n16*.json"))[:2]:
        tag = f.replace(res + "/", "").replace("/", "_").replace(".json", "")
        timeline(f, out, f"timeline_{tag}")


if __name__ == "__main__":
    main()
