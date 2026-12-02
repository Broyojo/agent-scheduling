"""Tool catalogue and sandbox backends (Docker containers or pinned local processes)."""
from __future__ import annotations

import asyncio
import os
import random
import sys
import sysconfig
import time

IMAGE = "agentsched-sandbox"

# name -> (shell command template, class, observation tokens fed back to the model).
# {PY} is the stdlib directory, {PYBIN} the interpreter, {WORK} the synthetic kernel script.
# The class is what a scheduler can know ahead of time: "light" is short I/O,
# "cpu" is core-bound, "mem" streams memory and contends with GPU decode on
# unified memory.
_DIRS = "email json http xml asyncio unittest multiprocessing concurrent logging importlib"
TOOLS: dict[str, tuple[str, str, int]] = {
    "read": ("cat {PY}/json/decoder.py {PY}/json/encoder.py", "light", 900),
    "grep": ("grep -rn 'import' {PY} | wc -l", "light", 120),
    "compile": ("cd {PY} && {PYBIN} -m compileall -f -q -d /tmp " + _DIRS, "cpu", 60),
    # numpy test suites measured as CPU-bound on the M4 (-3% decode at k=1), not bandwidth-bound.
    "test": ("cd /tmp && {PYBIN} -m pytest -q -p no:cacheprovider --pyargs numpy.linalg 2>&1 | tail -3", "cpu", 250),
    "build": (
        "cd /tmp && {PYBIN} -m pytest -q -p no:cacheprovider --pyargs numpy.linalg numpy.fft numpy.polynomial "
        "numpy.random numpy.ma 2>&1 | tail -3",
        "cpu",
        300,
    ),
    "cpu": ("{PYBIN} {WORK} cpu {n}", "cpu", 50),
    "membw": ("{PYBIN} {WORK} membw {n}", "mem", 50),
}

# Tool mixes, as (tool[:arg], weight).
MIXES: dict[str, list[tuple[str, float]]] = {
    # Coding-agent-like: mostly short reads and greps, sometimes tests or a build (heavy tail).
    "coding": [("read", 0.30), ("grep", 0.25), ("compile", 0.15), ("test", 0.25), ("build", 0.05)],
    "cpu": [("cpu:60", 1.0)],
    "membw": [("membw:440", 1.0)],
    "light": [("read", 0.5), ("grep", 0.5)],
}


def parse(spec: str) -> tuple[str, str, str, int]:
    """'cpu:6' -> (name, command template with {n} filled in, class, obs_tokens)."""
    name, _, arg = spec.partition(":")
    cmd, cls, obs = TOOLS[name]
    return name, cmd.replace("{n}", arg or "1"), cls, obs


def sample_tool(mix: str, rng: random.Random) -> str:
    specs, weights = zip(*MIXES[mix])
    return rng.choices(specs, weights=weights)[0]


async def _sh(*args: str) -> tuple[int, bytes]:
    p = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await p.communicate()
    return p.returncode, out


class SandboxPool:
    """One long-lived Docker container per agent, like a per-rollout sandbox."""

    VARS = {"PY": "/usr/local/lib/python3.12", "PYBIN": "python3", "WORK": "/opt/work.py"}

    def __init__(self, n: int, prefix: str = "sb"):
        self.names = [f"{prefix}-{i}" for i in range(n)]

    async def start(self) -> None:
        await self.stop()
        await asyncio.gather(*(_sh("docker", "run", "-d", "--rm", "--name", n, IMAGE) for n in self.names))

    async def stop(self) -> None:
        await asyncio.gather(*(_sh("docker", "rm", "-f", n) for n in self.names))

    async def exec(self, i: int, cmd: str) -> tuple[float, int]:
        cmd = cmd.format(**self.VARS)
        t0 = time.perf_counter()
        rc, _ = await _sh("docker", "exec", self.names[i], "sh", "-c", cmd)
        return time.perf_counter() - t0, rc


class ProcessPool:
    """Tools as plain subprocesses, optionally pinned to a CPU set (Linux taskset).

    Used inside Kubernetes pods (no Docker) and for CPU:GPU ratio sweeps, where
    `cpus` is the set of cores the sandboxes may use.
    """

    def __init__(self, n: int, cpus: str | None = None, prefix: str = "sb"):
        self.n, self.cpus = n, cpus
        here = os.path.dirname(os.path.abspath(__file__))
        self.vars = {
            # AGENTSCHED_STDLIB: a local stdlib copy, for hosts where the interpreter's lib dir
            # also holds site-packages or sits on a network filesystem.
            "PY": os.environ.get("AGENTSCHED_STDLIB") or sysconfig.get_paths()["stdlib"],
            "PYBIN": sys.executable,
            "WORK": os.path.join(here, "..", "sandbox", "work.py"),
        }
        self.env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.nice = int(os.environ.get("AGENTSCHED_NICE", "0"))

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def exec(self, i: int, cmd: str) -> tuple[float, int]:
        cmd = cmd.format(**self.vars)
        argv = ["sh", "-c", cmd]
        if self.nice:
            argv = ["nice", "-n", str(self.nice)] + argv  # yield to other users on shared hosts
        if self.cpus:
            argv = ["taskset", "-c", self.cpus] + argv
        t0 = time.perf_counter()
        p = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, env=self.env
        )
        rc = await p.wait()
        return time.perf_counter() - t0, rc


def make_pool(kind: str, n: int, cpus: str | None = None, prefix: str = "sb"):
    return SandboxPool(n, prefix) if kind == "docker" else ProcessPool(n, cpus, prefix)
