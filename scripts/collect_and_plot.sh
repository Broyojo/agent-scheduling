#!/usr/bin/env bash
# Gather results from every machine, render figures on dmserv, copy them into the poster.
cd "$(dirname "$0")/.."
mkdir -p results/{m4,a100,a5000,pc4090} poster/fig
rsync -a mac-mini:agent-scheduling/results/m4/ results/m4/ 2>/dev/null
[ -f results/m4/toolbase.json ] || rsync -a mac-mini:agent-scheduling/results/toolbase.json results/m4/toolbase.json 2>/dev/null
sky status as-a100 2>/dev/null | grep -q UP && rsync -a as-a100:sky_workdir/results/a100/ results/a100/ 2>/dev/null
sky status as-a5000 2>/dev/null | grep -q UP && rsync -a as-a5000:sky_workdir/results/a5000/ results/a5000/ 2>/dev/null
rsync -a pc:agent-scheduling/results/pc4090/ results/pc4090/ 2>/dev/null
J="ssh -J mac-mini"
rsync -a -e "$J" results/ dmserv:agent-scheduling/results/ --exclude sim.json
rsync -a -e "$J" analysis agentsched dmserv:agent-scheduling/
$J dmserv 'cd ~/agent-scheduling && .venv-plot/bin/python -m analysis.plots results figures 2>&1 | tail -20; .venv-plot/bin/python -m analysis.provision results figures 2>&1 | tail -8'
rsync -a -e "$J" dmserv:agent-scheduling/figures/ poster/fig/
rsync -a -e "$J" dmserv:agent-scheduling/results/sim.json results/sim.json 2>/dev/null
ls poster/fig
