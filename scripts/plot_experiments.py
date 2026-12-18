#!/usr/bin/env python3
"""General plotting script for the experiment output directories.

Reads ``evaluation_summary.json`` (and ``eval_scenario_*.csv`` if present) under
the output directory and builds summary plots for each experiment:

  - baseline : several agents (one per gamma_0), each trained/evaluated N times
  - exp_a    : several agents (gamma_0, gamma_s_danger grid), one run each
  - exp_b    : one agent (learnable discount), trained/evaluated N times

For each experiment it writes into ``<plots_dir>/<experiment>/``:
  - summary_travel_time_vs_collision_rate.png
        Mean traversal time vs mean collision rate per agent, with +/- std.
  - summary_per_scenario.png
        Mean collision rate and traversal time per scenario (S1..S5), with
        +/- std across runs (or across scenarios when there is only one run).
  - summary.json
        The aggregated numbers shown in the plots.

When exp_b exists, an extra plot is written comparing it with baseline:
  - <plots_dir>/exp_b/comparison_baseline_exp_b.png
        Baseline agents + exp_b as one additional data point (+/- std).

Usage:
    python scripts/plot_experiments.py
    python scripts/plot_experiments.py --output_dir output --plots_dir output/plots
    python scripts/plot_experiments.py --experiments baseline exp_a
"""

import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

EXPERIMENTS = ("baseline", "exp_a", "exp_b")
SCENARIO_ORDER = ["S1", "S2", "S3", "S4", "S5"]
METRICS = {
    "collision_rate": "Collision rate",
    "traversal_time": "Traversal time (s)",
}

BASELINE_RE = re.compile(r"g0_([0-9.]+)")
EXP_A_RE = re.compile(r"g0_([0-9.]+)_g_s_danger_([0-9.]+)")
EXP_B_RE = re.compile(r"g0_([0-9.]+)(?:_g(?:sd)_([0-9.]+))?")


def _std(values):
    """Sample standard deviation (ddof=1); 0.0 when fewer than 2 values."""
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def discover_agents(exp_dir):
    """Group all evaluation_summary.json files under exp_dir by agent.

    An agent is a folder that contains ``run_*/evaluation_summary.json`` files
    (multi-run), or a folder that directly contains ``evaluation_summary.json``
    (single run). Returns {agent_dir: [summary_path, ...]}.
    """
    agents = {}
    pattern = os.path.join(exp_dir, "**", "evaluation_summary.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        folder = os.path.dirname(path)
        if os.path.basename(folder).startswith("run_"):
            agent_dir = os.path.dirname(folder)
        else:
            agent_dir = folder
        agents.setdefault(agent_dir, []).append(path)
    return agents


def load_runs(summary_paths):
    """Return a list of run summaries: {scenario: {metric: value}}."""
    runs = []
    for path in summary_paths:
        with open(path) as f:
            raw = json.load(f)
        run = {}
        for scen, vals in raw.items():
            if not isinstance(vals, dict):
                continue
            run[scen] = {
                m: float(vals[m]) for m in METRICS if m in vals
            }
        if run:
            runs.append(run)
    return runs


def aggregate_agent(runs):
    """Compute mean/std per scenario and overall for one agent.

    The std is across runs. If the agent has only one run, the std falls back
    to the spread across scenarios so the error bars are still informative.
    """
    scenarios = sorted(
        {s for run in runs for s in run},
        key=lambda s: (SCENARIO_ORDER.index(s) if s in SCENARIO_ORDER else 99, s),
    )
    per_scenario = {}
    for scen in scenarios:
        per_scenario[scen] = {}
        for m in METRICS:
            vals = [run[scen][m] for run in runs if scen in run and m in run[scen]]
            if vals:
                per_scenario[scen][m] = {
                    "mean": float(np.mean(vals)),
                    "std": _std(vals),
                    "n": len(vals),
                }

    run_overall = {m: [] for m in METRICS}
    for run in runs:
        for m in METRICS:
            vals = [run[s][m] for s in run if m in run[s]]
            if vals:
                run_overall[m].append(float(np.mean(vals)))

    n_runs = len(runs)
    overall = {}
    for m in METRICS:
        vals = run_overall[m]
        if not vals:
            continue
        if n_runs > 1:
            std = _std(vals)
            std_source = "across runs"
        else:
            scen_vals = [
                per_scenario[s][m]["mean"]
                for s in scenarios
                if m in per_scenario[s]
            ]
            std = _std(scen_vals)
            std_source = "across scenarios (single run)"
        overall[m] = {
            "mean": float(np.mean(vals)),
            "std": std,
            "n_runs": n_runs,
            "std_source": std_source,
        }

    return {
        "n_runs": n_runs,
        "per_scenario": per_scenario,
        "overall": overall,
        "scenarios": scenarios,
    }


def agent_label(experiment, agent_dir):
    """Build a readable label (and sort key) from the agent folder name and path."""
    rel = agent_dir.replace(os.sep, "_")
    if experiment == "exp_a":
        m = EXP_A_RE.search(rel)
        if m:
            g0, gs = float(m.group(1)), float(m.group(2))
            return f"γ0={g0:g}, γs={gs:g}", (g0, gs)
    if experiment == "baseline":
        m = BASELINE_RE.search(rel)
        if m:
            g0 = float(m.group(1))
            return f"γ={g0:g}", (g0,)
    if experiment == "exp_b":
        m = EXP_B_RE.search(rel)
        if m:
            g0 = float(m.group(1))
            gs = float(m.group(2)) if m.group(2) is not None else None
            if gs is not None:
                return f"Exp B (γ0={g0:g}, γs={gs:g})", (g0, gs)
            return f"Exp B (γ0={g0:g})", (g0,)
    return os.path.basename(agent_dir), (0.0,)


def load_experiment(output_dir, experiment):
    exp_dir = os.path.join(output_dir, experiment)
    if not os.path.isdir(exp_dir):
        return []
    agents = []
    for agent_dir, paths in discover_agents(exp_dir).items():
        runs = load_runs(paths)
        if not runs:
            continue
        label, sort_key = agent_label(experiment, agent_dir)
        agg = aggregate_agent(runs)
        agg.update({
            "label": label,
            "agent_dir": os.path.relpath(agent_dir, output_dir),
            "sort_key": sort_key,
        })
        agents.append(agg)
    agents.sort(key=lambda a: (a["sort_key"], a["agent_dir"]))
    return agents


def plot_travel_vs_collision(agents, experiment, save_path):
    """Mean traversal time vs collision rate with +/- std error bars."""
    fig, ax = plt.subplots(figsize=(10, 7))

    cmap = plt.get_cmap("tab10" if len(agents) <= 10 else "tab20")
    show_labels = len(agents) == 1

    for i, agent in enumerate(agents):
        ov = agent["overall"]
        if "collision_rate" not in ov or "traversal_time" not in ov:
            continue
        c_mean = ov["collision_rate"]["mean"]
        c_std = ov["collision_rate"]["std"]
        t_mean = ov["traversal_time"]["mean"]
        t_std = ov["traversal_time"]["std"]

        color = cmap(i % cmap.N)
        marker = "o" if experiment != "exp_b" else "*"
        size = 90 if experiment != "exp_b" else 260
        ax.errorbar(
            c_mean, t_mean, xerr=c_std, yerr=t_std,
            fmt=marker, color=color, markersize=size if marker == "*" else 8,
            markeredgecolor="black", markeredgewidth=0.8,
            ecolor=color, elinewidth=1.4, capsize=3.5, alpha=0.9,
            label=agent["label"] if len(agents) <= 20 else None,
            zorder=4,
        )
        if show_labels:
            ax.annotate(
                agent["label"], (c_mean, t_mean),
                textcoords="offset points", xytext=(8, 6), fontsize=8,
            )

    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=1))
    ax.set_xlabel("Mean collision rate")
    ax.set_ylabel("Mean traversal time (s)")
    ax.set_title(f"{experiment}: travel time vs collision rate (mean ± std)")
    ax.grid(True, linestyle=":", alpha=0.6)
    if len(agents) <= 20:
        ax.legend(fontsize=8, loc="best", framealpha=0.9)
    else:
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_per_scenario(agents, experiment, save_path):
    """Collision rate and traversal time per scenario, mean +/- std across runs."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    scenarios = sorted(
        {s for a in agents for s in a["scenarios"]},
        key=lambda s: (SCENARIO_ORDER.index(s) if s in SCENARIO_ORDER else 99, s),
    )
    x = np.arange(len(scenarios))
    cmap = plt.get_cmap("tab10" if len(agents) <= 10 else "tab20")

    for ax, metric in zip(axes, ("collision_rate", "traversal_time")):
        for i, agent in enumerate(agents):
            means, stds = [], []
            for scen in scenarios:
                entry = agent["per_scenario"].get(scen, {}).get(metric)
                if entry is None:
                    means.append(np.nan)
                    stds.append(0.0)
                else:
                    means.append(entry["mean"])
                    stds.append(entry["std"])
            means = np.array(means)
            stds = np.array(stds)
            color = cmap(i % cmap.N)
            ax.plot(x, means, marker="o", markersize=5, linewidth=1.5,
                    color=color, label=agent["label"])
            ax.fill_between(x, means - stds, means + stds, color=color, alpha=0.12)

        ax.set_xticks(x)
        ax.set_xticklabels(scenarios)
        ax.set_xlabel("Evaluation scenario")
        ax.set_ylabel(METRICS[metric])
        ax.set_title(f"{experiment}: {METRICS[metric]} per scenario (mean ± std)")
        ax.grid(True, linestyle=":", alpha=0.6)
        if metric == "collision_rate":
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=1))

    handles, labels = axes[0].get_legend_handles_labels()
    if len(agents) <= 10:
        axes[1].legend(handles, labels, fontsize=8, loc="best", framealpha=0.9)
    else:
        fig.legend(handles, labels, fontsize=7, ncol=2, loc="center right",
                   bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(rect=[0, 0, 0.88 if len(agents) > 10 else 1.0, 1])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_baseline_with_exp_b(baseline_agents, exp_b_agents, save_path):
    """Baseline agents + exp_b as one additional data point (+/- std)."""
    fig, ax = plt.subplots(figsize=(10, 7))
    cmap = plt.get_cmap("tab10")

    for i, agent in enumerate(baseline_agents):
        ov = agent["overall"]
        if "collision_rate" not in ov or "traversal_time" not in ov:
            continue
        color = cmap(i % cmap.N)
        ax.errorbar(
            ov["collision_rate"]["mean"], ov["traversal_time"]["mean"],
            xerr=ov["collision_rate"]["std"], yerr=ov["traversal_time"]["std"],
            fmt="o", color=color, markersize=8, markeredgecolor="black",
            markeredgewidth=0.8, ecolor=color, elinewidth=1.4, capsize=3.5,
            label=f"Baseline {agent['label']}", zorder=3,
        )
        ax.annotate(agent["label"],
                    (ov["collision_rate"]["mean"], ov["traversal_time"]["mean"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=8)

    for j, agent in enumerate(exp_b_agents):
        ov = agent["overall"]
        if "collision_rate" not in ov or "traversal_time" not in ov:
            continue
        color = "tab:red" if j == 0 else "tab:pink"
        ax.errorbar(
            ov["collision_rate"]["mean"], ov["traversal_time"]["mean"],
            xerr=ov["collision_rate"]["std"], yerr=ov["traversal_time"]["std"],
            fmt="*", color=color, markersize=22, markeredgecolor="black",
            markeredgewidth=1.0, ecolor=color, elinewidth=1.8, capsize=4,
            label=agent["label"], zorder=5,
        )
        ax.annotate(agent["label"],
                    (ov["collision_rate"]["mean"], ov["traversal_time"]["mean"]),
                    textcoords="offset points", xytext=(10, -18), fontsize=9)

    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=1))
    ax.set_xlabel("Mean collision rate")
    ax.set_ylabel("Mean traversal time (s)")
    ax.set_title("Baseline vs exp_b: travel time vs collision rate (mean ± std)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8, loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot experiment results from the output directory.")
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--output_dir", default=os.path.join(root_dir, "output"),
                        help="Directory with experiment outputs (default: output).")
    parser.add_argument("--plots_dir", default=os.path.join(root_dir, "output", "plots"),
                        help="Directory to save plots (default: output/plots).")
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS),
                        choices=list(EXPERIMENTS),
                        help="Experiments to plot (default: all).")
    args = parser.parse_args()

    loaded = {}
    for experiment in args.experiments:
        agents = load_experiment(args.output_dir, experiment)
        loaded[experiment] = agents
        if not agents:
            print(f"[{experiment}] no evaluation summaries found under "
                  f"{os.path.join(args.output_dir, experiment)}; skipping.")
            continue

        plots_dir = os.path.join(args.plots_dir, experiment)
        os.makedirs(plots_dir, exist_ok=True)

        plot_travel_vs_collision(
            agents, experiment,
            os.path.join(plots_dir, "summary_travel_time_vs_collision_rate.png"))
        plot_per_scenario(
            agents, experiment,
            os.path.join(plots_dir, "summary_per_scenario.png"))

        summary = [
            {
                "label": a["label"],
                "agent_dir": a["agent_dir"],
                "n_runs": a["n_runs"],
                "overall": a["overall"],
                "per_scenario": a["per_scenario"],
            }
            for a in agents
        ]
        with open(os.path.join(plots_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print(f"[{experiment}] {len(agents)} agent(s):")
        for a in agents:
            ov = a["overall"]
            c = ov.get("collision_rate", {})
            t = ov.get("traversal_time", {})
            print(f"  {a['label']:<28} collision={c.get('mean', 0)*100:6.2f}% "
                  f"± {c.get('std', 0)*100:5.2f}  "
                  f"time={t.get('mean', 0):5.2f}s ± {t.get('std', 0):4.2f}  "
                  f"({a['n_runs']} run(s), std {c.get('std_source', '')})")

    if loaded.get("baseline") and loaded.get("exp_b"):
        plots_dir = os.path.join(args.plots_dir, "exp_b")
        os.makedirs(plots_dir, exist_ok=True)
        plot_baseline_with_exp_b(
            loaded["baseline"], loaded["exp_b"],
            os.path.join(plots_dir, "comparison_baseline_exp_b.png"))


if __name__ == "__main__":
    main()
