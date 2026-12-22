"""
sweep_arch.py
-------------
Train and evaluate one agent per policy architecture (mlp, gru, lstm)
and write a CSV + Markdown performance summary.

Outputs are grouped under:
  results/sweeps/arch_sweep_<timestamp>/
    sweep_config.json
    sweep_results.csv          # per-run overall metrics
    sweep_summary.csv          # per-architecture aggregated metrics
    performance_summary.md     # overall + per-scenario Markdown report
    arch_<arch>_s<seed>/
      checkpoints/
      tensorboard/
      evaluation/

Usage:
  bash scripts/sweep_arch.sh
  bash scripts/sweep_arch.sh --learning_rate 1.778e-4
  bash scripts/sweep_arch.sh --archs mlp gru lstm --seeds 42 43
  bash scripts/sweep_arch.sh --dry_run
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sweep_utils import (
    aggregate_grouped_rows,
    build_base_row,
    load_evaluation_summary,
    write_results_csv,
    write_summary_csv,
)
from src.wandb_utils import add_wandb_args, build_wandb_cli_args


def parse_args():
    parser = argparse.ArgumentParser(
        description="Architecture comparison sweep (MLP vs GRU vs LSTM) for baseline PPO."
    )
    # Architecture sweep options
    parser.add_argument(
        "--archs",
        type=str,
        nargs="+",
        default=["mlp", "gru", "lstm"],
        choices=["mlp", "gru", "lstm"],
        help="Architectures to train and compare.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
        help="Random seeds per architecture (default: one agent each, seed 42).",
    )
    parser.add_argument("--rnn_hidden_size", type=int, default=256, help="Hidden size for GRU/LSTM.")
    parser.add_argument("--n_rnn_layers", type=int, default=1, help="Number of stacked GRU/LSTM layers.")
    # Normal training defaults
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Shared learning rate.")
    parser.add_argument("--gamma", type=float, default=0.998, help="Fixed discount factor.")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda parameter.")
    parser.add_argument("--collision_penalty", type=float, default=-1.0, help="Terminal collision penalty.")
    parser.add_argument("--goal_reward", type=float, default=1.0, help="Terminal goal reward.")
    parser.add_argument("--progress_reward", type=float, default=0.001, help="Per-step progress reward.")
    parser.add_argument("--timesteps", type=int, default=2_000_000, help="Training timesteps per agent.")
    parser.add_argument("--num_workers", type=int, default=48, help="Parallel environment workers.")
    parser.add_argument("--n_steps", type=int, default=128, help="Rollout length per worker.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Minibatch size (default: 0.25 * num_workers * n_steps).",
    )
    parser.add_argument("--n_epochs", type=int, default=4, help="Number of PPO epochs per rollout.")
    parser.add_argument(
        "--port",
        type=int,
        default=(os.environ.get("SUMO_PORT") or None),
        help="SUMO/TraCI base port. Default: choose a free port.",
    )
    # Evaluation options
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["S1", "S2", "S3", "S4", "S5"],
        help="Scenarios to evaluate (S1..S5).",
    )
    parser.add_argument("--n_sims", type=int, default=20, help="Evaluation runs per scenario.")
    parser.add_argument("--skip_eval", action="store_true", help="Only train; skip evaluation.")
    # Execution options
    parser.add_argument("--output_dir", type=str, default=None, help="Override sweep output directory.")
    parser.add_argument("--fail_fast", action="store_true", help="Abort sweep immediately if a run fails.")
    parser.add_argument("--dry_run", action="store_true", help="Print planned runs without executing.")
    add_wandb_args(parser)
    return parser.parse_args()


def write_markdown_summary(sweep_dir, args, resolved_batch_size, summary_rows, per_scen_by_run):
    """Write performance_summary.md with overall and per-scenario comparison tables."""
    md_path = os.path.join(sweep_dir, "performance_summary.md")
    lines = [
        "# Architecture Sweep Performance Summary",
        "",
        "## Configuration",
        f"- **Architectures:** {', '.join(args.archs)}",
        f"- **Seeds:** {args.seeds}",
        f"- **Learning rate:** `{args.learning_rate}`",
        f"- **Timesteps:** `{args.timesteps}` (`{args.num_workers}` workers x `{args.n_steps}` steps, minibatch `{resolved_batch_size}`, `{args.n_epochs}` epochs)",
        f"- **Discount / GAE:** `gamma={args.gamma}`, `gae_lambda={args.gae_lambda}`",
        f"- **RNN config (GRU/LSTM):** `hidden_size={args.rnn_hidden_size}`, `num_layers={args.n_rnn_layers}`",
        f"- **Evaluation:** `{args.n_sims}` runs per scenario across `{', '.join(args.scenarios)}`",
        "",
        "## Overall Performance (All Scenarios)",
        "",
        "| Architecture | Seeds | Success Rate | Collision Rate | Avg Speed (m/s) | Traversal Time (s) | Waiting Time (s) | Min TTC (s) | Safe Gap (s) | Mean \\|Jerk\\| | Train Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt_pm(mean_val, std_val, digits=3, multi=False):
        if mean_val == "":
            return "-"
        if multi:
            return f"{mean_val:.{digits}f} +/- {std_val:.{digits}f}"
        return f"{mean_val:.{digits}f}"

    for s in summary_rows:
        multi = s["n_seeds"] > 1
        lines.append(
            f"| `{s['arch']}` | {s['n_seeds']} | "
            f"{fmt_pm(s['success_rate_mean'], s['success_rate_std'], 3, multi)} | "
            f"{fmt_pm(s['collision_rate_mean'], s['collision_rate_std'], 3, multi)} | "
            f"{fmt_pm(s['average_speed_mean'], s['average_speed_std'], 2, multi)} | "
            f"{fmt_pm(s['traversal_time_mean'], s['traversal_time_std'], 2, multi)} | "
            f"{fmt_pm(s['waiting_time_mean'], s['waiting_time_std'], 2, multi)} | "
            f"{fmt_pm(s['min_ttc_mean'], s['min_ttc_std'], 2, multi)} | "
            f"{fmt_pm(s['min_safe_gap_mean'], s['min_safe_gap_std'], 2, multi)} | "
            f"{fmt_pm(s['mean_abs_jerk_mean'], s['mean_abs_jerk_std'], 2, multi)} | "
            f"{s['train_seconds_mean']:.0f} |"
        )

    best = max(
        summary_rows,
        key=lambda s: (s["success_rate_mean"], -s["collision_rate_mean"], -s["traversal_time_mean"]),
    )
    lines.extend(
        [
            "",
            f"**Best overall architecture:** `{best['arch']}` "
            f"(success={best['success_rate_mean']:.3f}, "
            f"collision={best['collision_rate_mean']:.3f}, "
            f"traversal_time={best['traversal_time_mean']:.2f}s)",
            "",
            "## Per-Scenario Breakdown",
            "",
            "| Scenario | Architecture | Success Rate | Collision Rate | Avg Speed (m/s) | Traversal Time (s) | Min TTC (s) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for scen_id in args.scenarios:
        for arch in args.archs:
            scen_entries = [
                per_scen[scen_id]
                for (run_arch, _), per_scen in per_scen_by_run.items()
                if run_arch == arch and scen_id in per_scen
            ]
            if not scen_entries:
                continue
            lines.append(
                f"| {scen_id} | `{arch}` | "
                f"{np.mean([e['success_rate'] for e in scen_entries]):.3f} | "
                f"{np.mean([e['collision_rate'] for e in scen_entries]):.3f} | "
                f"{np.mean([e['average_speed'] for e in scen_entries]):.2f} | "
                f"{np.mean([e['traversal_time'] for e in scen_entries]):.2f} | "
                f"{np.mean([e['min_ttc'] for e in scen_entries]):.2f} |"
            )

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return md_path


def write_sweep_outputs(sweep_dir, args, resolved_batch_size, rows, per_scen_by_run):
    """Write CSVs + Markdown performance summary and print a console table."""
    results_csv = write_results_csv(sweep_dir, rows)
    arch_order = {arch: idx for idx, arch in enumerate(args.archs)}
    summary_rows = aggregate_grouped_rows(
        rows, "arch", sort_fn=lambda a: arch_order.get(a, 999)
    )
    summary_csv = write_summary_csv(sweep_dir, summary_rows)
    if not summary_rows:
        return

    md_path = write_markdown_summary(
        sweep_dir, args, resolved_batch_size, summary_rows, per_scen_by_run
    )

    print("\n" + "=" * 92)
    print(" ARCHITECTURE SWEEP SUMMARY")
    print("-" * 92)
    print(
        f"{'Arch':<8} {'Seeds':>5} {'Success':>14} {'Collision':>14} "
        f"{'AvgSpd':>10} {'TT[s]':>10} {'Wait[s]':>10} {'Train[s]':>10}"
    )
    print("-" * 92)
    for s in summary_rows:
        suc = f"{s['success_rate_mean']:.3f}+/-{s['success_rate_std']:.3f}"
        col = f"{s['collision_rate_mean']:.3f}+/-{s['collision_rate_std']:.3f}"
        print(
            f"{s['arch']:<8} {s['n_seeds']:>5d} {suc:>14} {col:>14} "
            f"{s['average_speed_mean']:>10.2f} {s['traversal_time_mean']:>10.2f} "
            f"{s['waiting_time_mean']:>10.2f} {s['train_seconds_mean']:>10.0f}"
        )
    print("=" * 92)

    best = max(
        summary_rows,
        key=lambda s: (s["success_rate_mean"], -s["collision_rate_mean"], -s["traversal_time_mean"]),
    )
    print(
        f"Best architecture: {best['arch']} "
        f"(success={best['success_rate_mean']:.3f}, "
        f"collision={best['collision_rate_mean']:.3f}, "
        f"traversal_time={best['traversal_time_mean']:.2f}s)"
    )
    print(f"Results CSV         : {results_csv}")
    print(f"Summary CSV         : {summary_csv}")
    print(f"Performance summary : {md_path}\n")


def main():
    args = parse_args()
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = args.output_dir or os.path.join(
        root_dir, "results", "sweeps", f"arch_sweep_{timestamp}"
    )

    resolved_batch_size = (
        args.batch_size
        if args.batch_size is not None
        else max(1, (args.num_workers * args.n_steps) // 4)
    )

    print("\n" + "=" * 76)
    print(" Architecture Sweep (MLP vs GRU vs LSTM)")
    print(f" Architectures  : {args.archs}")
    print(f" Seeds          : {args.seeds}")
    print(f" Total runs     : {len(args.archs) * len(args.seeds)}")
    print(f" Hyperparams    : lr={args.learning_rate}, gamma={args.gamma}, "
          f"gae_lambda={args.gae_lambda}, workers={args.num_workers}, "
          f"n_steps={args.n_steps}, batch_size={resolved_batch_size}, "
          f"n_epochs={args.n_epochs}, timesteps={args.timesteps}")
    print(f" RNN config     : hidden_size={args.rnn_hidden_size}, layers={args.n_rnn_layers}")
    print(f" Output dir     : {sweep_dir}")
    print("=" * 76 + "\n")

    if args.dry_run:
        for arch in args.archs:
            for seed in args.seeds:
                print(
                    f"[dry-run] arch={arch}, seed={seed}, lr={args.learning_rate} -> "
                    f"{os.path.join(sweep_dir, f'arch_{arch}_s{seed}')}"
                )
        return

    os.makedirs(sweep_dir, exist_ok=True)
    sweep_meta = vars(args).copy()
    sweep_meta["resolved_batch_size"] = resolved_batch_size
    with open(os.path.join(sweep_dir, "sweep_config.json"), "w") as f:
        json.dump(sweep_meta, f, indent=2)

    rows = []
    per_scen_by_run = {}
    total_runs = len(args.archs) * len(args.seeds)
    run_idx = 0

    for arch in args.archs:
        for seed in args.seeds:
            run_idx += 1
            run_dir = os.path.join(sweep_dir, f"arch_{arch}_s{seed}")
            checkpoint_dir = os.path.join(run_dir, "checkpoints")
            tensorboard_dir = os.path.join(run_dir, "tensorboard")
            evaluation_dir = os.path.join(run_dir, "evaluation")

            print(f"\n>>> [{run_idx}/{total_runs}] arch={arch}, seed={seed} <<<")

            train_cmd = [
                sys.executable,
                os.path.join(root_dir, "src", "configs", "train_baseline.py"),
                "--arch", arch,
                "--rnn_hidden_size", str(args.rnn_hidden_size),
                "--n_rnn_layers", str(args.n_rnn_layers),
                "--gamma", str(args.gamma),
                "--gae_lambda", str(args.gae_lambda),
                "--collision_penalty", str(args.collision_penalty),
                "--goal_reward", str(args.goal_reward),
                "--progress_reward", str(args.progress_reward),
                "--timesteps", str(args.timesteps),
                "--num_workers", str(args.num_workers),
                "--n_steps", str(args.n_steps),
                "--batch_size", str(resolved_batch_size),
                "--n_epochs", str(args.n_epochs),
                "--learning_rate", str(args.learning_rate),
                "--seed", str(seed),
                "--checkpoint_dir", checkpoint_dir,
                "--tensorboard_dir", tensorboard_dir,
            ]
            if args.port is not None:
                train_cmd.extend(["--port", str(args.port)])
            train_cmd.extend(
                build_wandb_cli_args(
                    args,
                    default_group=os.path.basename(sweep_dir),
                    run_name=f"arch_{arch}_s{seed}",
                )
            )

            row = build_base_row(run_dir, seed, arch=arch, learning_rate=args.learning_rate)

            t0 = time.monotonic()
            try:
                subprocess.run(train_cmd, check=True)
                row["train_seconds"] = round(time.monotonic() - t0, 2)

                if not args.skip_eval:
                    checkpoint_path = os.path.join(checkpoint_dir, "final_model.zip")
                    eval_cmd = [
                        sys.executable,
                        os.path.join(root_dir, "src", "eval", "evaluate_baseline.py"),
                        "--checkpoint", checkpoint_path,
                        "--arch", arch,
                        "--scenarios", *args.scenarios,
                        "--n_sims", str(args.n_sims),
                        "--seed", str(seed),
                        "--output_dir", evaluation_dir,
                    ]
                    if args.port is not None:
                        eval_cmd.extend(["--port", str(args.port)])
                    subprocess.run(eval_cmd, check=True)

                    summary_path = os.path.join(evaluation_dir, "evaluation_summary.json")
                    if os.path.exists(summary_path):
                        per_scen, overall = load_evaluation_summary(summary_path)
                        row.update(overall)
                        per_scen_by_run[(arch, seed)] = per_scen
            except subprocess.CalledProcessError as exc:
                row["train_seconds"] = round(time.monotonic() - t0, 2)
                row["status"] = f"failed (exit {exc.returncode})"
                print(f"ERROR in run arch={arch}, seed={seed}: {row['status']}")
                if args.fail_fast:
                    rows.append(row)
                    write_sweep_outputs(
                        sweep_dir, args, resolved_batch_size, rows, per_scen_by_run
                    )
                    sys.exit(exc.returncode)

            rows.append(row)
            write_sweep_outputs(
                sweep_dir, args, resolved_batch_size, rows, per_scen_by_run
            )

    if any(r["status"] != "ok" for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
