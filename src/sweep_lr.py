"""
sweep_lr.py
-----------
Run a log-spaced learning rate sweep (optionally across multiple seeds),
evaluate each trained checkpoint, and aggregate a comparison table.

Outputs are grouped under:
  results/sweeps/lr_sweep_<timestamp>/
    sweep_config.json
    sweep_results.csv        # per-(lr, seed) overall metrics
    sweep_summary.csv        # per-lr mean/std across seeds
    lr_<lr>_s<seed>/
      checkpoints/
      tensorboard/
      evaluation/

Usage:
  bash scripts/sweep_lr.sh
  bash scripts/sweep_lr.sh --lr_min 5e-5 --lr_max 1e-3 --num_lrs 6 --seeds 42 43 44
  bash scripts/sweep_lr.sh --lrs 1e-4 3e-4 1e-3 --timesteps 500000
  bash scripts/sweep_lr.sh --dry_run
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Log-spaced learning rate sweep for baseline PPO."
    )
    # Sweep grid
    parser.add_argument(
        "--lr_min",
        type=float,
        default=1e-4,
        help="Minimum learning rate for log-spaced grid (inclusive).",
    )
    parser.add_argument(
        "--lr_max",
        type=float,
        default=1e-3,
        help="Maximum learning rate for log-spaced grid (inclusive).",
    )
    parser.add_argument(
        "--num_lrs",
        type=int,
        default=5,
        help="Number of log-spaced learning rates between lr_min and lr_max.",
    )
    parser.add_argument(
        "--lrs",
        type=float,
        nargs="+",
        default=None,
        help="Explicit list of learning rates (overrides --lr_min/--lr_max/--num_lrs).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
        help="Random seeds to run per learning rate.",
    )
    # Training hyperparameters (match train_baseline.py defaults)
    parser.add_argument("--gamma", type=float, default=0.998, help="Fixed discount factor.")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda parameter.")
    parser.add_argument("--collision_penalty", type=float, default=-1.0, help="Terminal collision penalty.")
    parser.add_argument("--goal_reward", type=float, default=1.0, help="Terminal goal reward.")
    parser.add_argument("--progress_reward", type=float, default=0.001, help="Per-step progress reward.")
    parser.add_argument("--timesteps", type=int, default=1000000, help="Total training timesteps per run.")
    parser.add_argument("--num_workers", type=int, default=48, help="Number of parallel environment workers.")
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
    return parser.parse_args()


def get_learning_rates(args):
    """Return the sorted list of learning rates to sweep."""
    if args.lrs is not None:
        return [float(lr) for lr in args.lrs]
    if args.num_lrs < 1:
        raise ValueError("--num_lrs must be >= 1")
    if args.lr_min <= 0 or args.lr_max <= 0:
        raise ValueError("--lr_min and --lr_max must be positive")
    if args.num_lrs == 1:
        return [float(args.lr_min)]
    return [float(lr) for lr in np.geomspace(args.lr_min, args.lr_max, args.num_lrs)]


def compute_overall_metrics(summary_path):
    """Aggregate weighted-mean metrics across scenarios from evaluation_summary.json."""
    with open(summary_path) as f:
        per_scen = json.load(f)
    if not per_scen:
        return {}

    total_runs = sum(int(s["runs_count"]) for s in per_scen.values())
    if total_runs <= 0:
        return {}

    metric_keys = [
        k for k in next(iter(per_scen.values())).keys()
        if k not in ("seed", "runs_count")
    ]
    overall = {"eval_runs": total_runs}
    for key in metric_keys:
        overall[key] = sum(
            float(s[key]) * int(s["runs_count"]) for s in per_scen.values()
        ) / float(total_runs)
    return overall


def write_sweep_tables(sweep_dir, rows):
    """Write per-run and per-LR aggregated CSVs and print a summary table."""
    if not rows:
        return

    results_csv = os.path.join(sweep_dir, "sweep_results.csv")
    fieldnames = list(rows[0].keys())
    with open(results_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok_rows = [r for r in rows if r["status"] == "ok" and "success_rate" in r]
    if not ok_rows:
        return

    grouped = {}
    for row in ok_rows:
        grouped.setdefault(row["learning_rate"], []).append(row)

    summary_rows = []
    metric_keys = [
        "success_rate",
        "collision_rate",
        "average_speed",
        "traversal_time",
        "waiting_time",
        "min_ttc",
        "min_safe_gap",
        "mean_abs_jerk",
        "train_seconds",
    ]
    for lr in sorted(grouped.keys()):
        group = grouped[lr]
        entry = {
            "learning_rate": lr,
            "n_seeds": len(group),
        }
        for key in metric_keys:
            vals = [float(r[key]) for r in group if r.get(key) not in (None, "")]
            if vals:
                entry[f"{key}_mean"] = float(np.mean(vals))
                entry[f"{key}_std"] = float(np.std(vals))
            else:
                entry[f"{key}_mean"] = ""
                entry[f"{key}_std"] = ""
        summary_rows.append(entry)

    summary_csv = os.path.join(sweep_dir, "sweep_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n" + "=" * 86)
    print(" LEARNING RATE SWEEP SUMMARY")
    print("-" * 86)
    print(
        f"{'LR':<12} {'Seeds':>5} {'Success':>14} {'Collision':>14} "
        f"{'AvgSpd':>10} {'TT[s]':>10} {'Train[s]':>10}"
    )
    print("-" * 86)
    for s in summary_rows:
        suc = f"{s['success_rate_mean']:.3f}+/-{s['success_rate_std']:.3f}"
        col = f"{s['collision_rate_mean']:.3f}+/-{s['collision_rate_std']:.3f}"
        spd = f"{s['average_speed_mean']:.2f}"
        tt = f"{s['traversal_time_mean']:.2f}"
        tr = f"{s['train_seconds_mean']:.0f}"
        print(
            f"{s['learning_rate']:<12.6g} {s['n_seeds']:>5d} {suc:>14} "
            f"{col:>14} {spd:>10} {tt:>10} {tr:>10}"
        )
    print("=" * 86)

    best = max(
        summary_rows,
        key=lambda s: (s["success_rate_mean"], -s["collision_rate_mean"], -s["traversal_time_mean"]),
    )
    print(
        f"Best LR: {best['learning_rate']:.6g} "
        f"(success={best['success_rate_mean']:.3f}, "
        f"collision={best['collision_rate_mean']:.3f}, "
        f"traversal_time={best['traversal_time_mean']:.2f}s)"
    )
    print(f"Results CSV : {results_csv}")
    print(f"Summary CSV : {summary_csv}\n")


def main():
    args = parse_args()
    lrs = get_learning_rates(args)
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = args.output_dir or os.path.join(
        root_dir, "results", "sweeps", f"lr_sweep_{timestamp}"
    )

    resolved_batch_size = (
        args.batch_size
        if args.batch_size is not None
        else max(1, (args.num_workers * args.n_steps) // 4)
    )

    print("\n" + "=" * 76)
    print(" Log-Spaced Learning Rate Sweep")
    print(f" Learning rates : {[float(f'{lr:.6g}') for lr in lrs]}")
    print(f" Seeds          : {args.seeds}")
    print(f" Total runs     : {len(lrs) * len(args.seeds)}")
    print(f" Hyperparams    : gamma={args.gamma}, gae_lambda={args.gae_lambda}, "
          f"workers={args.num_workers}, n_steps={args.n_steps}, "
          f"batch_size={resolved_batch_size}, n_epochs={args.n_epochs}, "
          f"timesteps={args.timesteps}")
    print(f" Output dir     : {sweep_dir}")
    print("=" * 76 + "\n")

    if args.dry_run:
        for lr in lrs:
            for seed in args.seeds:
                print(
                    f"[dry-run] lr={lr:.6g}, seed={seed} -> "
                    f"{os.path.join(sweep_dir, f'lr_{lr:.6g}_s{seed}')}"
                )
        return

    os.makedirs(sweep_dir, exist_ok=True)
    sweep_meta = vars(args).copy()
    sweep_meta["resolved_lrs"] = lrs
    sweep_meta["resolved_batch_size"] = resolved_batch_size
    with open(os.path.join(sweep_dir, "sweep_config.json"), "w") as f:
        json.dump(sweep_meta, f, indent=2)

    rows = []
    total_runs = len(lrs) * len(args.seeds)
    run_idx = 0

    for lr in lrs:
        lr_tag = f"{lr:.6g}"
        for seed in args.seeds:
            run_idx += 1
            run_dir = os.path.join(sweep_dir, f"lr_{lr_tag}_s{seed}")
            checkpoint_dir = os.path.join(run_dir, "checkpoints")
            tensorboard_dir = os.path.join(run_dir, "tensorboard")
            evaluation_dir = os.path.join(run_dir, "evaluation")

            print(f"\n>>> [{run_idx}/{total_runs}] lr={lr_tag}, seed={seed} <<<")

            train_cmd = [
                sys.executable,
                os.path.join(root_dir, "src", "configs", "train_baseline.py"),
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
                "--learning_rate", str(lr),
                "--seed", str(seed),
                "--checkpoint_dir", checkpoint_dir,
                "--tensorboard_dir", tensorboard_dir,
            ]
            if args.port is not None:
                train_cmd.extend(["--port", str(args.port)])

            row = {
                "learning_rate": lr,
                "seed": seed,
                "status": "ok",
                "train_seconds": "",
                "eval_runs": "",
                "success_rate": "",
                "collision_rate": "",
                "average_speed": "",
                "traversal_time": "",
                "waiting_time": "",
                "min_ttc": "",
                "min_safe_gap": "",
                "near_collision_mean": "",
                "emergency_braking_mean": "",
                "mean_abs_jerk": "",
                "run_dir": run_dir,
            }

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
                        row.update(compute_overall_metrics(summary_path))
            except subprocess.CalledProcessError as exc:
                row["train_seconds"] = round(time.monotonic() - t0, 2)
                row["status"] = f"failed (exit {exc.returncode})"
                print(f"ERROR in run lr={lr_tag}, seed={seed}: {row['status']}")
                if args.fail_fast:
                    rows.append(row)
                    write_sweep_tables(sweep_dir, rows)
                    sys.exit(exc.returncode)

            rows.append(row)
            write_sweep_tables(sweep_dir, rows)

    if any(r["status"] != "ok" for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
