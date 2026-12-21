"""
evaluate_baseline.py
--------------------
Evaluate a trained baseline policy on scenarios S1..S5.

Usage:
  python src/eval/evaluate_baseline.py --checkpoint checkpoints/baseline/<run>/final_model.zip
"""

import argparse
import csv
import gc
import json
import os
import random
import sys
import time

import numpy as np

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.base_env_single import check_ports_available
from src.scenarios.traffic_scenarios import create_scenario_env

CSV_HEADER = [
    "run",
    "scenario",
    "seed",
    "collision",
    "success",
    "avg_speed",
    "min_safe_gap",
    "min_ttc",
    "emergency_braking_count",
    "near_collision_count",
    "traversal_time",
    "waiting_time",
    "stops_count",
    "max_deceleration",
    "mean_abs_jerk",
    "jerk_variance",
    "progress_reward",
    "goal_reward",
    "collision_penalty",
    "total_reward",
    "time_profile",
    "distance_profile",
    "velocity_profile",
    "jerk_profile",
    "acceleration_profile",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a baseline policy across scenarios."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint zip file.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["S1", "S2", "S3", "S4", "S5"],
        help="List of scenarios to evaluate (S1..S5).",
    )
    parser.add_argument(
        "--n_sims",
        type=int,
        default=20,
        help="Number of simulation runs per scenario.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for simulation and evaluation.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=(os.environ.get("SUMO_PORT") or None),
        help="SUMO/TraCI port. Default: choose a free port.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save evaluation results.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="auto",
        choices=["auto", "mlp", "gru", "lstm"],
        help="Model architecture (auto detects from experiment_config.json).",
    )
    return parser.parse_args()


def detect_architecture(checkpoint_path, requested_arch):
    """Resolve architecture from CLI flag or sibling experiment_config.json."""
    if requested_arch != "auto":
        return requested_arch
    cfg_path = os.path.join(os.path.dirname(checkpoint_path), "experiment_config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path) as f:
                return json.load(f).get("arch", "mlp")
        except Exception:
            pass
    return "auto"


def load_policy_model(checkpoint_path, requested_arch="auto"):
    """Load either PPO or RecurrentPPO checkpoint and return (model, is_recurrent)."""
    arch = detect_architecture(checkpoint_path, requested_arch)
    if arch == "mlp":
        return PPO.load(checkpoint_path), False

    if arch in ("gru", "lstm"):
        try:
            from sb3_contrib import RecurrentPPO
        except ImportError as exc:
            raise ImportError(
                "sb3-contrib is required to load GRU/LSTM checkpoints. "
                "Install it with: pip install sb3-contrib"
            ) from exc
        if arch == "gru":
            import src.models.recurrent_policies  # noqa: F401
        return RecurrentPPO.load(checkpoint_path), True

    try:
        return PPO.load(checkpoint_path), False
    except Exception:
        from sb3_contrib import RecurrentPPO
        try:
            import src.models.recurrent_policies  # noqa: F401
        except ImportError:
            pass
        return RecurrentPPO.load(checkpoint_path), True


def evaluate():
    args = parse_args()
    root_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )

    if args.port is not None:
        try:
            check_ports_available([args.port])
        except RuntimeError as exc:
            print("\nERROR: %s\n" % exc)
            sys.exit(2)

    checkpoint_path = args.checkpoint
    if not checkpoint_path.endswith(".zip"):
        checkpoint_path += ".zip"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    out_dir = args.output_dir or os.path.join(root_dir, "output", "eval_baseline")
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "=" * 76)
    print(" Baseline Autonomous Intersection Management Evaluation")
    print(f" Checkpoint : {checkpoint_path}")
    print(f" Scenarios  : {args.scenarios}")
    print(f" Runs/scen  : {args.n_sims}")
    print(f" Seed       : {args.seed}")
    print(f" Output dir : {out_dir}")
    print("=" * 76 + "\n")

    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        from stable_baselines3.common.utils import set_random_seed

        set_random_seed(args.seed)
    except Exception:
        pass

    print("Loading baseline model...")
    model, is_recurrent = load_policy_model(checkpoint_path, args.arch)
    print(f"Model loaded successfully (recurrent={is_recurrent}).\n")

    all_scenario_summaries = {}

    for scen_id in args.scenarios:
        print(f"\n>>> Running Scenario {scen_id} ({args.n_sims} runs) <<<")
        csv_path = os.path.join(out_dir, f"eval_scenario_{scen_id}.csv")

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
            writer.writeheader()

        scenario_runs = []

        for run_idx in range(args.n_sims):
            run_seed = args.seed + run_idx
            env = None
            row = None
            try:
                env = DummyVecEnv(
                    [
                        lambda s=run_seed: create_scenario_env(
                            scenario_id=scen_id,
                            root_dir=root_dir,
                            seed=s,
                            port=args.port,
                        )
                    ]
                )

                obs = env.reset()
                done = False
                final_info = {}
                lstm_states = None
                episode_starts = np.ones((1,), dtype=bool)

                while not done:
                    if is_recurrent:
                        action, lstm_states = model.predict(
                            obs,
                            state=lstm_states,
                            episode_start=episode_starts,
                            deterministic=True,
                        )
                    else:
                        action, _ = model.predict(obs, deterministic=True)
                    obs, reward, dones, infos = env.step(action)
                    done = dones[0]
                    episode_starts = dones
                    final_info = infos[0]

                telemetry = final_info.get("episode_telemetry", {})
                base_telemetry = final_info.get("telemetry", {})

                def fmt_arr(arr):
                    return ";".join(f"{float(x):.3f}" for x in (arr or []))

                row = {
                    "run": run_idx,
                    "scenario": scen_id,
                    "seed": run_seed,
                    "collision": int(telemetry.get("collision", 0)),
                    "success": int(telemetry.get("success", 0)),
                    "avg_speed": f"{telemetry.get('average_speed', 0.0):.4f}",
                    "min_safe_gap": f"{telemetry.get('min_safe_gap', 5.0):.4f}",
                    "min_ttc": f"{telemetry.get('min_ttc', 99.0):.4f}",
                    "emergency_braking_count": int(
                        telemetry.get("emergency_braking_count", 0)
                    ),
                    "near_collision_count": int(
                        telemetry.get("near_collision_count", 0)
                    ),
                    "traversal_time": f"{telemetry.get('traversal_time', 0.0):.4f}",
                    "waiting_time": f"{telemetry.get('waiting_time', 0.0):.4f}",
                    "stops_count": int(telemetry.get("stops_count", 0)),
                    "max_deceleration": f"{telemetry.get('max_deceleration', 0.0):.4f}",
                    "mean_abs_jerk": f"{telemetry.get('mean_abs_jerk', 0.0):.4f}",
                    "jerk_variance": f"{telemetry.get('jerk_variance', 0.0):.4f}",
                    "progress_reward": f"{telemetry.get('progress_reward', 0.0):.4f}",
                    "goal_reward": f"{telemetry.get('goal_reward', 0.0):.4f}",
                    "collision_penalty": f"{telemetry.get('collision_penalty', 0.0):.4f}",
                    "total_reward": f"{telemetry.get('total_reward', 0.0):.4f}",
                    "time_profile": fmt_arr(base_telemetry.get("agent_times", [])),
                    "distance_profile": fmt_arr(
                        base_telemetry.get("agent_distances", [])
                    ),
                    "velocity_profile": fmt_arr(
                        base_telemetry.get("agent_speeds", [])
                    ),
                    "jerk_profile": fmt_arr(base_telemetry.get("agent_jerks", [])),
                    "acceleration_profile": fmt_arr(
                        base_telemetry.get("agent_accelerations", [])
                    ),
                }

            except Exception as e:
                print(f"  Run {run_idx:02d} | ERROR: {e}")

            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
                del env
                gc.collect()
                time.sleep(0.05)

            if row is not None:
                with open(csv_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=CSV_HEADER).writerow(row)

                scenario_runs.append(
                    {
                        "collision_rate": float(row["collision"]),
                        "success_rate": float(row["success"]),
                        "average_speed": float(row["avg_speed"]),
                        "min_safe_gap": float(row["min_safe_gap"]),
                        "min_ttc": float(row["min_ttc"]),
                        "traversal_time": float(row["traversal_time"]),
                        "waiting_time": float(row["waiting_time"]),
                        "near_collision_mean": float(row["near_collision_count"]),
                        "emergency_braking_mean": float(
                            row["emergency_braking_count"]
                        ),
                        "mean_abs_jerk": float(row["mean_abs_jerk"]),
                    }
                )

                print(
                    f"  Run {run_idx:02d} | Col={row['collision']} "
                    f"Suc={row['success']} Spd={row['avg_speed']} m/s "
                    f"TT={row['traversal_time']} s MinTTC={row['min_ttc']} s "
                    f"SafeGap={row['min_safe_gap']}"
                )

        if scenario_runs:
            summary = {"seed": args.seed}
            for key in scenario_runs[0]:
                summary[key] = float(np.mean([r[key] for r in scenario_runs]))
            summary["runs_count"] = len(scenario_runs)
            all_scenario_summaries[scen_id] = summary

    summary_file = os.path.join(out_dir, "evaluation_summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_scenario_summaries, f, indent=2)

    print_evaluation_summary(all_scenario_summaries)
    print(f"\nEvaluation summary saved -> {summary_file}")
    print("\n--- EVALUATION COMPLETE ---\n")


SUMMARY_COLUMNS = [
    ("runs_count", "Runs", 5, "d"),
    ("success_rate", "Success", 8, ".3f"),
    ("collision_rate", "Collision", 9, ".3f"),
    ("average_speed", "AvgSpd", 8, ".2f"),
    ("traversal_time", "TT[s]", 8, ".2f"),
    ("waiting_time", "Wait[s]", 8, ".2f"),
    ("min_ttc", "MinTTC", 8, ".2f"),
    ("min_safe_gap", "SafeGap", 8, ".2f"),
    ("near_collision_mean", "NearCol", 8, ".2f"),
    ("emergency_braking_mean", "EmBrake", 8, ".2f"),
    ("mean_abs_jerk", "Jerk", 8, ".2f"),
]


def print_evaluation_summary(all_scenario_summaries):
    """Prints a compact summary table for all evaluated scenarios."""
    if not all_scenario_summaries:
        return

    def format_row(label, data):
        cells = [f"{label:<9}"]
        for key, _, width, spec in SUMMARY_COLUMNS:
            cells.append(f"{data[key]:>{width}{spec}}")
        return " ".join(cells)

    header = " ".join(
        [f"{'Scenario':<9}"]
        + [f"{title:>{width}}" for _, title, width, _ in SUMMARY_COLUMNS]
    )
    line = "-" * len(header)
    print("\n" + "=" * len(header))
    print(" EVALUATION SUMMARY")
    print(line)
    print(header)
    print(line)
    for scen_id, summary in all_scenario_summaries.items():
        print(format_row(scen_id, summary))

    total_runs = sum(
        int(summary["runs_count"])
        for summary in all_scenario_summaries.values()
    )
    overall = {"runs_count": total_runs}
    for key in next(iter(all_scenario_summaries.values())):
        if key in ("seed", "runs_count"):
            continue
        overall[key] = sum(
            float(summary[key]) * int(summary["runs_count"])
            for summary in all_scenario_summaries.values()
        ) / float(total_runs)
    print(line)
    print(format_row("Overall", overall))
    print("=" * len(header))


if __name__ == "__main__":
    evaluate()
