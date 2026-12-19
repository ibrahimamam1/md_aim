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
from copy import deepcopy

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
    "time_penalty",
    "gap_penalty",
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
        "--render",
        action="store_true",
        default=False,
        help="Render SUMO simulation.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save evaluation results.",
    )
    return parser.parse_args()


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

    print("Loading baseline PPO model...")
    model = PPO.load(checkpoint_path)
    print("Model loaded successfully.\n")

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
                            render=args.render,
                            seed=s,
                            port=args.port,
                        )
                    ]
                )

                obs = env.reset()
                done = False
                final_info = {}

                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, dones, infos = env.step(action)
                    done = dones[0]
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
                    "time_penalty": f"{telemetry.get('time_penalty', 0.0):.4f}",
                    "gap_penalty": f"{telemetry.get('gap_penalty', 0.0):.4f}",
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
                        "collision": float(row["collision"]),
                        "success": float(row["success"]),
                        "avg_speed": float(row["avg_speed"]),
                        "min_safe_gap": float(row["min_safe_gap"]),
                        "min_ttc": float(row["min_ttc"]),
                        "traversal_time": float(row["traversal_time"]),
                        "waiting_time": float(row["waiting_time"]),
                        "near_collision_count": float(row["near_collision_count"]),
                        "emergency_braking_count": float(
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
            summary = {
                "seed": args.seed,
                "collision_rate": float(
                    np.mean([r["collision"] for r in scenario_runs])
                ),
                "success_rate": float(
                    np.mean([r["success"] for r in scenario_runs])
                ),
                "average_speed": float(
                    np.mean([r["avg_speed"] for r in scenario_runs])
                ),
                "min_safe_gap": float(
                    np.mean([r["min_safe_gap"] for r in scenario_runs])
                ),
                "min_ttc": float(np.mean([r["min_ttc"] for r in scenario_runs])),
                "traversal_time": float(
                    np.mean([r["traversal_time"] for r in scenario_runs])
                ),
                "waiting_time": float(
                    np.mean([r["waiting_time"] for r in scenario_runs])
                ),
                "near_collision_mean": float(
                    np.mean([r["near_collision_count"] for r in scenario_runs])
                ),
                "emergency_braking_mean": float(
                    np.mean(
                        [r["emergency_braking_count"] for r in scenario_runs]
                    )
                ),
                "mean_abs_jerk": float(
                    np.mean([r["mean_abs_jerk"] for r in scenario_runs])
                ),
                "runs_count": len(scenario_runs),
            }
            all_scenario_summaries[scen_id] = summary

    summary_file = os.path.join(out_dir, "evaluation_summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_scenario_summaries, f, indent=2)

    print(f"\nEvaluation summary saved -> {summary_file}")
    print("\n--- EVALUATION COMPLETE ---\n")


if __name__ == "__main__":
    evaluate()
