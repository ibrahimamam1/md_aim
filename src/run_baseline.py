"""
run_baseline.py
---------------
Train the baseline PPO agent, then evaluate the final checkpoint.

Outputs for each run:
  results/baseline/<run_name>/
    checkpoints/   final_model.zip and experiment_config.json
    tensorboard/   TensorBoard logs
    evaluation/    per-scenario CSVs and evaluation summaries

Usage:
  bash run.sh
  bash run.sh --timesteps 2000000 --num_workers 48
  bash run.sh --n_sims 20 --scenarios S1 S2 S3 S4 S5
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.wandb_utils import add_wandb_args, build_wandb_cli_args


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the baseline agent and evaluate the final checkpoint."
    )
    # Training arguments
    parser.add_argument("--gamma", type=float, default=0.998,
                        help="Fixed discount factor.")
    parser.add_argument("--gae_lambda", type=float, default=0.95,
                        help="GAE lambda parameter.")
    parser.add_argument("--collision_penalty", type=float, default=-1.0,
                        help="Terminal collision penalty.")
    parser.add_argument("--goal_reward", type=float, default=1.0,
                        help="Terminal goal reward.")
    parser.add_argument("--progress_reward", type=float, default=0.001,
                        help="Per-step reward when the agent moves forward.")
    parser.add_argument("--timesteps", type=int, default=2_000_000,
                        help="Total training timesteps.")
    parser.add_argument("--num_workers", type=int, default=48,
                        help="Number of parallel environment workers.")
    parser.add_argument("--n_steps", type=int, default=128,
                        help="Rollout length per worker.")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Minibatch size (default: 0.25 * num_workers * n_steps, i.e. 1536).")
    parser.add_argument("--n_epochs", type=int, default=4,
                        help="Number of PPO epochs per rollout.")
    parser.add_argument("--arch", type=str, default="mlp",
                        choices=["mlp", "gru", "lstm"],
                        help="Actor-critic temporal head architecture.")
    parser.add_argument("--rnn_hidden_size", type=int, default=256,
                        help="Hidden size for GRU/LSTM layers.")
    parser.add_argument("--n_rnn_layers", type=int, default=1,
                        help="Number of stacked GRU/LSTM layers.")
    parser.add_argument("--learning_rate", type=float, default=3e-4,
                        help="Learning rate.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for training and evaluation.")
    parser.add_argument("--port", type=int,
                        default=(os.environ.get("SUMO_PORT") or None),
                        help="SUMO/TraCI base port. Default: choose a free port.")
    # Evaluation arguments
    parser.add_argument("--scenarios", nargs="+",
                        default=["S1", "S2", "S3", "S4", "S5"],
                        help="Scenarios to evaluate (S1..S5).")
    parser.add_argument("--n_sims", type=int, default=20,
                        help="Number of simulation runs per scenario.")
    add_wandb_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"baseline_{args.arch}_g{args.gamma}_lr{args.learning_rate}_s{args.seed}_{timestamp}"
    )
    run_dir = os.path.join(root_dir, "results", "baseline", run_name)
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    tensorboard_dir = os.path.join(run_dir, "tensorboard")
    evaluation_dir = os.path.join(run_dir, "evaluation")

    print(f"\nOutput folder: {run_dir}\n")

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
        "--n_epochs", str(args.n_epochs),
        "--arch", args.arch,
        "--rnn_hidden_size", str(args.rnn_hidden_size),
        "--n_rnn_layers", str(args.n_rnn_layers),
        "--learning_rate", str(args.learning_rate),
        "--seed", str(args.seed),
        "--checkpoint_dir", checkpoint_dir,
        "--tensorboard_dir", tensorboard_dir,
    ]
    if args.batch_size is not None:
        train_cmd.extend(["--batch_size", str(args.batch_size)])
    if args.port is not None:
        train_cmd.extend(["--port", str(args.port)])
    train_cmd.extend(build_wandb_cli_args(args, run_name=args.wandb_run_name or run_name))

    print(">>> Training final model <<<")
    subprocess.run(train_cmd, check=True)

    checkpoint_path = os.path.join(checkpoint_dir, "final_model.zip")
    eval_cmd = [
        sys.executable,
        os.path.join(root_dir, "src", "eval", "evaluate_baseline.py"),
        "--checkpoint", checkpoint_path,
        "--scenarios", *args.scenarios,
        "--n_sims", str(args.n_sims),
        "--seed", str(args.seed),
        "--output_dir", evaluation_dir,
        "--arch", args.arch,
    ]
    if args.port is not None:
        eval_cmd.extend(["--port", str(args.port)])

    print("\n>>> Evaluating final checkpoint <<<")
    subprocess.run(eval_cmd, check=True)

    print(f"\nRun complete. Outputs: {run_dir}\n")


if __name__ == "__main__":
    main()
