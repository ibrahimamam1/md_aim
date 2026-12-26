"""
visualize_model.py
------------------
Run one rendered SUMO-GUI episode with a trained checkpoint.

The SUMO GUI opens and shows the episode in real time. The ego vehicle is
shown in red by the environment; cross traffic is shown in green.

Usage:
  python src/eval/visualize_model.py \
      --checkpoint results/sweeps/<sweep>/arch_lstm_s42/checkpoints/final_model.zip \
      --arch lstm
  bash scripts/visualize_model.sh <checkpoint.zip> --arch gru --scenario S3
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.base_env_single import check_ports_available
from src.eval.evaluate_baseline import load_policy_model
from src.scenarios.traffic_scenarios import create_scenario_env


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a rendered SUMO-GUI episode for a trained checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint zip file.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="auto",
        choices=["auto", "mlp", "gru", "lstm"],
        help="Policy architecture (auto detects from experiment_config.json).",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="S3",
        choices=["S1", "S2", "S3", "S4", "S5"],
        help="Traffic scenario to render (default: S3, the training mix).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the simulation.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=(os.environ.get("SUMO_PORT") or None),
        help="SUMO/TraCI port. Default: choose a free port.",
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=1,
        help="Print status every N environment steps (default: 1).",
    )
    return parser.parse_args()


def main():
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

    np.random.seed(args.seed)

    print("\n" + "=" * 76)
    print(" Rendered Policy Visualization (SUMO-GUI)")
    print(f" Checkpoint : {checkpoint_path}")
    print(f" Arch       : {args.arch}")
    print(f" Scenario   : {args.scenario}")
    print(f" Seed       : {args.seed}")
    print("=" * 76 + "\n")

    model, is_recurrent = load_policy_model(checkpoint_path, args.arch)
    print(f"Model loaded (recurrent={is_recurrent}). Opening SUMO-GUI...")

    env = None
    try:
        env = DummyVecEnv(
            [
                lambda: create_scenario_env(
                    scenario_id=args.scenario,
                    root_dir=root_dir,
                    seed=args.seed,
                    port=args.port,
                    render=True,
                )
            ]
        )

        obs = env.reset()
        done = False
        step = 0
        lstm_states = None
        episode_starts = np.ones((1,), dtype=bool)
        final_info = {}
        t0 = time.monotonic()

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
            done = bool(dones[0])
            episode_starts = dones
            final_info = infos[0]
            step += 1

            if args.log_every > 0 and step % args.log_every == 0:
                # Obs index 3 is own speed / MAX_SPEED (13.89 m/s).
                speed_text = ""
                if not done:
                    ego_speed = float(obs[0][3]) * 13.89
                    speed_text = f" | ego_speed={ego_speed:.2f} m/s"
                print(
                    f" step {step:04d} | action={float(np.asarray(action).reshape(-1)[0]):+.3f}"
                    f" | reward={float(np.asarray(reward).reshape(-1)[0]):+.3f}"
                    f"{speed_text} | done={done}"
                )

        telemetry = final_info.get("episode_telemetry", {})
        print("\n" + "-" * 52)
        print(" Episode finished")
        print(f" Real time          : {time.monotonic() - t0:.1f} s")
        print(f" Success            : {telemetry.get('success', 0)}")
        print(f" Collision          : {telemetry.get('collision', 0)}")
        print(f" Traversal time     : {telemetry.get('traversal_time', 0.0):.2f} s")
        print(f" Average speed      : {telemetry.get('average_speed', 0.0):.2f} m/s")
        print(f" Min TTC            : {telemetry.get('min_ttc', float('inf')):.2f} s")
        print(f" Min safe gap       : {telemetry.get('min_safe_gap', 0.0):.2f} s")
        print("-" * 52)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
