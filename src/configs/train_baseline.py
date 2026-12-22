"""
train_baseline.py
-----------------
Train the single baseline agent with the cross-attention policy.

The baseline uses:
  - Fixed discount gamma (0.998 by default)
  - Single value head
  - Standard PPO
  - The 47-dim observation and scalar reward from AlphaEnv

Usage:
  python src/configs/train_baseline.py
  python src/configs/train_baseline.py --timesteps 2000000 --num_workers 48
"""

import argparse
import json
import os
import random
import sys
from copy import deepcopy
from datetime import datetime

import numpy as np

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from flow.core.params import (
    VehicleParams,
    NetParams,
    InitialConfig,
    TrafficLightParams,
    EnvParams,
    SumoParams,
    SumoCarFollowingParams,
    InFlows,
)
from flow.controllers import RLController, IDMController
from networks.asymetric_random import AsymmetricRandomNetwork

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from src.envs.alpha_env import AlphaEnv
from src.envs.base_env_single import check_ports_available
from src.models.attention_model import AttentionFeatureExtractor
from src.wandb_utils import add_wandb_args, create_wandb_callback, init_wandb_run


def parse_args():
    parser = argparse.ArgumentParser(description="Train the baseline intersection agent.")
    # Discount & GAE
    parser.add_argument("--gamma", type=float, default=0.998,
                        help="Fixed discount factor.")
    parser.add_argument("--gae_lambda", type=float, default=0.95,
                        help="GAE lambda parameter.")
    # Reward parameters
    parser.add_argument("--collision_penalty", type=float, default=-1.0,
                        help="Terminal collision penalty.")
    parser.add_argument("--goal_reward", type=float, default=1.0,
                        help="Terminal goal reward.")
    parser.add_argument("--progress_reward", type=float, default=0.001,
                        help="Per-step reward when the agent moves forward.")
    # Training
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
                        help="Random seed.")
    parser.add_argument("--port", type=int,
                        default=(os.environ.get("SUMO_PORT") or None),
                        help="SUMO/TraCI base port. Default: choose a free port.")
    # Logging and checkpoints
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Checkpoint directory.")
    parser.add_argument("--tensorboard_dir", type=str, default=None,
                        help="TensorBoard log directory.")
    add_wandb_args(parser)
    return parser.parse_args()


class BaselineTelemetryCallback(BaseCallback):
    """Aggregates episode telemetry and logs it to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._reset()

    def _reset(self):
        self._episodes = 0
        self._successes = 0
        self._collisions = 0
        self._sum_speed = 0.0
        self._sum_safe_gap = 0.0
        self._sum_min_ttc = 0.0
        self._sum_braking = 0
        self._sum_traversal_time = 0.0
        self._sum_mean_jerk = 0.0
        self._sum_progress_reward = 0.0
        self._sum_goal_reward = 0.0
        self._sum_collision_penalty = 0.0
        self._sum_total_reward = 0.0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            tele = info.get("episode_telemetry")
            if tele is None:
                continue

            self._episodes += 1
            if tele.get("success", 0) == 1:
                self._successes += 1
            if tele.get("collision", 0) == 1:
                self._collisions += 1

            self._sum_speed += float(tele.get("average_speed", 0.0))
            self._sum_safe_gap += float(tele.get("min_safe_gap", 5.0))
            self._sum_min_ttc += float(tele.get("min_ttc", 99.0))
            self._sum_braking += int(tele.get("emergency_braking_count", 0))
            self._sum_traversal_time += float(tele.get("traversal_time", 0.0))
            self._sum_mean_jerk += float(tele.get("mean_abs_jerk", 0.0))

            self._sum_progress_reward += float(tele.get("progress_reward", 0.0))
            self._sum_goal_reward += float(tele.get("goal_reward", 0.0))
            self._sum_collision_penalty += float(
                tele.get("collision_penalty", 0.0)
            )
            self._sum_total_reward += float(tele.get("total_reward", 0.0))
        return True

    def _on_rollout_end(self) -> bool:
        n = max(self._episodes, 1)
        if self._episodes > 0:
            self.logger.record("traffic/completed_episodes", self._episodes)
            self.logger.record("traffic/success_rate", self._successes / n)
            self.logger.record("traffic/collision_rate", self._collisions / n)
            self.logger.record("traffic/average_speed", self._sum_speed / n)
            self.logger.record("traffic/min_safe_gap", self._sum_safe_gap / n)
            self.logger.record("traffic/min_ttc", self._sum_min_ttc / n)
            self.logger.record(
                "traffic/emergency_braking_per_ep", self._sum_braking / n
            )
            self.logger.record(
                "traffic/traversal_time", self._sum_traversal_time / n
            )
            self.logger.record("traffic/mean_abs_jerk", self._sum_mean_jerk / n)
            self.logger.record(
                "rewards/progress_reward", self._sum_progress_reward / n
            )
            self.logger.record("rewards/goal_reward", self._sum_goal_reward / n)
            self.logger.record(
                "rewards/collision_penalty", self._sum_collision_penalty / n
            )
            self.logger.record("rewards/total_reward", self._sum_total_reward / n)

        self._reset()
        return True


def create_env_factory(args, worker_idx=0):
    root_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    net_file = os.path.join(
        root_dir, "networks", "100m_right_before_left.net.xml"
    )

    # Training inflows: all medium (275 veh/h) on N, S, E; ego from West.
    inflow = InFlows()
    inflow.add(veh_type="NonRL", edge="E#T-X", probability=275.0 / 3600.0,
               depart_lane=0, depart_speed=0, begin=1, color="green")
    inflow.add(veh_type="NonRL", edge="E#R-X", probability=275.0 / 3600.0,
               depart_lane=0, depart_speed=0, begin=1, color="green")
    inflow.add(veh_type="NonRL", edge="E#D-X", probability=275.0 / 3600.0,
               depart_lane=0, depart_speed=0, begin=1, color="green")
    inflow.add(veh_type="RL", edge="E#L-X", probability=0.3,
               depart_lane=0, depart_speed=0, begin=50, color="blue")

    vehicles = VehicleParams()
    rl_cfp = SumoCarFollowingParams(
        speed_mode=1,
        accel=2.6,
        decel=4.5,
        sigma=0.0,
        tau=0.8,
        min_gap=2.5,
        max_speed=55.0,
        speed_factor=1.0,
        speed_dev=0.0,
        impatience=0.0,
        car_follow_model="IDM",
    )
    non_rl_cfp = SumoCarFollowingParams(
        speed_mode=31,
        accel=2.6,
        decel=4.5,
        sigma=0.0,
        tau=0.8,
        min_gap=2.5,
        max_speed=55.0,
        speed_factor=1.0,
        speed_dev=0.0,
        impatience=0.0,
        car_follow_model="IDM",
    )
    vehicles.add(
        veh_id="RL",
        acceleration_controller=(RLController, {}),
        initial_speed=0,
        num_vehicles=0,
        car_following_params=rl_cfp,
        lane_change_params=None,
        color="blue",
    )
    vehicles.add(
        veh_id="NonRL",
        acceleration_controller=(IDMController, {}),
        initial_speed=0,
        num_vehicles=0,
        car_following_params=non_rl_cfp,
        lane_change_params=None,
        color="red",
    )

    net_params = NetParams(osm_path=None, template=net_file, inflows=inflow)
    initial_config = InitialConfig(
        shuffle=False,
        spacing="uniform",
        min_gap=12,
        perturbation=5.0,
        x0=5,
        bunching=0,
        lanes_distribution=float("inf"),
        edges_distribution=["E#D-X", "E#L-X", "E#R-X", "E#T-X"],
    )
    env_params = EnvParams(
        additional_params={
            "max_accel": 2.6,
            "max_decel": 4.5,
            "target_velocity": 55.0,
            "sort_vehicles": False,
        },
        horizon=180,
        warmup_steps=50,
        sims_per_step=1,
        evaluate=False,
        clip_actions=True,
    )
    port = getattr(args, "port", None)
    if port is not None:
        port = int(port) + int(worker_idx)

    sim_params = SumoParams(
        port=port,
        sim_step=0.25,
        lateral_resolution=None,
        no_step_log=True,
        render=False,
        save_render=False,
        sight_radius=25,
        show_radius=False,
        pxpm=2,
        force_color_update=False,
        overtake_right=False,
        seed=args.seed,
        restart_instance=True,
        print_warnings=False,
        teleport_time=0,
        num_clients=1,
        color_by_speed=False,
        use_ballistic=False,
    )

    worker_seed = int(args.seed) + int(worker_idx) * 10000

    def _make():
        random.seed(worker_seed)
        np.random.seed(worker_seed % (2 ** 32))
        net = AsymmetricRandomNetwork(
            name="AlphaEnv-Train",
            vehicles=deepcopy(vehicles),
            net_params=net_params,
            initial_config=initial_config,
            traffic_lights=TrafficLightParams(),
        )
        env = AlphaEnv(
            env_params=env_params,
            sim_params=deepcopy(sim_params),
            network=net,
            simulator="traci",
            seed=worker_seed,
            goal_reward=args.goal_reward,
            fail_penalty=args.collision_penalty,
            progress_reward=args.progress_reward,
        )
        return Monitor(env)

    return _make


def train_run(cfg):
    root_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )

    rollout_batch_size = cfg.num_workers * cfg.n_steps
    if cfg.batch_size is None:
        cfg.batch_size = max(1, rollout_batch_size // 4)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"baseline_{cfg.arch}_g{cfg.gamma}_lr{cfg.learning_rate}_s{cfg.seed}_{timestamp}"
    )

    checkpoint_root = cfg.checkpoint_dir or os.path.join(
        root_dir, "checkpoints", "baseline", run_name
    )
    tensorboard_dir = cfg.tensorboard_dir or os.path.join(
        root_dir, "tensorboard_logs", "baseline", run_name
    )
    os.makedirs(checkpoint_root, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    with open(os.path.join(checkpoint_root, "experiment_config.json"), "w") as f:
        json.dump(vars(cfg), f, indent=2)

    print("\n" + "=" * 76)
    print(" Baseline PPO Training (cross-attention policy)")
    print(f" Run name        : {run_name}")
    print(f" Architecture    : {cfg.arch}")
    print(f" Checkpoint root : {checkpoint_root}")
    print(f" Tensorboard dir : {tensorboard_dir}")
    print(f" Gamma           : {cfg.gamma}")
    print(f" GAE lambda      : {cfg.gae_lambda}")
    print(f" Timesteps       : {cfg.timesteps} across {cfg.num_workers} workers")
    print(f" Rollout batch   : {rollout_batch_size} ({cfg.num_workers} x {cfg.n_steps})")
    print(f" Minibatch size  : {cfg.batch_size} | Epochs : {cfg.n_epochs}")
    print(f" Learning rate   : {cfg.learning_rate}")
    print(f" Seed            : {cfg.seed}")
    print(f" W&B mode        : {cfg.wandb_mode} (project={cfg.wandb_project})")
    print("=" * 76 + "\n")

    set_random_seed(cfg.seed)

    if cfg.port is not None:
        num_ports = cfg.num_workers if cfg.num_workers > 1 else 1
        ports = [int(cfg.port) + idx for idx in range(num_ports)]
        try:
            check_ports_available(ports)
        except RuntimeError as exc:
            print("\nERROR: %s\n" % exc)
            sys.exit(2)

    if cfg.num_workers > 1:
        vec_env = SubprocVecEnv(
            [create_env_factory(cfg, worker_idx=i) for i in range(cfg.num_workers)]
        )
    else:
        vec_env = DummyVecEnv([create_env_factory(cfg)])

    policy_kwargs = dict(
        features_extractor_class=AttentionFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=256,
            ego_features=7,
            leader_features=5,
            neighbor_features=6,
            max_neighbors=5,
            embed_dim=64,
            num_heads=4,
        ),
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )

    if cfg.arch == "mlp":
        algo_cls = PPO
        policy = "MlpPolicy"
    else:
        try:
            from sb3_contrib import RecurrentPPO
        except ImportError as exc:
            raise ImportError(
                "sb3-contrib is required for --arch gru/lstm. "
                "Install it with: pip install sb3-contrib"
            ) from exc

        algo_cls = RecurrentPPO
        policy_kwargs.update(
            lstm_hidden_size=cfg.rnn_hidden_size,
            n_lstm_layers=cfg.n_rnn_layers,
        )
        if cfg.arch == "lstm":
            policy = "MlpLstmPolicy"
        else:
            from src.models.recurrent_policies import GRUActorCriticPolicy

            policy = GRUActorCriticPolicy

    model = algo_cls(
        policy,
        vec_env,
        gamma=cfg.gamma,
        policy_kwargs=policy_kwargs,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        n_epochs=cfg.n_epochs,
        gae_lambda=cfg.gae_lambda,
        clip_range=0.25,
        max_grad_norm=0.5,
        ent_coef=0.01,
        tensorboard_log=tensorboard_dir,
        verbose=1,
    )

    wandb_run = init_wandb_run(cfg, default_run_name=run_name, log_dir=tensorboard_dir)
    callbacks = [BaselineTelemetryCallback()]
    if wandb_run is not None:
        callbacks.append(create_wandb_callback(wandb_run))

    try:
        model.learn(
            total_timesteps=cfg.timesteps,
            callback=callbacks,
        )
    finally:
        final_model_path = os.path.join(checkpoint_root, "final_model")
        model.save(final_model_path)
        print(f"\nModel checkpoint saved -> {final_model_path}.zip")
        vec_env.close()
        if wandb_run is not None:
            wandb_run.finish()

    print("\n--- TRAINING COMPLETE ---\n")


def main():
    args = parse_args()
    train_run(args)


if __name__ == "__main__":
    main()
