"""
wandb_utils.py
--------------
Weights & Biases (wandb) integration for Stable-Baselines3 training runs.
"""

import os

import numpy as np


def add_wandb_args(parser):
    """Add standard W&B CLI arguments to an ArgumentParser."""
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=os.environ.get("WANDB_MODE", "online"),
        choices=["online", "offline", "disabled"],
        help="Weights & Biases logging mode (default: online, or $WANDB_MODE).",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=os.environ.get("WANDB_PROJECT", "md_aim"),
        help="Weights & Biases project name (default: md_aim, or $WANDB_PROJECT).",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=os.environ.get("WANDB_ENTITY") or None,
        help="Weights & Biases entity/team (default: $WANDB_ENTITY or logged-in default).",
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default=None,
        help="Weights & Biases run group name.",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="Override Weights & Biases run name.",
    )
    parser.add_argument(
        "--wandb_tags",
        type=str,
        nargs="+",
        default=None,
        help="Optional Weights & Biases tags.",
    )


def build_wandb_cli_args(args, default_group=None, run_name=None):
    """Build subprocess CLI flags forwarding W&B settings."""
    cmd = [
        "--wandb_mode", str(args.wandb_mode),
        "--wandb_project", str(args.wandb_project),
    ]
    if args.wandb_entity:
        cmd.extend(["--wandb_entity", str(args.wandb_entity)])
    group = args.wandb_group if args.wandb_group is not None else default_group
    if group:
        cmd.extend(["--wandb_group", str(group)])
    effective_run_name = run_name if run_name is not None else getattr(args, "wandb_run_name", None)
    if effective_run_name:
        cmd.extend(["--wandb_run_name", str(effective_run_name)])
    if getattr(args, "wandb_tags", None):
        cmd.extend(["--wandb_tags", *args.wandb_tags])
    return cmd


def init_wandb_run(cfg, default_run_name, log_dir):
    """Initialize a W&B run unless ``cfg.wandb_mode == 'disabled'``."""
    mode = getattr(cfg, "wandb_mode", "disabled")
    if mode == "disabled":
        return None

    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb is required when --wandb_mode is not 'disabled'. "
            "Install it with: pip install wandb (or pass --wandb_mode disabled)."
        ) from exc

    tags = list(cfg.wandb_tags) if getattr(cfg, "wandb_tags", None) else []
    if getattr(cfg, "arch", None) and cfg.arch not in tags:
        tags.append(cfg.arch)

    return wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        group=cfg.wandb_group,
        name=cfg.wandb_run_name or default_run_name,
        tags=tags or None,
        mode=mode,
        dir=log_dir,
        config=vars(cfg),
    )


def create_wandb_callback(wandb_run):
    """Create an SB3 callback that attaches a W&B KVWriter to the logger."""
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import KVWriter

    class WandbOutputFormat(KVWriter):
        """SB3 logger output format that forwards scalar metrics to W&B."""

        def __init__(self, run):
            self.wandb_run = run

        def write(self, key_values, key_excluded, step=0):
            payload = {}
            for key, value in key_values.items():
                if key_excluded:
                    excluded = key_excluded.get(key)
                    if excluded and ("wandb" in excluded or "tensorboard" in excluded):
                        continue
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float, np.number)):
                    scalar = float(value)
                    if np.isfinite(scalar):
                        payload[key] = scalar

            if payload:
                self.wandb_run.log(payload, step=int(step))

        def close(self):
            pass

    class WandbLoggerCallback(BaseCallback):
        """Attaches ``WandbOutputFormat`` to the SB3 logger at training start."""

        def __init__(self, run, verbose=0):
            super().__init__(verbose)
            self.wandb_run = run

        def _on_training_start(self) -> None:
            if self.wandb_run is None or self.logger is None:
                return
            if not any(isinstance(fmt, WandbOutputFormat) for fmt in self.logger.output_formats):
                self.logger.output_formats.append(WandbOutputFormat(self.wandb_run))

        def _on_step(self) -> bool:
            return True

    return WandbLoggerCallback(wandb_run)
