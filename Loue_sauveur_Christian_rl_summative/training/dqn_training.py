"""Train DQN agents on the MicroParcelEnv with sweepable hyperparameters."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.custom_env import MicroParcelEnv


@dataclass
class SweepConfig:
    id: str
    learning_rate: float
    buffer_size: int
    batch_size: int
    gamma: float
    train_freq: int
    exploration_fraction: float = 0.2
    target_update_interval: int = 1_000


DQN_SWEEP: List[SweepConfig] = [
    SweepConfig("dqn_baseline", 1e-3, 10_000, 128, 0.99, 4, 0.2, 1_000),
    SweepConfig("dqn_fast", 2e-3, 8_000, 64, 0.95, 1, 0.3, 800),
    SweepConfig("dqn_stable", 5e-4, 20_000, 256, 0.995, 4, 0.15, 2_000),
]


def make_env(seed: int, env_kwargs: Dict):
    def _init():
        return MicroParcelEnv(seed=seed, **env_kwargs)

    return _init


def train_config(config: SweepConfig, args: argparse.Namespace) -> Dict[str, float]:
    env_kwargs = {"max_timesteps": args.env_max_steps}
    env = DummyVecEnv([make_env(args.seed, env_kwargs)])
    log_dir = Path(args.log_dir) / "dqn" / config.id
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir) / "dqn"
    model_dir.mkdir(parents=True, exist_ok=True)

    model = DQN(
        "MultiInputPolicy",
        env,
        learning_rate=config.learning_rate,
        buffer_size=config.buffer_size,
        batch_size=config.batch_size,
        gamma=config.gamma,
        train_freq=config.train_freq,
        exploration_fraction=config.exploration_fraction,
        target_update_interval=config.target_update_interval,
        verbose=1,
        tensorboard_log=str(log_dir / "tb"),
    )
    model.learn(total_timesteps=args.total_timesteps)
    model_path = model_dir / f"{config.id}.zip"
    model.save(str(model_path))

    mean_reward, std_reward = evaluate_policy(model, MicroParcelEnv(**env_kwargs), n_eval_episodes=args.eval_episodes)

    env.close()
    return {
        "id": config.id,
        "mean_reward": float(mean_reward),
        "std_reward": float(std_reward),
        "model_path": str(model_path),
    }


def write_results(rows: Iterable[Dict[str, float]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "mean_reward", "std_reward", "model_path"]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DQN training pipeline for MicroParcelEnv")
    parser.add_argument("--total-timesteps", type=int, default=250_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-max-steps", type=int, default=120)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--sweep", choices=[cfg.id for cfg in DQN_SWEEP] + ["all"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = DQN_SWEEP if args.sweep == "all" else [cfg for cfg in DQN_SWEEP if cfg.id == args.sweep]
    results: List[Dict[str, float]] = []
    for cfg in configs:
        print(f"Training {cfg.id}...")
        metrics = train_config(cfg, args)
        results.append(metrics)
    write_results(results, Path(args.log_dir) / "dqn" / "dqn_results.csv")


if __name__ == "__main__":
    main()
