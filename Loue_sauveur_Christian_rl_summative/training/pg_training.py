"""Policy-gradient (PPO) training utilities for MicroParcelEnv."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.custom_env import MicroParcelEnv


@dataclass
class PPOConfig:
    id: str
    learning_rate: float
    n_steps: int
    batch_size: int
    gamma: float
    ent_coef: float = 0.0
    clip_range: float = 0.2
    vf_coef: float = 0.5


PPO_SWEEP: List[PPOConfig] = [
    PPOConfig("ppo_baseline", 3e-4, 1024, 128, 0.99, 0.01, 0.2, 0.5),
    PPOConfig("ppo_long", 2e-4, 2048, 256, 0.995, 0.005, 0.15, 0.7),
    PPOConfig("ppo_fast", 5e-4, 512, 64, 0.97, 0.02, 0.25, 0.4),
]


def make_env(seed: int, env_kwargs: Dict):
    def _init():
        return MicroParcelEnv(seed=seed, **env_kwargs)

    return _init


def train_config(config: PPOConfig, args: argparse.Namespace) -> Dict[str, float]:
    env_kwargs = {"max_timesteps": args.env_max_steps}
    env = DummyVecEnv([make_env(args.seed, env_kwargs)])
    log_dir = Path(args.log_dir) / "pg" / config.id
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir) / "pg"
    model_dir.mkdir(parents=True, exist_ok=True)

    model = PPO(
        "MultiInputPolicy",
        env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        gamma=config.gamma,
        ent_coef=config.ent_coef,
        clip_range=config.clip_range,
        vf_coef=config.vf_coef,
        verbose=1,
        tensorboard_log=str(log_dir / "tb"),
    )
    model.learn(total_timesteps=args.total_timesteps)
    model_path = model_dir / f"{config.id}.zip"
    model.save(str(model_path))

    eval_env = MicroParcelEnv(**env_kwargs)
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=args.eval_episodes)

    env.close()
    eval_env.close()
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
    parser = argparse.ArgumentParser(description="PPO training pipeline for MicroParcelEnv")
    parser.add_argument("--total-timesteps", type=int, default=400_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--env-max-steps", type=int, default=120)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--sweep", choices=[cfg.id for cfg in PPO_SWEEP] + ["all"], default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = PPO_SWEEP if args.sweep == "all" else [cfg for cfg in PPO_SWEEP if cfg.id == args.sweep]
    results = []
    for cfg in configs:
        print(f"Training {cfg.id}...")
        metrics = train_config(cfg, args)
        results.append(metrics)
    write_results(results, Path(args.log_dir) / "pg" / "pg_results.csv")


if __name__ == "__main__":
    main()
