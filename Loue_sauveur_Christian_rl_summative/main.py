"""Entry point to play with the trained MicroParcel agent."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict

import imageio
import numpy as np
from stable_baselines3 import DQN, PPO

from environment.custom_env import MicroParcelEnv

ALGOS: Dict[str, object] = {"dqn": DQN, "pg": PPO}
RESULT_FILES = {"dqn": Path("logs/dqn/dqn_results.csv"), "pg": Path("logs/pg/pg_results.csv")}
MODEL_ROOTS = {"dqn": Path("models/dqn"), "pg": Path("models/pg")}


def auto_select_model(algo: str) -> Path:
    result_file = RESULT_FILES[algo]
    if result_file.exists():
        with result_file.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            best_path = None
            best_score = float("-inf")
            for row in reader:
                try:
                    score = float(row.get("mean_reward", "-inf"))
                except ValueError:
                    continue
                if score > best_score and row.get("model_path"):
                    best_score = score
                    best_path = Path(row["model_path"])
            if best_path and best_path.exists():
                return best_path
    # fallback
    candidates = sorted(MODEL_ROOTS[algo].glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No checkpoints for {algo}. Run training first or pass --model-path.")
    return candidates[0]


def rollout(model, env: MicroParcelEnv, episodes: int, record: Path | None) -> None:
    frames = []
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            if record and info.get("frame") is not None:
                frames.append(info["frame"])
            done = terminated or truncated
        print(f"Episode {ep+1}: reward={ep_reward:.2f} cash={info['cash']:.2f}")
    if record and frames:
        record.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(record, frames, fps=env.metadata.get("render_fps", 6))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interact with the MicroParcel agent")
    parser.add_argument("--algo", choices=list(ALGOS.keys()), default="pg")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model_path
    if model_path is None:
        model_path = auto_select_model(args.algo)
        print(f"Auto-selected model {model_path}")

    env = MicroParcelEnv(render_mode="human" if args.render else "rgb_array", seed=args.seed)
    model_cls = ALGOS[args.algo]
    model = model_cls.load(str(model_path))
    rollout(model, env, args.episodes, args.record)
    env.close()


if __name__ == "__main__":
    main()
