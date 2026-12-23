"""Standalone independent evaluator for saved CustomPPO checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils import RunningMeanStd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.custom_ppo import CustomPPO
from utils.eval_utils import evaluate_policy
from utils.networks import build_actor_critic


def load_obs_rms(raw: dict | None) -> RunningMeanStd | None:
    if raw is None:
        return None
    rms = RunningMeanStd(clip_max=raw.get("clip_max", 10.0))
    rms.mean = np.asarray(raw["mean"], dtype=np.float64)
    rms.var = np.asarray(raw["var"], dtype=np.float64)
    rms.count = float(raw["count"])
    return rms


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved CustomPPO checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed-base", type=int, default=20_000)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    cli_cfg = ckpt["config"]["cli_args"]
    env_id = cli_cfg["env"]

    probe = gym.make(env_id)
    net_bundle = build_actor_critic(
        observation_space=probe.observation_space,
        action_space=probe.action_space,
        hidden_sizes=cli_cfg["hidden_sizes"],
        activation=cli_cfg["activation"],
        device=args.device,
        deterministic_eval=args.deterministic,
    )
    probe.close()

    algo = CustomPPO(
        policy=net_bundle.policy,
        critic=net_bundle.critic,
        optim=AdamOptimizerFactory(lr=cli_cfg["lr"]),
        eps_clip=cli_cfg["eps_clip"],
        vf_coef=cli_cfg["vf_coef"],
        ent_coef=cli_cfg["ent_coef"],
        gae_lambda=cli_cfg["gae_lambda"],
        gamma=cli_cfg["gamma"],
    )
    algo.load_state_dict(ckpt["algorithm_state_dict"])
    obs_rms = load_obs_rms(ckpt.get("obs_rms"))

    res = evaluate_policy(
        policy=algo.policy,
        env_id=env_id,
        n_episodes=args.episodes,
        deterministic=args.deterministic,
        eval_seed_base=args.seed_base,
        obs_rms=obs_rms,
    )
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
