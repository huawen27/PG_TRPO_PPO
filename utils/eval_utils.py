"""Independent policy evaluation utility (separate episodes, fixed eval seeds)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
import torch

from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.data import Batch
from tianshou.utils import RunningMeanStd


@dataclass
class EvalResult:
    env_id: str
    n_episodes: int
    deterministic: bool
    eval_seed_base: int
    mean_return: float
    std_return: float
    median_return: float
    min_return: float
    max_return: float
    mean_length: float
    std_length: float
    episode_returns: list[float]
    episode_lengths: list[int]

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def evaluate_policy(
    policy: ProbabilisticActorPolicy,
    env_id: str,
    n_episodes: int = 20,
    deterministic: bool = True,
    eval_seed_base: int = 10_000,
    obs_rms: RunningMeanStd | None = None,
) -> EvalResult:
    """Evaluate a trained policy over ``n_episodes`` independent episodes.

    Each episode ``i`` uses an independent Gymnasium environment reset with
    seed ``eval_seed_base + i``. Training statistics (such as ``obs_rms``) are
    strictly frozen and never updated during evaluation.
    """
    prev_det = policy.deterministic_eval
    prev_train_step = policy.is_within_training_step
    was_training = policy.training

    policy.eval()
    policy.deterministic_eval = deterministic
    policy.is_within_training_step = False

    env = gym.make(env_id)
    returns: list[float] = []
    lengths: list[int] = []

    try:
        for ep in range(n_episodes):
            obs, info = env.reset(seed=eval_seed_base + ep)
            done = False
            ep_ret = 0.0
            ep_len = 0
            while not done:
                obs_in = obs_rms.norm(obs) if obs_rms is not None else obs
                batch = Batch(obs=np.expand_dims(obs_in, axis=0), info=[info])
                out = policy(batch)
                act_raw = out.act[0]
                act_env = policy.map_action(act_raw)
                obs, reward, terminated, truncated, info = env.step(act_env)
                ep_ret += float(reward)
                ep_len += 1
                done = bool(terminated or truncated)
            returns.append(ep_ret)
            lengths.append(ep_len)
    finally:
        env.close()
        policy.deterministic_eval = prev_det
        policy.is_within_training_step = prev_train_step
        if was_training:
            policy.train()

    ret_arr = np.asarray(returns, dtype=np.float64)
    len_arr = np.asarray(lengths, dtype=np.float64)
    return EvalResult(
        env_id=env_id,
        n_episodes=n_episodes,
        deterministic=deterministic,
        eval_seed_base=eval_seed_base,
        mean_return=float(ret_arr.mean()),
        std_return=float(ret_arr.std(ddof=0)),
        median_return=float(np.median(ret_arr)),
        min_return=float(ret_arr.min()),
        max_return=float(ret_arr.max()),
        mean_length=float(len_arr.mean()),
        std_length=float(len_arr.std(ddof=0)),
        episode_returns=returns,
        episode_lengths=lengths,
    )
