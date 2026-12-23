"""Environment construction and observation normalization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from tianshou.env import BaseVectorEnv, DummyVectorEnv, VectorEnvNormObs


@dataclass
class EnvBundle:
    env_id: str
    train_envs: BaseVectorEnv
    eval_envs: BaseVectorEnv
    observation_space: gym.Space
    action_space: gym.Space
    obs_norm: bool
    env_metadata: dict[str, Any]


def build_vector_envs(
    env_id: str,
    seed: int,
    num_train_envs: int = 8,
    num_eval_envs: int = 5,
    obs_norm: bool = True,
    obs_clip: float = 10.0,
) -> EnvBundle:
    """Create vectorized training & independent evaluation environments.

    Evaluation environments always have ``update_obs_rms=False`` so evaluation
    never leaks into or mutates training normalization statistics.
    """
    probe_env = gym.make(env_id)
    obs_space = probe_env.observation_space
    act_space = probe_env.action_space
    spec = probe_env.spec
    env_metadata = {
        "env_id": env_id,
        "gymnasium_version": gym.__version__,
        "max_episode_steps": getattr(spec, "max_episode_steps", None),
        "reward_threshold": getattr(spec, "reward_threshold", None),
        "obs_shape": list(obs_space.shape) if obs_space.shape is not None else None,
        "action_space": str(act_space),
        "obs_norm": obs_norm,
        "obs_clip": obs_clip if obs_norm else None,
    }
    probe_env.close()

    train_envs: BaseVectorEnv = DummyVectorEnv(
        [lambda: gym.make(env_id) for _ in range(num_train_envs)]
    )
    eval_envs: BaseVectorEnv = DummyVectorEnv(
        [lambda: gym.make(env_id) for _ in range(num_eval_envs)]
    )

    if obs_norm:
        train_envs = VectorEnvNormObs(train_envs, update_obs_rms=True, clip_max=obs_clip)
        eval_envs = VectorEnvNormObs(eval_envs, update_obs_rms=False, clip_max=obs_clip)

    train_envs.seed(seed)
    eval_envs.seed(seed + 10_000)

    return EnvBundle(
        env_id=env_id,
        train_envs=train_envs,
        eval_envs=eval_envs,
        observation_space=obs_space,
        action_space=act_space,
        obs_norm=obs_norm,
        env_metadata=env_metadata,
    )


def sync_obs_rms(train_envs: BaseVectorEnv, eval_envs: BaseVectorEnv) -> None:
    """Copy running observation statistics from training envs to frozen eval envs."""
    if isinstance(train_envs, VectorEnvNormObs) and isinstance(eval_envs, VectorEnvNormObs):
        rms = train_envs.get_obs_rms()
        eval_rms = eval_envs.get_obs_rms()
        eval_rms.mean = np.array(rms.mean, copy=True)
        eval_rms.var = np.array(rms.var, copy=True)
        eval_rms.count = float(rms.count)
        eval_rms.clip_max = rms.clip_max
        eval_envs.set_obs_rms(eval_rms)
