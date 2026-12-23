"""Actor-Critic network builder with standard PPO orthogonal initialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Independent, Normal

from tianshou.algorithm.modelfree.reinforce import (
    DiscreteActorPolicy,
    ProbabilisticActorPolicy,
)
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic, ContinuousCritic
from tianshou.utils.net.discrete import DiscreteActor, DiscreteCritic


@dataclass
class ActorCriticBundle:
    policy: ProbabilisticActorPolicy
    critic: nn.Module
    actor_params: int
    critic_params: int
    action_type: str


def _continuous_dist_fn(loc_scale: tuple[torch.Tensor, torch.Tensor]) -> Independent:
    loc, scale = loc_scale
    return Independent(Normal(loc, scale), 1)


def _discrete_dist_fn(logits: torch.Tensor) -> Categorical:
    return Categorical(logits=logits)


def _init_orthogonal(module: nn.Module, gain: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_actor_critic(
    observation_space: gym.Space,
    action_space: gym.Space,
    hidden_sizes: Sequence[int] = (64, 64),
    activation: str = "tanh",
    device: str | torch.device = "cpu",
    action_bound_method: str = "clip",
    deterministic_eval: bool = True,
    init_log_std: float = -0.5,
) -> ActorCriticBundle:
    """Build separate Actor and Critic MLPs matching Schulman et al. (2017) & Tianshou.

    Using separate Actor and Critic networks avoids gradient interference between
    policy and value objectives and facilitates direct comparison with PG and TRPO.
    """
    act_cls = nn.Tanh if activation.lower() == "tanh" else nn.ReLU
    state_shape = observation_space.shape
    assert state_shape is not None, "Observation space must have a defined shape."

    net_a = Net(
        state_shape=state_shape,
        hidden_sizes=list(hidden_sizes),
        activation=act_cls,
    )
    net_c = Net(
        state_shape=state_shape,
        hidden_sizes=list(hidden_sizes),
        activation=act_cls,
    )

    if isinstance(action_space, gym.spaces.Box):
        action_shape = action_space.shape
        assert action_shape is not None
        actor = ContinuousActorProbabilistic(
            preprocess_net=net_a,
            action_shape=action_shape,
            unbounded=True,
            conditioned_sigma=False,
        ).to(device)
        critic = ContinuousCritic(preprocess_net=net_c).to(device)

        # Standard PPO orthogonal initialization
        actor.preprocess.apply(lambda m: _init_orthogonal(m, gain=float(np.sqrt(2.0))))
        actor.mu.apply(lambda m: _init_orthogonal(m, gain=0.01))
        nn.init.constant_(actor.sigma_param, init_log_std)

        critic.preprocess.apply(lambda m: _init_orthogonal(m, gain=float(np.sqrt(2.0))))
        critic.last.apply(lambda m: _init_orthogonal(m, gain=1.0))

        policy = ProbabilisticActorPolicy(
            actor=actor,
            dist_fn=_continuous_dist_fn,
            action_space=action_space,
            observation_space=observation_space,
            deterministic_eval=deterministic_eval,
            action_scaling=True,
            action_bound_method=action_bound_method,  # type: ignore[arg-type]
        )
        action_type = "continuous"

    elif isinstance(action_space, gym.spaces.Discrete):
        action_shape = int(action_space.n)
        actor = DiscreteActor(
            preprocess_net=net_a,
            action_shape=action_shape,
            softmax_output=False,
        ).to(device)
        critic = DiscreteCritic(preprocess_net=net_c).to(device)

        actor.preprocess.apply(lambda m: _init_orthogonal(m, gain=float(np.sqrt(2.0))))
        actor.last.apply(lambda m: _init_orthogonal(m, gain=0.01))
        critic.preprocess.apply(lambda m: _init_orthogonal(m, gain=float(np.sqrt(2.0))))
        critic.last.apply(lambda m: _init_orthogonal(m, gain=1.0))

        policy = DiscreteActorPolicy(
            actor=actor,
            dist_fn=_discrete_dist_fn,
            action_space=action_space,
            observation_space=observation_space,
            deterministic_eval=deterministic_eval,
        )
        action_type = "discrete"
    else:
        raise ValueError(f"Unsupported action space: {action_space}")

    actor_params = sum(p.numel() for p in actor.parameters() if p.requires_grad)
    critic_params = sum(p.numel() for p in critic.parameters() if p.requires_grad)

    return ActorCriticBundle(
        policy=policy,
        critic=critic,
        actor_params=actor_params,
        critic_params=critic_params,
        action_type=action_type,
    )
