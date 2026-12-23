"""Unit verification tests auditing CustomVPG, CustomReinforce, and CustomTRPO math vs code.

Run:
    python tests/test_pg_trpo_math.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tianshou.algorithm.algorithm_base import policy_within_training_step
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv

warnings.filterwarnings(
    "ignore",
    message="action_scaling and action_bound_method are only intended",
    category=UserWarning,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms import CustomReinforce, CustomTRPO, CustomVPG
from utils.networks import build_actor_critic


def test_trpo_enforces_exact_kl_constraint() -> None:
    """Verify CustomTRPO strictly enforces empirical mean exact KL <= max_kl via line search."""
    torch.manual_seed(0)
    np.random.seed(0)

    envs = DummyVectorEnv([lambda: gym.make("Hopper-v5") for _ in range(2)])
    envs.seed(0)
    probe = gym.make("Hopper-v5")
    bundle = build_actor_critic(probe.observation_space, probe.action_space)
    probe.close()

    max_kl = 0.01
    algo = CustomTRPO(
        policy=bundle.policy,
        critic=bundle.critic,
        optim=AdamOptimizerFactory(lr=1e-3),
        max_kl=max_kl,
        cg_iters=10,
        critic_epochs=2,
    )
    buf = VectorReplayBuffer(total_size=512, buffer_num=2)
    collector = Collector(algo, envs, buf)
    collector.reset(gym_reset_kwargs={"seed": 0})

    kls = []
    accepted = 0
    for _ in range(5):
        buf.reset()
        with policy_within_training_step(algo.policy):
            collector.collect(n_step=256)
            stats = algo.update(buffer=buf, batch_size=None, repeat=1)
        assert algo.last_post_update_exact_kl <= max_kl + 1e-7, (
            f"TRPO violated KL bound: {algo.last_post_update_exact_kl} > {max_kl}"
        )
        kls.append(algo.last_post_update_exact_kl)
        accepted += stats.line_search_accepted

    envs.close()
    assert accepted >= 1, "Expected at least one accepted TRPO line-search step"
    print(
        f"[PASS] test_trpo_enforces_exact_kl_constraint "
        f"(max_kl={max_kl}, max_observed_kl={max(kls):.6f}, accepted={accepted}/5)"
    )


def test_vpg_and_reinforce_exact_kl_and_update() -> None:
    """Verify CustomVPG and CustomReinforce run cleanly and log finite exact KL."""
    torch.manual_seed(1)
    np.random.seed(1)

    envs = DummyVectorEnv([lambda: gym.make("Hopper-v5") for _ in range(2)])
    envs.seed(1)
    probe = gym.make("Hopper-v5")

    # Test CustomVPG
    bundle_vpg = build_actor_critic(probe.observation_space, probe.action_space)
    vpg = CustomVPG(
        policy=bundle_vpg.policy,
        critic=bundle_vpg.critic,
        actor_optim=AdamOptimizerFactory(lr=3e-3),
        critic_optim=AdamOptimizerFactory(lr=1e-3),
        critic_epochs=2,
    )
    buf = VectorReplayBuffer(total_size=512, buffer_num=2)
    col = Collector(vpg, envs, buf)
    col.reset(gym_reset_kwargs={"seed": 1})
    with policy_within_training_step(vpg.policy):
        col.collect(n_step=256)
        stats_vpg = vpg.update(buffer=buf, batch_size=None, repeat=1)
    assert np.isfinite(vpg.last_post_update_exact_kl) and vpg.last_post_update_exact_kl > 0.0
    assert stats_vpg.gradient_steps > 1

    # Test CustomReinforce
    bundle_rf = build_actor_critic(probe.observation_space, probe.action_space)
    rf = CustomReinforce(
        policy=bundle_rf.policy,
        optim=AdamOptimizerFactory(lr=3e-3),
        gamma=0.99,
        batch_return_norm=True,
    )
    buf2 = VectorReplayBuffer(total_size=512, buffer_num=2)
    col2 = Collector(rf, envs, buf2)
    col2.reset(gym_reset_kwargs={"seed": 1})
    with policy_within_training_step(rf.policy):
        col2.collect(n_step=256)
        stats_rf = rf.update(buffer=buf2, batch_size=None, repeat=1)
    assert np.isfinite(rf.last_post_update_exact_kl) and rf.last_post_update_exact_kl > 0.0
    assert stats_rf.gradient_steps == 1

    probe.close()
    envs.close()
    print(
        f"[PASS] test_vpg_and_reinforce_exact_kl_and_update "
        f"(vpg_kl={vpg.last_post_update_exact_kl:.5f}, reinforce_kl={rf.last_post_update_exact_kl:.5f})"
    )


if __name__ == "__main__":
    test_trpo_enforces_exact_kl_constraint()
    test_vpg_and_reinforce_exact_kl_and_update()
    print("All PG and TRPO verification tests passed!")
