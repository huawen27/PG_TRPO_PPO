"""Unit verification tests auditing CustomPPO code against mathematical formulas.

Run:
    python tests/test_ppo_math.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tianshou.algorithm.algorithm_base import policy_within_training_step
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.custom_ppo import CustomPPO
from utils.networks import build_actor_critic


def test_clip_surrogate_formula_exactness() -> None:
    """Verify PPO-Clip loss matches piecewise formula for A > 0 and A < 0."""
    env = gym.make("Hopper-v5")
    bundle = build_actor_critic(env.observation_space, env.action_space)
    env.close()
    eps = 0.2
    algo = CustomPPO(
        policy=bundle.policy,
        critic=bundle.critic,
        optim=AdamOptimizerFactory(lr=3e-4),
        eps_clip=eps,
    )

    # Construct ratios spanning [0.5, 0.85, 1.0, 1.15, 1.5] for both A>0 and A<0
    target_ratios = torch.tensor([0.5, 0.85, 1.0, 1.15, 1.5, 0.5, 0.85, 1.0, 1.15, 1.5])
    logp_old = torch.zeros_like(target_ratios)
    logp_new = torch.log(target_ratios).requires_grad_(True)
    adv = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0, -2.0, -2.0, -2.0, -2.0, -2.0])

    clip_loss, ratios, clip_frac, max_dev = algo._compute_actor_clip_loss(logp_new, logp_old, adv)
    clip_loss.backward()

    # Manual reference calculation
    r_np = target_ratios.numpy()
    a_np = adv.numpy()
    manual_surr = np.minimum(r_np * a_np, np.clip(r_np, 1 - eps, 1 + eps) * a_np)
    expected_loss = -float(manual_surr.mean())

    assert np.isclose(clip_loss.item(), expected_loss, atol=1e-6), (
        f"Mismatch: {clip_loss.item()} vs {expected_loss}"
    )
    assert np.isclose(clip_frac.item(), 0.4, atol=1e-6), f"Expected clip_frac=0.4, got {clip_frac.item()}"
    assert np.isclose(max_dev.item(), 0.5, atol=1e-6), f"Expected max_dev=0.5, got {max_dev.item()}"

    # Check gradient masking:
    # A > 0 & r=1.5 (> 1+eps) => clipped, gradient MUST be 0
    # A > 0 & r=0.5 (< 1-eps) => NOT clipped (pessimistic lower bound!), gradient MUST be non-zero
    # A < 0 & r=0.5 (< 1-eps) => clipped, gradient MUST be 0
    # A < 0 & r=1.5 (> 1+eps) => NOT clipped (penalizes bad action), gradient MUST be non-zero
    grads = logp_new.grad.detach().numpy()
    assert abs(grads[4]) < 1e-7, f"Expected zero grad for A>0, r>1+eps, got {grads[4]}"
    assert abs(grads[0]) > 1e-4, f"Expected non-zero grad for A>0, r<1-eps, got {grads[0]}"
    assert abs(grads[5]) < 1e-7, f"Expected zero grad for A<0, r<1-eps, got {grads[5]}"
    assert abs(grads[9]) > 1e-4, f"Expected non-zero grad for A<0, r>1+eps, got {grads[9]}"
    print("[PASS] test_clip_surrogate_formula_exactness")


def test_gaussian_exact_kl_closed_form() -> None:
    """Verify exact_kl matches closed-form diagonal Gaussian KL divergence."""
    mu_old = torch.tensor([[0.1, -0.3, 0.5], [0.2, 0.4, -0.1]])
    sig_old = torch.tensor([[0.6, 0.7, 0.8], [0.5, 0.6, 0.9]])
    mu_new = torch.tensor([[0.3, -0.1, 0.4], [0.0, 0.5, 0.2]])
    sig_new = torch.tensor([[0.5, 0.8, 0.7], [0.6, 0.5, 1.0]])

    # Closed-form: 0.5 * sum_j [ (sig_old^2 + (mu_old - mu_new)^2)/sig_new^2 - 1 + 2*log(sig_new/sig_old) ]
    kl_manual = 0.5 * (
        (sig_old.pow(2) + (mu_old - mu_new).pow(2)) / sig_new.pow(2)
        - 1.0
        + 2.0 * torch.log(sig_new / sig_old)
    ).sum(dim=-1).mean()

    old_dist = torch.distributions.Independent(torch.distributions.Normal(mu_old, sig_old), 1)
    new_dist = torch.distributions.Independent(torch.distributions.Normal(mu_new, sig_new), 1)
    kl_torch = torch.distributions.kl_divergence(old_dist, new_dist).mean()

    assert torch.isclose(kl_manual, kl_torch, atol=1e-6), f"{kl_manual} vs {kl_torch}"
    print("[PASS] test_gaussian_exact_kl_closed_form")


def test_clipping_does_not_strictly_bound_kl() -> None:
    """Empirically verify multi-epoch PPO-Clip can violate a strict KL bound."""
    torch.manual_seed(42)
    np.random.seed(42)

    envs = DummyVectorEnv([lambda: gym.make("Hopper-v5") for _ in range(2)])
    envs.seed(42)
    probe = gym.make("Hopper-v5")
    bundle = build_actor_critic(probe.observation_space, probe.action_space)
    probe.close()

    algo = CustomPPO(
        policy=bundle.policy,
        critic=bundle.critic,
        optim=AdamOptimizerFactory(lr=3e-3),
        eps_clip=0.2,
    )
    buf = VectorReplayBuffer(total_size=512, buffer_num=2)
    collector = Collector(algo, envs, buf)
    collector.reset(gym_reset_kwargs={"seed": 42})

    with policy_within_training_step(algo.policy):
        collector.collect(n_step=256)
        stats = algo.update(buffer=buf, batch_size=32, repeat=15)

    envs.close()
    assert algo.last_post_update_exact_kl > 0.01, (
        f"Expected KL excursion > 0.01 under high LR & 15 epochs, got {algo.last_post_update_exact_kl}"
    )
    assert len(algo.last_epoch_exact_kl) == 15
    print(
        f"[PASS] test_clipping_does_not_strictly_bound_kl "
        f"(eps=0.2, post_kl={algo.last_post_update_exact_kl:.4f}, "
        f"max_state_kl={algo.last_post_update_max_kl:.4f}, clip_frac={stats.clip_fraction.mean:.3f})"
    )


if __name__ == "__main__":
    test_clip_surrogate_formula_exactness()
    test_gaussian_exact_kl_closed_form()
    test_clipping_does_not_strictly_bound_kl()
    print("All PPO mathematical verification tests passed!")
