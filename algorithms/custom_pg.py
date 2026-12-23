"""Custom Policy Gradient (VPG with Value Baseline+GAE & Vanilla REINFORCE) on Tianshou 2.1.0.

Provides two clean on-policy PG implementations aligned with the unified MDP formulation:
1. ``CustomVPG``: Vanilla Policy Gradient with a learned state-value baseline V_phi(s)
   and GAE(gamma, lambda) advantage estimation (matching OpenAI Spinning Up VPG).
   Performs a single on-policy Actor gradient ascent step per rollout batch (no clipping,
   no KL constraint) so step size is controlled solely by the actor learning rate.
2. ``CustomReinforce``: Classical Monte-Carlo REINFORCE (no Critic baseline, GAE lambda=1.0),
   used to empirically demonstrate the variance-reduction effect of value baselines and GAE.

Both classes cache old policy distribution parameters before the update and compute exact
analytical KL divergence D_KL(pi_{theta_old} || pi_{theta_new}) on the exact same footing
as CustomTRPO and CustomPPO.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Independent, Normal, kl_divergence

from tianshou.algorithm.algorithm_base import OnPolicyAlgorithm, TrainingStats
from tianshou.algorithm.modelfree.a2c import ActorCriticOnPolicyAlgorithm
from tianshou.algorithm.modelfree.reinforce import (
    DiscountedReturnComputation,
    ProbabilisticActorPolicy,
)
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import ReplayBuffer, SequenceSummaryStats, to_torch, to_torch_as
from tianshou.data.types import (
    BatchWithAdvantagesProtocol,
    BatchWithReturnsProtocol,
    RolloutBatchProtocol,
)
from tianshou.utils.net.continuous import ContinuousCritic
from tianshou.utils.net.discrete import DiscreteCritic


def _extract_dist_params(
    dist: torch.distributions.Distribution,
) -> tuple[str, torch.Tensor, torch.Tensor | None]:
    if isinstance(dist, Independent) and isinstance(dist.base_dist, Normal):
        return "normal_indep", dist.base_dist.loc.detach(), dist.base_dist.scale.detach()
    if isinstance(dist, Normal):
        return "normal", dist.loc.detach(), dist.scale.detach()
    if isinstance(dist, Categorical):
        return "categorical", dist.logits.detach(), None
    raise TypeError(f"Unsupported distribution for exact KL: {type(dist)}")


def _rebuild_dist(
    kind: str,
    p1: torch.Tensor,
    p2: torch.Tensor | None,
) -> torch.distributions.Distribution:
    if kind == "normal_indep":
        assert p2 is not None
        return Independent(Normal(p1, p2), 1)
    if kind == "normal":
        assert p2 is not None
        return Normal(p1, p2)
    if kind == "categorical":
        return Categorical(logits=p1)
    raise ValueError(f"Unknown distribution kind: {kind}")


def _compute_explained_variance(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    yt = y_true.detach().cpu().numpy().reshape(-1)
    yp = y_pred.detach().cpu().numpy().reshape(-1)
    var_y = float(np.var(yt))
    if var_y < 1e-12:
        return float("nan")
    return float(1.0 - np.var(yt - yp) / var_y)


@dataclass(kw_only=True)
class PGTrainingStats(TrainingStats):
    """Unified training & KL diagnostics for PG (VPG & REINFORCE)."""

    loss: SequenceSummaryStats
    actor_loss: SequenceSummaryStats
    vf_loss: SequenceSummaryStats
    ent_loss: SequenceSummaryStats
    exact_kl: SequenceSummaryStats
    grad_norm: SequenceSummaryStats
    explained_variance: float
    gradient_steps: int


class CustomVPG(ActorCriticOnPolicyAlgorithm):
    """Vanilla Policy Gradient (VPG) with learned Critic baseline + GAE(gamma, lambda).

    Actor update (1 full-batch on-policy gradient step per rollout):
        L_PG(theta) = -E_t[ log pi_theta(a_t | s_t) * A_t^GAE ] - ent_coef * E_t[ H(pi_theta) ]

    Critic update (mini-batch MSE regression onto TD(lambda) returns):
        L_VF(phi) = E_t[ (V_phi(s_t) - R_t)^2 ]
    """

    def __init__(
        self,
        *,
        policy: ProbabilisticActorPolicy,
        critic: torch.nn.Module | ContinuousCritic | DiscreteCritic,
        actor_optim: OptimizerFactory,
        critic_optim: OptimizerFactory,
        critic_epochs: int = 10,
        critic_batch_size: int = 64,
        advantage_normalization: bool = True,
        ent_coef: float = 0.0,
        max_grad_norm: float | None = 0.5,
        gae_lambda: float = 0.95,
        max_batchsize: int = 256,
        gamma: float = 0.99,
        return_scaling: bool = False,
    ) -> None:
        super().__init__(
            policy=policy,
            critic=critic,
            optim=critic_optim,
            optim_include_actor=False,
            max_grad_norm=max_grad_norm,
            gae_lambda=gae_lambda,
            max_batchsize=max_batchsize,
            gamma=gamma,
            return_scaling=return_scaling,
        )
        self.actor_optim = self._create_optimizer(
            self.policy.actor,
            actor_optim,
            max_grad_norm=max_grad_norm,
        )
        self.critic_epochs = int(critic_epochs)
        self.critic_batch_size = int(critic_batch_size)
        self.advantage_normalization = bool(advantage_normalization)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = max_grad_norm

        self.last_post_update_exact_kl: float = 0.0
        self.last_post_update_max_kl: float = 0.0

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> BatchWithAdvantagesProtocol:
        batch = self._add_returns_and_advantages(batch, buffer, indices)
        batch.act = to_torch_as(batch.act, batch.v_s)

        p1_chunks, p2_chunks = [], []
        dist_kind = "normal_indep"
        with torch.no_grad():
            for mb in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                dist_old = self.policy(mb).dist
                dist_kind, p1, p2 = _extract_dist_params(dist_old)
                p1_chunks.append(p1)
                if p2 is not None:
                    p2_chunks.append(p2)
        batch.old_dist_p1 = torch.cat(p1_chunks, dim=0)
        if p2_chunks:
            batch.old_dist_p2 = torch.cat(p2_chunks, dim=0)
        self._cached_dist_kind = dist_kind
        return batch

    def _update_with_batch(  # type: ignore[override]
        self,
        batch: BatchWithAdvantagesProtocol,
        batch_size: int | None,
        repeat: int,
    ) -> PGTrainingStats:
        _ = batch_size
        _ = repeat
        explained_var = _compute_explained_variance(batch.returns, batch.v_s)

        # 1. Single full-batch on-policy Actor PG step [Eq. PG-Score]
        advantages = batch.adv.reshape(-1)
        if self.advantage_normalization and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + self._eps)

        dist = self.policy(batch).dist
        log_prob = dist.log_prob(batch.act).reshape(-1)
        actor_loss = -(log_prob * advantages).mean()
        ent_bonus = dist.entropy().mean()
        pg_obj = actor_loss - self.ent_coef * ent_bonus

        self.actor_optim._optim.zero_grad()
        pg_obj.backward()
        if self.max_grad_norm is not None:
            actor_grad_norm = float(
                nn.utils.clip_grad_norm_(
                    self.policy.actor.parameters(),
                    max_norm=self.max_grad_norm,
                ).item()
            )
        else:
            sq = sum(
                float(p.grad.detach().pow(2).sum().item())
                for p in self.policy.actor.parameters()
                if p.grad is not None
            )
            actor_grad_norm = float(np.sqrt(sq))
        self.actor_optim._optim.step()

        # 2. Measure exact analytical KL(pi_old || pi_new) after Actor update
        post_kls = []
        with torch.no_grad():
            for mb in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                new_dist = self.policy(mb).dist
                p2 = getattr(mb, "old_dist_p2", None)
                old_dist = _rebuild_dist(self._cached_dist_kind, mb.old_dist_p1, p2)
                post_kls.append(kl_divergence(old_dist, new_dist).reshape(-1))
        all_kl = torch.cat(post_kls, dim=0)
        self.last_post_update_exact_kl = float(all_kl.mean().item())
        self.last_post_update_max_kl = float(all_kl.max().item())

        # 3. Fit Critic value baseline V_phi(s) via mini-batch MSE
        vf_losses: list[float] = []
        grad_steps = 1
        for _ in range(self.critic_epochs):
            for mb in batch.split(self.critic_batch_size, shuffle=True, merge_last=True):
                grad_steps += 1
                values = self.critic(mb.obs).reshape(-1)
                vf_loss = (values - mb.returns.reshape(-1)).pow(2).mean()
                self.optim.step(vf_loss)
                vf_losses.append(float(vf_loss.item()))

        mean_vf = float(np.mean(vf_losses)) if vf_losses else 0.0
        total_loss = float(pg_obj.item()) + 0.5 * mean_vf
        return PGTrainingStats(
            loss=SequenceSummaryStats.from_sequence([total_loss]),
            actor_loss=SequenceSummaryStats.from_sequence([float(actor_loss.item())]),
            vf_loss=SequenceSummaryStats.from_sequence(vf_losses or [0.0]),
            ent_loss=SequenceSummaryStats.from_sequence([float(ent_bonus.item())]),
            exact_kl=SequenceSummaryStats.from_sequence([self.last_post_update_exact_kl]),
            grad_norm=SequenceSummaryStats.from_sequence([actor_grad_norm]),
            explained_variance=explained_var,
            gradient_steps=grad_steps,
        )


class CustomReinforce(OnPolicyAlgorithm[ProbabilisticActorPolicy]):
    """Classical Monte-Carlo REINFORCE (no Critic baseline) with exact KL diagnostics.

    Directly corresponds to Tianshou's ``Reinforce`` with optional return centering
    (constant scalar baseline) or raw discounted returns G_t, and adds exact KL tracking.
    """

    def __init__(
        self,
        *,
        policy: ProbabilisticActorPolicy,
        optim: OptimizerFactory,
        gamma: float = 0.99,
        return_standardization: bool = False,
        batch_return_norm: bool = False,
        max_grad_norm: float | None = 0.5,
        max_batchsize: int = 256,
    ) -> None:
        super().__init__(policy=policy)
        self.discounted_return_computation = DiscountedReturnComputation(
            gamma=gamma,
            return_standardization=return_standardization,
        )
        self.optim = self._create_optimizer(
            self.policy.actor,
            optim,
            max_grad_norm=max_grad_norm,
        )
        self.batch_return_norm = bool(batch_return_norm)
        self.max_grad_norm = max_grad_norm
        self.max_batchsize = max_batchsize
        self._eps = 1e-8

        self.last_post_update_exact_kl: float = 0.0
        self.last_post_update_max_kl: float = 0.0

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> BatchWithReturnsProtocol:
        batch = self.discounted_return_computation.add_discounted_returns(batch, buffer, indices)
        p1_chunks, p2_chunks = [], []
        dist_kind = "normal_indep"
        with torch.no_grad():
            for mb in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                dist_old = self.policy(mb).dist
                dist_kind, p1, p2 = _extract_dist_params(dist_old)
                p1_chunks.append(p1)
                if p2 is not None:
                    p2_chunks.append(p2)
        batch.old_dist_p1 = torch.cat(p1_chunks, dim=0)
        if p2_chunks:
            batch.old_dist_p2 = torch.cat(p2_chunks, dim=0)
        self._cached_dist_kind = dist_kind
        return cast(BatchWithReturnsProtocol, batch)

    def _update_with_batch(  # type: ignore[override]
        self,
        batch: BatchWithReturnsProtocol,
        batch_size: int | None,
        repeat: int,
    ) -> PGTrainingStats:
        _ = batch_size
        _ = repeat

        result = self.policy(batch)
        dist = result.dist
        act = to_torch_as(batch.act, result.act)
        ret = to_torch(batch.returns, torch.float, result.act.device).reshape(-1)
        if self.batch_return_norm and ret.numel() > 1:
            ret = (ret - ret.mean()) / (ret.std() + self._eps)

        log_prob = dist.log_prob(act).reshape(-1)
        actor_loss = -(log_prob * ret).mean()
        ent_bonus = dist.entropy().mean()

        self.optim._optim.zero_grad()
        actor_loss.backward()
        if self.max_grad_norm is not None:
            grad_norm = float(
                nn.utils.clip_grad_norm_(
                    self.policy.actor.parameters(),
                    max_norm=self.max_grad_norm,
                ).item()
            )
        else:
            sq = sum(
                float(p.grad.detach().pow(2).sum().item())
                for p in self.policy.actor.parameters()
                if p.grad is not None
            )
            grad_norm = float(np.sqrt(sq))
        self.optim._optim.step()

        post_kls = []
        with torch.no_grad():
            for mb in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                new_dist = self.policy(mb).dist
                p2 = getattr(mb, "old_dist_p2", None)
                old_dist = _rebuild_dist(self._cached_dist_kind, mb.old_dist_p1, p2)
                post_kls.append(kl_divergence(old_dist, new_dist).reshape(-1))
        all_kl = torch.cat(post_kls, dim=0)
        self.last_post_update_exact_kl = float(all_kl.mean().item())
        self.last_post_update_max_kl = float(all_kl.max().item())

        val = float(actor_loss.item())
        return PGTrainingStats(
            loss=SequenceSummaryStats.from_sequence([val]),
            actor_loss=SequenceSummaryStats.from_sequence([val]),
            vf_loss=SequenceSummaryStats.from_sequence([0.0]),
            ent_loss=SequenceSummaryStats.from_sequence([float(ent_bonus.item())]),
            exact_kl=SequenceSummaryStats.from_sequence([self.last_post_update_exact_kl]),
            grad_norm=SequenceSummaryStats.from_sequence([grad_norm]),
            explained_variance=float("nan"),
            gradient_steps=1,
        )
