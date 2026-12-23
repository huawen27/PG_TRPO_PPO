"""Custom PPO-Clip implementation built on Tianshou 2.1.0.

This module substantially rewrites Tianshou's PPO policy-update pipeline
(inheriting directly from ``ActorCriticOnPolicyAlgorithm`` rather than
delegating to stock ``tianshou.algorithm.modelfree.ppo.PPO``) so that:

1. Every mathematical equation in the PPO-Clip derivation maps cleanly and
   auditably to explicit code lines (annotated with ``[Eq. ...]`` tags).
2. Both **exact analytical KL divergence**
   :math:`\\mathbb{E}_t[D_{\\mathrm{KL}}(\\pi_{\\theta_{\\mathrm{old}}}(\\cdot|s_t) \\| \\pi_\\theta(\\cdot|s_t))]`
   (using cached old distribution parameters) and **empirical approximate KL**
   estimators (Schulman's ``k3`` and ``k1``) are computed on every mini-batch
   and aggregated per epoch, allowing direct empirical verification that
   PPO-Clip does *not* enforce a strict KL upper bound (unlike TRPO's explicit
   line-search constraint).
3. Optimization diagnostics (clip fraction, max ratio deviation, explained
   variance, pre-clip gradient L2 norm, and per-epoch KL trajectory across the
   ``K`` update epochs) are logged for every rollout iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Independent, Normal, kl_divergence

from tianshou.algorithm.algorithm_base import TrainingStats
from tianshou.algorithm.modelfree.a2c import ActorCriticOnPolicyAlgorithm
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import ReplayBuffer, SequenceSummaryStats, to_torch_as
from tianshou.data.types import LogpOldProtocol, RolloutBatchProtocol
from tianshou.utils.net.continuous import ContinuousCritic
from tianshou.utils.net.discrete import DiscreteCritic


@dataclass(kw_only=True)
class CustomPPOTrainingStats(TrainingStats):
    """Comprehensive optimization and KL diagnostics for a PPO update."""

    loss: SequenceSummaryStats
    actor_loss: SequenceSummaryStats
    vf_loss: SequenceSummaryStats
    ent_loss: SequenceSummaryStats
    exact_kl: SequenceSummaryStats
    approx_kl_k3: SequenceSummaryStats
    approx_kl_k1: SequenceSummaryStats
    clip_fraction: SequenceSummaryStats
    ratio_max_dev: SequenceSummaryStats
    grad_norm: SequenceSummaryStats
    explained_variance: float
    epochs_completed: int
    gradient_steps: int


class CustomPPO(ActorCriticOnPolicyAlgorithm):
    """Substantially rewritten PPO-Clip algorithm on Tianshou 2.1.0.

    Reference:
        Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347 (2017).

    Objective (minimization form):
        L(theta, phi) = -L_CLIP(theta) + vf_coef * L_VF(phi) - ent_coef * S[pi_theta]
    """

    def __init__(
        self,
        *,
        policy: ProbabilisticActorPolicy,
        critic: torch.nn.Module | ContinuousCritic | DiscreteCritic,
        optim: OptimizerFactory,
        eps_clip: float = 0.2,
        dual_clip: float | None = None,
        value_clip: bool = False,
        value_clip_eps: float | None = None,
        advantage_normalization: bool = True,
        recompute_advantage: bool = False,
        vf_coef: float = 0.5,
        ent_coef: float = 0.0,
        max_grad_norm: float | None = 0.5,
        gae_lambda: float = 0.95,
        max_batchsize: int = 256,
        gamma: float = 0.99,
        return_scaling: bool = False,
        target_kl: float | None = None,
    ) -> None:
        if eps_clip <= 0.0:
            raise ValueError(f"eps_clip must be positive, got {eps_clip}.")
        if dual_clip is not None and dual_clip <= 1.0:
            raise ValueError(f"dual_clip must be > 1.0 when enabled, got {dual_clip}.")
        if target_kl is not None and target_kl <= 0.0:
            raise ValueError(f"target_kl must be positive when enabled, got {target_kl}.")

        super().__init__(
            policy=policy,
            critic=critic,
            optim=optim,
            optim_include_actor=True,
            max_grad_norm=max_grad_norm,
            gae_lambda=gae_lambda,
            max_batchsize=max_batchsize,
            gamma=gamma,
            return_scaling=return_scaling,
        )
        self.eps_clip = float(eps_clip)
        self.dual_clip = dual_clip
        self.value_clip = bool(value_clip)
        self.value_clip_eps = float(value_clip_eps if value_clip_eps is not None else eps_clip)
        self.advantage_normalization = bool(advantage_normalization)
        self.recompute_adv = bool(recompute_advantage)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl

        # Diagnostic traces updated after every rollout update
        self.last_epoch_exact_kl: list[float] = []
        self.last_epoch_clip_frac: list[float] = []
        self.last_post_update_exact_kl: float = 0.0
        self.last_post_update_max_kl: float = 0.0

    # ------------------------------------------------------------------
    # Distribution helper for exact analytical KL(pi_old || pi_new)
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_dist_params(
        dist: torch.distributions.Distribution,
    ) -> tuple[str, torch.Tensor, torch.Tensor | None]:
        """Extract raw distribution parameters so pi_old can be reconstructed cleanly."""
        if isinstance(dist, Independent) and isinstance(dist.base_dist, Normal):
            return "normal_indep", dist.base_dist.loc.detach(), dist.base_dist.scale.detach()
        if isinstance(dist, Normal):
            return "normal", dist.loc.detach(), dist.scale.detach()
        if isinstance(dist, Categorical):
            return "categorical", dist.logits.detach(), None
        raise TypeError(f"Unsupported distribution type for exact KL computation: {type(dist)}")

    @staticmethod
    def _rebuild_old_dist(
        dist_kind: str,
        param1: torch.Tensor,
        param2: torch.Tensor | None,
    ) -> torch.distributions.Distribution:
        """Reconstruct pi_{theta_old}(.|s) from cached tensors."""
        if dist_kind == "normal_indep":
            assert param2 is not None
            return Independent(Normal(param1, param2), 1)
        if dist_kind == "normal":
            assert param2 is not None
            return Normal(param1, param2)
        if dist_kind == "categorical":
            return Categorical(logits=param1)
        raise ValueError(f"Unknown cached distribution kind: {dist_kind}")

    @staticmethod
    def _compute_explained_variance(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
        """Compute explained variance: 1 - Var(y_true - y_pred) / Var(y_true)."""
        y_true_np = y_true.detach().cpu().numpy().reshape(-1)
        y_pred_np = y_pred.detach().cpu().numpy().reshape(-1)
        var_y = float(np.var(y_true_np))
        if var_y < 1e-12:
            return float("nan")
        return float(1.0 - np.var(y_true_np - y_pred_np) / var_y)

    # ------------------------------------------------------------------
    # Step 1: Rollout batch preprocessing (GAE + old log-prob + old dist)
    # ------------------------------------------------------------------
    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> LogpOldProtocol:
        """Compute GAE(gamma, lambda), TD(lambda) returns, and cache old policy stats.

        [Eq. GAE]:
            delta_t = r_t + gamma * V(s_{t+1}) * (1 - d_term_t) - V(s_t)
            A_t^GAE = sum_{l >= 0} (gamma * lambda)^l * delta_{t+l}
            R_t     = A_t^GAE + V(s_t)

        [Eq. Old Policy Cache]:
            logp_old_t = log pi_{theta_old}(a_t | s_t)
            (old_loc_t, old_scale_t) or old_logits_t cached for exact KL(pi_old || pi_theta)
        """
        if self.recompute_adv:
            self._buffer, self._indices = buffer, indices

        # GAE advantages & returns (handles terminated vs time-limit truncated via value_mask)
        batch = self._add_returns_and_advantages(batch, buffer, indices)
        batch.act = to_torch_as(batch.act, batch.v_s)

        logp_old_chunks: list[torch.Tensor] = []
        p1_chunks: list[torch.Tensor] = []
        p2_chunks: list[torch.Tensor] = []
        dist_kind: str | None = None

        with torch.no_grad():
            for minibatch in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                dist_old = self.policy(minibatch).dist
                logp_old_chunks.append(dist_old.log_prob(minibatch.act))
                kind, p1, p2 = self._extract_dist_params(dist_old)
                dist_kind = kind
                p1_chunks.append(p1)
                if p2 is not None:
                    p2_chunks.append(p2)

        batch.logp_old = torch.cat(logp_old_chunks, dim=0).reshape(-1)
        batch.old_dist_p1 = torch.cat(p1_chunks, dim=0)
        if p2_chunks:
            batch.old_dist_p2 = torch.cat(p2_chunks, dim=0)
        self._cached_dist_kind = dist_kind or "normal_indep"
        return cast(LogpOldProtocol, batch)

    # ------------------------------------------------------------------
    # Step 2: Core PPO-Clip losses (explicit formula-to-code mapping)
    # ------------------------------------------------------------------
    def _compute_actor_clip_loss(
        self,
        logp_new: torch.Tensor,
        logp_old: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute PPO-Clip actor surrogate loss and ratio/clip diagnostics.

        [Eq. Ratio]:
            r_t(theta) = exp(log pi_theta(a_t|s_t) - log pi_{theta_old}(a_t|s_t))

        [Eq. PPO-Clip]:
            L_CLIP(theta) = E_t[ min( r_t(theta) * A_t,
                                      clip(r_t(theta), 1 - eps, 1 + eps) * A_t ) ]
            actor_loss = -L_CLIP(theta)
        """
        log_ratio = (logp_new - logp_old).reshape(-1)
        # Clamp log_ratio mildly only against numerical overflow in exp() while preserving true ratios
        ratios = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0)).float()

        surr1 = ratios * advantages
        clipped_ratios = torch.clamp(ratios, 1.0 - self.eps_clip, 1.0 + self.eps_clip)
        surr2 = clipped_ratios * advantages

        if self.dual_clip is not None:
            clip1 = torch.min(surr1, surr2)
            clip2 = torch.max(clip1, self.dual_clip * advantages)
            clip_loss = -torch.where(advantages < 0, clip2, clip1).mean()
        else:
            clip_loss = -torch.min(surr1, surr2).mean()

        with torch.no_grad():
            clip_frac = ((ratios - 1.0).abs() > self.eps_clip).float().mean()
            ratio_max_dev = (ratios - 1.0).abs().max()

        return clip_loss, ratios, clip_frac, ratio_max_dev

    def _compute_critic_loss(
        self,
        values: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
    ) -> torch.Tensor:
        """Compute critic value-function loss L_VF(phi).

        [Eq. Value Loss]:
            Standard MSE: L_VF = E_t[ (V_phi(s_t) - R_t)^2 ]
            Clipped VF:   L_VF = E_t[ max( (V_phi - R_t)^2, (V_clip - R_t)^2 ) ]
        """
        if self.value_clip:
            v_clipped = old_values + (values - old_values).clamp(
                -self.value_clip_eps,
                self.value_clip_eps,
            )
            vf_loss_unclipped = (values - returns).pow(2)
            vf_loss_clipped = (v_clipped - returns).pow(2)
            return torch.max(vf_loss_unclipped, vf_loss_clipped).mean()
        return (values - returns).pow(2).mean()

    def _compute_kl_diagnostics(
        self,
        minibatch: LogpOldProtocol,
        new_dist: torch.distributions.Distribution,
        logp_new: torch.Tensor,
        ratios: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact analytical KL and empirical approximate KL estimators.

        [Eq. Exact Analytical KL]:
            D_KL(pi_old || pi_new) = E_t[ kl_divergence(pi_old(.|s_t), pi_new(.|s_t)) ]
        [Eq. Approx KL k3 (Schulman, 2020, unbiased & non-negative)]:
            approx_kl_k3 = E_t[ (r_t - 1) - log r_t ]
        [Eq. Approx KL k1 (first-order log-ratio)]:
            approx_kl_k1 = E_t[ log pi_old(a_t|s_t) - log pi_new(a_t|s_t) ]
        """
        with torch.no_grad():
            p2 = getattr(minibatch, "old_dist_p2", None)
            old_dist = self._rebuild_old_dist(
                self._cached_dist_kind,
                minibatch.old_dist_p1,
                p2,
            )
            exact_kl = kl_divergence(old_dist, new_dist).mean()
            log_ratio = (logp_new - minibatch.logp_old).reshape(-1)
            approx_kl_k3 = ((ratios - 1.0) - log_ratio).mean()
            approx_kl_k1 = (-log_ratio).mean()
        return exact_kl, approx_kl_k3, approx_kl_k1

    # ------------------------------------------------------------------
    # Step 3: Multi-epoch mini-batch optimization loop
    # ------------------------------------------------------------------
    def _update_with_batch(  # type: ignore[override]
        self,
        batch: LogpOldProtocol,
        batch_size: int | None,
        repeat: int,
    ) -> CustomPPOTrainingStats:
        """Run K epochs of shuffled mini-batch PPO-Clip updates."""
        losses: list[float] = []
        clip_losses: list[float] = []
        vf_losses: list[float] = []
        ent_losses: list[float] = []
        exact_kls: list[float] = []
        approx_kls_k3: list[float] = []
        approx_kls_k1: list[float] = []
        clip_fracs: list[float] = []
        ratio_max_devs: list[float] = []
        grad_norms: list[float] = []

        self.last_epoch_exact_kl = []
        self.last_epoch_clip_frac = []

        # Explained variance of the value function on the rollout batch before updates
        explained_var = self._compute_explained_variance(batch.returns, batch.v_s)

        split_batch_size = batch_size or -1
        gradient_steps = 0
        epochs_completed = 0
        stop_early = False

        for epoch_idx in range(repeat):
            if self.recompute_adv and epoch_idx > 0:
                batch = cast(
                    LogpOldProtocol,
                    self._add_returns_and_advantages(batch, self._buffer, self._indices),
                )

            epoch_kls: list[float] = []
            epoch_clips: list[float] = []

            for minibatch in batch.split(split_batch_size, shuffle=True, merge_last=True):
                gradient_steps += 1

                # 1. Advantage preparation (optional per-minibatch standardization)
                advantages = minibatch.adv.reshape(-1)
                if self.advantage_normalization and advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + self._eps)

                # 2. Forward pass through current policy pi_theta
                dist = self.policy(minibatch).dist
                logp_new = dist.log_prob(minibatch.act).reshape(-1)

                # 3. PPO-Clip surrogate loss [Eq. Ratio & Eq. PPO-Clip]
                clip_loss, ratios, clip_frac, ratio_max_dev = self._compute_actor_clip_loss(
                    logp_new=logp_new,
                    logp_old=minibatch.logp_old.reshape(-1),
                    advantages=advantages,
                )

                # 4. Critic value loss [Eq. Value Loss]
                values = self.critic(minibatch.obs).reshape(-1)
                vf_loss = self._compute_critic_loss(
                    values=values,
                    returns=minibatch.returns.reshape(-1),
                    old_values=minibatch.v_s.reshape(-1),
                )

                # 5. Policy entropy bonus [Eq. Entropy]
                ent_bonus = dist.entropy().mean()

                # 6. Combined total loss [Eq. Total Loss]
                total_loss = clip_loss + self.vf_coef * vf_loss - self.ent_coef * ent_bonus

                # 7. Exact & empirical KL diagnostics (no_grad)
                exact_kl, approx_kl_k3, approx_kl_k1 = self._compute_kl_diagnostics(
                    minibatch=minibatch,
                    new_dist=dist,
                    logp_new=logp_new,
                    ratios=ratios,
                )

                # 8. Backpropagation + gradient norm clipping + Adam step
                self.optim._optim.zero_grad()
                total_loss.backward()
                if self.max_grad_norm is not None:
                    grad_norm = float(
                        nn.utils.clip_grad_norm_(
                            self.optim._module.parameters(),
                            max_norm=self.max_grad_norm,
                        ).item()
                    )
                else:
                    total_sq = sum(
                        float(p.grad.detach().pow(2).sum().item())
                        for p in self.optim._module.parameters()
                        if p.grad is not None
                    )
                    grad_norm = float(np.sqrt(total_sq))
                self.optim._optim.step()

                # Record mini-batch diagnostics
                losses.append(float(total_loss.item()))
                clip_losses.append(float(clip_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ent_losses.append(float(ent_bonus.item()))
                exact_kls.append(float(exact_kl.item()))
                approx_kls_k3.append(float(approx_kl_k3.item()))
                approx_kls_k1.append(float(approx_kl_k1.item()))
                clip_fracs.append(float(clip_frac.item()))
                ratio_max_devs.append(float(ratio_max_dev.item()))
                grad_norms.append(grad_norm)
                epoch_kls.append(float(exact_kl.item()))
                epoch_clips.append(float(clip_frac.item()))

            epochs_completed += 1
            mean_epoch_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
            mean_epoch_clip = float(np.mean(epoch_clips)) if epoch_clips else 0.0
            self.last_epoch_exact_kl.append(mean_epoch_kl)
            self.last_epoch_clip_frac.append(mean_epoch_clip)

            # Optional KL early stopping (disabled by default in pure PPO-Clip)
            if self.target_kl is not None and mean_epoch_kl > 1.5 * self.target_kl:
                stop_early = True
                break

        # Post-update full-batch exact KL D_KL(pi_{theta_old} || pi_{theta_new})
        # This directly measures the total distribution shift after all K epochs,
        # which is the exact quantity constrained by TRPO's line search.
        post_kls: list[torch.Tensor] = []
        with torch.no_grad():
            for minibatch in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                new_dist = self.policy(minibatch).dist
                p2 = getattr(minibatch, "old_dist_p2", None)
                old_dist = self._rebuild_old_dist(
                    self._cached_dist_kind,
                    minibatch.old_dist_p1,
                    p2,
                )
                post_kls.append(kl_divergence(old_dist, new_dist).reshape(-1))
        if post_kls:
            all_post_kl = torch.cat(post_kls, dim=0)
            self.last_post_update_exact_kl = float(all_post_kl.mean().item())
            self.last_post_update_max_kl = float(all_post_kl.max().item())
        else:
            self.last_post_update_exact_kl = 0.0
            self.last_post_update_max_kl = 0.0

        _ = stop_early
        return CustomPPOTrainingStats(
            loss=SequenceSummaryStats.from_sequence(losses),
            actor_loss=SequenceSummaryStats.from_sequence(clip_losses),
            vf_loss=SequenceSummaryStats.from_sequence(vf_losses),
            ent_loss=SequenceSummaryStats.from_sequence(ent_losses),
            exact_kl=SequenceSummaryStats.from_sequence(exact_kls),
            approx_kl_k3=SequenceSummaryStats.from_sequence(approx_kls_k3),
            approx_kl_k1=SequenceSummaryStats.from_sequence(approx_kls_k1),
            clip_fraction=SequenceSummaryStats.from_sequence(clip_fracs),
            ratio_max_dev=SequenceSummaryStats.from_sequence(ratio_max_devs),
            grad_norm=SequenceSummaryStats.from_sequence(grad_norms),
            explained_variance=explained_var,
            epochs_completed=epochs_completed,
            gradient_steps=gradient_steps,
        )
