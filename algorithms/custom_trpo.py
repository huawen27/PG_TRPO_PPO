"""Custom TRPO implementation on Tianshou 2.1.0 with full KL & line-search diagnostics.

Extends Tianshou's ``TRPO`` (arXiv:1502.05477) with:
1. Full-batch Actor natural-gradient step via Fisher-vector product (FVP) + Conjugate
   Gradients (CG) + backtracking line search enforcing empirical mean KL <= max_kl
   and strict surrogate improvement.
2. Fixes two subtle bugs found while auditing Tianshou 2.1.0 stock ``trpo.py`` / ``npg.py``:
   - Adds epsilon stability guards in advantage standardization and max step-size denominator.
   - When backtracking line search fails and rolls back parameters, records actual post-update
     KL = 0.0 instead of the rejected candidate's KL.
3. Uses mini-batch Adam Critic fitting (``critic_epochs``, ``critic_batch_size``) matching
   CustomPPO and CustomVPG so Critic capacity does not confound the Actor optimization comparison.
4. Logs ``post_update_exact_kl``, ``post_update_max_kl``, ``step_size``, ``backtracks_used``,
   ``line_search_accepted``, ``cg_residual``, and ``explained_variance``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import kl_divergence

from tianshou.algorithm.algorithm_base import TrainingStats
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.modelfree.trpo import TRPO
from tianshou.algorithm.optim import OptimizerFactory
from tianshou.data import ReplayBuffer, SequenceSummaryStats, to_torch_as
from tianshou.data.types import BatchWithAdvantagesProtocol, RolloutBatchProtocol
from tianshou.utils.net.continuous import ContinuousCritic
from tianshou.utils.net.discrete import DiscreteCritic


@dataclass(kw_only=True)
class CustomTRPOTrainingStats(TrainingStats):
    """Comprehensive optimization, CG, and backtracking line-search diagnostics."""

    loss: SequenceSummaryStats
    actor_loss: SequenceSummaryStats
    vf_loss: SequenceSummaryStats
    ent_loss: SequenceSummaryStats
    exact_kl: SequenceSummaryStats
    step_size: SequenceSummaryStats
    grad_norm: SequenceSummaryStats
    backtracks_used: int
    line_search_accepted: int
    cg_residual: float
    explained_variance: float
    gradient_steps: int


class CustomTRPO(TRPO):
    """Instrumented and numerically guarded TRPO built on Tianshou 2.1.0."""

    def __init__(
        self,
        *,
        policy: ProbabilisticActorPolicy,
        critic: torch.nn.Module | ContinuousCritic | DiscreteCritic,
        optim: OptimizerFactory,
        max_kl: float = 0.01,
        backtrack_coeff: float = 0.8,
        max_backtracks: int = 10,
        cg_iters: int = 10,
        damping: float = 0.1,
        critic_epochs: int = 10,
        critic_batch_size: int = 64,
        advantage_normalization: bool = True,
        gae_lambda: float = 0.95,
        max_batchsize: int = 256,
        gamma: float = 0.99,
        return_scaling: bool = False,
        max_grad_norm: float | None = 0.5,
    ) -> None:
        super().__init__(
            policy=policy,
            critic=critic,
            optim=optim,
            max_kl=max_kl,
            backtrack_coeff=backtrack_coeff,
            max_backtracks=max_backtracks,
            optim_critic_iters=critic_epochs,
            advantage_normalization=advantage_normalization,
            gae_lambda=gae_lambda,
            max_batchsize=max_batchsize,
            gamma=gamma,
            return_scaling=return_scaling,
        )
        self._damping = float(damping)
        self.cg_iters = int(cg_iters)
        self.critic_epochs = int(critic_epochs)
        self.critic_batch_size = int(critic_batch_size)
        self.optim._max_grad_norm = max_grad_norm

        self.last_post_update_exact_kl: float = 0.0
        self.last_post_update_max_kl: float = 0.0
        self.last_backtracks_used: int = 0
        self.last_line_search_accepted: int = 0
        self.last_cg_residual: float = 0.0

    @staticmethod
    def _compute_explained_variance(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
        yt = y_true.detach().cpu().numpy().reshape(-1)
        yp = y_pred.detach().cpu().numpy().reshape(-1)
        var_y = float(np.var(yt))
        if var_y < 1e-12:
            return float("nan")
        return float(1.0 - np.var(yt - yp) / var_y)

    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> BatchWithAdvantagesProtocol:
        batch = self._add_returns_and_advantages(batch, buffer, indices)
        batch.act = to_torch_as(batch.act, batch.v_s)
        old_log_prob = []
        with torch.no_grad():
            for mb in batch.split(self.max_batchsize, shuffle=False, merge_last=True):
                old_log_prob.append(self.policy(mb).dist.log_prob(mb.act))
        batch.logp_old = torch.cat(old_log_prob, dim=0).reshape(-1)
        if self.advantage_normalization and batch.adv.numel() > 1:
            batch.adv = (batch.adv - batch.adv.mean()) / (batch.adv.std() + self._eps)
        return batch

    def _cg_solve(
        self,
        b: torch.Tensor,
        flat_kl_grad: torch.Tensor,
        nsteps: int,
        residual_tol: float = 1e-10,
    ) -> tuple[torch.Tensor, float]:
        """Solve (F + damping * I) x = b via Conjugate Gradients using FVP."""
        x = torch.zeros_like(b)
        r = b.clone()
        p = b.clone()
        rdotr = torch.dot(r, r)
        for _ in range(nsteps):
            if rdotr.item() < residual_tol:
                break
            z = self._MVP(p, flat_kl_grad)
            pdotz = torch.dot(p, z)
            if pdotz.item() <= 1e-12:
                break
            alpha = rdotr / pdotz
            x = x + alpha * p
            r = r - alpha * z
            new_rdotr = torch.dot(r, r)
            if new_rdotr.item() < residual_tol:
                rdotr = new_rdotr
                break
            p = r + (new_rdotr / (rdotr + 1e-12)) * p
            rdotr = new_rdotr
        return x, float(torch.sqrt(torch.clamp(rdotr, min=0.0)).item())

    def _update_with_batch(  # type: ignore[override]
        self,
        batch: BatchWithAdvantagesProtocol,
        batch_size: int | None,
        repeat: int,
    ) -> CustomTRPOTrainingStats:
        """Full-batch TRPO Actor update + mini-batch Critic regression."""
        _ = batch_size
        _ = repeat

        explained_var = self._compute_explained_variance(batch.returns, batch.v_s)
        advantages = batch.adv.reshape(-1)
        logp_old = batch.logp_old.reshape(-1)

        # 1. Surrogate objective L(theta) and first-order policy gradient g [Eq. TRPO-Surr]
        dist = self.policy(batch).dist
        logp = dist.log_prob(batch.act).reshape(-1)
        ratio = torch.exp(logp - logp_old)
        actor_loss = -(ratio * advantages).mean()
        ent_bonus = float(dist.entropy().mean().item())
        flat_grads = self._get_flat_grad(actor_loss, self.policy.actor, retain_graph=True).detach()
        grad_norm = float(torch.norm(flat_grads).item())

        # 2. Second-order KL approximation: Fisher-vector product + CG [Eq. TRPO-CG]
        with torch.no_grad():
            old_dist = self.policy(batch).dist

        kl = kl_divergence(old_dist, dist).mean()
        flat_kl_grad = self._get_flat_grad(kl, self.policy.actor, create_graph=True)

        # Note: flat_grads = grad(-L) = -g, so solving H * d = -flat_grads = g gives ascent direction
        search_direction, cg_res = self._cg_solve(-flat_grads, flat_kl_grad, nsteps=self.cg_iters)

        # 3. Trust-region maximal step size beta = sqrt(2 * delta / (s^T F s)) [Eq. TRPO-Step]
        s_f_s = torch.dot(search_direction, self._MVP(search_direction, flat_kl_grad))
        if s_f_s.item() <= 1e-12 or not torch.isfinite(s_f_s):
            full_step = torch.zeros_like(search_direction)
            max_step_size = 0.0
        else:
            max_step_size = float(torch.sqrt(2.0 * self.max_kl / s_f_s).item())
            full_step = max_step_size * search_direction

        # 4. Backtracking line search enforcing empirical mean KL <= max_kl & surrogate gain
        accepted = 0
        backtracks_used = 0
        final_step_size = 0.0
        final_kl_mean = 0.0
        final_kl_max = 0.0
        final_actor_loss = float(actor_loss.item())

        with torch.no_grad():
            flat_params = torch.cat(
                [param.data.view(-1) for param in self.policy.actor.parameters()]
            )
            if max_step_size > 0.0:
                for i in range(self.max_backtracks):
                    frac = self.backtrack_coeff**i
                    cand_params = flat_params + frac * full_step
                    self._set_from_flat_params(self.policy.actor, cand_params)

                    new_dist = self.policy(batch).dist
                    new_logp = new_dist.log_prob(batch.act).reshape(-1)
                    new_ratio = torch.exp(torch.clamp(new_logp - logp_old, min=-20.0, max=20.0))
                    new_actor_loss = -(new_ratio * advantages).mean()
                    cand_kl_vec = kl_divergence(old_dist, new_dist).reshape(-1)
                    cand_kl_mean = float(cand_kl_vec.mean().item())
                    cand_kl_max = float(cand_kl_vec.max().item())

                    if (
                        np.isfinite(cand_kl_mean)
                        and np.isfinite(float(new_actor_loss.item()))
                        and cand_kl_mean <= self.max_kl
                        and float(new_actor_loss.item()) < float(actor_loss.item())
                    ):
                        accepted = 1
                        backtracks_used = i
                        final_step_size = frac * max_step_size
                        final_kl_mean = cand_kl_mean
                        final_kl_max = cand_kl_max
                        final_actor_loss = float(new_actor_loss.item())
                        break

                if not accepted:
                    # Roll back cleanly; actual post-update KL is strictly 0.0
                    self._set_from_flat_params(self.policy.actor, flat_params)
                    backtracks_used = self.max_backtracks
                    final_step_size = 0.0
                    final_kl_mean = 0.0
                    final_kl_max = 0.0

        self.last_post_update_exact_kl = final_kl_mean
        self.last_post_update_max_kl = final_kl_max
        self.last_backtracks_used = backtracks_used
        self.last_line_search_accepted = accepted
        self.last_cg_residual = cg_res

        # 5. Critic value-function regression via mini-batch Adam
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
        total_loss = final_actor_loss + 0.5 * mean_vf

        return CustomTRPOTrainingStats(
            loss=SequenceSummaryStats.from_sequence([total_loss]),
            actor_loss=SequenceSummaryStats.from_sequence([final_actor_loss]),
            vf_loss=SequenceSummaryStats.from_sequence(vf_losses or [0.0]),
            ent_loss=SequenceSummaryStats.from_sequence([ent_bonus]),
            exact_kl=SequenceSummaryStats.from_sequence([final_kl_mean]),
            step_size=SequenceSummaryStats.from_sequence([final_step_size]),
            grad_norm=SequenceSummaryStats.from_sequence([grad_norm]),
            backtracks_used=backtracks_used,
            line_search_accepted=accepted,
            cg_residual=cg_res,
            explained_variance=explained_var,
            gradient_steps=grad_steps,
        )
