"""Unified training & evaluation entry point for PG (VPG / REINFORCE), TRPO, and PPO.

Guarantees identical environments, observation normalization, network architecture,
interaction budget, seeding, periodic evaluation, and 20-episode independent final
evaluation across all three algorithms for fair Topic-2 comparison.

Usage examples:
    python train_algo.py --algo pg --env Hopper-v5 --seed 0 --lr 3e-3
    python train_algo.py --algo reinforce --env Hopper-v5 --seed 0 --lr 3e-3
    python train_algo.py --algo trpo --env Hopper-v5 --seed 0 --max-kl 0.01
    python train_algo.py --algo ppo --env Hopper-v5 --seed 0 --eps-clip 0.2 --repeat 10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import tianshou
import torch
import yaml
from tianshou.algorithm.algorithm_base import policy_within_training_step
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import VectorEnvNormObs
from torch.utils.tensorboard import SummaryWriter

warnings.filterwarnings(
    "ignore",
    message="action_scaling and action_bound_method are only intended",
    category=UserWarning,
)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms import (
    CustomPPO,
    CustomPPOTrainingStats,
    CustomReinforce,
    CustomTRPO,
    CustomTRPOTrainingStats,
    CustomVPG,
    PGTrainingStats,
)
from utils.envs import build_vector_envs, sync_obs_rms
from utils.eval_utils import evaluate_policy
from utils.networks import build_actor_critic


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_hardware_and_versions(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": str(platform.python_version()),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_count": int(os.cpu_count() or 0),
        "processor": str(platform.processor()),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "tianshou_version": str(tianshou.__version__),
        "gymnasium_version": str(gym.__version__),
        "numpy_version": str(np.__version__),
    }
    try:
        import mujoco

        info["mujoco_version"] = str(mujoco.__version__)
    except ImportError:
        info["mujoco_version"] = None
    info["gpu_name"] = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None
    return info


def serialize_obs_rms(envs: Any) -> dict[str, Any] | None:
    if not isinstance(envs, VectorEnvNormObs):
        return None
    rms = envs.get_obs_rms()
    return {
        "mean": rms.mean.tolist() if hasattr(rms.mean, "tolist") else rms.mean,
        "var": rms.var.tolist() if hasattr(rms.var, "tolist") else rms.var,
        "count": float(rms.count),
        "clip_max": rms.clip_max,
    }


def save_checkpoint(
    path: Path,
    algo: Any,
    train_envs: Any,
    config: dict[str, Any],
    env_step: int,
) -> None:
    payload = {
        "env_step": env_step,
        "algorithm_state_dict": algo.state_dict(),
        "obs_rms": serialize_obs_rms(train_envs),
        "config": config,
    }
    torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified PG / TRPO / PPO Trainer (Tianshou 2.1.0)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--algo",
        type=str,
        required=True,
        choices=["pg", "reinforce", "trpo", "ppo"],
        help="Algorithm to train: pg (VPG w/ baseline+GAE), reinforce (MC PG), trpo, ppo",
    )
    parser.add_argument("--env", type=str, default="Hopper-v5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--step-per-collect", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=10, help="PPO epochs K or Critic epochs")
    parser.add_argument("--eps-clip", type=float, default=0.2)
    parser.add_argument("--max-kl", type=float, default=0.01, help="TRPO KL trust-region delta")
    parser.add_argument("--backtrack-coeff", type=float, default=0.8)
    parser.add_argument("--max-backtracks", type=int, default=10)
    parser.add_argument("--cg-iters", type=int, default=10)
    parser.add_argument("--damping", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor/joint learning rate")
    parser.add_argument("--critic-lr", type=float, default=1e-3, help="Critic LR for PG & TRPO")
    parser.add_argument("--lr-decay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--adv-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-return-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--obs-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--activation", type=str, default="tanh", choices=["tanh", "relu"])
    parser.add_argument("--num-train-envs", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=10_240)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--final-eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seed-base", type=int, default=10_000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--quiet", action="store_true")

    pre_args, _ = parser.parse_known_args()
    if pre_args.config is not None:
        with open(pre_args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        parser.set_defaults(**cfg)
    return parser.parse_args()


def build_algorithm(
    args: argparse.Namespace,
    net_bundle: Any,
    n_iterations: int,
) -> Any:
    if args.algo == "ppo":
        optim_factory = AdamOptimizerFactory(lr=args.lr, eps=1e-5)
        if args.lr_decay:
            optim_factory = optim_factory.with_lr_scheduler_factory(
                LRSchedulerFactoryLinear(
                    max_epochs=n_iterations,
                    epoch_num_steps=args.step_per_collect,
                    collection_step_num_env_steps=args.step_per_collect,
                )
            )
        return CustomPPO(
            policy=net_bundle.policy,
            critic=net_bundle.critic,
            optim=optim_factory,
            eps_clip=args.eps_clip,
            advantage_normalization=args.adv_norm,
            vf_coef=args.vf_coef,
            ent_coef=args.ent_coef,
            max_grad_norm=args.max_grad_norm,
            gae_lambda=args.gae_lambda,
            gamma=args.gamma,
        )

    if args.algo == "trpo":
        critic_optim = AdamOptimizerFactory(lr=args.critic_lr, eps=1e-5)
        if args.lr_decay:
            critic_optim = critic_optim.with_lr_scheduler_factory(
                LRSchedulerFactoryLinear(
                    max_epochs=n_iterations,
                    epoch_num_steps=args.step_per_collect,
                    collection_step_num_env_steps=args.step_per_collect,
                )
            )
        return CustomTRPO(
            policy=net_bundle.policy,
            critic=net_bundle.critic,
            optim=critic_optim,
            max_kl=args.max_kl,
            backtrack_coeff=args.backtrack_coeff,
            max_backtracks=args.max_backtracks,
            cg_iters=args.cg_iters,
            damping=args.damping,
            critic_epochs=args.repeat,
            critic_batch_size=args.batch_size,
            advantage_normalization=args.adv_norm,
            gae_lambda=args.gae_lambda,
            gamma=args.gamma,
            max_grad_norm=args.max_grad_norm,
        )

    if args.algo == "pg":
        actor_optim = AdamOptimizerFactory(lr=args.lr, eps=1e-5)
        critic_optim = AdamOptimizerFactory(lr=args.critic_lr, eps=1e-5)
        if args.lr_decay:
            sched = LRSchedulerFactoryLinear(
                max_epochs=n_iterations,
                epoch_num_steps=args.step_per_collect,
                collection_step_num_env_steps=args.step_per_collect,
            )
            actor_optim = actor_optim.with_lr_scheduler_factory(sched)
            critic_optim = critic_optim.with_lr_scheduler_factory(sched)
        return CustomVPG(
            policy=net_bundle.policy,
            critic=net_bundle.critic,
            actor_optim=actor_optim,
            critic_optim=critic_optim,
            critic_epochs=args.repeat,
            critic_batch_size=args.batch_size,
            advantage_normalization=args.adv_norm,
            ent_coef=args.ent_coef,
            max_grad_norm=args.max_grad_norm,
            gae_lambda=args.gae_lambda,
            gamma=args.gamma,
        )

    if args.algo == "reinforce":
        actor_optim = AdamOptimizerFactory(lr=args.lr, eps=1e-5)
        if args.lr_decay:
            actor_optim = actor_optim.with_lr_scheduler_factory(
                LRSchedulerFactoryLinear(
                    max_epochs=n_iterations,
                    epoch_num_steps=args.step_per_collect,
                    collection_step_num_env_steps=args.step_per_collect,
                )
            )
        return CustomReinforce(
            policy=net_bundle.policy,
            optim=actor_optim,
            gamma=args.gamma,
            return_standardization=False,
            batch_return_norm=args.batch_return_norm,
            max_grad_norm=args.max_grad_norm,
        )

    raise ValueError(f"Unsupported algo: {args.algo}")


def train(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    set_global_seed(args.seed)

    if args.run_name:
        run_name = args.run_name
    elif args.algo == "trpo":
        run_name = f"trpo_{args.env}_kl{args.max_kl}_seed{args.seed}"
    elif args.algo in ("pg", "reinforce"):
        run_name = f"{args.algo}_{args.env}_lr{args.lr}_seed{args.seed}"
    else:
        run_name = f"ppo_{args.env}_eps{args.eps_clip}_K{args.repeat}_seed{args.seed}"

    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    env_bundle = build_vector_envs(
        env_id=args.env,
        seed=args.seed,
        num_train_envs=args.num_train_envs,
        num_eval_envs=5,
        obs_norm=args.obs_norm,
    )
    net_bundle = build_actor_critic(
        observation_space=env_bundle.observation_space,
        action_space=env_bundle.action_space,
        hidden_sizes=args.hidden_sizes,
        activation=args.activation,
        device=device,
        action_bound_method="clip",
        deterministic_eval=True,
    )

    n_iterations = max(1, int(np.ceil(args.total_steps / args.step_per_collect)))
    algo = build_algorithm(args, net_bundle, n_iterations)

    buffer_size = args.step_per_collect + args.num_train_envs * 64
    buffer = VectorReplayBuffer(total_size=buffer_size, buffer_num=args.num_train_envs)
    train_collector = Collector(algo, env_bundle.train_envs, buffer, exploration_noise=False)
    train_collector.reset(gym_reset_kwargs={"seed": args.seed})

    config_record = {
        "algo": args.algo,
        "cli_args": vars(args),
        "env_metadata": env_bundle.env_metadata,
        "network": {
            "hidden_sizes": list(args.hidden_sizes),
            "activation": args.activation,
            "actor_params": net_bundle.actor_params,
            "critic_params": 0 if args.algo == "reinforce" else net_bundle.critic_params,
            "total_params": (
                net_bundle.actor_params
                if args.algo == "reinforce"
                else net_bundle.actor_params + net_bundle.critic_params
            ),
            "action_type": net_bundle.action_type,
        },
        "hardware_and_versions": get_hardware_and_versions(device),
        "n_iterations": n_iterations,
    }
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config_record, f, allow_unicode=True, sort_keys=False)

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    train_fields = [
        "iteration",
        "env_step",
        "wall_time_sec",
        "lr",
        "train_ep_return_mean",
        "train_ep_return_std",
        "train_ep_len_mean",
        "loss_mean",
        "actor_loss_mean",
        "vf_loss_mean",
        "ent_loss_mean",
        "exact_kl_mean",
        "post_update_exact_kl",
        "post_update_max_kl",
        "grad_norm_mean",
        "explained_variance",
        "step_size",
        "backtracks_used",
        "line_search_accepted",
        "cg_residual",
        "clip_fraction_mean",
        "gradient_steps",
    ]
    eval_fields = [
        "env_step",
        "wall_time_sec",
        "eval_return_mean",
        "eval_return_std",
        "eval_return_median",
        "eval_return_min",
        "eval_return_max",
        "eval_len_mean",
        "n_episodes",
        "deterministic",
    ]

    t_start = time.perf_counter()
    env_step = 0
    best_eval_return = -float("inf")
    best_eval_step = 0
    peak_train_ep_return = -float("inf")
    next_eval_step = args.eval_interval

    with (
        open(run_dir / "train_metrics.csv", "w", newline="", encoding="utf-8") as f_train,
        open(run_dir / "eval_curve.csv", "w", newline="", encoding="utf-8") as f_eval,
    ):
        train_writer = csv.DictWriter(f_train, fieldnames=train_fields)
        eval_writer = csv.DictWriter(f_eval, fieldnames=eval_fields)
        train_writer.writeheader()
        eval_writer.writeheader()

        # Step 0 evaluation
        obs_rms = (
            env_bundle.train_envs.get_obs_rms()
            if isinstance(env_bundle.train_envs, VectorEnvNormObs)
            else None
        )
        init_eval = evaluate_policy(
            policy=algo.policy,
            env_id=args.env,
            n_episodes=args.eval_episodes,
            deterministic=True,
            eval_seed_base=args.eval_seed_base,
            obs_rms=obs_rms,
        )
        eval_writer.writerow(
            {
                "env_step": 0,
                "wall_time_sec": 0.0,
                "eval_return_mean": init_eval.mean_return,
                "eval_return_std": init_eval.std_return,
                "eval_return_median": init_eval.median_return,
                "eval_return_min": init_eval.min_return,
                "eval_return_max": init_eval.max_return,
                "eval_len_mean": init_eval.mean_length,
                "n_episodes": init_eval.n_episodes,
                "deterministic": True,
            }
        )
        f_eval.flush()

        for it in range(1, n_iterations + 1):
            buffer.reset()
            with policy_within_training_step(algo.policy):
                collect_stats = train_collector.collect(n_step=args.step_per_collect)
                env_step += int(collect_stats.n_collected_steps)
                stats = algo.update(
                    buffer=buffer,
                    batch_size=args.batch_size if args.algo == "ppo" else None,
                    repeat=args.repeat if args.algo == "ppo" else 1,
                )

            elapsed = time.perf_counter() - t_start
            if args.algo == "pg":
                current_lr = float(algo.actor_optim._optim.param_groups[0]["lr"])
            else:
                current_lr = float(algo.optim._optim.param_groups[0]["lr"])

            if collect_stats.n_collected_episodes > 0:
                tr_ret_mean = float(np.mean(collect_stats.returns))
                tr_ret_std = float(np.std(collect_stats.returns))
                tr_len_mean = float(np.mean(collect_stats.lens))
                peak_train_ep_return = max(peak_train_ep_return, float(np.max(collect_stats.returns)))
            else:
                tr_ret_mean = float("nan")
                tr_ret_std = float("nan")
                tr_len_mean = float("nan")

            row: dict[str, Any] = {
                "iteration": it,
                "env_step": env_step,
                "wall_time_sec": round(elapsed, 3),
                "lr": current_lr,
                "train_ep_return_mean": tr_ret_mean,
                "train_ep_return_std": tr_ret_std,
                "train_ep_len_mean": tr_len_mean,
                "loss_mean": stats.loss.mean,
                "actor_loss_mean": stats.actor_loss.mean,
                "vf_loss_mean": stats.vf_loss.mean,
                "ent_loss_mean": stats.ent_loss.mean,
                "exact_kl_mean": stats.exact_kl.mean,
                "post_update_exact_kl": algo.last_post_update_exact_kl,
                "post_update_max_kl": algo.last_post_update_max_kl,
                "grad_norm_mean": stats.grad_norm.mean,
                "explained_variance": stats.explained_variance,
                "step_size": (
                    stats.step_size.mean if isinstance(stats, CustomTRPOTrainingStats) else float("nan")
                ),
                "backtracks_used": (
                    stats.backtracks_used if isinstance(stats, CustomTRPOTrainingStats) else 0
                ),
                "line_search_accepted": (
                    stats.line_search_accepted if isinstance(stats, CustomTRPOTrainingStats) else 1
                ),
                "cg_residual": (
                    stats.cg_residual if isinstance(stats, CustomTRPOTrainingStats) else float("nan")
                ),
                "clip_fraction_mean": (
                    stats.clip_fraction.mean if isinstance(stats, CustomPPOTrainingStats) else 0.0
                ),
                "gradient_steps": stats.gradient_steps,
            }
            train_writer.writerow(row)
            f_train.flush()

            writer.add_scalar("train/actor_loss", stats.actor_loss.mean, env_step)
            writer.add_scalar("train/vf_loss", stats.vf_loss.mean, env_step)
            writer.add_scalar("kl/post_update_exact_kl", algo.last_post_update_exact_kl, env_step)
            writer.add_scalar("train/explained_variance", stats.explained_variance, env_step)

            if env_step >= next_eval_step or it == n_iterations:
                sync_obs_rms(env_bundle.train_envs, env_bundle.eval_envs)
                obs_rms = (
                    env_bundle.train_envs.get_obs_rms()
                    if isinstance(env_bundle.train_envs, VectorEnvNormObs)
                    else None
                )
                ev = evaluate_policy(
                    policy=algo.policy,
                    env_id=args.env,
                    n_episodes=args.eval_episodes,
                    deterministic=True,
                    eval_seed_base=args.eval_seed_base,
                    obs_rms=obs_rms,
                )
                eval_writer.writerow(
                    {
                        "env_step": env_step,
                        "wall_time_sec": round(elapsed, 3),
                        "eval_return_mean": ev.mean_return,
                        "eval_return_std": ev.std_return,
                        "eval_return_median": ev.median_return,
                        "eval_return_min": ev.min_return,
                        "eval_return_max": ev.max_return,
                        "eval_len_mean": ev.mean_length,
                        "n_episodes": ev.n_episodes,
                        "deterministic": True,
                    }
                )
                f_eval.flush()
                writer.add_scalar("eval/return_mean", ev.mean_return, env_step)

                if ev.mean_return > best_eval_return:
                    best_eval_return = ev.mean_return
                    best_eval_step = env_step
                    save_checkpoint(run_dir / "best_model.pt", algo, env_bundle.train_envs, config_record, env_step)

                if not args.quiet:
                    extra = (
                        f"acc={stats.line_search_accepted} bt={stats.backtracks_used}"
                        if isinstance(stats, CustomTRPOTrainingStats)
                        else f"gn={stats.grad_norm.mean:.3f}"
                    )
                    print(
                        f"[{run_name}] step={env_step:7d}/{args.total_steps} | "
                        f"eval={ev.mean_return:8.2f}±{ev.std_return:6.2f} | "
                        f"post_kl={algo.last_post_update_exact_kl:.5f} | "
                        f"ev={stats.explained_variance:.3f} | {extra} | time={elapsed:6.1f}s",
                        flush=True,
                    )
                next_eval_step = env_step + args.eval_interval

            if env_step >= args.total_steps:
                break

    total_train_time = time.perf_counter() - t_start
    save_checkpoint(run_dir / "final_model.pt", algo, env_bundle.train_envs, config_record, env_step)

    obs_rms = (
        env_bundle.train_envs.get_obs_rms()
        if isinstance(env_bundle.train_envs, VectorEnvNormObs)
        else None
    )
    final_det = evaluate_policy(
        policy=algo.policy,
        env_id=args.env,
        n_episodes=args.final_eval_episodes,
        deterministic=True,
        eval_seed_base=args.eval_seed_base + 5000,
        obs_rms=obs_rms,
    )
    final_stoch = evaluate_policy(
        policy=algo.policy,
        env_id=args.env,
        n_episodes=args.final_eval_episodes,
        deterministic=False,
        eval_seed_base=args.eval_seed_base + 5000,
        obs_rms=obs_rms,
    )

    summary = {
        "algo": args.algo,
        "run_name": run_name,
        "env_id": args.env,
        "seed": args.seed,
        "max_kl": args.max_kl if args.algo == "trpo" else None,
        "eps_clip": args.eps_clip if args.algo == "ppo" else None,
        "repeat": args.repeat,
        "lr": args.lr,
        "critic_lr": args.critic_lr if args.algo in ("pg", "trpo") else args.lr,
        "total_env_steps": env_step,
        "wall_time_sec": round(total_train_time, 3),
        "steps_per_sec": round(env_step / max(total_train_time, 1e-6), 2),
        "final_eval_deterministic": final_det.to_dict(),
        "final_eval_stochastic": final_stoch.to_dict(),
        "best_periodic_eval_return": best_eval_return,
        "best_periodic_eval_step": best_eval_step,
        "peak_training_episode_return": peak_train_ep_return,
    }
    with open(run_dir / "final_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    writer.close()
    env_bundle.train_envs.close()
    env_bundle.eval_envs.close()

    if not args.quiet:
        print(
            f"[DONE {run_name}] Final Det ({args.final_eval_episodes} eps): "
            f"{final_det.mean_return:.2f} ± {final_det.std_return:.2f} | "
            f"Final Stoch: {final_stoch.mean_return:.2f} ± {final_stoch.std_return:.2f} | "
            f"Time: {total_train_time:.1f}s",
            flush=True,
        )
    return summary


if __name__ == "__main__":
    train(parse_args())
