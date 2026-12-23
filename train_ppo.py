"""Training & evaluation entry point for CustomPPO on Tianshou 2.1.0.

Usage example:
    python train_ppo.py --env Hopper-v5 --seed 0 --total-steps 300000 --eps-clip 0.2 --repeat 10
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

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.custom_ppo import CustomPPO, CustomPPOTrainingStats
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
    if torch.cuda.is_available():
        info["gpu_name"] = str(torch.cuda.get_device_name(0))
    else:
        info["gpu_name"] = None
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
    algo: CustomPPO,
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
    parser = argparse.ArgumentParser(description="Train CustomPPO (Tianshou 2.1.0)")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file")
    parser.add_argument("--env", type=str, default="Hopper-v5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--step-per-collect", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=10, help="PPO update epochs K per batch")
    parser.add_argument("--eps-clip", type=float, default=0.2, help="PPO clipping epsilon")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-decay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--value-clip", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--adv-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recompute-adv", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--return-scaling", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--obs-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--activation", type=str, default="tanh", choices=["tanh", "relu"])
    parser.add_argument("--num-train-envs", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=10_240)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--final-eval-episodes", type=int, default=20)
    parser.add_argument("--eval-seed-base", type=int, default=10_000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--quiet", action="store_true")

    # Apply YAML defaults before final CLI override
    pre_args, _ = parser.parse_known_args()
    if pre_args.config is not None:
        with open(pre_args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        parser.set_defaults(**cfg)
    return parser.parse_args()


def train(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    set_global_seed(args.seed)

    run_name = (
        args.run_name
        if args.run_name
        else f"ppo_{args.env}_eps{args.eps_clip}_K{args.repeat}_lr{args.lr}_seed{args.seed}"
    )
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build training and isolated evaluation environments
    env_bundle = build_vector_envs(
        env_id=args.env,
        seed=args.seed,
        num_train_envs=args.num_train_envs,
        num_eval_envs=5,
        obs_norm=args.obs_norm,
    )

    # 2. Build Actor-Critic networks
    net_bundle = build_actor_critic(
        observation_space=env_bundle.observation_space,
        action_space=env_bundle.action_space,
        hidden_sizes=args.hidden_sizes,
        activation=args.activation,
        device=device,
        action_bound_method="clip",
        deterministic_eval=True,
    )

    # 3. Optimizer + optional linear LR decay across rollout iterations
    n_iterations = max(1, int(np.ceil(args.total_steps / args.step_per_collect)))
    optim_factory = AdamOptimizerFactory(lr=args.lr, eps=1e-5)
    if args.lr_decay:
        lr_scheduler_factory = LRSchedulerFactoryLinear(
            max_epochs=n_iterations,
            epoch_num_steps=args.step_per_collect,
            collection_step_num_env_steps=args.step_per_collect,
        )
        optim_factory = optim_factory.with_lr_scheduler_factory(lr_scheduler_factory)

    # 4. Instantiate CustomPPO (substantially rewritten Tianshou 2.1.0 module)
    algo = CustomPPO(
        policy=net_bundle.policy,
        critic=net_bundle.critic,
        optim=optim_factory,
        eps_clip=args.eps_clip,
        value_clip=args.value_clip,
        advantage_normalization=args.adv_norm,
        recompute_advantage=args.recompute_adv,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        gae_lambda=args.gae_lambda,
        gamma=args.gamma,
        return_scaling=args.return_scaling,
        target_kl=args.target_kl,
    )

    # 5. Collector and on-policy replay buffer
    buffer_size = args.step_per_collect + args.num_train_envs * 64
    buffer = VectorReplayBuffer(total_size=buffer_size, buffer_num=args.num_train_envs)
    train_collector = Collector(algo, env_bundle.train_envs, buffer, exploration_noise=False)
    train_collector.reset(gym_reset_kwargs={"seed": args.seed})

    # Record full experiment configuration & hardware metadata
    config_record = {
        "cli_args": vars(args),
        "env_metadata": env_bundle.env_metadata,
        "network": {
            "hidden_sizes": list(args.hidden_sizes),
            "activation": args.activation,
            "actor_params": net_bundle.actor_params,
            "critic_params": net_bundle.critic_params,
            "total_params": net_bundle.actor_params + net_bundle.critic_params,
            "action_type": net_bundle.action_type,
        },
        "hardware_and_versions": get_hardware_and_versions(device),
        "n_iterations": n_iterations,
    }
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config_record, f, allow_unicode=True, sort_keys=False)

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    train_csv_path = run_dir / "train_metrics.csv"
    eval_csv_path = run_dir / "eval_curve.csv"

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
        "exact_kl_max",
        "post_update_exact_kl",
        "post_update_max_kl",
        "approx_kl_k3_mean",
        "approx_kl_k1_mean",
        "clip_fraction_mean",
        "ratio_max_dev_mean",
        "ratio_max_dev_max",
        "grad_norm_mean",
        "explained_variance",
        "epochs_completed",
        "gradient_steps",
        "epoch_kl_trace",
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
    next_eval_step = 0

    with (
        open(train_csv_path, "w", newline="", encoding="utf-8") as f_train,
        open(eval_csv_path, "w", newline="", encoding="utf-8") as f_eval,
    ):
        train_writer = csv.DictWriter(f_train, fieldnames=train_fields)
        eval_writer = csv.DictWriter(f_eval, fieldnames=eval_fields)
        train_writer.writeheader()
        eval_writer.writeheader()

        # Step 0 baseline evaluation before any gradient updates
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
        next_eval_step = args.eval_interval

        # Main on-policy rollout + PPO-Clip update loop
        for it in range(1, n_iterations + 1):
            buffer.reset()
            with policy_within_training_step(algo.policy):
                collect_stats = train_collector.collect(n_step=args.step_per_collect)
                env_step += int(collect_stats.n_collected_steps)
                stats = algo.update(
                    buffer=buffer,
                    batch_size=args.batch_size,
                    repeat=args.repeat,
                )
            assert isinstance(stats, CustomPPOTrainingStats)

            elapsed = time.perf_counter() - t_start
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

            row = {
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
                "exact_kl_max": stats.exact_kl.max,
                "post_update_exact_kl": algo.last_post_update_exact_kl,
                "post_update_max_kl": algo.last_post_update_max_kl,
                "approx_kl_k3_mean": stats.approx_kl_k3.mean,
                "approx_kl_k1_mean": stats.approx_kl_k1.mean,
                "clip_fraction_mean": stats.clip_fraction.mean,
                "ratio_max_dev_mean": stats.ratio_max_dev.mean,
                "ratio_max_dev_max": stats.ratio_max_dev.max,
                "grad_norm_mean": stats.grad_norm.mean,
                "explained_variance": stats.explained_variance,
                "epochs_completed": stats.epochs_completed,
                "gradient_steps": stats.gradient_steps,
                "epoch_kl_trace": json.dumps([round(x, 6) for x in algo.last_epoch_exact_kl]),
            }
            train_writer.writerow(row)
            f_train.flush()

            # TensorBoard logging
            writer.add_scalar("train/loss", stats.loss.mean, env_step)
            writer.add_scalar("train/actor_loss", stats.actor_loss.mean, env_step)
            writer.add_scalar("train/vf_loss", stats.vf_loss.mean, env_step)
            writer.add_scalar("train/entropy", stats.ent_loss.mean, env_step)
            writer.add_scalar("kl/exact_kl_mean", stats.exact_kl.mean, env_step)
            writer.add_scalar("kl/post_update_exact_kl", algo.last_post_update_exact_kl, env_step)
            writer.add_scalar("kl/approx_kl_k3", stats.approx_kl_k3.mean, env_step)
            writer.add_scalar("kl/clip_fraction", stats.clip_fraction.mean, env_step)
            writer.add_scalar("train/explained_variance", stats.explained_variance, env_step)
            writer.add_scalar("train/lr", current_lr, env_step)
            if not np.isnan(tr_ret_mean):
                writer.add_scalar("train/ep_return_mean", tr_ret_mean, env_step)

            # Periodic independent evaluation for learning curve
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
                writer.add_scalar("eval/return_std", ev.std_return, env_step)

                if ev.mean_return > best_eval_return:
                    best_eval_return = ev.mean_return
                    best_eval_step = env_step
                    save_checkpoint(run_dir / "best_model.pt", algo, env_bundle.train_envs, config_record, env_step)

                if not args.quiet:
                    print(
                        f"[{run_name}] step={env_step:7d}/{args.total_steps} | "
                        f"eval={ev.mean_return:8.2f}±{ev.std_return:6.2f} | "
                        f"post_kl={algo.last_post_update_exact_kl:.5f} | "
                        f"clip={stats.clip_fraction.mean:.3f} | "
                        f"ev={stats.explained_variance:.3f} | "
                        f"time={elapsed:6.1f}s",
                        flush=True,
                    )
                next_eval_step = env_step + args.eval_interval

            if env_step >= args.total_steps:
                break

    total_train_time = time.perf_counter() - t_start
    save_checkpoint(run_dir / "final_model.pt", algo, env_bundle.train_envs, config_record, env_step)

    # Independent final evaluation: BOTH deterministic (primary) & stochastic (supplementary)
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
        "run_name": run_name,
        "env_id": args.env,
        "seed": args.seed,
        "eps_clip": args.eps_clip,
        "repeat": args.repeat,
        "lr": args.lr,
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
            f"Peak Eval: {best_eval_return:.2f} | Time: {total_train_time:.1f}s",
            flush=True,
        )
    return summary


if __name__ == "__main__":
    train(parse_args())
