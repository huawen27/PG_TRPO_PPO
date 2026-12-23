"""Aggregate ALL 51 Topic-2 runs (PG, REINFORCE, TRPO, PPO) and generate unified figures & tables.

Reads ONLY from raw saved CSV/JSON logs under ``results/`` so every single figure
and summary metric is 100% traceable and reproducible.

Usage:
    python scripts/plot_all_comparison.py --results-dir results --output-dir figures_all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.28
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["legend.frameon"] = True
    plt.rcParams["legend.framealpha"] = 0.92


def load_runs(results_dir: Path, run_names: list[str]) -> list[dict[str, Any]]:
    runs = []
    for name in run_names:
        rdir = results_dir / name
        eval_csv = rdir / "eval_curve.csv"
        train_csv = rdir / "train_metrics.csv"
        final_json = rdir / "final_eval.json"
        if not (eval_csv.exists() and train_csv.exists() and final_json.exists()):
            continue
        with open(final_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
        runs.append(
            {
                "run_name": name,
                "eval_df": pd.read_csv(eval_csv),
                "train_df": pd.read_csv(train_csv),
                "summary": summary,
            }
        )
    return runs


def interp_group(
    dfs: list[pd.DataFrame],
    x_col: str,
    y_col: str,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ys = []
    for df in dfs:
        x = df[x_col].to_numpy(dtype=np.float64)
        y = df[y_col].to_numpy(dtype=np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() < 2:
            continue
        ys.append(np.interp(grid, x[valid], y[valid]))
    arr = np.vstack(ys)
    return arr.mean(axis=0), arr.std(axis=0, ddof=0)


def smooth(y: np.ndarray, w: int = 5) -> np.ndarray:
    if w <= 1 or len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def summarize_group(
    group: str,
    algo: str,
    env: str,
    hyper: str,
    runs: list[dict[str, Any]],
    threshold: float = 1000.0,
) -> dict[str, Any]:
    det_means = [r["summary"]["final_eval_deterministic"]["mean_return"] for r in runs]
    det_ep_stds = [r["summary"]["final_eval_deterministic"]["std_return"] for r in runs]
    stoch_means = [r["summary"]["final_eval_stochastic"]["mean_return"] for r in runs]
    best_evals = [r["summary"]["best_periodic_eval_return"] for r in runs]
    peak_trains = [r["summary"]["peak_training_episode_return"] for r in runs]
    times = [r["summary"]["wall_time_sec"] for r in runs]
    sps = [r["summary"]["steps_per_sec"] for r in runs]

    aucs, hits = [], []
    for r in runs:
        edf = r["eval_df"]
        x = edf["env_step"].to_numpy(dtype=np.float64)
        y = edf["eval_return_mean"].to_numpy(dtype=np.float64)
        aucs.append(float(np.trapezoid(y, x) / max(x[-1] - x[0], 1.0)))
        hit_df = edf[edf["eval_return_mean"] >= threshold]
        hits.append(float(hit_df["env_step"].iloc[0]) if len(hit_df) > 0 else float("nan"))

    kl_means = [float(r["train_df"]["post_update_exact_kl"].mean()) for r in runs]
    kl_p95s = [float(r["train_df"]["post_update_exact_kl"].quantile(0.95)) for r in runs]
    kl_maxs = [float(r["train_df"]["post_update_exact_kl"].max()) for r in runs]
    kl_gt_001 = [float((r["train_df"]["post_update_exact_kl"] > 0.01).mean()) for r in runs]
    ev_vals = [float(r["train_df"]["explained_variance"].dropna().mean()) for r in runs if r["train_df"]["explained_variance"].notna().any()]

    ls_acc = []
    bt_avg = []
    for r in runs:
        if "line_search_accepted" in r["train_df"].columns:
            ls_acc.append(float(r["train_df"]["line_search_accepted"].mean()))
        if "backtracks_used" in r["train_df"].columns:
            bt_avg.append(float(r["train_df"]["backtracks_used"].mean()))

    valid_hits = [h for h in hits if np.isfinite(h)]
    return {
        "group": group,
        "algo": algo,
        "env": env,
        "hyper": hyper,
        "n_seeds": len(runs),
        "final_det_mean": float(np.mean(det_means)),
        "final_det_std": float(np.std(det_means, ddof=0)),
        "final_det_ep_std_avg": float(np.mean(det_ep_stds)),
        "final_stoch_mean": float(np.mean(stoch_means)),
        "final_stoch_std": float(np.std(stoch_means, ddof=0)),
        "best_eval_mean": float(np.mean(best_evals)),
        "best_eval_std": float(np.std(best_evals, ddof=0)),
        "peak_train_ep_mean": float(np.mean(peak_trains)),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs, ddof=0)),
        "steps_to_1000_mean": float(np.mean(valid_hits)) if valid_hits else float("nan"),
        "seeds_reached_1000": f"{len(valid_hits)}/{len(runs)}",
        "post_kl_mean": float(np.mean(kl_means)),
        "post_kl_p95": float(np.mean(kl_p95s)),
        "post_kl_max": float(np.max(kl_maxs)),
        "frac_kl_gt_0.01": float(np.mean(kl_gt_001)),
        "explained_var_mean": float(np.mean(ev_vals)) if ev_vals else float("nan"),
        "ls_accept_rate": float(np.mean(ls_acc)) if ls_acc else float("nan"),
        "avg_backtracks": float(np.mean(bt_avg)) if bt_avg else float("nan"),
        "wall_time_mean_s": float(np.mean(times)),
        "wall_time_std_s": float(np.std(times, ddof=0)),
        "steps_per_sec_mean": float(np.mean(sps)),
    }


def plot_main_three_algo_curves(
    hopper_dict: dict[str, list[dict[str, Any]]],
    cheetah_dict: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    styles = {
        "PG (VPG, lr=3e-3)": ("#2ca02c", "--"),
        "TRPO (δ=0.01)": ("#ff7f0e", "-."),
        "PPO-Clip (ε=0.2, K=10)": ("#1f77b4", "-"),
    }
    for ax, data_map, title in [
        (axes[0], hopper_dict, "Hopper-v5：PG vs TRPO vs PPO 学习曲线"),
        (axes[1], cheetah_dict, "HalfCheetah-v5：PG vs TRPO vs PPO 学习曲线"),
    ]:
        for label, runs in data_map.items():
            if not runs:
                continue
            color, ls = styles[label]
            max_s = min(r["eval_df"]["env_step"].max() for r in runs)
            grid = np.linspace(0, max_s, 120)
            m, s = interp_group([r["eval_df"] for r in runs], "env_step", "eval_return_mean", grid)
            det_vals = [r["summary"]["final_eval_deterministic"]["mean_return"] for r in runs]
            ax.plot(
                grid / 1e3,
                m,
                color=color,
                linestyle=ls,
                linewidth=2.2,
                label=f"{label} (终评: {np.mean(det_vals):.1f}±{np.std(det_vals):.1f})",
            )
            ax.fill_between(grid / 1e3, m - s, m + s, color=color, alpha=0.16)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
        ax.set_ylabel("独立评估平均回报 (Mean ± Std)", fontsize=10)
        ax.legend(loc="best", fontsize=8.4)
    save_fig(fig, out_dir, "fig_all_1_main_comparison")


def plot_three_algo_kl_comparison(
    hopper_dict: dict[str, list[dict[str, Any]]],
    cheetah_dict: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    styles = {
        "PG (VPG, lr=3e-3)": ("#2ca02c", "--"),
        "TRPO (δ=0.01)": ("#ff7f0e", "-."),
        "PPO-Clip (ε=0.2, K=10)": ("#1f77b4", "-"),
    }
    for ax, data_map, title in [
        (axes[0], hopper_dict, "Hopper-v5：三算法实际更新精确 KL 对比"),
        (axes[1], cheetah_dict, "HalfCheetah-v5：三算法实际更新精确 KL 对比"),
    ]:
        for label, runs in data_map.items():
            if not runs:
                continue
            color, ls = styles[label]
            max_s = min(r["train_df"]["env_step"].max() for r in runs)
            min_s = max(r["train_df"]["env_step"].min() for r in runs)
            grid = np.linspace(min_s, max_s, 130)
            m, s = interp_group([r["train_df"] for r in runs], "env_step", "post_update_exact_kl", grid)
            m_sm = smooth(m, 5)
            ax.plot(grid / 1e3, m_sm, color=color, linestyle=ls, linewidth=2.1, label=label)
            ax.fill_between(grid / 1e3, np.maximum(0.0, m_sm - s), m_sm + s, color=color, alpha=0.14)
        ax.axhline(0.01, color="black", linestyle=":", linewidth=1.5, label="TRPO 显式约束阈值 δ=0.01")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
        ax.set_ylabel(r"$D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}} \parallel \pi_{\theta_{\mathrm{new}}})$", fontsize=10)
        ax.legend(loc="best", fontsize=8.6)
    save_fig(fig, out_dir, "fig_all_2_kl_comparison")


def plot_trpo_kl_ablation(
    groups: list[tuple[str, float, list[dict[str, Any]], str]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax_ret, ax_kl, ax_bt = axes
    for label, delta, runs, color in groups:
        if not runs:
            continue
        max_e = min(r["eval_df"]["env_step"].max() for r in runs)
        ge = np.linspace(0, max_e, 100)
        mr, sr = interp_group([r["eval_df"] for r in runs], "env_step", "eval_return_mean", ge)
        ax_ret.plot(ge / 1e3, mr, color=color, linewidth=2.1, label=label)
        ax_ret.fill_between(ge / 1e3, mr - sr, mr + sr, color=color, alpha=0.16)

        max_t = min(r["train_df"]["env_step"].max() for r in runs)
        min_t = max(r["train_df"]["env_step"].min() for r in runs)
        gt = np.linspace(min_t, max_t, 120)
        mk, sk = interp_group([r["train_df"] for r in runs], "env_step", "post_update_exact_kl", gt)
        mk_sm = smooth(mk, 5)
        ax_kl.plot(gt / 1e3, mk_sm, color=color, linewidth=2.0, label=label)
        ax_kl.fill_between(gt / 1e3, np.maximum(0.0, mk_sm - sk), mk_sm + sk, color=color, alpha=0.14)
        ax_kl.axhline(delta, color=color, linestyle=":", linewidth=1.2, alpha=0.8)

        ms, ss = interp_group([r["train_df"] for r in runs], "env_step", "step_size", gt)
        ms_sm = smooth(ms, 5)
        ax_bt.plot(gt / 1e3, ms_sm, color=color, linewidth=2.0, label=label)
        ax_bt.fill_between(gt / 1e3, np.maximum(0.0, ms_sm - ss), ms_sm + ss, color=color, alpha=0.14)

    ax_ret.set_title("TRPO KL 阈值消融：评估回报 (Hopper-v5)", fontsize=11, fontweight="bold")
    ax_ret.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_ret.set_ylabel("独立评估平均回报", fontsize=10)
    ax_ret.legend(loc="best", fontsize=8.8)

    ax_kl.set_title("TRPO 实际更新精确 KL（严格受限于虚线 δ）", fontsize=11, fontweight="bold")
    ax_kl.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_kl.set_ylabel(r"$D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}} \parallel \pi_{\theta_{\mathrm{new}}})$", fontsize=10)
    ax_kl.legend(loc="best", fontsize=8.8)

    ax_bt.set_title("TRPO 线搜索实际采用步长", fontsize=11, fontweight="bold")
    ax_bt.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_bt.set_ylabel("自然梯度步长 β", fontsize=10)
    ax_bt.legend(loc="best", fontsize=8.8)

    save_fig(fig, out_dir, "fig_all_3_trpo_kl_ablation")


def plot_pg_baseline_and_lr(
    pg_groups: list[tuple[str, list[dict[str, Any]], str, str]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax_ret, ax_kl, ax_gn = axes
    for label, runs, color, ls in pg_groups:
        if not runs:
            continue
        max_e = min(r["eval_df"]["env_step"].max() for r in runs)
        ge = np.linspace(0, max_e, 100)
        mr, sr = interp_group([r["eval_df"] for r in runs], "env_step", "eval_return_mean", ge)
        ax_ret.plot(ge / 1e3, mr, color=color, linestyle=ls, linewidth=2.1, label=label)
        ax_ret.fill_between(ge / 1e3, mr - sr, mr + sr, color=color, alpha=0.15)

        max_t = min(r["train_df"]["env_step"].max() for r in runs)
        min_t = max(r["train_df"]["env_step"].min() for r in runs)
        gt = np.linspace(min_t, max_t, 120)
        mk, sk = interp_group([r["train_df"] for r in runs], "env_step", "post_update_exact_kl", gt)
        mk_sm = smooth(mk, 5)
        ax_kl.plot(gt / 1e3, mk_sm, color=color, linestyle=ls, linewidth=2.0, label=label)
        ax_kl.fill_between(gt / 1e3, np.maximum(0.0, mk_sm - sk), mk_sm + sk, color=color, alpha=0.14)

        mg, sg = interp_group([r["train_df"] for r in runs], "env_step", "grad_norm_mean", gt)
        mg_sm = smooth(mg, 5)
        ax_gn.plot(gt / 1e3, mg_sm, color=color, linestyle=ls, linewidth=2.0, label=label)
        ax_gn.fill_between(gt / 1e3, np.maximum(0.0, mg_sm - sg), mg_sm + sg, color=color, alpha=0.14)

    ax_ret.set_title("PG 基线作用与学习率敏感性：评估回报", fontsize=11, fontweight="bold")
    ax_ret.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_ret.set_ylabel("独立评估平均回报", fontsize=10)
    ax_ret.legend(loc="best", fontsize=8.4)

    ax_kl.axhline(0.01, color="black", linestyle=":", linewidth=1.3, label="δ=0.01 参考线")
    ax_kl.set_title("PG 无约束更新下的实际精确 KL 波动", fontsize=11, fontweight="bold")
    ax_kl.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_kl.set_ylabel(r"$D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}} \parallel \pi_{\theta_{\mathrm{new}}})$", fontsize=10)
    ax_kl.legend(loc="best", fontsize=8.4)

    ax_gn.set_title("PG 裁剪前策略梯度范数（方差指标）", fontsize=11, fontweight="bold")
    ax_gn.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_gn.set_ylabel(r"$\|\nabla_\theta \hat{J}(\theta)\|_2$", fontsize=10)
    ax_gn.legend(loc="best", fontsize=8.4)

    save_fig(fig, out_dir, "fig_all_4_pg_baseline_and_lr")


def plot_efficiency_and_cost(
    summary_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    main_rows = [r for r in summary_rows if r["group"].startswith("Main:")]
    if not main_rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))
    envs = ["Hopper-v5", "HalfCheetah-v5"]
    algos = ["PG", "TRPO", "PPO"]
    colors = {"PG": "#2ca02c", "TRPO": "#ff7f0e", "PPO": "#1f77b4"}
    x = np.arange(len(envs))
    width = 0.25

    lookup = {(r["algo"], r["env"]): r for r in main_rows}

    for idx, algo in enumerate(algos):
        offset = (idx - 1) * width
        ret_m = [lookup[(algo, e)]["final_det_mean"] if (algo, e) in lookup else 0 for e in envs]
        ret_s = [lookup[(algo, e)]["final_det_std"] if (algo, e) in lookup else 0 for e in envs]
        axes[0].bar(x + offset, ret_m, width, yerr=ret_s, capsize=4, label=algo, color=colors[algo], alpha=0.88)

        time_m = [lookup[(algo, e)]["wall_time_mean_s"] if (algo, e) in lookup else 0 for e in envs]
        time_s = [lookup[(algo, e)]["wall_time_std_s"] if (algo, e) in lookup else 0 for e in envs]
        axes[1].bar(x + offset, time_m, width, yerr=time_s, capsize=4, label=algo, color=colors[algo], alpha=0.88)

        kl_max = [lookup[(algo, e)]["post_kl_max"] if (algo, e) in lookup else 0 for e in envs]
        axes[2].bar(x + offset, kl_max, width, label=algo, color=colors[algo], alpha=0.88)

    axes[0].set_title("(a) 最终独立评估回报（确定性 20 回合）", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(envs)
    axes[0].set_ylabel("回报 (Mean ± Std)")
    axes[0].legend()

    axes[1].set_title("(b) 单种子训练耗时对比（300k 步）", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(envs)
    axes[1].set_ylabel("训练时间 (秒)")
    axes[1].legend()

    axes[2].axhline(0.01, color="black", linestyle=":", linewidth=1.4, label="δ=0.01 阈值")
    axes[2].set_ylim(0, 0.0255)
    axes[2].set_title("(c) 全训练最大单步精确 KL 散度", fontsize=11, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(envs)
    axes[2].set_ylabel(r"$\max_k D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}} \parallel \pi_{\theta_{\mathrm{new}}})$")
    axes[2].legend(loc="upper right", ncol=2, fontsize=8.5)

    save_fig(fig, out_dir, "fig_all_5_efficiency_and_cost")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate unified PG vs TRPO vs PPO plots and tables")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--output-dir", type=str, default="figures_all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    configure_matplotlib()
    rdir = Path(args.results_dir)
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds

    # Load all groups
    pg_hop = load_runs(rdir, [f"main_pg_Hopper-v5_lr0.003_seed{s}" for s in seeds])
    pg_che = load_runs(rdir, [f"main_pg_HalfCheetah-v5_lr0.003_seed{s}" for s in seeds])
    trpo_hop = load_runs(rdir, [f"main_trpo_Hopper-v5_kl0.01_seed{s}" for s in seeds])
    trpo_che = load_runs(rdir, [f"main_trpo_HalfCheetah-v5_kl0.01_seed{s}" for s in seeds])
    ppo_hop = load_runs(rdir, [f"main_Hopper-v5_eps0.2_K10_seed{s}" for s in seeds])
    ppo_che = load_runs(rdir, [f"main_HalfCheetah-v5_eps0.2_K10_seed{s}" for s in seeds])

    rf_hop = load_runs(rdir, [f"ablation_reinforce_Hopper-v5_lr0.003_seed{s}" for s in seeds])
    pg_lr1 = load_runs(rdir, [f"ablation_pg_Hopper-v5_lr0.001_seed{s}" for s in seeds])
    pg_lr3 = load_runs(rdir, [f"ablation_pg_Hopper-v5_lr0.01_seed{s}" for s in seeds])

    trpo_kl005 = load_runs(rdir, [f"ablation_trpo_Hopper-v5_kl0.005_seed{s}" for s in seeds])
    trpo_kl05 = load_runs(rdir, [f"ablation_trpo_Hopper-v5_kl0.05_seed{s}" for s in seeds])

    ppo_eps01 = load_runs(rdir, [f"ablation_Hopper-v5_eps0.1_K10_seed{s}" for s in seeds])
    ppo_eps03 = load_runs(rdir, [f"ablation_Hopper-v5_eps0.3_K10_seed{s}" for s in seeds])
    ppo_eps05 = load_runs(rdir, [f"ablation_Hopper-v5_eps0.5_K10_seed{s}" for s in seeds])
    ppo_k1 = load_runs(rdir, [f"ablation_Hopper-v5_eps0.2_K1_seed{s}" for s in seeds])
    ppo_k5 = load_runs(rdir, [f"ablation_Hopper-v5_eps0.2_K5_seed{s}" for s in seeds])
    ppo_k20 = load_runs(rdir, [f"ablation_Hopper-v5_eps0.2_K20_seed{s}" for s in seeds])

    specs = [
        ("Main: PG (Hopper-v5)", "PG", "Hopper-v5", "VPG lr=3e-3", pg_hop),
        ("Main: TRPO (Hopper-v5)", "TRPO", "Hopper-v5", "δ=0.01", trpo_hop),
        ("Main: PPO (Hopper-v5)", "PPO", "Hopper-v5", "ε=0.2, K=10", ppo_hop),
        ("Main: PG (HalfCheetah-v5)", "PG", "HalfCheetah-v5", "VPG lr=3e-3", pg_che),
        ("Main: TRPO (HalfCheetah-v5)", "TRPO", "HalfCheetah-v5", "δ=0.01", trpo_che),
        ("Main: PPO (HalfCheetah-v5)", "PPO", "HalfCheetah-v5", "ε=0.2, K=10", ppo_che),
        ("Ablation: REINFORCE w/o Critic", "REINFORCE", "Hopper-v5", "MC lr=3e-3", rf_hop),
        ("Ablation: PG lr=1e-3", "PG", "Hopper-v5", "VPG lr=1e-3", pg_lr1),
        ("Ablation: PG lr=1e-2", "PG", "Hopper-v5", "VPG lr=1e-2", pg_lr3),
        ("Ablation: TRPO δ=0.005", "TRPO", "Hopper-v5", "δ=0.005", trpo_kl005),
        ("Ablation: TRPO δ=0.05", "TRPO", "Hopper-v5", "δ=0.05", trpo_kl05),
        ("Ablation: PPO ε=0.1", "PPO", "Hopper-v5", "ε=0.1, K=10", ppo_eps01),
        ("Ablation: PPO ε=0.3", "PPO", "Hopper-v5", "ε=0.3, K=10", ppo_eps03),
        ("Ablation: PPO ε=0.5", "PPO", "Hopper-v5", "ε=0.5, K=10", ppo_eps05),
        ("Ablation: PPO K=1", "PPO", "Hopper-v5", "ε=0.2, K=1", ppo_k1),
        ("Ablation: PPO K=5", "PPO", "Hopper-v5", "ε=0.2, K=5", ppo_k5),
        ("Ablation: PPO K=20", "PPO", "Hopper-v5", "ε=0.2, K=20", ppo_k20),
    ]
    rows = [summarize_group(g, a, e, h, rs) for g, a, e, h, rs in specs if rs]
    df = pd.DataFrame(rows)
    df.to_csv(odir / "all_algorithms_summary.csv", index=False, encoding="utf-8-sig")
    with open(odir / "all_algorithms_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    hopper_main_map = {
        "PG (VPG, lr=3e-3)": pg_hop,
        "TRPO (δ=0.01)": trpo_hop,
        "PPO-Clip (ε=0.2, K=10)": ppo_hop,
    }
    cheetah_main_map = {
        "PG (VPG, lr=3e-3)": pg_che,
        "TRPO (δ=0.01)": trpo_che,
        "PPO-Clip (ε=0.2, K=10)": ppo_che,
    }

    plot_main_three_algo_curves(hopper_main_map, cheetah_main_map, odir)
    plot_three_algo_kl_comparison(hopper_main_map, cheetah_main_map, odir)
    plot_trpo_kl_ablation(
        [
            ("TRPO δ=0.005", 0.005, trpo_kl005, "#2ca02c"),
            ("TRPO δ=0.01 (默认)", 0.01, trpo_hop, "#ff7f0e"),
            ("TRPO δ=0.05", 0.05, trpo_kl05, "#d62728"),
        ],
        odir,
    )
    plot_pg_baseline_and_lr(
        [
            ("REINFORCE (无基线 MC, lr=3e-3)", rf_hop, "#7f7f7f", ":"),
            ("PG (VPG, lr=1e-3)", pg_lr1, "#1f77b4", "-."),
            ("PG (VPG, lr=3e-3, 默认)", pg_hop, "#2ca02c", "-"),
            ("PG (VPG, lr=1e-2)", pg_lr3, "#d62728", "--"),
        ],
        odir,
    )
    plot_efficiency_and_cost(rows, odir)

    print(f"Saved unified summary table and 5 figures to {odir}")
    cols = [
        "group",
        "final_det_mean",
        "final_det_std",
        "post_kl_mean",
        "post_kl_max",
        "frac_kl_gt_0.01",
        "wall_time_mean_s",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
