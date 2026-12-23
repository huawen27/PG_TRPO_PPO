"""Aggregate raw PPO experiment logs and generate publication-quality figures & tables.

Reads ONLY from saved CSV/JSON logs under ``results/`` so every figure and table
is 100% traceable to raw experimental data.

Usage:
    python scripts/plot_results.py --results-dir results --output-dir figures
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
    plt.rcParams["legend.framealpha"] = 0.9


def load_group_runs(results_dir: Path, run_names: list[str]) -> list[dict[str, Any]]:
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


def interpolate_curves(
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


def smooth_series(y: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    kernel = np.ones(window) / window
    padded = np.pad(y, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def compute_steps_to_threshold(eval_df: pd.DataFrame, threshold: float) -> float:
    hit = eval_df[eval_df["eval_return_mean"] >= threshold]
    if len(hit) == 0:
        return float("nan")
    return float(hit["env_step"].iloc[0])


def summarize_group(
    group_label: str,
    env_id: str,
    eps_clip: float,
    repeat: int,
    runs: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    det_means = [r["summary"]["final_eval_deterministic"]["mean_return"] for r in runs]
    det_within_stds = [r["summary"]["final_eval_deterministic"]["std_return"] for r in runs]
    stoch_means = [r["summary"]["final_eval_stochastic"]["mean_return"] for r in runs]
    best_evals = [r["summary"]["best_periodic_eval_return"] for r in runs]
    peak_trains = [r["summary"]["peak_training_episode_return"] for r in runs]
    times = [r["summary"]["wall_time_sec"] for r in runs]
    sps = [r["summary"]["steps_per_sec"] for r in runs]

    # Sample efficiency: AUC (mean eval return over budget) & steps to threshold
    aucs = []
    steps_hit = []
    for r in runs:
        edf = r["eval_df"]
        x = edf["env_step"].to_numpy(dtype=np.float64)
        y = edf["eval_return_mean"].to_numpy(dtype=np.float64)
        aucs.append(float(np.trapezoid(y, x) / max(x[-1] - x[0], 1.0)))
        steps_hit.append(compute_steps_to_threshold(edf, threshold))

    # KL & Clipping diagnostics across updates
    post_kl_means = [float(r["train_df"]["post_update_exact_kl"].mean()) for r in runs]
    post_kl_p95s = [float(r["train_df"]["post_update_exact_kl"].quantile(0.95)) for r in runs]
    post_kl_maxs = [float(r["train_df"]["post_update_exact_kl"].max()) for r in runs]
    approx_kl_means = [float(r["train_df"]["approx_kl_k3_mean"].mean()) for r in runs]
    clip_frac_means = [float(r["train_df"]["clip_fraction_mean"].mean()) for r in runs]
    kl_gt_001 = [float((r["train_df"]["post_update_exact_kl"] > 0.01).mean()) for r in runs]
    kl_gt_002 = [float((r["train_df"]["post_update_exact_kl"] > 0.02).mean()) for r in runs]
    ev_means = [float(r["train_df"]["explained_variance"].dropna().mean()) for r in runs]

    valid_hits = [s for s in steps_hit if np.isfinite(s)]

    return {
        "group": group_label,
        "env": env_id,
        "eps_clip": eps_clip,
        "repeat_K": repeat,
        "n_seeds": len(runs),
        "final_det_mean": float(np.mean(det_means)),
        "final_det_std": float(np.std(det_means, ddof=0)),
        "final_det_ep_std_avg": float(np.mean(det_within_stds)),
        "final_stoch_mean": float(np.mean(stoch_means)),
        "final_stoch_std": float(np.std(stoch_means, ddof=0)),
        "best_eval_mean": float(np.mean(best_evals)),
        "best_eval_std": float(np.std(best_evals, ddof=0)),
        "peak_train_ep_mean": float(np.mean(peak_trains)),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs, ddof=0)),
        "threshold": threshold,
        "steps_to_threshold_mean": float(np.mean(valid_hits)) if valid_hits else float("nan"),
        "seeds_reached_threshold": f"{len(valid_hits)}/{len(runs)}",
        "post_kl_mean": float(np.mean(post_kl_means)),
        "post_kl_std": float(np.std(post_kl_means, ddof=0)),
        "post_kl_p95": float(np.mean(post_kl_p95s)),
        "post_kl_max": float(np.max(post_kl_maxs)),
        "approx_kl_k3_mean": float(np.mean(approx_kl_means)),
        "clip_frac_mean": float(np.mean(clip_frac_means)),
        "frac_updates_kl_gt_0.01": float(np.mean(kl_gt_001)),
        "frac_updates_kl_gt_0.02": float(np.mean(kl_gt_002)),
        "explained_var_mean": float(np.mean(ev_means)),
        "wall_time_mean_s": float(np.mean(times)),
        "wall_time_std_s": float(np.std(times, ddof=0)),
        "steps_per_sec_mean": float(np.mean(sps)),
    }


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_main_learning_curves(
    hopper_runs: list[dict[str, Any]],
    cheetah_runs: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    configs = [
        (axes[0], hopper_runs, "Hopper-v5", "#1f77b4"),
        (axes[1], cheetah_runs, "HalfCheetah-v5", "#d62728"),
    ]
    for ax, runs, title, color in configs:
        if not runs:
            continue
        max_step = min(r["eval_df"]["env_step"].max() for r in runs)
        grid = np.linspace(0, max_step, 120)
        mean_y, std_y = interpolate_curves([r["eval_df"] for r in runs], "env_step", "eval_return_mean", grid)
        ax.plot(grid / 1e3, mean_y, color=color, linewidth=2.2, label="PPO-Clip (ε=0.2, K=10, 3 seeds)")
        ax.fill_between(grid / 1e3, mean_y - std_y, mean_y + std_y, color=color, alpha=0.20)
        for i, r in enumerate(runs):
            df = r["eval_df"]
            ax.plot(
                df["env_step"] / 1e3,
                df["eval_return_mean"],
                color=color,
                alpha=0.28,
                linewidth=0.9,
                linestyle="--",
                label="单种子曲线" if i == 0 else None,
            )
        det_vals = [r["summary"]["final_eval_deterministic"]["mean_return"] for r in runs]
        ax.scatter(
            [max_step / 1e3],
            [np.mean(det_vals)],
            color="black",
            zorder=5,
            s=42,
            label=f"最终独立评估: {np.mean(det_vals):.1f}±{np.std(det_vals):.1f}",
        )
        ax.set_title(f"{title} 学习曲线", fontsize=12, fontweight="bold")
        ax.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10.5)
        ax.set_ylabel("独立评估平均回报", fontsize=10.5)
        ax.legend(loc="lower right", fontsize=8.8)

    save_fig(fig, out_dir, "fig1_main_learning_curves")


def plot_factor_three_panel(
    groups: list[tuple[str, list[dict[str, Any]], str]],
    title_prefix: str,
    out_dir: Path,
    stem: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))
    ax_ret, ax_kl, ax_clip = axes

    for label, runs, color in groups:
        if not runs:
            continue
        max_eval = min(r["eval_df"]["env_step"].max() for r in runs)
        grid_e = np.linspace(0, max_eval, 100)
        m_ret, s_ret = interpolate_curves([r["eval_df"] for r in runs], "env_step", "eval_return_mean", grid_e)
        ax_ret.plot(grid_e / 1e3, m_ret, label=label, color=color, linewidth=2.0)
        ax_ret.fill_between(grid_e / 1e3, m_ret - s_ret, m_ret + s_ret, color=color, alpha=0.16)

        max_tr = min(r["train_df"]["env_step"].max() for r in runs)
        grid_t = np.linspace(runs[0]["train_df"]["env_step"].min(), max_tr, 120)
        m_kl, s_kl = interpolate_curves([r["train_df"] for r in runs], "env_step", "post_update_exact_kl", grid_t)
        m_kl_sm = smooth_series(m_kl, 5)
        ax_kl.plot(grid_t / 1e3, m_kl_sm, label=label, color=color, linewidth=2.0)
        ax_kl.fill_between(grid_t / 1e3, np.maximum(0, m_kl_sm - s_kl), m_kl_sm + s_kl, color=color, alpha=0.14)

        m_cl, s_cl = interpolate_curves([r["train_df"] for r in runs], "env_step", "clip_fraction_mean", grid_t)
        m_cl_sm = smooth_series(m_cl, 5)
        ax_clip.plot(grid_t / 1e3, m_cl_sm, label=label, color=color, linewidth=2.0)
        ax_clip.fill_between(grid_t / 1e3, np.maximum(0, m_cl_sm - s_cl), m_cl_sm + s_cl, color=color, alpha=0.14)

    ax_ret.set_title(f"{title_prefix}：评估回报变化", fontsize=11.5, fontweight="bold")
    ax_ret.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_ret.set_ylabel("独立评估平均回报", fontsize=10)
    ax_ret.legend(loc="best", fontsize=8.8)

    ax_kl.axhline(0.01, color="black", linestyle=":", linewidth=1.4, label="TRPO 典型阈值 δ=0.01")
    ax_kl.set_title(f"{title_prefix}：更新后精确 KL 散度", fontsize=11.5, fontweight="bold")
    ax_kl.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_kl.set_ylabel(r"$D_{\mathrm{KL}}(\pi_{\theta_{\mathrm{old}}} \parallel \pi_{\theta_{\mathrm{new}}})$", fontsize=10)
    ax_kl.legend(loc="best", fontsize=8.5)

    ax_clip.set_title(f"{title_prefix}：截断触发比例 (Clip Fraction)", fontsize=11.5, fontweight="bold")
    ax_clip.set_xlabel(r"环境交互步数 ($\times 10^3$ 步)", fontsize=10)
    ax_clip.set_ylabel(r"$\mathbb{P}(|r_t(\theta)-1| > \epsilon)$", fontsize=10)
    ax_clip.legend(loc="best", fontsize=8.8)

    save_fig(fig, out_dir, stem)


def plot_kl_mechanism_and_tradeoff(
    k_groups: list[tuple[str, list[dict[str, Any]], str]],
    summary_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax_epoch, ax_trade = axes

    # Panel (a): Intra-batch exact KL progression across epochs 1..K
    for label, runs, color in k_groups:
        if not runs:
            continue
        traces = []
        for r in runs:
            for s in r["train_df"]["epoch_kl_trace"]:
                arr = json.loads(s)
                if len(arr) > 0:
                    traces.append(arr)
        if not traces:
            continue
        min_len = min(len(t) for t in traces)
        mat = np.array([t[:min_len] for t in traces], dtype=np.float64)
        epochs = np.arange(1, min_len + 1)
        mean_kl = mat.mean(axis=0)
        p75_kl = np.percentile(mat, 75, axis=0)
        p25_kl = np.percentile(mat, 25, axis=0)
        ax_epoch.plot(epochs, mean_kl, marker="o", markersize=4.5, linewidth=2.0, color=color, label=label)
        ax_epoch.fill_between(epochs, p25_kl, p75_kl, color=color, alpha=0.14)

    ax_epoch.axhline(0.01, color="black", linestyle=":", linewidth=1.4, label="TRPO 典型阈值 δ=0.01")
    ax_epoch.set_title("(a) 单批次多轮更新中的精确 KL 漂移", fontsize=11.5, fontweight="bold")
    ax_epoch.set_xlabel(r"批内更新轮次 $k$ ($1 \to K$)", fontsize=10)
    ax_epoch.set_ylabel("平均精确 KL 散度（均值及四分位带）", fontsize=10)
    ax_epoch.legend(loc="upper left", fontsize=8.5)

    # Panel (b): Update magnitude (mean post KL) vs final eval return on Hopper-v5
    hopper_rows = [r for r in summary_rows if r["env"] == "Hopper-v5"]
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    offset_map = {
        (0.2, 1): (10, -4),
        (0.1, 10): (8, 12),
        (0.2, 5): (-20, 14),
        (0.2, 10): (10, -6),
        (0.2, 20): (10, 4),
        (0.3, 10): (10, 4),
        (0.5, 10): (-58, 14),
    }
    for idx, row in enumerate(hopper_rows):
        color = palette[idx % len(palette)]
        x = row["post_kl_mean"]
        y = row["final_det_mean"]
        yerr = row["final_det_std"]
        ax_trade.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o",
            markersize=7.5,
            capsize=4,
            color=color,
            linewidth=1.6,
        )
        tag = f"ε={row['eps_clip']}, K={row['repeat_K']}"
        dx, dy = offset_map.get((row["eps_clip"], row["repeat_K"]), (6, 5))
        ax_trade.annotate(
            tag,
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            color=color,
            fontweight="bold",
        )

    ax_trade.axvline(0.01, color="black", linestyle=":", linewidth=1.3, label="δ=0.01 参考线")
    ax_trade.set_xlim(-0.002, 0.056)
    ax_trade.set_title("(b) Hopper-v5 更新幅度 (KL) 与性能/稳定性权衡", fontsize=11.5, fontweight="bold")
    ax_trade.set_xlabel("全训练平均更新后精确 KL 散度", fontsize=10)
    ax_trade.set_ylabel("最终独立评估回报 (Mean ± Std)", fontsize=10)
    ax_trade.legend(loc="best", fontsize=8.8)

    save_fig(fig, out_dir, "fig4_kl_mechanism_and_tradeoff")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PPO results and export summary tables")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--output-dir", type=str, default="figures")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    configure_matplotlib()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds

    hopper_main = load_group_runs(results_dir, [f"main_Hopper-v5_eps0.2_K10_seed{s}" for s in seeds])
    cheetah_main = load_group_runs(results_dir, [f"main_HalfCheetah-v5_eps0.2_K10_seed{s}" for s in seeds])

    eps_01 = load_group_runs(results_dir, [f"ablation_Hopper-v5_eps0.1_K10_seed{s}" for s in seeds])
    eps_03 = load_group_runs(results_dir, [f"ablation_Hopper-v5_eps0.3_K10_seed{s}" for s in seeds])
    eps_05 = load_group_runs(results_dir, [f"ablation_Hopper-v5_eps0.5_K10_seed{s}" for s in seeds])

    k_1 = load_group_runs(results_dir, [f"ablation_Hopper-v5_eps0.2_K1_seed{s}" for s in seeds])
    k_5 = load_group_runs(results_dir, [f"ablation_Hopper-v5_eps0.2_K5_seed{s}" for s in seeds])
    k_20 = load_group_runs(results_dir, [f"ablation_Hopper-v5_eps0.2_K20_seed{s}" for s in seeds])

    summary_rows = []
    group_specs = [
        ("Main: Hopper-v5 (ε=0.2, K=10)", "Hopper-v5", 0.2, 10, hopper_main, 1000.0),
        ("Main: HalfCheetah-v5 (ε=0.2, K=10)", "HalfCheetah-v5", 0.2, 10, cheetah_main, 1000.0),
        ("Ablation ε=0.1 (K=10)", "Hopper-v5", 0.1, 10, eps_01, 1000.0),
        ("Ablation ε=0.3 (K=10)", "Hopper-v5", 0.3, 10, eps_03, 1000.0),
        ("Ablation ε=0.5 (K=10)", "Hopper-v5", 0.5, 10, eps_05, 1000.0),
        ("Ablation K=1 (ε=0.2)", "Hopper-v5", 0.2, 1, k_1, 1000.0),
        ("Ablation K=5 (ε=0.2)", "Hopper-v5", 0.2, 5, k_5, 1000.0),
        ("Ablation K=20 (ε=0.2)", "Hopper-v5", 0.2, 20, k_20, 1000.0),
    ]
    for label, env_id, eps, k, runs, thresh in group_specs:
        if runs:
            summary_rows.append(summarize_group(label, env_id, eps, k, runs, thresh))

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "summary_table.csv", index=False, encoding="utf-8-sig")
    with open(out_dir / "summary_report.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)

    # Generate figures
    plot_main_learning_curves(hopper_main, cheetah_main, out_dir)
    plot_factor_three_panel(
        groups=[
            ("ε=0.1 (K=10)", eps_01, "#2ca02c"),
            ("ε=0.2 (K=10, 默认)", hopper_main, "#1f77b4"),
            ("ε=0.3 (K=10)", eps_03, "#ff7f0e"),
            ("ε=0.5 (K=10)", eps_05, "#d62728"),
        ],
        title_prefix="截断系数 ε 消融 (Hopper-v5)",
        out_dir=out_dir,
        stem="fig2_ablation_eps_clip",
    )
    plot_factor_three_panel(
        groups=[
            ("K=1 (ε=0.2)", k_1, "#9467bd"),
            ("K=5 (ε=0.2)", k_5, "#2ca02c"),
            ("K=10 (ε=0.2, 默认)", hopper_main, "#1f77b4"),
            ("K=20 (ε=0.2)", k_20, "#d62728"),
        ],
        title_prefix="每批更新轮数 K 消融 (Hopper-v5)",
        out_dir=out_dir,
        stem="fig3_ablation_repeat_K",
    )
    plot_kl_mechanism_and_tradeoff(
        k_groups=[
            ("K=1", k_1, "#9467bd"),
            ("K=5", k_5, "#2ca02c"),
            ("K=10 (默认)", hopper_main, "#1f77b4"),
            ("K=20", k_20, "#d62728"),
        ],
        summary_rows=summary_rows,
        out_dir=out_dir,
    )

    print(f"Saved summary table and 4 figures to {out_dir}")
    print(df_summary[["group", "final_det_mean", "final_det_std", "post_kl_mean", "post_kl_max", "clip_frac_mean", "frac_updates_kl_gt_0.01", "wall_time_mean_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
