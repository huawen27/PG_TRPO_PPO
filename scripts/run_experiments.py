"""Orchestrate multi-seed main benchmarks and PPO factor/ablation studies.

Experiments executed:
  1. Main multi-seed benchmarks (2 MuJoCo tasks x 3 seeds, unified budget):
       - Hopper-v5      (eps_clip=0.2, repeat=10, seeds=[0, 1, 2])
       - HalfCheetah-v5 (eps_clip=0.2, repeat=10, seeds=[0, 1, 2])
  2. Factor study A — Clipping parameter epsilon (Hopper-v5, K=10, 3 seeds each):
       - eps_clip in {0.1, 0.2 (reused), 0.3, 0.5}
  3. Factor study B — Update epochs per batch K (Hopper-v5, eps=0.2, 3 seeds each):
       - repeat in {1, 5, 10 (reused), 20}

Usage:
    python scripts/run_experiments.py --workers 6 --total-steps 300000
    python scripts/run_experiments.py --workers 1 --total-steps 500000  # e.g. Colab
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = PROJECT_ROOT / "train_ppo.py"


@dataclass(frozen=True)
class RunSpec:
    group: str
    run_name: str
    env: str
    seed: int
    eps_clip: float
    repeat: int
    lr: float = 3e-4


def build_experiment_plan(seeds: list[int]) -> list[RunSpec]:
    specs: list[RunSpec] = []

    # 1. Main benchmark: Hopper-v5 & HalfCheetah-v5 (eps=0.2, K=10)
    for env in ["Hopper-v5", "HalfCheetah-v5"]:
        for s in seeds:
            specs.append(
                RunSpec(
                    group=f"main_{env}",
                    run_name=f"main_{env}_eps0.2_K10_seed{s}",
                    env=env,
                    seed=s,
                    eps_clip=0.2,
                    repeat=10,
                )
            )

    # 2. Factor study A: Clipping parameter eps_clip on Hopper-v5 (K=10)
    # (eps=0.2 shares results with main_Hopper-v5 to avoid redundant compute)
    for eps in [0.1, 0.3, 0.5]:
        for s in seeds:
            specs.append(
                RunSpec(
                    group=f"ablation_eps_{eps}",
                    run_name=f"ablation_Hopper-v5_eps{eps}_K10_seed{s}",
                    env="Hopper-v5",
                    seed=s,
                    eps_clip=eps,
                    repeat=10,
                )
            )

    # 3. Factor study B: Update epochs K on Hopper-v5 (eps=0.2)
    # (K=10 shares results with main_Hopper-v5)
    for k in [1, 5, 20]:
        for s in seeds:
            specs.append(
                RunSpec(
                    group=f"ablation_K_{k}",
                    run_name=f"ablation_Hopper-v5_eps0.2_K{k}_seed{s}",
                    env="Hopper-v5",
                    seed=s,
                    eps_clip=0.2,
                    repeat=k,
                )
            )

    return specs


def execute_run(
    spec: RunSpec,
    total_steps: int,
    output_dir: Path,
    eval_interval: int,
    eval_episodes: int,
    final_eval_episodes: int,
    num_threads: int,
    force: bool,
) -> tuple[str, int, float]:
    run_dir = output_dir / spec.run_name
    done_marker = run_dir / "final_eval.json"
    if done_marker.exists() and not force:
        return spec.run_name, 0, 0.0

    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--env",
        spec.env,
        "--seed",
        str(spec.seed),
        "--total-steps",
        str(total_steps),
        "--eps-clip",
        str(spec.eps_clip),
        "--repeat",
        str(spec.repeat),
        "--lr",
        str(spec.lr),
        "--eval-interval",
        str(eval_interval),
        "--eval-episodes",
        str(eval_episodes),
        "--final-eval-episodes",
        str(final_eval_episodes),
        "--num-threads",
        str(num_threads),
        "--run-name",
        spec.run_name,
        "--output-dir",
        str(output_dir),
        "--quiet",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        err_log = run_dir / "error.log"
        run_dir.mkdir(parents=True, exist_ok=True)
        err_log.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    return spec.run_name, proc.returncode, dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PPO benchmark and ablation suite")
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--eval-interval", type=int, default=10_240)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--final-eval-episodes", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = build_experiment_plan(args.seeds)

    print(
        f"Planned {len(specs)} PPO runs (total_steps={args.total_steps}, "
        f"seeds={args.seeds}, workers={args.workers})",
        flush=True,
    )
    t_all = time.perf_counter()

    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                execute_run,
                spec,
                args.total_steps,
                output_dir,
                args.eval_interval,
                args.eval_episodes,
                args.final_eval_episodes,
                args.num_threads,
                args.force,
            ): spec
            for spec in specs
        }
        completed = 0
        for fut in concurrent.futures.as_completed(futs):
            run_name, rc, dt = fut.result()
            completed += 1
            if rc != 0:
                failures.append(run_name)
                print(f"[{completed:2d}/{len(specs)}] FAILED {run_name} (rc={rc})", flush=True)
            else:
                res_file = output_dir / run_name / "final_eval.json"
                with open(res_file, "r", encoding="utf-8") as f:
                    res = json.load(f)
                det = res["final_eval_deterministic"]
                tag = "SKIPPED(cached)" if dt == 0.0 else f"{dt:5.1f}s"
                print(
                    f"[{completed:2d}/{len(specs)}] OK {run_name:44s} | "
                    f"final_det={det['mean_return']:8.2f}±{det['std_return']:6.2f} | {tag}",
                    flush=True,
                )

    total_dt = time.perf_counter() - t_all
    print(f"Suite completed in {total_dt:.1f}s. Failures: {len(failures)}", flush=True)
    if failures:
        raise SystemExit(f"Failed runs: {failures}")


if __name__ == "__main__":
    main()
