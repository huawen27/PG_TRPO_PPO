"""Orchestrate PG (VPG + REINFORCE) and TRPO multi-seed benchmarks & ablations.

Aligned 100% with the existing PPO experiments under ``results/``:
  - Same 2 MuJoCo tasks: Hopper-v5, HalfCheetah-v5
  - Same environment interaction budget: 300,000 steps (step_per_collect=2048)
  - Same 3 independent seeds: [0, 1, 2]
  - Same [64, 64] Tanh networks, frozen obs_rms, and 20-episode independent evaluation

Experiments executed (27 runs total):
  1. Main PG (VPG with Value Baseline + GAE, lr=3e-3): Hopper-v5 & HalfCheetah-v5 x 3 seeds (6)
  2. Main TRPO (max_kl=0.01): Hopper-v5 & HalfCheetah-v5 x 3 seeds (6)
  3. PG Baseline & LR Ablation on Hopper-v5 (3 seeds each):
       - REINFORCE (no Critic baseline, MC returns, lr=3e-3) (3)
       - VPG lr=1e-3 (3)
       - VPG lr=1e-2 (3)
  4. TRPO KL Threshold Ablation on Hopper-v5 (3 seeds each):
       - TRPO max_kl=0.005 (3)
       - TRPO max_kl=0.05 (3)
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
TRAIN_SCRIPT = PROJECT_ROOT / "train_algo.py"


@dataclass(frozen=True)
class RunSpec:
    algo: str
    run_name: str
    env: str
    seed: int
    lr: float = 3e-3
    critic_lr: float = 1e-3
    max_kl: float = 0.01
    repeat: int = 10


def build_plan(seeds: list[int]) -> list[RunSpec]:
    specs: list[RunSpec] = []

    # 1. Main PG (VPG w/ baseline+GAE) & Main TRPO on both MuJoCo tasks
    for env in ["Hopper-v5", "HalfCheetah-v5"]:
        for s in seeds:
            specs.append(
                RunSpec(
                    algo="pg",
                    run_name=f"main_pg_{env}_lr0.003_seed{s}",
                    env=env,
                    seed=s,
                    lr=3e-3,
                    critic_lr=1e-3,
                    repeat=10,
                )
            )
            specs.append(
                RunSpec(
                    algo="trpo",
                    run_name=f"main_trpo_{env}_kl0.01_seed{s}",
                    env=env,
                    seed=s,
                    critic_lr=1e-3,
                    max_kl=0.01,
                    repeat=10,
                )
            )

    # 2. PG Baseline ablation (REINFORCE w/o Critic) & LR ablation on Hopper-v5
    for s in seeds:
        specs.append(
            RunSpec(
                algo="reinforce",
                run_name=f"ablation_reinforce_Hopper-v5_lr0.003_seed{s}",
                env="Hopper-v5",
                seed=s,
                lr=3e-3,
            )
        )
    for lr in [1e-3, 1e-2]:
        for s in seeds:
            specs.append(
                RunSpec(
                    algo="pg",
                    run_name=f"ablation_pg_Hopper-v5_lr{lr}_seed{s}",
                    env="Hopper-v5",
                    seed=s,
                    lr=lr,
                    critic_lr=1e-3,
                    repeat=10,
                )
            )

    # 3. TRPO KL threshold delta ablation on Hopper-v5
    for max_kl in [0.005, 0.05]:
        for s in seeds:
            specs.append(
                RunSpec(
                    algo="trpo",
                    run_name=f"ablation_trpo_Hopper-v5_kl{max_kl}_seed{s}",
                    env="Hopper-v5",
                    seed=s,
                    critic_lr=1e-3,
                    max_kl=max_kl,
                    repeat=10,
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
        "--algo",
        spec.algo,
        "--env",
        spec.env,
        "--seed",
        str(spec.seed),
        "--total-steps",
        str(total_steps),
        "--lr",
        str(spec.lr),
        "--critic-lr",
        str(spec.critic_lr),
        "--max-kl",
        str(spec.max_kl),
        "--repeat",
        str(spec.repeat),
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
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "error.log").write_text(
            proc.stdout + "\n--- STDERR ---\n" + proc.stderr,
            encoding="utf-8",
        )
    return spec.run_name, proc.returncode, dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PG and TRPO benchmarks & ablations")
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--eval-interval", type=int, default=10_240)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--final-eval-episodes", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = build_plan(args.seeds)

    print(
        f"Planned {len(specs)} PG/TRPO runs (total_steps={args.total_steps}, "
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
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            run_name, rc, dt = fut.result()
            done += 1
            if rc != 0:
                failures.append(run_name)
                print(f"[{done:2d}/{len(specs)}] FAILED {run_name} (rc={rc})", flush=True)
            else:
                res_file = output_dir / run_name / "final_eval.json"
                with open(res_file, "r", encoding="utf-8") as f:
                    res = json.load(f)
                det = res["final_eval_deterministic"]
                tag = "SKIPPED(cached)" if dt == 0.0 else f"{dt:5.1f}s"
                print(
                    f"[{done:2d}/{len(specs)}] OK {run_name:48s} | "
                    f"final_det={det['mean_return']:8.2f}±{det['std_return']:6.2f} | {tag}",
                    flush=True,
                )

    print(f"PG/TRPO suite completed in {time.perf_counter() - t_all:.1f}s. Failures: {len(failures)}", flush=True)
    if failures:
        raise SystemExit(f"Failed runs: {failures}")


if __name__ == "__main__":
    main()
